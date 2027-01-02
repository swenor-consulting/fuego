#!/usr/bin/env python3
"""Adaptive peak-finding multi-user concurrency sweep for released Fuego Muse setups.

Canonical rule (aligned with bench/TESTING_PROTOCOL.md and enfuego.dev):
- Starts at level 1 (anchored to validated context_sweep fresh trials).
- Minimum doubling sweep: 1, 2, 4, 8 (stopping earlier ONLY on confirmed server_capacity).
- At c=2 and c=4, recheck any dip/tie against running best (retaining both passes, using
  final pass) and ALWAYS continue doubling.
- At c >= 8, a confirmed dip or tie against running best stops doubling (stop_reason="decline").
- Confirmed reproducible server capacity rejection (two independent attempts) stops immediately
  with {"status": "capacity_exceeded", "reason": "server_capacity", "confirmed": true}.
- Midpoint refinement: refine midpoints between best doubling and its nearest tested neighbors
  on each side (including a rejected upper boundary), then rank all status=="ok" levels by
  unrounded (median_total_tps, -c).
- Per-repeat atomic checkpointing (--checkpoint) bound to setup/model/topology/engine_revision/
  anchor_sha256/generation+server settings/harness_sha256 so multi-window sweeps resume cleanly
  at exact repeat granularity without cross-setup contamination.
"""
import argparse
import hashlib
import json
import os
import statistics
import threading
import time
import urllib.error
from pathlib import Path
from uuid import uuid4

from muse_context_sweep import build_prompt_for_target, detect_model, sse_chat
from sse_reader import HttpStatusError, expected_mode_setup, loads_strict_json, mode_setup


def unrounded_median_total_tps(repeats) -> float:
    vals = []
    for rep in repeats:
        tot_toks = sum(r["completion_tokens"] for r in rep["requests"])
        vals.append(1000.0 * tot_toks / rep["wall_ms"])
    return float(statistics.median(vals))


def rank_key(tps: float, c: int) -> tuple[float, int]:
    return (tps, -c)


def is_server_capacity_http_error(exc: Exception) -> bool:
    return isinstance(exc, (urllib.error.HTTPError, HttpStatusError)) and exc.code in (429, 507)


def run_level_repeat(url: str, model: str, setup: str, sz: int, cal_body: str, c: int, pass_idx: int, rep: int, max_tokens: int, reasoning_effort: str = "none", allow_natural_stop: bool = False, topology: str | None = None):
    expected_setup = expected_mode_setup(setup, topology)
    if expected_setup is None:
        raise ValueError(f"Unknown or mismatched setup/topology: {setup!r} / {topology!r}")
    reset_res = sse_chat(url, model, [{"role": "user", "content": f"Reset conc {sz} c{c} p{pass_idx} r{rep}."}], max_tokens=2, reasoning_effort="none", allow_empty_completion=True)
    if mode_setup(reset_res.get("mode")) != expected_setup:
        raise RuntimeError(f"Reset at ctx={sz} c={c} p{pass_idx} r{rep}: timings.mode setup mismatch")

    wall_start = [0.0]

    def mark_release():
        wall_start[0] = time.perf_counter()

    barrier = threading.Barrier(c + 1, action=mark_release)
    results = [None] * c
    capacity_hits = []
    fatal_errors = []
    ts_base = int(time.time())
    namespace = uuid4().hex

    def worker(slot: int):
        pid = f"ctx{sz}_c{c}_p{pass_idx}_r{rep}_s{slot}"
        prompt = f"[CONC_{setup}_{sz}_C{c}_P{pass_idx}_R{rep}_S{slot}_{ts_base + slot}]\n{cal_body}"
        cache_salt = f"{namespace}:{pid}"
        try:
            assert len(cache_salt) >= 32
            barrier.wait(timeout=30)
            res = sse_chat(url, model, [{"role": "user", "content": prompt}], max_tokens=max_tokens, reasoning_effort=reasoning_effort, cache_salt=cache_salt)
            res.pop("_text", None)
            if mode_setup(res.get("mode")) != expected_setup:
                fatal_errors.append(f"slot {slot}: timings.mode setup mismatch")
                return
            ct = res["completion_tokens"]
            fr = res["finish_reason"]
            rt_val = res["reasoning_tokens"]
            if allow_natural_stop:
                if ct < 64 or ct > max_tokens or (ct < max_tokens and fr != "stop"):
                    fatal_errors.append(f"slot {slot}: completion_tokens or finish_reason invalid")
                    return
            elif ct != max_tokens:
                fatal_errors.append(f"slot {slot}: completion_tokens does not match output budget")
                return
            if abs(res["prompt_tokens"] - sz) > 32:
                fatal_errors.append(f"slot {slot}: prompt_tokens outside target +/-32")
                return
            if res["cached_prefix_tokens"] not in (0, 68):
                fatal_errors.append(f"slot {slot}: cached_prefix_tokens not in {{0, 68}}")
                return
            if res["ttft_ms"] <= 0 or res["decode_tps"] <= 0 or res["total_ms"] <= 0:
                fatal_errors.append(f"slot {slot}: non-positive timing")
                return
            slot_rec = {
                "slot": slot,
                "prompt_id": pid,
                "prompt_tokens": res["prompt_tokens"],
                "cached_prefix_tokens": res["cached_prefix_tokens"],
                "completion_tokens": ct,
                "reasoning_tokens": rt_val,
                "finish_reason": fr,
                "ttft_ms": res["ttft_ms"],
                "decode_tps": res["decode_tps"],
                "total_ms": res["total_ms"],
                "ok": True,
            }
            results[slot] = slot_rec
        except Exception as exc:
            if is_server_capacity_http_error(exc):
                capacity_hits.append(f"slot {slot}: HTTP {getattr(exc, 'code', '?')}")
            elif isinstance(exc, urllib.error.HTTPError):
                fatal_errors.append(f"slot {slot}: HTTP {exc.code}")
            elif isinstance(exc, RuntimeError):
                fatal_errors.append(f"slot {slot}: {exc}")
            else:
                fatal_errors.append(f"slot {slot}: {type(exc).__name__}")

    threads = [threading.Thread(target=worker, args=(s,)) for s in range(c)]
    for t in threads:
        t.start()
    barrier.wait(timeout=30)
    for t in threads:
        t.join()
    wall_ms = round((time.perf_counter() - wall_start[0]) * 1e3, 2)

    if fatal_errors:
        raise RuntimeError(f"Invalid sweep run at ctx={sz} c={c} p{pass_idx} r{rep}: {'; '.join(fatal_errors[:3])}")
    if capacity_hits:
        return None, True
    return {"repeat": rep, "wall_ms": wall_ms, "requests": results}, False


def save_checkpoint(path: Path | None, ckpt: dict):
    if not path:
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ckpt, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_or_init_checkpoint(path: Path | None, expected_meta: dict) -> dict:
    if path and path.is_file():
        try:
            ckpt = loads_strict_json(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Invalid checkpoint JSON: {exc}") from exc
        if not isinstance(ckpt, dict):
            raise RuntimeError(f"Checkpoint JSON must be an object, got {type(ckpt).__name__}")
        meta = ckpt.get("_meta")
        if meta != expected_meta:
            raise RuntimeError(f"Checkpoint metadata mismatch (refusing cross-setup/setting reuse): {meta} != {expected_meta}")
        return ckpt
    ckpt = {"_meta": expected_meta, "sizes": {}}
    save_checkpoint(path, ckpt)
    return ckpt


def measure_pass_resumable(
    url: str, model: str, setup: str, sz: int, cal_body: str, c: int, pass_idx: int, reps: int, max_tokens: int,
    ckpt: dict, ckpt_path: Path | None, reasoning_effort: str = "none", allow_natural_stop: bool = False,
    topology: str | None = None,
):
    sz_state = ckpt["sizes"].setdefault(str(sz), {})
    c_state = sz_state.setdefault(str(c), {"passes": {}, "final": None})
    p_key = str(pass_idx)
    p_state = c_state["passes"].setdefault(p_key, {"status": None, "repeats": []})

    if p_state["status"] == "capacity_exceeded":
        print(f"[{setup} ctx={sz} c={c:2d} p{pass_idx}] Resumed confirmed server_capacity from checkpoint", flush=True)
        return {"status": "capacity_exceeded", "reason": "server_capacity", "confirmed": True}, 0.0
    if p_state["status"] == "ok" and len(p_state["repeats"]) == reps:
        med = unrounded_median_total_tps(p_state["repeats"])
        print(f"[{setup} ctx={sz} c={c:2d} p{pass_idx}] Resumed completed pass from checkpoint (tps={med:.4f})", flush=True)
        return {"status": "ok", "repeats": p_state["repeats"]}, med

    repeats = list(p_state["repeats"])
    for rep in range(len(repeats) + 1, reps + 1):
        rep_rec, cap_hit = run_level_repeat(url, model, setup, sz, cal_body, c, pass_idx, rep, max_tokens, reasoning_effort=reasoning_effort, allow_natural_stop=allow_natural_stop, topology=topology)
        if cap_hit:
            print(f"[{setup} ctx={sz} c={c:2d}] Server capacity rejection observed; confirming with second independent attempt...", flush=True)
            _, cap_hit2 = run_level_repeat(url, model, setup, sz, cal_body, c, pass_idx + 100, 1, max_tokens, reasoning_effort=reasoning_effort, allow_natural_stop=allow_natural_stop, topology=topology)
            if not cap_hit2:
                raise RuntimeError(f"Non-reproducible capacity error at ctx={sz} c={c}; aborting run")
            p_state["status"] = "capacity_exceeded"
            p_state["repeats"] = []
            save_checkpoint(ckpt_path, ckpt)
            return {"status": "capacity_exceeded", "reason": "server_capacity", "confirmed": True}, 0.0
        repeats.append(rep_rec)
        p_state["repeats"] = repeats
        if len(repeats) == reps:
            p_state["status"] = "ok"
        save_checkpoint(ckpt_path, ckpt)
        tot_toks = sum(r["completion_tokens"] for r in rep_rec["requests"])
        tot_tps = 1000.0 * tot_toks / rep_rec["wall_ms"]
        mean_tot = sum(r["total_ms"] for r in rep_rec["requests"]) / c
        print(
            f"[{setup} ctx={sz} c={c:2d} p{pass_idx} r{rep}] ok={c}/{c} wall={rep_rec['wall_ms']:.1f}ms "
            f"total_tps={tot_tps:.2f} mean_total={mean_tot:.1f}ms (checkpointed)",
            flush=True,
        )
    med = unrounded_median_total_tps(repeats)
    return {"status": "ok", "repeats": repeats}, med


def load_level1_anchor_tps(speed_json_path: str, expected_setup: str, expected_model: str, expected_topo: str, expected_rev: str, sz_str: str) -> tuple[float, str]:
    raw = Path(speed_json_path).read_bytes()
    anchor_sha = hashlib.sha256(raw).hexdigest()
    try:
        sp = loads_strict_json(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid anchor speed.json: {exc}") from exc
    if not isinstance(sp, dict):
        raise RuntimeError(f"Anchor speed.json must be an object, got {type(sp).__name__}")
    if sp.get("model") != expected_model:
        raise RuntimeError(f"Anchor speed.json model mismatch: {sp.get('model')} != {expected_model}")
    if sp.get("topology") != expected_topo:
        raise RuntimeError(f"Anchor speed.json topology mismatch: {sp.get('topology')} != {expected_topo}")
    cs = sp.get("context_sweep") or {}
    if cs.get("setup") != expected_setup or cs.get("topology") != expected_topo or cs.get("engine_revision") != expected_rev:
        raise RuntimeError(
            f"Anchor context_sweep metadata mismatch: setup={cs.get('setup')}, topo={cs.get('topology')}, rev={cs.get('engine_revision')}"
        )
    if "model" in cs and cs["model"] != expected_model:
        raise RuntimeError(f"Anchor context_sweep model mismatch: {cs['model']} != {expected_model}")
    sz_map = cs.get("sizes") if isinstance(cs.get("sizes"), dict) else cs
    fresh = sz_map[sz_str]["fresh"]
    if len(fresh) != 3:
        raise RuntimeError(f"Anchor context_sweep.{sz_str}.fresh expected 3 trials, got {len(fresh)}")
    vals = [1000.0 * tr["completion_tokens"] / tr["total_ms"] for tr in fresh]
    return float(statistics.median(vals)), anchor_sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--setup", required=True)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--engine-revision", required=True)
    ap.add_argument("--anchor-speed-json", required=True)
    ap.add_argument("--sizes", default="8192")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--allow-natural-stop", action="store_true")
    ap.add_argument("--max-seq", type=int, default=36864)
    ap.add_argument("--max-concurrent-slots", type=int, default=8)
    ap.add_argument("--max-safe-concurrency", type=int, default=32)
    ap.add_argument("--checkpoint", default=None, help="Per-repeat atomic checkpoint JSON bound to full run metadata")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    expected_setup = expected_mode_setup(args.setup, args.topology)
    if expected_setup is None:
        raise ValueError(f"Unknown or mismatched --setup/--topology: {args.setup!r} / {args.topology!r}")

    model = detect_model(args.url)
    warm = sse_chat(args.url, model, [{"role": "user", "content": "Say ready in one word."}], max_tokens=8, reasoning_effort="none", allow_empty_completion=True)
    if mode_setup(warm.get("mode")) != expected_setup:
        raise RuntimeError("Warmup timings.mode setup mismatch")

    harness_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    helper_sha = hashlib.sha256((Path(__file__).resolve().parent / "muse_context_sweep.py").read_bytes()).hexdigest()
    sizes_list = [s.strip() for s in args.sizes.split(",") if s.strip()]
    l1_map = {}
    anchor_sha = None
    for sz_str in sizes_list:
        l1_tps, anchor_sha = load_level1_anchor_tps(args.anchor_speed_json, args.setup, model, args.topology, args.engine_revision, sz_str)
        l1_map[sz_str] = l1_tps

    ckpt_meta = {
        "setup": args.setup,
        "model": model,
        "topology": args.topology,
        "engine_revision": args.engine_revision,
        "anchor_sha256": anchor_sha,
        "output_budget": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "reps": args.reps,
        "max_seq": args.max_seq,
        "max_concurrent_slots": args.max_concurrent_slots,
        "harness_sha256": harness_sha,
        "helper_sha256": helper_sha,
    }
    ckpt_path = Path(args.checkpoint) if args.checkpoint else None
    ckpt = load_or_init_checkpoint(ckpt_path, ckpt_meta)

    out = {
        "version": 1,
        "setup": args.setup,
        "model": model,
        "topology": args.topology,
        "engine_revision": args.engine_revision,
        "output_budget": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "max_seq": args.max_seq,
        "max_concurrent_slots": args.max_concurrent_slots,
        "sizes": {},
    }

    for sz_str in sizes_list:
        sz = int(sz_str)
        l1_tps = l1_map[sz_str]
        print(f"[{args.setup} ctx={sz}] Verified Level 1 anchor unrounded median total_tps={l1_tps:.4f}", flush=True)

        cal_txt = build_prompt_for_target(args.url, model, sz, f"CONC_CAL_{sz}_{int(time.time())}", expected_setup=expected_setup)
        cal_body = cal_txt.split("\n", 1)[1]

        tested: dict[int, tuple[dict, float]] = {1: ({"status": "ok", "source": "context_sweep_anchor"}, l1_tps)}
        best_dbl_c = 1
        best_dbl_tps = l1_tps
        stop_reason = "safety_limit"
        doublings_tested = [1]

        # Phase 1: Exponential doubling (minimum 1, 2, 4, 8 unless confirmed server_capacity)
        c = 2
        while c <= args.max_safe_concurrency:
            sz_state = ckpt["sizes"].setdefault(sz_str, {})
            c_state = sz_state.setdefault(str(c), {"passes": {}, "final": None})
            if c_state.get("final") is not None:
                entry = c_state["final"]
                tps = unrounded_median_total_tps(entry["repeats"]) if entry.get("status") == "ok" else 0.0
                print(f"[{args.setup} ctx={sz} c={c}] Resumed finalized level from checkpoint (status={entry['status']} tps={tps:.4f})", flush=True)
            else:
                entry, tps = measure_pass_resumable(args.url, model, args.setup, sz, cal_body, c, 1, args.reps, args.max_tokens, ckpt, ckpt_path, reasoning_effort=args.reasoning_effort, allow_natural_stop=args.allow_natural_stop, topology=args.topology)
                if entry["status"] == "ok" and rank_key(tps, c) <= rank_key(best_dbl_tps, best_dbl_c):
                    print(f"[{args.setup} ctx={sz} c={c}] Dip/tie ({tps:.4f} vs best {best_dbl_tps:.4f} @ c={best_dbl_c}), confirming...", flush=True)
                    entry2, tps2 = measure_pass_resumable(args.url, model, args.setup, sz, cal_body, c, 2, args.reps, args.max_tokens, ckpt, ckpt_path, reasoning_effort=args.reasoning_effort, allow_natural_stop=args.allow_natural_stop, topology=args.topology)
                    if entry2["status"] != "ok":
                        entry, tps = entry2, 0.0
                    else:
                        entry2["rechecked"] = True
                        entry2["recheck_initial_repeats"] = entry["repeats"]
                        entry, tps = entry2, tps2
                c_state["final"] = entry
                save_checkpoint(ckpt_path, ckpt)

            tested[c] = (entry, tps)
            doublings_tested.append(c)
            if entry["status"] != "ok":
                stop_reason = "capacity_exceeded"
                break
            if rank_key(tps, c) > rank_key(best_dbl_tps, best_dbl_c):
                best_dbl_c, best_dbl_tps = c, tps
            elif c >= 8:
                stop_reason = "decline"
                break
            c *= 2

        # Phase 2: Refine midpoints between best_dbl_c and its nearest tested doubling neighbors on each side
        doublings_sorted = sorted(doublings_tested)
        idx = doublings_sorted.index(best_dbl_c)
        candidates = []
        if idx > 0:
            lo = doublings_sorted[idx - 1]
            if best_dbl_c - lo >= 2:
                candidates.append((lo + best_dbl_c) // 2)
        if idx + 1 < len(doublings_sorted):
            hi = doublings_sorted[idx + 1]
            if hi - best_dbl_c >= 2:
                candidates.append((best_dbl_c + hi) // 2)

        for cand in sorted(set(candidates)):
            if cand > args.max_safe_concurrency or cand in tested:
                continue
            sz_state = ckpt["sizes"].setdefault(sz_str, {})
            c_state = sz_state.setdefault(str(cand), {"passes": {}, "final": None})
            if c_state.get("final") is not None:
                entry = c_state["final"]
                tps = unrounded_median_total_tps(entry["repeats"]) if entry.get("status") == "ok" else 0.0
                print(f"[{args.setup} ctx={sz} c={cand}] Resumed refinement from checkpoint (tps={tps:.4f})", flush=True)
            else:
                print(f"[{args.setup} ctx={sz}] Midpoint refinement at c={cand}...", flush=True)
                entry, tps = measure_pass_resumable(args.url, model, args.setup, sz, cal_body, cand, 1, args.reps, args.max_tokens, ckpt, ckpt_path, reasoning_effort=args.reasoning_effort, allow_natural_stop=args.allow_natural_stop, topology=args.topology)
                c_state["final"] = entry
                save_checkpoint(ckpt_path, ckpt)
            tested[cand] = (entry, tps)

        ok_items = [(k, tps) for k, (e, tps) in tested.items() if e["status"] == "ok"]
        peak_c, _ = max(ok_items, key=lambda kv: rank_key(kv[1], kv[0]))

        levels_out = {str(k): tested[k][0] for k in sorted(tested)}
        out["sizes"][sz_str] = {
            "stop_reason": stop_reason,
            "peak_concurrency": peak_c,
            "peak_confirmed": stop_reason in ("decline", "capacity_exceeded"),
            "levels": levels_out,
        }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
