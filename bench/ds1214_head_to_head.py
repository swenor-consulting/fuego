#!/usr/bin/env python3
"""Apples-to-apples OpenAI HTTP/SSE head-to-head benchmark for DeepSeek-V4.1-Flash (DS1214).

Runs identical workloads against any OpenAI-compatible server (Fuego serve-ds1214 Switch/Ring,
or dsv4-pico):
  1. 5 real single-stream (c=1) decode workloads (256 tokens each, SSE streaming):
     - Python Code (quicksort + tests)
     - Rust Systems Code (lock-free ring buffer)
     - Technical Chat (RoCEv2 RDMA allreduce explanation)
     - Structured JSON (API schema generation)
     - Agentic Tool/Code Edit (refactoring a class with diffs)
  2. Multi-turn Prefix KV Cache Reuse (Turn 1 cold ~1200 tok system+doc vs Turn 2 warm follow-up)
  3. Cold Prefill throughput (~512, ~1024, ~2048, ~4096 tokens, max_tokens=1)
  4. Plain AR baseline check (when supported via use_spec=false)
"""

import argparse
import concurrent.futures
import json
import math
import re
import sys
import time
import urllib.request

from sse_reader import VALID_EFFORTS, allowed_efforts_for_model, loads_strict_json, sse_chat

HEX40 = re.compile(r"^[0-9a-f]{40}\Z")
ZERO_SHA = "0" * 40


WORKLOADS = [
    (
        "code_python",
        "Write a clean, well-typed Python implementation of quicksort and mergesort with unit tests using pytest.",
        256,
    ),
    (
        "code_rust",
        "Write a thread-safe bounded SPSC ring buffer in Rust using std::sync::atomic with push, pop, len, and a unit test.",
        256,
    ),
    (
        "chat_tech",
        "Explain clearly how RoCEv2 RDMA Write with Immediate works for 4-node tensor-parallel LLM inference, comparing a 1-hop switch fabric against a 2-hop bidirectional ring.",
        256,
    ),
    (
        "json_struct",
        "Return a valid JSON array of 10 synthetic cloud GPU server inventory records. Each object must have fields: id, hostname, region, gpu_model, gpu_count, memory_gb, interconnect, status, and monthly_cost_usd.",
        256,
    ),
    (
        "agentic_edit",
        "You are an autonomous coding agent. Given a Python FastAPI service with /health, /items, and /orders endpoints, produce a structured step-by-step plan and concrete code patches to add Redis caching with TTL, circuit-breaker fallback, and Prometheus latency histograms.",
        256,
    ),
]


def detect_model_info(base_url, requested_model=None, api_key=None):
    hdrs = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    mreq = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models", headers=hdrs)
    with urllib.request.urlopen(mreq, timeout=15) as r:
        try:
            mdata = loads_strict_json(r.read().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"/v1/models returned invalid JSON: {exc}") from exc
    if not isinstance(mdata, dict):
        raise RuntimeError(f"/v1/models expected JSON object, got {type(mdata).__name__}")
    entries = mdata.get("data")
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("/v1/models returned empty data")
    entry = None
    if requested_model:
        for item in entries:
            if isinstance(item, dict) and item.get("id") == requested_model:
                entry = item
                break
        if entry is None:
            raise RuntimeError(f"Model {requested_model!r} not found in /v1/models")
    else:
        entry = entries[0]
    if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not entry["id"]:
        raise RuntimeError("/v1/models entry missing model id")
    max_seq = entry.get("max_model_len")
    if type(max_seq) is not int or max_seq <= 0:
        raise RuntimeError(f"/v1/models entry for {entry['id']!r} missing valid max_model_len (got {max_seq!r})")
    return entry["id"], max_seq


def make_filler_prompt(approx_tokens):
    # Deterministic non-trivial technical prose (~120 tokens per paragraph)
    para = (
        "Section {i}: In high-throughput distributed inference clusters built on unified memory "
        "Blackwell nodes, tensor parallelism shards attention projections, routed MoE experts, and "
        "vocabulary heads across four ranks connected by 200 Gbps RoCEv2 links. Careful overlap of "
        "RDMA all-reduce collectives with L2 weight prefetching and CUDA graph replay minimizes "
        "per-layer synchronization jitter while sustaining deterministic greedy verification across "
        "multi-token speculative blocks.\n"
    )
    n_paras = max(1, approx_tokens // 85)
    body = "".join(para.format(i=k) for k in range(n_paras))
    return f"{body}\nSummarize the main architectural theme in one short sentence."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-ar", action="store_true")
    ap.add_argument("--concurrency", default="1,4,8", help="Comma-separated multi-user concurrency levels (e.g. 1,4,8,16)")
    ap.add_argument("--conc-tokens", type=int, default=128)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--max-reasoning-tokens", type=int, default=None)
    ap.add_argument("--engine-revision", required=True)
    ap.add_argument("--topology", default=None)
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()
    if not HEX40.match(args.engine_revision) or args.engine_revision == ZERO_SHA:
        raise ValueError(f"--engine-revision must be a non-zero 40-char lowercase git SHA, got {args.engine_revision!r}")
    if args.reasoning_effort not in VALID_EFFORTS:
        raise ValueError(f"--reasoning-effort must be one of {sorted(VALID_EFFORTS)}, got {args.reasoning_effort!r}")
    import os
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    base_extra = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else None
    if args.reasoning_effort == "none":
        if args.max_reasoning_tokens is not None:
            raise ValueError("--max-reasoning-tokens must not be set when --reasoning-effort is 'none'")
        max_rsn = None
    else:
        if args.max_reasoning_tokens is None or not (1 <= args.max_reasoning_tokens <= 16384):
            raise ValueError("--max-reasoning-tokens (int in 1..16384) is required when --reasoning-effort != 'none'")
        max_rsn = args.max_reasoning_tokens
    workload_extra = dict(base_extra) if base_extra else {}
    if max_rsn is not None:
        workload_extra["max_reasoning_tokens"] = max_rsn
    if not workload_extra:
        workload_extra = None

    # Query /v1/models for model id (when not passed) and server max_model_len
    model, max_seq = detect_model_info(args.url, requested_model=args.model, api_key=api_key)
    allowed_eff = allowed_efforts_for_model(model)
    if args.reasoning_effort not in allowed_eff:
        raise ValueError(
            f"--reasoning-effort must be one of {sorted(allowed_eff)} for model {model!r}, got {args.reasoning_effort!r}"
        )
    print(f"=== Benchmarking [{args.label}] url={args.url} model={model} max_seq={max_seq} ===", flush=True)

    # Warmup (short 16-tok request so CUDA graphs & caches are warm; unmeasured, may end without visible text)
    _ = sse_chat(
        args.url, model, [{"role": "user", "content": "Say hello in five words."}], 16,
        extra={"reasoning_effort": "none"}, api_key=api_key, allow_empty_completion=True,
    )

    results = {
        "label": args.label,
        "url": args.url,
        "model": model,
        "engine_revision": args.engine_revision,
        "max_seq": max_seq,
        "reasoning_effort": args.reasoning_effort,
        "conc_tokens": args.conc_tokens,
        "workloads": {},
        "prefill": {},
        "prefix_cache": {},
        "concurrency": {},
    }
    if max_rsn is not None:
        results["max_reasoning_tokens"] = max_rsn
    if args.topology:
        results["topology"] = args.topology

    # 1. 5 Decode workloads
    tps_list = []
    for name, prompt, max_tok in WORKLOADS:
        res = sse_chat(args.url, model, [{"role": "user", "content": prompt}], max_tok, extra=workload_extra, api_key=api_key)
        res.pop("_text", None)
        wl_cached = (res.get("timings") or {}).get("cached_prefix_tokens")
        if type(wl_cached) is not int or wl_cached < 0:
            raise RuntimeError(f"Workload {name} missing measured timings.cached_prefix_tokens (got {wl_cached!r})")
        if max_rsn is not None and res["finish_reason"] != "stop":
            raise RuntimeError(
                f"Workload {name} ended with finish_reason={res['finish_reason']!r} (must be 'stop' for thinking runs; budget reached)"
            )
        results["workloads"][name] = res
        tps_list.append(res["decode_tps"])
        tm = res.get("timings") or {}
        extra = ""
        if tm:
            extra = (
                f" | acc={tm.get('avg_tok_per_round', 0):.2f} "
                f"draft={tm.get('draft_ms_avg', 0):.2f}ms ver={tm.get('verify_ms_avg', 0):.2f}ms"
            )
        print(
            f"  [{name:12s}] {res['completion_tokens']:3d} tok | TTFT={res['ttft_ms']:6.1f}ms | "
            f"decode={res['decode_tps']:6.2f} tok/s{extra}",
            flush=True,
        )
    results["avg_decode_tps"] = round(sum(tps_list) / len(tps_list), 2)
    print(f"  >>> 5-Workload Mean Decode: {results['avg_decode_tps']:.2f} tok/s", flush=True)

    # 2. Cold Prefill (512, 1024, 2048, 4096 approx tokens, distinct leading digit per length!)
    allowed_cold_cached = (0, 68) if model.startswith("muse") else (0,)
    for target_len in [512, 1024, 2048, 4096]:
        p_txt = f"{target_len} [COLD_RUN_{args.label}_{target_len}_{int(time.time())}]\n" + make_filler_prompt(target_len)
        res = sse_chat(args.url, model, [{"role": "user", "content": p_txt}], 4, extra=workload_extra, api_key=api_key)
        ptok = res["prompt_tokens"]
        if ptok <= 0:
            raise RuntimeError(f"Prefill ~{target_len} missing measured prompt_tokens")
        pf_cached = (res.get("timings") or {}).get("cached_prefix_tokens")
        if type(pf_cached) is not int or pf_cached not in allowed_cold_cached:
            allowed_desc = "0 or 68" if model.startswith("muse") else "0"
            raise RuntimeError(
                f"Prefill ~{target_len} timings.cached_prefix_tokens must be {allowed_desc} (got {pf_cached!r})"
            )
        if pf_cached >= ptok:
            raise RuntimeError(
                f"Prefill ~{target_len} cached_prefix_tokens ({pf_cached}) must be less than prompt_tokens ({ptok})"
            )
        pf_ms = (res.get("timings") or {}).get("prefill_ms")
        if type(pf_ms) not in (int, float) or not math.isfinite(pf_ms) or pf_ms <= 0:
            raise RuntimeError(f"Prefill ~{target_len} missing measured timings.prefill_ms")
        pf_tps = round((ptok - pf_cached) / max(pf_ms * 1e-3, 1e-6), 1)
        results["prefill"][str(target_len)] = {
            "prompt_tokens": ptok,
            "cached_prefix_tokens": pf_cached,
            "completion_tokens": res["completion_tokens"],
            "finish_reason": res["finish_reason"],
            "ttft_ms": res["ttft_ms"],
            "prefill_ms": round(pf_ms, 2),
            "prefill_tps": pf_tps,
        }
        print(
            f"  [prefill ~{target_len:4d}] actual={ptok:4d} tok | TTFT={res['ttft_ms']:7.1f}ms | {pf_tps:7.1f} tok/s",
            flush=True,
        )

    # 3. Multi-turn Prefix KV Cache Reuse (~1024-tok shared doc)
    shared_doc = f"[PREFIX_TEST_{int(time.time())}]\n" + make_filler_prompt(1024)
    t1 = sse_chat(args.url, model, [{"role": "user", "content": shared_doc}], 32, extra=workload_extra, api_key=api_key)
    t1_text = t1.pop("_text", None)
    if max_rsn is not None and t1["finish_reason"] != "stop":
        raise RuntimeError(
            f"Prefix probe turn1 ended with finish_reason={t1['finish_reason']!r} (must be 'stop' for thinking runs; budget reached)"
        )
    if not isinstance(t1_text, str) or not t1_text:
        raise RuntimeError("Prefix probe turn1 missing full assistant text")
    t2 = sse_chat(
        args.url,
        model,
        [
            {"role": "user", "content": shared_doc},
            {"role": "assistant", "content": t1_text},
            {"role": "user", "content": "Now list three bullet points on RoCEv2 overlap."},
        ],
        32,
        extra=workload_extra,
        api_key=api_key,
    )
    t2.pop("_text", None)
    if max_rsn is not None and t2["finish_reason"] != "stop":
        raise RuntimeError(
            f"Prefix probe turn2 ended with finish_reason={t2['finish_reason']!r} (must be 'stop' for thinking runs; budget reached)"
        )
    t2_cached = (t2.get("timings") or {}).get("cached_prefix_tokens")
    if type(t2_cached) is not int or t2_cached < 0:
        raise RuntimeError(f"Prefix probe turn2 missing measured timings.cached_prefix_tokens (got {t2_cached!r})")
    pc_rec = {
        "turn1_ttft_ms": t1["ttft_ms"],
        "turn2_ttft_ms": t2["ttft_ms"],
        "turn1_prompt_tokens": t1["prompt_tokens"],
        "turn2_prompt_tokens": t2["prompt_tokens"],
        "turn1_completion_tokens": t1["completion_tokens"],
        "turn2_completion_tokens": t2["completion_tokens"],
        "turn1_finish_reason": t1["finish_reason"],
        "turn2_finish_reason": t2["finish_reason"],
        "turn1_reasoning_tokens": t1["reasoning_tokens"],
        "turn2_reasoning_tokens": t2["reasoning_tokens"],
        "turn2_cached_tokens": t2_cached,
        "speedup_x": round(t1["ttft_ms"] / max(t2["ttft_ms"], 0.1), 2),
    }
    results["prefix_cache"] = pc_rec
    print(
        f"  [prefix_cache] Turn1 TTFT={t1['ttft_ms']:.1f}ms -> Turn2 TTFT={t2['ttft_ms']:.1f}ms "
        f"({results['prefix_cache']['speedup_x']:.2f}x faster, cached={results['prefix_cache']['turn2_cached_tokens']})",
        flush=True,
    )

    # 4. Multi-User Concurrency (c = 1, 4, 8, ... simultaneous SSE streams, apples-to-apples!)
    conc_prompts = [
        "Write a concise Python binary search tree with insert and search methods.",
        "Explain TCP congestion control (CUBIC vs BBR) clearly in bullet points.",
        "Write a Rust function to parse a CSV line handling quoted commas, plus tests.",
        "Design a clean PostgreSQL schema for a multi-tenant SaaS billing system.",
        "Explain how CUDA warp shuffle reductions work and show a 32-thread sum example.",
        "Write a TypeScript LRU cache with O(1) get and put operations.",
        "Compare RoCEv2 and InfiniBand flow control (PFC + ECN vs credit-based).",
        "Write a Go worker pool that processes jobs concurrently with context cancellation.",
    ]
    for c_str in [s.strip() for s in args.concurrency.split(",") if s.strip()]:
        c = int(c_str)
        def run_one(i):
            prompt = f"[CONC_C{c}_U{i}_{int(time.time())}] " + conc_prompts[i % len(conc_prompts)]
            return sse_chat(args.url, model, [{"role": "user", "content": prompt}], args.conc_tokens, extra=workload_extra, api_key=api_key)
        t_c0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            outs = list(ex.map(run_one, range(c)))
        wall_s = max(time.perf_counter() - t_c0, 1e-6)
        per_req_cap = args.conc_tokens if max_rsn is None else (args.conc_tokens + max_rsn)
        for idx, o in enumerate(outs):
            used = o["completion_tokens"] if max_rsn is None else (o["completion_tokens"] + o["reasoning_tokens"])
            if used > per_req_cap:
                raise RuntimeError(
                    f"Concurrency c={c} request {idx} used {used} tokens, exceeding per-request budget {per_req_cap}"
                )
        tot_toks = sum(o["completion_tokens"] for o in outs)
        if tot_toks <= 0:
            raise RuntimeError(f"Concurrency c={c} produced 0 visible tokens across {c} requests")
        agg_tps = round(tot_toks / wall_s, 2)
        avg_user_tps = round(sum(o["decode_tps"] for o in outs) / len(outs), 2)
        avg_ttft = round(sum(o["ttft_ms"] for o in outs) / len(outs), 1)
        accs = [o.get("timings", {}).get("avg_tok_per_round", 0) for o in outs if o.get("timings", {}).get("avg_tok_per_round", 0) > 0]
        avg_acc = round(sum(accs) / len(accs), 2) if accs else 0.0
        drs = [o.get("timings", {}).get("draft_ms_avg", 0) for o in outs if o.get("timings", {}).get("draft_ms_avg", 0) > 0]
        vrs = [o.get("timings", {}).get("verify_ms_avg", 0) for o in outs if o.get("timings", {}).get("verify_ms_avg", 0) > 0]
        avg_dr = round(sum(drs) / len(drs), 2) if drs else 0.0
        avg_vr = round(sum(vrs) / len(vrs), 2) if vrs else 0.0
        results["concurrency"][str(c)] = {
            "users": c,
            "total_tokens": tot_toks,
            "wall_s": round(wall_s, 3),
            "agg_tps": agg_tps,
            "per_user_tps": avg_user_tps,
            "avg_ttft_ms": avg_ttft,
            "avg_acc": avg_acc,
            "avg_draft_ms": avg_dr,
            "avg_verify_ms": avg_vr,
        }
        acc_str = f" | acc={avg_acc:.2f}" if avg_acc > 0 else ""
        dv_str = f" | dr={avg_dr:.1f}ms ver={avg_vr:.1f}ms" if (avg_dr > 0 or avg_vr > 0) else ""
        print(
            f"  [concurrency c={c:2d}] {tot_toks:4d} tok in {wall_s:5.2f}s | agg={agg_tps:6.1f} tok/s | "
            f"per_user={avg_user_tps:5.1f} tok/s | avg_TTFT={avg_ttft:6.1f}ms{acc_str}{dv_str}",
            flush=True,
        )

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
