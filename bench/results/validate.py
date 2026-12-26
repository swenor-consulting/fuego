#!/usr/bin/env python3
"""Validate bench/results/v1.json and verify all committed artifact SHA-256 digests."""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "bench/results/v1.json"

PROFILES = {
    "muse1": ("muse", 1, "local"),
    "muse2": ("muse", 2, "switch"),
    "muse4": ("muse", 4, "switch"),
    "deep4-switch": ("deep", 4, "switch"),
    "deep4-ring": ("deep", 4, "ring"),
}
STATUSES = {"ready", "tuning", "planned"}
EFFORTS = {"none", "low", "medium", "high", "xhigh", "max", "adaptive", "enabled"}
CLOUD_PROVIDERS = {"OpenAI", "Anthropic", "Google"}
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9.-]*$")
WORKLOADS = {"code_rust", "code_python", "chat_tech", "json_struct", "agentic_edit"}
SUITES = {"gsm8k", "humaneval", "mmlu_pro", "ifeval", "gpqa", "livecodebench"}
FIRE_SUITES = ("mmlu_pro", "gpqa", "livecodebench", "ifeval")
ISO_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
URL_RE = re.compile(r"^https://\S+$")


def pinned_protocol_sha_for_effort(effort: str) -> str:
    req(effort in EFFORTS, f"unknown reasoning_effort: {effort}")
    fname = "quality_v1_protocol.json" if effort == "none" else f"quality_v1_protocol_{effort}.json"
    p = ROOT / "bench/results" / fname
    req(p.is_file(), f"missing pinned protocol manifest {fname}")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def allowed_protocol_shas_for_effort(effort: str) -> set[str]:
    shas = {pinned_protocol_sha_for_effort(effort)}
    for prefix in (
        "quality_v1_1_protocol",
        "quality_v1_2_protocol",
        "quality_v1_3_protocol",
        "quality_v1_4_protocol",
        "quality_v1_5_protocol",
    ):
        fname = f"{prefix}.json" if effort == "none" else f"{prefix}_{effort}.json"
        p = ROOT / "bench/results" / fname
        if p.is_file():
            shas.add(hashlib.sha256(p.read_bytes()).hexdigest())
    return shas


SOLVE_CLOCKS = {"http_submit_to_body", "claude_launch_to_exit", "codex_turn_to_exit"}


def check_solve_time(st_obj, allowed_clocks: set[str], ctx: str):
    req(isinstance(st_obj, dict), f"{ctx}: solve_time must be object")
    req(
        set(st_obj) == {"clock", "requests", "reported", "total_ms", "mean_ms", "median_ms", "p90_ms", "by_suite_mean_ms"},
        f"{ctx}: invalid solve_time keys",
    )
    req(st_obj["clock"] in allowed_clocks, f"{ctx}: invalid solve_time.clock {st_obj['clock']!r}")
    req(type(st_obj["requests"]) is int and st_obj["requests"] == 240, f"{ctx}: solve_time.requests must be 240")
    req(type(st_obj["reported"]) is int and st_obj["reported"] == 240, f"{ctx}: solve_time.reported must be 240")
    for k in ("total_ms", "mean_ms", "median_ms", "p90_ms"):
        pos(st_obj[k], f"{ctx}.solve_time.{k}")
    req(abs(st_obj["total_ms"] / 240.0 - st_obj["mean_ms"]) <= 0.01, f"{ctx}: solve_time total_ms/240 != mean_ms")
    bs = st_obj["by_suite_mean_ms"]
    req(isinstance(bs, dict) and set(bs) == set(FIRE_SUITES), f"{ctx}: invalid solve_time.by_suite_mean_ms keys")
    for sk in FIRE_SUITES:
        pos(bs[sk], f"{ctx}.solve_time.by_suite_mean_ms.{sk}")
    suite_avg = sum(bs[sk] for sk in FIRE_SUITES) / 4.0
    req(abs(suite_avg - st_obj["mean_ms"]) <= 0.01, f"{ctx}: solve_time suite mean average != mean_ms")


def req(cond, msg):
    if not cond:
        raise ValueError(msg)


def pos(v, name):
    req(type(v) in (int, float) and math.isfinite(v) and v > 0, f"{name}: must be finite > 0")


def pos_int(v, name):
    req(type(v) is int and v > 0, f"{name}: must be positive int")


def check_source(src, kinds, ctx):
    req(isinstance(src, dict), f"{ctx}: source must be object")
    req(set(src) <= {"kind", "sha256", "revision", "artifact", "measured_at"}, f"{ctx}: unexpected source keys")
    req(src.get("kind") in kinds, f"{ctx}: invalid kind {src.get('kind')}")
    req(bool(HEX64.match(str(src.get("sha256", "")))), f"{ctx}: invalid sha256")
    if "revision" in src:
        req(bool(HEX40.match(str(src["revision"]))), f"{ctx}: revision must be 40-char git SHA")
    if "measured_at" in src:
        req(bool(ISO_UTC.match(str(src["measured_at"]))), f"{ctx}: measured_at must be ISO-8601 UTC ending in Z")
    req("artifact" in src, f"{ctx}: source needs the artifact its numbers come from")
    rel = src["artifact"]
    req(isinstance(rel, str) and not rel.startswith("/") and ".." not in Path(rel).parts, f"{ctx}: bad artifact path")
    art = ROOT / rel
    req(art.is_file(), f"{ctx}: missing artifact {rel}")
    digest = hashlib.sha256(art.read_bytes()).hexdigest()
    req(digest == src["sha256"], f"{ctx}: artifact sha256 mismatch ({digest} != {src['sha256']})")


def check_artifact(run, key, section, ctx):
    src = run["source"]
    art = json.loads((ROOT / src["artifact"]).read_text(encoding="utf-8"))
    model, sparks, topology = PROFILES[key]
    expected_model = {"muse": "muse-glimmer-1.5-30b-nvfp4", "deep": "deepseek-v4.1-flash"}[model]
    mode = f"tp{sparks}-dflash2" if model == "muse" else f"ds1214-tp4-{topology}-dspark"

    def match(field, actual, expected):
        req(actual == expected, f"{ctx}: artifact mismatch {field}")

    for obj in (art, art.get("context_sweep", {})):
        for field, expected in (("model", expected_model), ("topology", topology),
                                ("setup", key), ("engine_revision", src.get("revision"))):
            if field in obj:
                match(field, obj[field], expected)
    if section == "speed":
        for sample in art["workloads"].values():
            match("mode", sample["timings"]["mode"], mode)
        values = {
            "decode": {k: v["decode_tps"] for k, v in art["workloads"].items()},
            "prefill": {k: {"tokens": v["prompt_tokens"], "tps": v["prefill_tps"]} for k, v in art["prefill"].items()},
            "concurrency": {k: {"aggregate": v["agg_tps"], "ttft_ms": v["avg_ttft_ms"]} for k, v in art["concurrency"].items()},
            "prefix_ms": art["prefix_cache"]["turn2_ttft_ms"],
            "prefix_gain": art["prefix_cache"]["speedup_x"],
        }
    else:
        match("mode", art["mode"], mode)
        scores = dict(art.get("scores", {}))
        for suite, field in (("gsm8k", "gsm8k_correct"), ("humaneval", "humaneval_pass")):
            if field in art or suite + "_total" in art:
                value = [art[field], art[suite + "_total"]]
                if suite in scores:
                    match("scores", scores[suite], value)
                if value[1]:
                    scores[suite] = value
        if "protocol_sha256" in art and "index_v1" in run:
            match("protocol_sha256", art["protocol_sha256"], run["index_v1"]["protocol_sha256"])
        values = {"scores": scores}
        for field in ("exact_match_ar", "index_v1"):
            if field in art or field in run:
                values[field] = art.get(field)
    for field, value in values.items():
        match(field, run.get(field), value)


def check_score_map(scores, ctx, allow_pct=False):
    req(isinstance(scores, dict) and len(scores) > 0, f"{ctx}: scores must be non-empty object")
    req(set(scores) <= SUITES, f"{ctx}: unknown suites {set(scores) - SUITES}")
    for suite, val in scores.items():
        if isinstance(val, list):
            req(len(val) == 2 and type(val[0]) is int and type(val[1]) is int and 0 <= val[0] <= val[1] and val[1] > 0,
                f"{ctx}.{suite}: expected [passed, total]")
        elif allow_pct and type(val) in (int, float) and math.isfinite(val) and 0.0 <= val <= 100.0:
            pass
        else:
            raise ValueError(f"{ctx}.{suite}: invalid score format")


def validate():
    data = json.loads(REPORT.read_text(encoding="utf-8"))
    req({"version", "status", "references", "speed", "quality"} <= set(data) <= {"version", "status", "references", "speed", "quality", "concurrency_sweep", "variants"}, "Unexpected top-level keys")
    req(data["version"] == 1, "version must be 1")

    # References
    refs = data["references"]
    req(set(refs) == {"muse", "deep"}, "references must cover muse and deep")
    for model_key, r in refs.items():
        req(set(r) <= {"model_card", "drafter_card", "harness", "baselines"}, f"references.{model_key}: bad keys")
        mc = r.get("model_card", {})
        req(isinstance(mc, dict) and mc.get("label") and URL_RE.match(str(mc.get("url", ""))),
            f"references.{model_key}.model_card invalid")
        if "drafter_card" in r:
            dc = r["drafter_card"]
            req(isinstance(dc, dict) and dc.get("label") and URL_RE.match(str(dc.get("url", ""))),
                f"references.{model_key}.drafter_card invalid")
        h = r.get("harness", {})
        req(isinstance(h, dict) and h.get("speed") and h.get("quality"), f"references.{model_key}.harness incomplete")
        for hk in ("speed", "quality"):
            req((ROOT / h[hk]).is_file(), f"references.{model_key}.harness.{hk} missing file: {h[hk]}")

    # Status
    status = data["status"]
    req(set(status) == set(PROFILES), "status must define every profile")
    for k, st in status.items():
        req(st in STATUSES, f"status.{k}: invalid status {st}")

    # Speed
    speed = data["speed"]
    req(set(speed) == set(PROFILES), "speed must cover every profile")
    for key, run in speed.items():
        model, sparks, topo = PROFILES[key]
        req(run.get("model") == model and run.get("sparks") == sparks and run.get("topology") == topo,
            f"speed.{key}: hardware/model mismatch")
        fields = set(run) - {"model", "sparks", "topology", "source"}
        check_source(run["source"], {"sse"}, f"speed.{key}")
        req(fields == {"decode", "prefill", "concurrency", "prefix_ms", "prefix_gain"},
            f"speed.{key}: incomplete sse fields")
        req(set(run["decode"]) == WORKLOADS, f"speed.{key}: incomplete workloads")
        req(set(run["prefill"]) == {"512", "1024", "2048", "4096"}, f"speed.{key}: incomplete prefill")
        req({"1", "4"} <= set(run["concurrency"]), f"speed.{key}: missing concurrency levels")
        for c, sample in run["concurrency"].items():
            req(set(sample) == {"aggregate", "ttft_ms"}, f"speed.{key}.concurrency.{c}: bad keys")
            pos(sample["aggregate"], f"speed.{key}.concurrency.{c}.aggregate")
            pos(sample["ttft_ms"], f"speed.{key}.concurrency.{c}.ttft_ms")
        pos(run["prefix_ms"], f"speed.{key}.prefix_ms")
        pos(run["prefix_gain"], f"speed.{key}.prefix_gain")
        for wk, rate in run["decode"].items():
            pos(rate, f"speed.{key}.decode.{wk}")
        for pl, pf in run.get("prefill", {}).items():
            req(pl in {"512", "1024", "2048", "4096"} and set(pf) == {"tokens", "tps"}, f"speed.{key}.prefill.{pl}")
            pos_int(pf["tokens"], f"speed.{key}.prefill.{pl}.tokens")
            pos(pf["tps"], f"speed.{key}.prefill.{pl}.tps")
        check_artifact(run, key, "speed", f"speed.{key}")
        art_rel = run.get("source", {}).get("artifact")
        if art_rel:
            art_data = json.loads((ROOT / art_rel).read_text(encoding="utf-8"))
            if "context_sweep" in art_data:
                cs = art_data["context_sweep"]
                req(isinstance(cs, dict), f"speed.{key}: context_sweep must be object")
                sz_map = cs.get("sizes") if isinstance(cs.get("sizes"), dict) else {
                    k: cs[k] for k in ("1024", "8192", "32768") if k in cs
                }
                req(set(sz_map) == {"1024", "8192", "32768"}, f"speed.{key}: context_sweep must contain 1024, 8192, 32768 (got {sorted(sz_map)})")
                for sz_k in ("1024", "8192", "32768"):
                    entry = sz_map[sz_k]
                    req(isinstance(entry, dict), f"speed.{key}.context_sweep.{sz_k}: must be object")
                    for kind in ("fresh", "followup"):
                        trials = entry.get(kind)
                        req(isinstance(trials, list) and len(trials) == 3, f"speed.{key}.context_sweep.{sz_k}.{kind}: expected 3 trials")
                        for ti, tr in enumerate(trials):
                            req(tr.get("completion_tokens") == 256, f"speed.{key}.context_sweep.{sz_k}.{kind}[{ti}]: completion_tokens must be 256")
                            pos(tr.get("ttft_ms"), f"speed.{key}.context_sweep.{sz_k}.{kind}[{ti}].ttft_ms")
                            pos(tr.get("decode_tps"), f"speed.{key}.context_sweep.{sz_k}.{kind}[{ti}].decode_tps")
                            pos(tr.get("total_ms"), f"speed.{key}.context_sweep.{sz_k}.{kind}[{ti}].total_ms")
                            if status.get(key) == "ready" and cs.get("engine_revision") != "949a7f0131be04e5971aac006130ddaf66b24d58":
                                rt = tr.get("reasoning_tokens")
                                req(type(rt) is int and rt >= 0, f"speed.{key}.context_sweep.{sz_k}.{kind}[{ti}]: missing reasoning_tokens")
                                if cs.get("reasoning_effort") == "none":
                                    req(rt == 0, f"speed.{key}.context_sweep.{sz_k}.{kind}[{ti}]: effort=none requires reasoning_tokens=0")

    # Quality
    quality = data["quality"]
    req(set(quality) <= set(PROFILES), "quality contains unknown profile")
    for key, run in quality.items():
        model, sparks, topo = PROFILES[key]
        req(run.get("model") == model and run.get("sparks") == sparks and run.get("topology") == topo,
            f"quality.{key}: hardware/model mismatch")
        check_source(run["source"], {"eval"}, f"quality.{key}")
        check_artifact(run, key, "quality", f"quality.{key}")
        fields = set(run) - {"model", "sparks", "topology", "source"}
        req(fields <= {"scores", "exact_match_ar", "reference_scores", "index_v1"}, f"quality.{key}: unexpected keys")
        req("scores" in run, f"quality.{key}: missing scores")
        check_score_map(run["scores"], f"quality.{key}.scores", allow_pct=False)
        if "exact_match_ar" in run:
            req(type(run["exact_match_ar"]) is bool, f"quality.{key}.exact_match_ar must be bool")
        if "reference_scores" in run:
            check_score_map(run["reference_scores"], f"quality.{key}.reference_scores", allow_pct=True)
        if "index_v1" in run:
            iv = run["index_v1"]
            req(isinstance(iv, dict) and set(iv) == {"protocol_sha256", "weights_revision", "quantization"},
                f"quality.{key}.index_v1: invalid keys")
            req(bool(HEX64.match(str(iv["protocol_sha256"]))), f"quality.{key}.index_v1.protocol_sha256 invalid")
            req(bool(HEX40.match(str(iv["weights_revision"]))), f"quality.{key}.index_v1.weights_revision invalid")
            req(isinstance(iv["quantization"], str) and len(iv["quantization"]) > 0, f"quality.{key}.index_v1.quantization invalid")
            req("revision" in run["source"], f"quality.{key}: index_v1 requires source.revision")

    # Optional Stage 4: Concurrency Sweep (required for shared-use streaks, optional for solo-only ready profiles)
    if "concurrency_sweep" in data:
        cs_map = data["concurrency_sweep"]
        req(isinstance(cs_map, dict) and set(cs_map) <= set(PROFILES), "concurrency_sweep contains unknown profile")
        for key, meta in cs_map.items():
            req(isinstance(meta, dict) and set(meta) == {"artifact", "sha256", "revision", "measured_at"},
                f"concurrency_sweep.{key}: invalid keys")
            req(bool(HEX64.match(str(meta["sha256"]))), f"concurrency_sweep.{key}: invalid sha256")
            req(bool(HEX40.match(str(meta["revision"]))), f"concurrency_sweep.{key}: invalid revision")
            req(bool(ISO_UTC.match(str(meta["measured_at"]))), f"concurrency_sweep.{key}: invalid measured_at")
            rel = meta["artifact"]
            req(isinstance(rel, str) and not rel.startswith("/") and ".." not in Path(rel).parts, f"concurrency_sweep.{key}: bad artifact path")
            art = ROOT / rel
            req(art.is_file(), f"concurrency_sweep.{key}: missing artifact {rel}")
            req(hashlib.sha256(art.read_bytes()).hexdigest() == meta["sha256"], f"concurrency_sweep.{key}: sha256 mismatch")
            art_obj = json.loads(art.read_text(encoding="utf-8"))
            req(art_obj.get("setup") == key and art_obj.get("engine_revision") == meta["revision"],
                f"concurrency_sweep.{key}: artifact setup/revision mismatch")
            req(isinstance(art_obj.get("max_concurrent_slots"), int) and art_obj["max_concurrent_slots"] > 0,
                f"concurrency_sweep.{key}: missing positive max_concurrent_slots")
            req(isinstance(art_obj.get("sizes"), dict) and len(art_obj["sizes"]) > 0,
                f"concurrency_sweep.{key}: sizes must be non-empty")
            for sz_k, sz_obj in art_obj["sizes"].items():
                req(sz_k in {"1024", "8192", "32768"}, f"concurrency_sweep.{key}: invalid size {sz_k}")
                req(sz_obj.get("stop_reason") in {"decline", "useful_decline", "capacity_exceeded", "safety_limit"},
                    f"concurrency_sweep.{key}.{sz_k}: invalid stop_reason")
                req(type(sz_obj.get("peak_confirmed")) is bool, f"concurrency_sweep.{key}.{sz_k}: missing peak_confirmed")
                if sz_obj["stop_reason"] == "safety_limit":
                    req(sz_obj["peak_confirmed"] is False, f"concurrency_sweep.{key}.{sz_k}: safety_limit must have peak_confirmed=false")
                lvls = sz_obj.get("levels")
                req(isinstance(lvls, dict) and "1" in lvls, f"concurrency_sweep.{key}.{sz_k}: missing level 1")
                if sz_obj["stop_reason"] == "decline":
                    req({"1", "2", "4", "8"} <= set(lvls), f"concurrency_sweep.{key}.{sz_k}: decline sweep must cover at least 1, 2, 4, 8")
                for c_str, lv in lvls.items():
                    st = lv.get("status")
                    req(st in {"ok", "capacity_exceeded"}, f"concurrency_sweep.{key}.{sz_k}.c{c_str}: invalid status")
                    if st == "capacity_exceeded":
                        req(c_str != "1" and lv.get("reason") == "server_capacity" and lv.get("confirmed") is True,
                            f"concurrency_sweep.{key}.{sz_k}.c{c_str}: capacity_exceeded must have reason=server_capacity and confirmed=true")
                    elif c_str != "1":
                        reps = lv.get("repeats")
                        req(isinstance(reps, list) and len(reps) == 3, f"concurrency_sweep.{key}.{sz_k}.c{c_str}: expected 3 repeats")

    # Readiness Gate (Stages 1-3 strictly enforced for every ready profile)
    proto_path = ROOT / "bench/results/quality_v1_protocol.json"
    pinned_proto_sha = hashlib.sha256(proto_path.read_bytes()).hexdigest() if proto_path.is_file() else None
    for key, st in status.items():
        if st == "ready":
            req(key in speed, f"ready profile {key} missing speed")
            req(key in quality and quality[key].get("scores"), f"ready profile {key} missing quality scores")
            model = PROFILES[key][0]
            req(model in refs, f"ready profile {key} missing references")
            sp_entry = speed[key]
            q_entry = quality[key]
            req(q_entry.get("exact_match_ar") is True, f"ready profile {key}: requires exact_match_ar=true")
            req("revision" in sp_entry["source"] and "revision" in q_entry["source"], f"ready profile {key}: requires source.revision on speed and quality")
            req(sp_entry["source"]["revision"] == q_entry["source"]["revision"], f"ready profile {key}: speed and quality revisions must match")
            req("index_v1" in q_entry, f"ready profile {key}: requires index_v1 FIRE Score v1")
            if pinned_proto_sha:
                req(q_entry["index_v1"]["protocol_sha256"] in allowed_protocol_shas_for_effort("none"), f"ready profile {key}: protocol_sha256 mismatch")
            for suite_k in ("mmlu_pro", "gpqa", "livecodebench", "ifeval"):
                sv = q_entry["scores"].get(suite_k)
                req(isinstance(sv, list) and len(sv) == 2 and sv[1] == 60, f"ready profile {key}: missing 60-item FIRE suite {suite_k}")
            for diag_k, diag_tot in (("gsm8k", 40), ("humaneval", 20)):
                dv = q_entry["scores"].get(diag_k)
                req(isinstance(dv, list) and len(dv) == 2 and dv[1] == diag_tot, f"ready profile {key}: missing diagnostic {diag_k}/{diag_tot}")
            ev_art_rel = q_entry["source"].get("artifact")
            req(bool(ev_art_rel), f"ready profile {key}: requires quality artifact")
            ev_art = json.loads((ROOT / ev_art_rel).read_text(encoding="utf-8"))
            req(ev_art.get("parity_matched") == 5 and ev_art.get("parity_total") == 5,
                f"ready profile {key}: eval artifact must record parity_matched=5, parity_total=5")
            if "truncated_count" in ev_art:
                tc = ev_art["truncated_count"]
                req(isinstance(tc, dict) and set(tc) == set(FIRE_SUITES), f"ready profile {key}: bad truncated_count keys")
                for sk in FIRE_SUITES:
                    req(type(tc[sk]) is int and 0 <= tc[sk] <= 60, f"ready profile {key}: invalid truncated_count.{sk}")
            if "solve_time" in ev_art:
                check_solve_time(ev_art["solve_time"], {"http_submit_to_body"}, f"ready profile {key}")
            if "checkpoint_sessions" in ev_art:
                cs = ev_art["checkpoint_sessions"]
                req(type(cs) is int and cs >= 1, f"ready profile {key}: invalid checkpoint_sessions {cs!r}")
            sp_art_rel = sp_entry["source"].get("artifact")
            req(bool(sp_art_rel), f"ready profile {key}: requires speed artifact")
            sp_art = json.loads((ROOT / sp_art_rel).read_text(encoding="utf-8"))
            req("context_sweep" in sp_art, f"ready profile {key}: speed artifact must include 18-trial context_sweep")

    # Optional multi-effort local variants
    if "variants" in data:
        variants = data["variants"]
        req(isinstance(variants, dict), "variants must be object")
        seen_pe = set()
        for slug, var in variants.items():
            req(bool(SLUG_RE.match(slug)), f"variants.{slug}: invalid slug")
            req(isinstance(var, dict), f"variants.{slug}: must be object")
            req({"profile", "reasoning_effort", "status"} <= set(var) <= {"profile", "reasoning_effort", "status", "speed", "quality", "concurrency_sweep"},
                f"variants.{slug}: invalid keys")
            prof = var["profile"]
            eff = var["reasoning_effort"]
            vst = var["status"]
            req(prof in PROFILES, f"variants.{slug}: unknown profile {prof}")
            req(eff in EFFORTS, f"variants.{slug}: invalid reasoning_effort {eff}")
            req(vst in STATUSES, f"variants.{slug}: invalid status {vst}")
            req((prof, eff) not in seen_pe, f"variants.{slug}: duplicate (profile, reasoning_effort) {(prof, eff)}")
            seen_pe.add((prof, eff))
            for section in ("speed", "quality"):
                if section in var:
                    check_source(var[section].get("source"), {"sse" if section == "speed" else "eval"}, f"variants.{slug}.{section}")
                    check_artifact(var[section], prof, section, f"variants.{slug}.{section}")
            if vst == "ready":
                req("speed" in var and "quality" in var, f"variants.{slug}: ready variant requires speed and quality")
                expected_proto = pinned_protocol_sha_for_effort(eff)
                q = var["quality"]
                sp = var["speed"]
                check_source(sp["source"], {"sse"}, f"variants.{slug}.speed")
                check_source(q["source"], {"eval"}, f"variants.{slug}.quality")
                req(sp["source"].get("revision") == q["source"].get("revision"), f"variants.{slug}: speed/quality revision mismatch")
                req(q.get("exact_match_ar") is True, f"variants.{slug}: requires exact_match_ar=true")
                req(q.get("index_v1", {}).get("protocol_sha256") in allowed_protocol_shas_for_effort(eff), f"variants.{slug}: protocol_sha256 mismatch for effort {eff}")
                ev_rel = q["source"].get("artifact")
                if ev_rel:
                    ev_obj = json.loads((ROOT / ev_rel).read_text(encoding="utf-8"))
                    if "truncated_count" in ev_obj:
                        tc = ev_obj["truncated_count"]
                        req(isinstance(tc, dict) and set(tc) == set(FIRE_SUITES), f"variants.{slug}: bad truncated_count keys")
                        for sk in FIRE_SUITES:
                            req(type(tc[sk]) is int and 0 <= tc[sk] <= 60, f"variants.{slug}: invalid truncated_count.{sk}")
                    if "solve_time" in ev_obj:
                        check_solve_time(ev_obj["solve_time"], {"http_submit_to_body"}, f"variants.{slug}")
                    if "checkpoint_sessions" in ev_obj:
                        cs = ev_obj["checkpoint_sessions"]
                        req(type(cs) is int and cs >= 1, f"variants.{slug}: invalid checkpoint_sessions {cs!r}")

    print(f"OK: {REPORT.relative_to(ROOT)} validated ({len(speed)} speed, {len(quality)} quality, ready={[k for k,v in status.items() if v=='ready']})")

    cloud_path = ROOT / "bench/results/cloud_v1.json"
    if cloud_path.is_file():
        validate_cloud(cloud_path)


def validate_cloud(cloud_path: Path):
    data = json.loads(cloud_path.read_text(encoding="utf-8"))
    req(set(data) == {"version", "protocol_sha256", "models"}, "cloud_v1.json: unexpected top-level keys")
    req(data["version"] == 1, "cloud_v1.json: version must be 1")
    req(data["protocol_sha256"] == pinned_protocol_sha_for_effort("none"), "cloud_v1.json: top-level protocol_sha256 must match none protocol")
    models = data["models"]
    req(isinstance(models, dict), "cloud_v1.json: models must be object")
    seen_ident = set()
    defaults_per_model: dict[tuple[str, str], str] = {}
    for slug, entry in models.items():
        req(bool(SLUG_RE.match(slug)), f"cloud.{slug}: invalid slug")
        req(isinstance(entry, dict), f"cloud.{slug}: entry must be object")
        st = entry.get("status")
        req(st in STATUSES, f"cloud.{slug}: invalid status {st}")
        req(entry.get("provider") in CLOUD_PROVIDERS, f"cloud.{slug}: invalid provider")
        req(isinstance(entry.get("model_id"), str) and len(entry["model_id"]) > 0, f"cloud.{slug}: missing model_id")
        req(isinstance(entry.get("display_name"), str) and len(entry["display_name"]) > 0, f"cloud.{slug}: missing display_name")
        req(entry.get("access_path") == "subscription-cli", f"cloud.{slug}: access_path must be subscription-cli")
        req(entry.get("tools_enabled") is False and entry.get("web_search_enabled") is False, f"cloud.{slug}: tools and web_search must be false")
        if "is_default" in entry:
            req(type(entry["is_default"]) is bool, f"cloud.{slug}: is_default must be bool")
            if entry["is_default"] is True:
                mk = (entry["provider"], entry["model_id"])
                req(mk not in defaults_per_model, f"cloud.{slug}: duplicate is_default=true for {mk} (already {defaults_per_model.get(mk)})")
                defaults_per_model[mk] = slug
        if "context_limit" in entry:
            pos_int(entry["context_limit"], f"cloud.{slug}.context_limit")
        if "context_source_url" in entry:
            req(bool(URL_RE.match(str(entry["context_source_url"]))), f"cloud.{slug}: invalid context_source_url")
        eff = entry.get("reasoning_effort")
        req(eff in EFFORTS, f"cloud.{slug}: missing/invalid reasoning_effort {eff}")
        req(bool(ISO_UTC.match(str(entry.get("measured_at", "")))), f"cloud.{slug}: invalid measured_at")
        expected_proto = pinned_protocol_sha_for_effort(eff)
        req(entry.get("protocol_sha256") == expected_proto, f"cloud.{slug}: protocol_sha256 mismatch for effort {eff}")
        mv = entry.get("model_version") or entry["model_id"]
        ident = (entry["provider"], entry["model_id"], mv, eff)
        req(ident not in seen_ident, f"cloud.{slug}: duplicate (provider, model_id, version, effort) {ident}")
        seen_ident.add(ident)

        if st in ("ready", "tuning") and "eval_sha256" in entry:
            ev_path = ROOT / "bench/results/runs/cloud" / slug / "eval.json"
            req(ev_path.is_file(), f"cloud.{slug}: missing eval.json")
            req(hashlib.sha256(ev_path.read_bytes()).hexdigest() == entry["eval_sha256"], f"cloud.{slug}: eval_sha256 mismatch")
            ev = json.loads(ev_path.read_text(encoding="utf-8"))
            req(ev.get("model_id") == entry["model_id"] and ev.get("reasoning_effort") == eff, f"cloud.{slug}: eval metadata mismatch")
            req(ev.get("protocol_sha256") == expected_proto, f"cloud.{slug}: eval protocol_sha256 mismatch")
            req(ev.get("access_path") == "subscription-cli" and ev.get("tools_enabled") is False and ev.get("web_search_enabled") is False,
                f"cloud.{slug}: eval flags mismatch")
            for sk in FIRE_SUITES:
                sv = (ev.get("scores") or {}).get(sk)
                req(isinstance(sv, list) and len(sv) == 2 and sv[1] == 60, f"cloud.{slug}: eval missing {sk}/60")
            ru = ev.get("reasoning_usage")
            req(isinstance(ru, dict) and set(ru) == {"requests", "reported", "nonzero", "total_tokens", "max_tokens"},
                f"cloud.{slug}: eval missing reasoning_usage")
            req(ru["requests"] == 240, f"cloud.{slug}: reasoning_usage.requests must be 240")
            if eff == "none":
                req(ru["reported"] == 240 and ru["nonzero"] == 0 and ru["total_tokens"] == 0,
                    f"cloud.{slug}: effort=none requires 0 observed reasoning tokens across all 240 items")
            if "solve_time" in ev:
                expected_clk = {"claude_launch_to_exit"} if str(entry["provider"]).lower() == "anthropic" else {"codex_turn_to_exit"}
                check_solve_time(ev["solve_time"], expected_clk, f"cloud.{slug}")

        if st == "ready":
            req("eval_sha256" in entry and "speed_sha256" in entry, f"cloud.{slug}: ready entry requires eval_sha256 and speed_sha256")
            sp_path = ROOT / "bench/results/runs/cloud" / slug / "speed.json"
            req(sp_path.is_file(), f"cloud.{slug}: missing speed.json")
            req(hashlib.sha256(sp_path.read_bytes()).hexdigest() == entry["speed_sha256"], f"cloud.{slug}: speed_sha256 mismatch")
            sp = json.loads(sp_path.read_text(encoding="utf-8"))
            req(sp.get("model_id") == entry["model_id"] and sp.get("reasoning_effort") == eff and sp.get("output_budget") == 256,
                f"cloud.{slug}: speed metadata mismatch")
            req(isinstance(sp.get("sizes"), dict) and len(sp["sizes"]) > 0, f"cloud.{slug}: speed sizes empty")
            for sz_k, sz_v in sp["sizes"].items():
                req(sz_k in {"short", "1024", "8192", "32768"}, f"cloud.{slug}: bad speed size {sz_k}")
                trials = sz_v.get("fresh")
                req(isinstance(trials, list) and len(trials) == 3, f"cloud.{slug}.{sz_k}: expected 3 fresh trials")
                deliveries = set()
                seen_pids = set()
                for tr in trials:
                    pid = tr.get("prompt_id")
                    req(isinstance(pid, str) and len(pid) > 0 and pid not in seen_pids,
                        f"cloud.{slug}.{sz_k}: missing or duplicate prompt_id {pid!r}")
                    seen_pids.add(pid)
                    ct = tr.get("completion_tokens")
                    deliv = tr.get("delivery")
                    req(deliv in {"streamed", "buffered"}, f"cloud.{slug}.{sz_k}: invalid delivery {deliv}")
                    deliveries.add(deliv)
                    req(type(ct) is int and ct >= 80 and tr.get("token_source") == "provider",
                        f"cloud.{slug}.{sz_k}: >=80 visible tokens and provider provenance required")
                    rt = tr.get("reasoning_tokens")
                    req(type(rt) is int and rt >= 0, f"cloud.{slug}.{sz_k}: reasoning_tokens must be non-negative int")
                    if eff == "none":
                        req(rt == 0, f"cloud.{slug}.{sz_k}: effort=none trial must have reasoning_tokens=0")
                    if sz_k != "short":
                        req(abs(tr.get("prompt_tokens", 0) - int(sz_k)) <= 32, f"cloud.{slug}.{sz_k}: prompt_tokens outside +/-32")
                    pos(tr.get("total_ms"), f"cloud.{slug}.{sz_k}.total_ms")
                    if deliv == "streamed":
                        pos(tr.get("ttft_ms"), f"cloud.{slug}.{sz_k}.ttft_ms")
                        pos(tr.get("decode_tps"), f"cloud.{slug}.{sz_k}.decode_tps")
                    else:
                        req("ttft_ms" not in tr and "decode_tps" not in tr,
                            f"cloud.{slug}.{sz_k}: buffered delivery must omit ttft_ms and decode_tps")
                req(len(deliveries) == 1, f"cloud.{slug}.{sz_k}: mixed delivery modes within a size")
        elif "observations_sha256" in entry:
            obs_path = ROOT / "bench/results/runs/cloud" / slug / "observations.json"
            req(obs_path.is_file(), f"cloud.{slug}: missing observations.json")
            req(hashlib.sha256(obs_path.read_bytes()).hexdigest() == entry["observations_sha256"], f"cloud.{slug}: observations_sha256 mismatch")

    print(f"OK: {cloud_path.relative_to(ROOT)} validated ({len(models)} cloud entries)")


if __name__ == "__main__":
    try:
        validate()
    except Exception as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
