#!/usr/bin/env python3
"""Apples-to-apples OpenAI HTTP/SSE head-to-head benchmark for DeepSeek-V4.1-Flash (DS1214).

Needs a Fuego server (Fuego serve-ds1214 Switch/Ring), because it reads Fuego's own fields:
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
import math
import re
import sys
import time
import urllib.request
from uuid import uuid4

from sse_reader import detect_model_info, sse_chat
from stage3 import (PREFILL_SEEDS, PREFIX_SEEDS, SAMPLED_TRIAL_FIELDS, TRIAL_FIELDS,
                    WORKLOAD_SEEDS, add_clock_args, check_cache_salt, check_reasoning_budget, clock_from_args,
                    cold_cache_counts, concurrency_seed, is_short_answer, metric, run_stage, sampled_chat, sampled_metadata)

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
    add_clock_args(ap)
    ap.add_argument("--skip-ar", action="store_true")
    ap.add_argument("--concurrency", default="1,4,8", help="Comma-separated multi-user concurrency levels (e.g. 1,4,8,16)")
    ap.add_argument("--conc-tokens", type=int, default=128)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--max-reasoning-tokens", type=int, default=None)
    ap.add_argument("--engine-revision", required=True)
    ap.add_argument("--topology", default=None)
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()
    check_reasoning_budget(args)
    run_stage(args, clock_from_args(ap, args), run)


def run(args, clock, results):
    if not HEX40.match(args.engine_revision) or args.engine_revision == ZERO_SHA:
        raise ValueError(f"--engine-revision must be a non-zero 40-char lowercase git SHA, got {args.engine_revision!r}")
    import os
    levels = [int(level) for level in args.concurrency.split(",") if level.strip()]
    if args.reasoning_effort != "none" and len(levels) != len(set(levels)):
        raise ValueError("Thinking On requires distinct --concurrency levels")
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    base_extra = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else None
    max_rsn = args.max_reasoning_tokens
    workload_extra = dict(base_extra) if base_extra else {}
    if max_rsn is not None:
        workload_extra["max_reasoning_tokens"] = max_rsn
    if not workload_extra:
        workload_extra = None

    # Query /v1/models for model id, max_model_len, and supported_reasoning_efforts
    model, max_seq, supported_efforts = detect_model_info(args.url, requested_model=args.model, api_key=api_key)
    if args.reasoning_effort not in supported_efforts:
        raise ValueError(f"--reasoning-effort {args.reasoning_effort!r} is not supported by the server")
    print(f"=== Benchmarking [{args.label}] url={args.url} model={model} max_seq={max_seq} ===", flush=True)

    sampling = sampled_metadata(args.reasoning_effort)

    def trial(messages, budget, seed, *, pair_seed=None, allow_short_answer=False, cache_salt=None):
        if sampling:
            extra = {**workload_extra, "cache_salt": f"{namespace}:{seed if pair_seed is None else pair_seed}"}
            return sampled_chat(args.url, model, messages, budget, extra=extra,
                                decoding=sampling["decoding"], seed=seed, clock=clock, api_key=api_key,
                                allow_short_answer=allow_short_answer)
        extra = workload_extra if cache_salt is None else {**workload_extra, "cache_salt": cache_salt}
        return sse_chat(args.url, model, messages, budget, extra=extra, api_key=api_key)

    if sampling:
        namespace, results["cache_salt_check"] = check_cache_salt(args.url, model, api_key=api_key)

    # Warmup (short 16-tok request so CUDA graphs & caches are warm; unmeasured, may end without visible text)
    warmup_extra = {"reasoning_effort": "none"}
    if sampling:
        warmup_extra["cache_salt"] = uuid4().hex
    _ = sse_chat(
        args.url, model, [{"role": "user", "content": "Say hello in five words."}], 16,
        extra=warmup_extra, api_key=api_key, allow_empty_completion=True,
    )

    results.update({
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
    })
    if max_rsn is not None:
        results["max_reasoning_tokens"] = max_rsn
    if args.topology:
        results["topology"] = args.topology
    results.update(sampling)

    # 1. 5 Decode workloads
    tps_list = []
    cut_count = short_answer_count = 0
    for name, prompt, max_tok in WORKLOADS:
        if clock is not None:
            clock.before(name)
        res = trial([{"role": "user", "content": prompt}], max_tok, WORKLOAD_SEEDS[name], allow_short_answer=True)
        res.pop("_text", None)
        results["workloads"][name] = res
        cut = res.get("cut", False)
        short = bool(sampling) and is_short_answer(res)
        cut_count += cut
        short_answer_count += short
        if not (cut or short):
            tps_list.append(res["decode_tps"])
        tm = res.get("timings") or {}
        extra = ""
        if tm:
            extra = (
                f" | acc={tm.get('avg_tok_per_round', 0):.2f} "
                f"draft={tm.get('draft_ms_avg', 0):.2f}ms ver={tm.get('verify_ms_avg', 0):.2f}ms"
            )
        print(
            f"  [{name:12s}] {res['completion_tokens']:3d} tok | TTFT={metric(res['ttft_ms'], '6.1f')}ms | "
            f"decode={metric(res['decode_tps'], '6.2f')} tok/s{extra}"
            + (" | CUT" if cut else " | SHORT ANSWER" if short else ""),
            flush=True,
        )
    results["avg_decode_tps"] = (
        round(sum(tps_list) / len(tps_list), 2) if len(tps_list) == len(WORKLOADS) else None
    )
    if short_answer_count:
        results["short_answer_count"] = short_answer_count
    if results["avg_decode_tps"] is None:
        print(f"  >>> 5-Workload Mean Decode: not measurable ({cut_count}/5 cut, {short_answer_count}/5 short answers)", flush=True)
    else:
        print(f"  >>> 5-Workload Mean Decode: {results['avg_decode_tps']:.2f} tok/s", flush=True)

    # 2. Cold Prefill (512, 1024, 2048, 4096 approx tokens, distinct leading digit per length!)
    allowed_cold_cached = cold_cache_counts(model.startswith("muse"), isolated=bool(sampling))
    for target_len in [512, 1024, 2048, 4096]:
        if clock is not None:
            clock.before(f"prefill-{target_len}")
        tag = f"COLD_RUN_{target_len}" if sampling else f"COLD_RUN_{args.label}_{target_len}_{int(time.time())}"
        p_txt = f"{target_len} [{tag}]\n" + make_filler_prompt(target_len)
        res = trial([{"role": "user", "content": p_txt}], 4, PREFILL_SEEDS[target_len])
        ptok = res["prompt_tokens"]
        if ptok <= 0:
            raise RuntimeError(f"Prefill ~{target_len} missing measured prompt_tokens")
        pf_cached = res["timings"]["cached_prefix_tokens"]
        if pf_cached not in allowed_cold_cached:
            allowed_desc = " or ".join(map(str, allowed_cold_cached))
            raise RuntimeError(
                f"Prefill ~{target_len} timings.cached_prefix_tokens must be {allowed_desc}"
            )
        if pf_cached >= ptok:
            raise RuntimeError(
                f"Prefill ~{target_len} cached_prefix_tokens must be less than prompt_tokens"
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
        if sampling:
            results["prefill"][str(target_len)].update({k: res[k] for k in (*TRIAL_FIELDS, *SAMPLED_TRIAL_FIELDS)})
        print(
            f"  [prefill ~{target_len:4d}] actual={ptok:4d} tok | TTFT={metric(res['ttft_ms'], '7.1f')}ms | {pf_tps:7.1f} tok/s"
            + (" | CUT" if res.get("cut") else ""),
            flush=True,
        )

    # 3. Multi-turn Prefix KV Cache Reuse (~1024-tok shared doc)
    if clock is not None:
        clock.before("prefix")
    tag = "PREFIX_TEST" if sampling else f"PREFIX_TEST_{int(time.time())}"
    shared_doc = f"[{tag}]\n" + make_filler_prompt(1024)
    t1 = trial([{"role": "user", "content": shared_doc}], 32, PREFIX_SEEDS["turn1"])
    t1_text = t1.pop("_text", None)
    if not isinstance(t1_text, str) or (not t1_text and not t1.get("cut")):
        raise RuntimeError("Prefix probe turn1 missing full assistant text")
    t2 = trial(
        [
            {"role": "user", "content": shared_doc},
            {"role": "assistant", "content": t1_text},
            {"role": "user", "content": "Now list three bullet points on RoCEv2 overlap."},
        ],
        32,
        PREFIX_SEEDS["turn2"],
        pair_seed=PREFIX_SEEDS["turn1"],
    )
    t2.pop("_text", None)
    t2_cached = t2["timings"]["cached_prefix_tokens"]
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
        "speedup_x": (
            None if t1.get("cut") or t2.get("cut")
            else round(t1["ttft_ms"] / max(t2["ttft_ms"], 0.1), 2)
        ),
    }
    if sampling:
        pc_rec["turn1_cached_tokens"] = t1["timings"]["cached_prefix_tokens"]
        for turn, row in (("turn1", t1), ("turn2", t2)):
            pc_rec.update({f"{turn}_{k}": row[k] for k in (*TRIAL_FIELDS, *SAMPLED_TRIAL_FIELDS)})
    results["prefix_cache"] = pc_rec
    gain = pc_rec["speedup_x"]
    print(
        f"  [prefix_cache] Turn1 TTFT={metric(t1['ttft_ms'], '.1f')}ms -> Turn2 TTFT={metric(t2['ttft_ms'], '.1f')}ms "
        f"({f'{gain:.2f}x faster' if gain is not None else 'cut; speedup not measurable'}, cached={t2_cached})",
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
    for c in levels:
        cache_namespace = uuid4().hex if not sampling and model.startswith("muse") else None

        def run_one(i):
            tag = f"CONC_C{c}_U{i}"
            if not sampling:
                tag += f"_{int(time.time())}"
            prompt = f"[{tag}] " + conc_prompts[i % len(conc_prompts)]
            cache_salt = f"{cache_namespace}:c{c}:s{i}" if cache_namespace is not None else None
            assert cache_salt is None or len(cache_salt) >= 32
            return trial([{"role": "user", "content": prompt}], args.conc_tokens, concurrency_seed(c, i),
                         pair_seed=f"concurrency:{c}:{i}", cache_salt=cache_salt)
        if clock is not None:
            clock.before(f"concurrency-{c}")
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
        if not sampling and tot_toks <= 0:
            raise RuntimeError(f"Concurrency c={c} produced 0 visible tokens across {c} requests")
        agg_tps = round(tot_toks / wall_s, 2)
        rates = [o["decode_tps"] for o in outs]
        firsts = [o["ttft_ms"] for o in outs]
        avg_user_tps = None if None in rates else round(sum(rates) / len(outs), 2)
        avg_ttft = None if None in firsts else round(sum(firsts) / len(outs), 1)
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
        if sampling:
            results["concurrency"][str(c)]["trials"] = [
                {**{k: o[k] for k in ("prompt_tokens", *TRIAL_FIELDS, *SAMPLED_TRIAL_FIELDS)},
                 "cached_prefix_tokens": o["timings"]["cached_prefix_tokens"]} for o in outs
            ]
        acc_str = f" | acc={avg_acc:.2f}" if avg_acc > 0 else ""
        dv_str = f" | dr={avg_dr:.1f}ms ver={avg_vr:.1f}ms" if (avg_dr > 0 or avg_vr > 0) else ""
        print(
            f"  [concurrency c={c:2d}] {tot_toks:4d} tok in {wall_s:5.2f}s | agg={agg_tps:6.1f} tok/s | "
            f"per_user={metric(avg_user_tps, '5.1f')} tok/s | avg_TTFT={metric(avg_ttft, '6.1f')}ms{acc_str}{dv_str}",
            flush=True,
        )


if __name__ == "__main__":
    main()
