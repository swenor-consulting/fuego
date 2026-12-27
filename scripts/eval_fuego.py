#!/usr/bin/env python3
"""
End-to-end Speed + Quality Benchmark Suite for fuego OpenAI HTTP server.
Evaluates GSM8K (40 problems) and HumanEval (20 problems) against live /v1/chat/completions,
measuring exact task accuracy, tok/s, avg tokens/round, draft/verify latency, and Saguaro hit rate.
"""
import argparse
import json
import math
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

_BENCH_DIR = str(Path(__file__).resolve().parents[1] / "bench")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)
from sse_reader import loads_strict_json  # noqa: E402


def detect_model(base_url: str) -> str:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models")
    with urllib.request.urlopen(req, timeout=15) as r:
        data = loads_strict_json(r.read().decode("utf-8"))
        return data["data"][0]["id"]


def post_chat(base_url: str, model: str, messages, max_tokens: int = 384, temperature: float = 0.0,
              use_spec: bool = True, reasoning_effort: str = "none"):
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "use_spec": use_spec,
        "reasoning_effort": reasoning_effort,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return loads_strict_json(r.read().decode("utf-8"))


def extract_gsm8k_gold(ans: str) -> str:
    m = re.search(r"####\s*(-?[\d,\.]+)", ans)
    return m.group(1).replace(",", "").strip() if m else ""


def extract_gsm8k_pred(text: str) -> str:
    # Prefer #### <num>, then \boxed{<num>}, then last numeric token
    m = re.search(r"####\s*\$?\s*(-?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    m = re.search(r"\\boxed\{\s*\$?\s*(-?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else ""


def numbers_equal(a: str, b: str) -> bool:
    if not a or not b:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-4
    except ValueError:
        return a == b


def extract_python_code(text: str, prompt: str) -> str:
    # Extract fenced python block if present, else use raw text
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = m.group(1) if m else text
    # If completion already defines the function, return code directly; else append to prompt
    fn_match = re.search(r"def\s+(\w+)\s*\(", prompt)
    fn_name = fn_match.group(1) if fn_match else ""
    if fn_name and f"def {fn_name}" in code:
        # Preserve any imports from prompt
        imports = "\n".join(line for line in prompt.splitlines() if line.startswith(("from ", "import ")))
        return (imports + "\n" + code) if imports else code
    # Indent body if needed
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        code = "\n".join(("    " + l if l.strip() else l) for l in lines)
    return prompt + "\n" + code


def check_humaneval(prompt: str, completion: str, test_code: str, entry_point: str) -> bool:
    full_code = extract_python_code(completion, prompt) + "\n\n" + test_code + f"\n\ncheck({entry_point})\n"
    try:
        res = subprocess.run(
            [sys.executable, "-c", full_code],
            capture_output=True,
            timeout=5,
        )
        return res.returncode == 0
    except Exception:
        return False


def _is_ar_mode(mode: str) -> bool:
    low = mode.lower()
    return low == "autoregressive" or low == "ar" or low.endswith("-ar")


def _extract_diag_reply(resp, *, reasoning_effort: str, expected_mode: str | None, ctx: str) -> tuple[str, dict, str]:
    if not isinstance(resp, dict):
        raise RuntimeError(f"{ctx}: response must be JSON object, got {type(resp).__name__}")
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"{ctx}: response missing choices[0]")
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        raise RuntimeError(f"{ctx}: response missing choices[0].message")
    content = msg.get("content")
    if content is not None and not isinstance(content, str):
        raise RuntimeError(f"{ctx}: message.content must be string, got {type(content).__name__}")
    if reasoning_effort == "none" and "reasoning_content" in msg:
        raise RuntimeError(f"{ctx}: unexpected reasoning_content key while reasoning_effort='none'")
    rc = msg.get("reasoning_content")
    if rc is not None and not isinstance(rc, str):
        raise RuntimeError(f"{ctx}: message.reasoning_content must be string, got {type(rc).__name__}")
    if reasoning_effort == "none":
        ans = content or ""
    else:
        ans = content or rc or ""

    t = resp.get("timings")
    if not isinstance(t, dict):
        raise RuntimeError(f"{ctx}: response missing timings object")
    mode = t.get("mode")
    if not isinstance(mode, str) or not mode:
        raise RuntimeError(f"{ctx}: timings.mode must be non-empty string, got {mode!r}")
    if expected_mode is not None and mode != expected_mode:
        raise RuntimeError(f"{ctx}: inconsistent timings.mode {mode!r} != {expected_mode!r}")
    ct = t.get("completion_tokens")
    if type(ct) is not int or ct < 0:
        raise RuntimeError(f"{ctx}: timings.completion_tokens must be non-negative int, got {ct!r}")
    rounds = t.get("rounds")
    if type(rounds) is not int or rounds < 0:
        raise RuntimeError(f"{ctx}: timings.rounds must be non-negative int, got {rounds!r}")
    if ct >= 2 and rounds <= 0:
        raise RuntimeError(f"{ctx}: timings.rounds must be positive int when completion_tokens >= 2, got {rounds!r}")
    for k in ("saguaro_hits", "saguaro_misses"):
        v = t.get(k)
        if type(v) is not int or v < 0:
            raise RuntimeError(f"{ctx}: timings.{k} must be non-negative int, got {v!r}")
    for k in ("decode_ms", "tok_per_sec"):
        v = t.get(k)
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise RuntimeError(f"{ctx}: timings.{k} must be finite >= 0, got {v!r}")
        if ct >= 2 and v <= 0:
            raise RuntimeError(f"{ctx}: timings.{k} must be finite > 0 when completion_tokens >= 2, got {v!r}")
    for k in ("prefill_ms", "avg_tok_per_round", "draft_ms_avg", "verify_ms_avg"):
        v = t.get(k)
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise RuntimeError(f"{ctx}: timings.{k} must be finite >= 0, got {v!r}")
    return ans, t, mode


def _extract_parity_reply(resp, *, want_spec: bool, reasoning_effort: str, ctx: str) -> tuple[str, str]:
    if not isinstance(resp, dict):
        raise RuntimeError(f"{ctx}: response must be JSON object, got {type(resp).__name__}")
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"{ctx}: response missing choices[0]")
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        raise RuntimeError(f"{ctx}: response missing choices[0].message")
    content = msg.get("content")
    if content is not None and not isinstance(content, str):
        raise RuntimeError(f"{ctx}: message.content must be string, got {type(content).__name__}")
    if reasoning_effort == "none" and "reasoning_content" in msg:
        raise RuntimeError(f"{ctx}: unexpected reasoning_content key while reasoning_effort='none'")
    rc = msg.get("reasoning_content")
    if rc is not None and not isinstance(rc, str):
        raise RuntimeError(f"{ctx}: message.reasoning_content must be string, got {type(rc).__name__}")
    t = resp.get("timings")
    if not isinstance(t, dict):
        raise RuntimeError(f"{ctx}: response missing timings object")
    mode = t.get("mode")
    if not isinstance(mode, str) or not mode:
        raise RuntimeError(f"{ctx}: timings.mode must be non-empty string, got {mode!r}")
    if want_spec:
        if _is_ar_mode(mode):
            raise RuntimeError(f"{ctx}: speculative parity arm reported AR mode {mode!r}")
    else:
        if not _is_ar_mode(mode):
            raise RuntimeError(f"{ctx}: autoregressive parity arm reported non-AR mode {mode!r}")
    return content or "", mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default=None)
    ap.add_argument("--evaldata", default="./evaldata")
    ap.add_argument("--gsm8k", type=int, default=40)
    ap.add_argument("--humaneval", type=int, default=20)
    ap.add_argument("--parity-prompts", type=int, default=0)
    ap.add_argument("--parity-tokens", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--use-spec", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--engine-revision", default=None)
    ap.add_argument("--label", default="run")
    ap.add_argument("--topology", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.engine_revision is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", args.engine_revision) or args.engine_revision == "0" * 40:
            raise ValueError(f"--engine-revision must be a non-zero 40-char lowercase git SHA, got {args.engine_revision!r}")
    if not math.isfinite(args.temperature) or args.temperature < 0.0:
        raise ValueError(f"--temperature must be finite >= 0, got {args.temperature!r}")

    model = args.model or detect_model(args.url)
    use_spec = bool(args.use_spec)
    total_toks = 0
    total_decode_s = 0.0
    total_rounds = 0
    total_hits = 0
    total_misses = 0
    draft_ms_acc = 0.0
    verify_ms_acc = 0.0
    mode_name = ""

    gsm_ok = 0
    gsm_total = 0
    if args.gsm8k > 0:
        with open(f"{args.evaldata.rstrip('/')}/gsm8k_test.jsonl") as f:
            rows = [json.loads(line) for _, line in zip(range(args.gsm8k), f)]
        if len(rows) < args.gsm8k:
            raise ValueError(f"gsm8k_test.jsonl has only {len(rows)} rows, requested {args.gsm8k}")
        gsm_total = len(rows)
        for i, row in enumerate(rows):
            msgs = [
                {"role": "system", "content": "Solve the math problem step by step concisely, then write the final numeric answer on the last line as: #### <number>"},
                {"role": "user", "content": row["question"]},
            ]
            resp = post_chat(args.url, model, msgs, max_tokens=args.max_tokens, temperature=args.temperature,
                             use_spec=use_spec, reasoning_effort=args.reasoning_effort)
            ans, t, mode_name = _extract_diag_reply(
                resp,
                reasoning_effort=args.reasoning_effort,
                expected_mode=mode_name or None,
                ctx=f"GSM8K #{i+1}",
            )
            gold = extract_gsm8k_gold(row["answer"])
            pred = extract_gsm8k_pred(ans)
            ok = numbers_equal(pred, gold)
            if ok:
                gsm_ok += 1
            elif (i - gsm_ok) < 3:
                print(f"  [GSM8K MISS #{i+1}] gold={gold!r} pred={pred!r} tail={ans[-120:]!r}", flush=True)
            total_toks += t["completion_tokens"]
            total_decode_s += t["decode_ms"] / 1000.0
            total_rounds += t["rounds"]
            total_hits += t["saguaro_hits"]
            total_misses += t["saguaro_misses"]
            draft_ms_acc += t["draft_ms_avg"] * t["rounds"]
            verify_ms_acc += t["verify_ms_avg"] * t["rounds"]
            if (i + 1) % 10 == 0 or i == 0:
                print(
                    f"[{args.label}] GSM8K {i+1}/{len(rows)}: acc={gsm_ok}/{i+1} | "
                    f"last={t['tok_per_sec']:.1f} tok/s ({t['avg_tok_per_round']:.2f} t/r, "
                    f"sag={t['saguaro_hits']}/{t['saguaro_hits']+t['saguaro_misses']})",
                    flush=True,
                )

    he_ok = 0
    he_total = 0
    if args.humaneval > 0:
        with open(f"{args.evaldata.rstrip('/')}/humaneval.jsonl") as f:
            rows = [json.loads(line) for _, line in zip(range(args.humaneval), f)]
        if len(rows) < args.humaneval:
            raise ValueError(f"humaneval.jsonl has only {len(rows)} rows, requested {args.humaneval}")
        he_total = len(rows)
        for i, row in enumerate(rows):
            msgs = [
                {"role": "system", "content": "You are an expert Python programmer. Return ONLY the complete Python function inside a ```python code block with no extra explanation."},
                {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{row['prompt']}```"},
            ]
            resp = post_chat(args.url, model, msgs, max_tokens=args.max_tokens, temperature=args.temperature,
                             use_spec=use_spec, reasoning_effort=args.reasoning_effort)
            ans, t, mode_name = _extract_diag_reply(
                resp,
                reasoning_effort=args.reasoning_effort,
                expected_mode=mode_name or None,
                ctx=f"HumanEval #{i+1}",
            )
            ok = check_humaneval(row["prompt"], ans, row["test"], row["entry_point"])
            if ok:
                he_ok += 1
            total_toks += t["completion_tokens"]
            total_decode_s += t["decode_ms"] / 1000.0
            total_rounds += t["rounds"]
            total_hits += t["saguaro_hits"]
            total_misses += t["saguaro_misses"]
            draft_ms_acc += t["draft_ms_avg"] * t["rounds"]
            verify_ms_acc += t["verify_ms_avg"] * t["rounds"]
            if (i + 1) % 5 == 0 or i == 0:
                print(
                    f"[{args.label}] HumanEval {i+1}/{len(rows)}: pass@1={he_ok}/{i+1} | "
                    f"last={t['tok_per_sec']:.1f} tok/s ({t['avg_tok_per_round']:.2f} t/r, "
                    f"sag={t['saguaro_hits']}/{t['saguaro_hits']+t['saguaro_misses']})",
                    flush=True,
                )

    parity_matched = 0
    parity_total = 0
    if args.parity_prompts > 0:
        parity_qs = [
            "Write a Python function to compute the nth Fibonacci number iteratively.",
            "Explain TCP three-way handshake in three concise bullet points.",
            "Write a Rust function that reverses a string slice.",
            "Return a JSON object with keys name, port, and enabled for a web server.",
            "Solve step by step: what is 17 * 23 + 45?",
        ][: args.parity_prompts]
        parity_ar_mode = None
        parity_sp_mode = mode_name if (mode_name and use_spec) else None
        for pi, q in enumerate(parity_qs):
            msgs = [{"role": "user", "content": q}]
            r_ar = post_chat(args.url, model, msgs, max_tokens=args.parity_tokens, temperature=0.0,
                             use_spec=False, reasoning_effort=args.reasoning_effort)
            r_sp = post_chat(args.url, model, msgs, max_tokens=args.parity_tokens, temperature=0.0,
                             use_spec=True, reasoning_effort=args.reasoning_effort)
            a_ar, ar_mode = _extract_parity_reply(
                r_ar, want_spec=False, reasoning_effort=args.reasoning_effort, ctx=f"Parity #{pi+1} AR",
            )
            a_sp, sp_mode = _extract_parity_reply(
                r_sp, want_spec=True, reasoning_effort=args.reasoning_effort, ctx=f"Parity #{pi+1} spec",
            )
            if ar_mode == sp_mode:
                raise RuntimeError(f"Parity #{pi+1}: AR and speculative arms reported identical mode {ar_mode!r}")
            if parity_ar_mode is not None and ar_mode != parity_ar_mode:
                raise RuntimeError(f"Parity #{pi+1}: inconsistent AR mode {ar_mode!r} != {parity_ar_mode!r}")
            if parity_sp_mode is not None and sp_mode != parity_sp_mode:
                raise RuntimeError(f"Parity #{pi+1}: inconsistent speculative mode {sp_mode!r} != {parity_sp_mode!r}")
            parity_ar_mode = ar_mode
            parity_sp_mode = sp_mode
            parity_total += 1
            if bool(a_ar.strip()) and a_ar == a_sp:
                parity_matched += 1
            else:
                print(f"  [PARITY DIFF #{pi+1}] ar={a_ar[:100]!r} vs sp={a_sp[:100]!r}", flush=True)
            print(f"[{args.label}] PARITY {pi+1}/{len(parity_qs)}: exact={bool(a_ar.strip()) and a_ar == a_sp}", flush=True)

    agg_tps = total_toks / total_decode_s if total_decode_s > 0 else 0.0
    agg_tpr = total_toks / total_rounds if total_rounds > 0 else 0.0
    agg_draft = draft_ms_acc / total_rounds if total_rounds > 0 else 0.0
    agg_verify = verify_ms_acc / total_rounds if total_rounds > 0 else 0.0
    sag_rate = 100.0 * total_hits / (total_hits + total_misses) if (total_hits + total_misses) > 0 else 0.0

    summary = {
        "label": args.label,
        "model": model,
        "mode": mode_name,
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "gsm8k_correct": gsm_ok,
        "gsm8k_total": gsm_total,
        "humaneval_pass": he_ok,
        "humaneval_total": he_total,
        "total_completion_tokens": total_toks,
        "total_decode_s": round(total_decode_s, 3),
        "sustained_tok_per_sec": round(agg_tps, 2),
        "avg_tok_per_round": round(agg_tpr, 2),
        "avg_draft_ms": round(agg_draft, 2),
        "avg_verify_ms": round(agg_verify, 2),
        "saguaro_hits": total_hits,
        "saguaro_misses": total_misses,
        "saguaro_hit_rate_pct": round(sag_rate, 1),
    }
    if parity_total > 0:
        summary["exact_match_ar"] = (parity_matched == parity_total)
        summary["parity_matched"] = parity_matched
        summary["parity_total"] = parity_total
        summary["parity_tokens"] = args.parity_tokens
    if args.topology:
        summary["topology"] = args.topology
    if args.engine_revision:
        summary["engine_revision"] = args.engine_revision
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
    print("\nSUMMARY_JSON:" + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
