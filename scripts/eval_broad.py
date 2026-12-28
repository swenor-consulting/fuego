#!/usr/bin/env python3
"""Fuego Quality v1 (FIRE Score) evaluator for OpenAI-compatible HTTP servers.

Evaluates deterministic, stratified 60-item suites pinned by bench/results/quality_v1_6_protocol.json:
  - Knowledge:             MMLU-Pro (60 items across all 14 categories, accuracy)
  - Reasoning:             GPQA Diamond (60 items, accuracy)
  - Coding:                LiveCodeBench v6 (30 AtCoder stdin + 30 LeetCode functional, all tests, pass@1)
  - Instruction Following: IFEval (60 items across all 25 instruction types, strict prompt accuracy)

Protocol mode verifies the harness, grader environment, decoding and question
files before inference, and keeps request/reply records outside the checkout.
"""
import argparse
import base64
import hashlib
import io
import json
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
from pathlib import Path

try:
    import langdetect
    from langdetect import DetectorFactory
    from langdetect import detect as _langdetect_detect
except Exception:
    langdetect = None
    DetectorFactory = None
    _langdetect_detect = None

try:
    import nltk
    from nltk.tokenize import sent_tokenize as _nltk_sent_tokenize
except Exception:
    nltk = None
    _nltk_sent_tokenize = None


SUITES = ("gpqa", "mmlu_pro", "ifeval", "livecodebench")
LANGDETECT_SEED = 0
NLTK_TOKENIZER = "punkt_tab"


def detect_model(base_url: str) -> str:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models")
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read().decode("utf-8"))
        return data["data"][0]["id"]


def post_chat(base_url: str, model: str, messages, max_tokens: int = 4096,
              temperature: float = 0.0, top_p: float = 1.0, use_spec: bool = True,
              reasoning_effort: str = "none", seed: int | None = None,
              timeout: float = 1800.0, capture=None):
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"timeout must be finite > 0, got {timeout!r}")
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "use_spec": use_spec,
        "reasoning_effort": reasoning_effort,
    }
    if seed is not None:
        payload["seed"] = seed
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    reply = raw.decode("utf-8")
    if capture is not None:
        capture(payload, reply)
    return json.loads(reply), elapsed_ms


def extract_choice(text: str, valid_letters: str) -> str:
    boxed_hits = []
    idx = 0
    while True:
        pos = text.find("\\boxed{", idx)
        if pos == -1:
            break
        depth = 0
        end = -1
        for k in range(pos + 6, len(text)):
            ch = text[k]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = k
                    break
        if end == -1:
            break
        inner = text[pos + 7 : end].strip()
        prev = None
        unwrapped = inner
        while prev != unwrapped:
            prev = unwrapped
            unwrapped = re.sub(
                r"\\(?:text(?:bf|rm|it|sf|tt)?|mathrm|mathbf|boldsymbol|operatorname)\s*\{([^{}]*)\}",
                r"\1",
                unwrapped,
            ).strip()
        cand = ""
        m_exact = re.fullmatch(rf"\(?([{valid_letters}])\)?\.?", unwrapped)
        if m_exact:
            cand = m_exact.group(1)
        else:
            m_paren = re.match(
                rf"^\(\s*([{valid_letters}])\s*\)(?:$|[\.:](?:\s|$)|(?:\s|\\[,;: !]|\\q?quad)+(?!\s*(?:[=+*/^_<>]|-\s)))",
                unwrapped,
            )
            m_punct = re.match(rf"^([{valid_letters}])[\)\:\.](?:\s|\\|$)", unwrapped)
            m_word = re.match(rf"^(?:option|choice)\s+\(?([{valid_letters}])\)?(?:\b|$)", unwrapped, re.I)
            if m_paren:
                cand = m_paren.group(1)
            elif m_punct:
                cand = m_punct.group(1)
            elif m_word:
                cand = m_word.group(1).upper()
        if cand:
            boxed_hits.append(cand)
        idx = end + 1
    if boxed_hits:
        return boxed_hits[-1]
    pat_ans = rf"(?:final\s+(?:answer|choice)|answer|choice)\s*(?:is|:)\s*\*?\*?\(?([{valid_letters}])\)?\*?\*?\b"
    m = re.findall(pat_ans, text, re.I)
    if m:
        return m[-1].upper()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        m_last = re.fullmatch(rf"\*?\*?\(?([{valid_letters}])\)?\.?\*?\*?", lines[-1])
        if m_last:
            return m_last.group(1).upper()
    return ""


def check_relation(count: int, target: int, relation: str) -> bool:
    if relation == "at least":
        return count >= target
    if relation == "less than":
        return count < target
    if relation == "at most":
        return count <= target
    return count == target


def check_response_language(text: str, lang: str) -> bool:
    t = text.strip()
    if not t or not lang:
        return False
    if _langdetect_detect is None or DetectorFactory is None:
        raise RuntimeError("langdetect is required for strict IFEval language grading")
    # Re-seed deterministically before each call so grading is order-independent.
    DetectorFactory.seed = LANGDETECT_SEED
    try:
        got = _langdetect_detect(t).lower()
        target = lang.lower()
        return got == target or got.split("-")[0] == target.split("-")[0]
    except Exception:
        return False


def count_sentences_ifeval(text: str) -> int:
    t = text.strip()
    if not t:
        return 0
    if _nltk_sent_tokenize is None:
        raise RuntimeError("nltk (punkt_tab) is required for strict IFEval sentence counting")
    return len(_nltk_sent_tokenize(t))


def check_ifeval_instruction(iid: str, kw: dict, text: str) -> bool:
    t = text.strip()
    # Reject empty or whitespace-only responses on every strict IFEval constraint.
    if not t:
        return False
    if iid == "punctuation:no_comma":
        return "," not in t
    if iid == "change_case:english_lowercase":
        return t == t.lower() and any(c.isalpha() for c in t)
    if iid == "change_case:english_capital":
        return t == t.upper() and any(c.isalpha() for c in t)
    if iid == "change_case:capital_word_frequency":
        words = re.findall(r"\b[A-Za-z]+\b", t)
        caps = sum(1 for w in words if w.isupper())
        return check_relation(caps, int(kw.get("capital_frequency", 1)), kw.get("capital_relation", "at least"))
    if iid == "length_constraints:number_words":
        words = re.findall(r"\w+", t)
        return check_relation(len(words), int(kw.get("num_words", 1)), kw.get("relation", "at least"))
    if iid == "length_constraints:number_sentences":
        return check_relation(count_sentences_ifeval(t), int(kw.get("num_sentences", 1)), kw.get("relation", "at least"))
    if iid == "length_constraints:number_paragraphs":
        # Exact Google IFEval ParagraphChecker: paragraphs separated by *** divider.
        target_p = int(kw.get("num_paragraphs", 1))
        parts = re.split(r"\s?\*\*\*\s?", t)
        non_empty = [p for p in parts if p.strip()]
        if target_p > 1 and "***" not in t:
            return False
        if len(parts) != target_p:
            return False
        return len(non_empty) == target_p
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
        num_p = kw.get("num_paragraphs")
        if num_p is not None and len(paras) != int(num_p):
            return False
        n = int(kw.get("nth_paragraph", 1))
        first = (kw.get("first_word") or "").strip().lower()
        if len(paras) < n:
            return False
        m = re.match(r"^[^A-Za-z0-9]*([A-Za-z0-9']+)", paras[n - 1])
        return bool(m and m.group(1).lower() == first)
    if iid == "keywords:existence":
        low = t.lower()
        return all((w or "").lower() in low for w in (kw.get("keywords") or []))
    if iid == "keywords:forbidden_words":
        low = t.lower()
        return all(not re.search(rf"\b{re.escape(w.lower())}\b", low) for w in (kw.get("forbidden_words") or []))
    if iid == "keywords:frequency":
        w = (kw.get("keyword") or "").lower()
        cnt = len(re.findall(rf"\b{re.escape(w)}\b", t.lower()))
        return check_relation(cnt, int(kw.get("frequency", 1)), kw.get("relation", "at least"))
    if iid == "keywords:letter_frequency":
        ch = (kw.get("letter") or "").lower()
        cnt = t.lower().count(ch)
        return check_relation(cnt, int(kw.get("let_frequency", 1)), kw.get("let_relation", "at least"))
    if iid == "detectable_format:json_format":
        s = t
        m = re.match(r"^```(?:json)?\s*\n(.*?)```$", s, re.S)
        if m:
            s = m.group(1).strip()
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if iid == "detectable_format:number_highlighted_sections":
        hits = re.findall(r"\*[^*\n]+\*", t)
        return len(hits) >= int(kw.get("num_highlights", 1))
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", t))
    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+[^\s*]", t)
        return len(bullets) == int(kw.get("num_bullets", 1))
    if iid == "detectable_format:multiple_sections":
        spl = kw.get("section_spliter") or "SECTION"
        cnt = len(re.findall(rf"\b{re.escape(spl)}\s*\d+", t))
        return cnt >= int(kw.get("num_sections", 1))
    if iid == "detectable_format:constrained_response":
        low = t.lower()
        return any(p in low for p in ("my answer is yes.", "my answer is no.", "my answer is maybe."))
    if iid == "startend:end_checker":
        ep = (kw.get("end_phrase") or "").strip().lower()
        return t.lower().rstrip("\"' ").endswith(ep.rstrip("\"' "))
    if iid == "startend:quotation":
        return len(t) >= 2 and t[0] == '"' and t[-1] == '"'
    if iid == "combination:two_responses":
        parts = [p.strip() for p in t.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if iid == "combination:repeat_prompt":
        p = (kw.get("prompt_to_repeat") or "").strip().lower()
        return bool(p) and t.lower().startswith(p)
    if iid == "detectable_content:postscript":
        mk = (kw.get("postscript_marker") or "P.S.").strip()
        pat = re.escape(mk).replace(r"\.", r"\.?")
        return bool(re.search(rf"(?m)(?:^|\s){pat}", t, re.I))
    if iid == "detectable_content:number_placeholders":
        cnt = len(re.findall(r"\[[^\[\]\n]+\]", t))
        return cnt >= int(kw.get("num_placeholders", 1))
    if iid == "language:response_language":
        return check_response_language(t, kw.get("language") or "")
    return False


def extract_python_block(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else text


def decode_lcb_tests(row: dict):
    pub = json.loads(row["public_test_cases"])
    priv_raw = row["private_test_cases"]
    try:
        priv = json.loads(priv_raw)
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(priv_raw))))
    return pub + priv


_RLIMIT_PRELUDE = r"""
import resource
try:
    resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))
except Exception:
    pass
"""

_LCB_STDIN_HARNESS = _RLIMIT_PRELUDE + r"""
import io, json, sys
payload = json.loads(sys.stdin.read())
code = payload["code"]
tests = payload["tests"]
compiled = compile(code, "<solution>", "exec")
for tc in tests:
    old_in, old_out = sys.stdin, sys.stdout
    sys.stdin = io.StringIO(str(tc.get("input", "")))
    buf = io.StringIO()
    sys.stdout = buf
    ns = {"__name__": "__main__"}
    try:
        exec(compiled, ns)
    except SystemExit as e:
        if e.code not in (None, 0):
            sys.stdin, sys.stdout = old_in, old_out
            sys.exit(1)
    except Exception:
        sys.stdin, sys.stdout = old_in, old_out
        sys.exit(1)
    finally:
        sys.stdin, sys.stdout = old_in, old_out
    got = buf.getvalue().strip()
    exp = str(tc.get("output", "")).strip()
    if got != exp:
        g_lines = [l.rstrip() for l in got.splitlines()]
        e_lines = [l.rstrip() for l in exp.splitlines()]
        if g_lines != e_lines:
            sys.exit(1)
sys.exit(0)
"""

_LCB_FUNC_HARNESS = _RLIMIT_PRELUDE + r"""
import collections, functools, heapq, itertools, json, math, re, sys, typing
from typing import *
payload = json.loads(sys.stdin.read())
code = payload["code"]
fn_name = payload["func_name"]
tests = payload["tests"]
ns = {
    "__name__": "__main__",
    "List": List, "Optional": Optional, "Dict": Dict, "Set": Set, "Tuple": Tuple, "Any": Any,
    "collections": collections, "functools": functools, "heapq": heapq, "itertools": itertools, "math": math, "re": re,
}
try:
    exec(compile(code, "<solution>", "exec"), ns)
    if "Solution" in ns and hasattr(ns["Solution"], fn_name):
        fn = getattr(ns["Solution"](), fn_name)
    elif fn_name in ns:
        fn = ns[fn_name]
    else:
        sys.exit(1)
    for tc in tests:
        raw_in = str(tc.get("input", "")).strip()
        args = [json.loads(line) for line in raw_in.splitlines() if line.strip() != ""]
        exp = json.loads(str(tc.get("output", "")).strip())
        got = fn(*args)
        if isinstance(exp, float) and isinstance(got, (int, float)):
            if abs(float(got) - exp) > 1e-5:
                sys.exit(1)
        elif got != exp:
            sys.exit(1)
except Exception:
    sys.exit(1)
sys.exit(0)
"""


def check_livecodebench(row: dict, code: str) -> bool:
    tests = decode_lcb_tests(row)
    if not tests or not code.strip():
        return False
    ttype = tests[0].get("testtype", "stdin")
    meta = row.get("metadata") or "{}"
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    if ttype == "functional":
        fn_name = meta.get("func_name", "")
        if not fn_name:
            return False
        payload = json.dumps({"code": code, "func_name": fn_name, "tests": tests})
        harness = _LCB_FUNC_HARNESS
    else:
        payload = json.dumps({"code": code, "tests": tests})
        harness = _LCB_STDIN_HARNESS
    with tempfile.TemporaryDirectory(prefix="fuego_lcb_") as tmpdir:
        try:
            res = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                input=payload,
                capture_output=True,
                text=True,
                cwd=tmpdir,
                env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"},
                timeout=12,
            )
            return res.returncode == 0
        except Exception:
            return False


def verify_task_ids_digest(suite_name: str, rows: list, protocol: dict) -> str:
    if suite_name == "mmlu_pro":
        ids = [str(r["question_id"]) for r in rows]
    elif suite_name == "gpqa":
        ids = [hashlib.sha256(r["problem"].encode("utf-8")).hexdigest()[:16] for r in rows]
    elif suite_name == "livecodebench":
        ids = [str(r["question_id"]) for r in rows]
    elif suite_name == "ifeval":
        ids = [str(r["key"]) for r in rows]
    else:
        raise ValueError(f"Unknown suite {suite_name}")
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()
    if protocol:
        spec = protocol["suites"][suite_name]
        if len(rows) != spec["total"]:
            raise RuntimeError(f"{suite_name}: count {len(rows)} != protocol total {spec['total']}")
        if digest != spec["task_ids_sha256"]:
            raise RuntimeError(f"{suite_name}: task_ids_sha256 {digest} != protocol {spec['task_ids_sha256']}")
    return digest


def load_suite(evaldata: Path, suite: str, count: int, protocol: dict | None) -> list:
    path = evaldata / f"{suite}_v1_60.jsonl"
    if protocol is None:
        with path.open(encoding="utf-8") as lines:
            return [json.loads(line) for line in islice(lines, count)]

    raw = path.read_bytes()
    expected = protocol["suites"][suite]["question_file_sha256"]
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected:
        raise RuntimeError(f"{path.name}: question_file_sha256 {digest} != protocol {expected}")
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def verify_grader(dependencies: dict) -> dict:
    observed = {}
    for package, module in (("langdetect", langdetect), ("nltk", nltk)):
        try:
            actual = version(package) if module is not None else "not importable"
        except PackageNotFoundError:
            actual = "distribution metadata not installed"
        expected = dependencies[package]
        if actual != expected:
            raise RuntimeError(f"Protocol requires {package}=={expected}; found {actual}.")
        observed[package] = actual
    observed.update(langdetect_seed=LANGDETECT_SEED, nltk_tokenizer=NLTK_TOKENIZER)
    for key in ("langdetect_seed", "nltk_tokenizer"):
        if observed[key] != dependencies[key]:
            raise RuntimeError(f"Protocol requires {key}={dependencies[key]!r}; harness uses {observed[key]!r}.")
    try:
        # Exercise the tokenizer's actual resource lookup and loading before inference.
        _nltk_sent_tokenize("Tokenizer preflight.")
    except (LookupError, OSError):
        raise RuntimeError(f"Protocol requires NLTK's English {NLTK_TOKENIZER} tokenizer data.") from None
    return observed


def open_private_answers(path_arg: str, summary_path: str | None):
    path = Path(path_arg)
    directory = path.parent.resolve()
    repo = Path(__file__).resolve().parents[1]
    if directory.is_relative_to(repo) or any((p / ".git").exists() for p in (directory, *directory.parents)):
        raise ValueError("--raw-answers-out must be outside Git worktrees")
    path = directory / path.name
    if summary_path and path == Path(summary_path).resolve():
        raise ValueError("--raw-answers-out and --out must be different files")
    # Exclusive creation refuses existing files, including symbolic links.
    return open(path, "x+b", opener=lambda name, flags: os.open(name, flags, 0o600))


def verify_private_answers(file, expected_size: int, expected_sha: str):
    file.flush()
    fd = file.fileno()
    os.fsync(fd)
    file.seek(0)
    actual_sha = hashlib.file_digest(file, "sha256").hexdigest()
    opened = os.fstat(fd)
    try:
        linked = os.stat(file.name, follow_symlinks=False)
    except FileNotFoundError:
        linked = None
    if linked is None or not os.path.samestat(opened, linked) or opened.st_size != expected_size or actual_sha != expected_sha:
        raise RuntimeError("Private raw answers changed before summary; no result was written.")


def enforce_protocol(protocol: dict, args):
    self_sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    expected_sha = protocol.get("harness_sha256", "")
    if self_sha != expected_sha:
        raise RuntimeError(f"harness_sha256 mismatch: got {self_sha}, protocol requires {expected_sha}")
    # Enforce decoding parameters.
    dec = protocol["decoding"]
    if args.reasoning_effort != dec["reasoning_effort"]:
        raise RuntimeError(f"reasoning_effort {args.reasoning_effort!r} != protocol {dec['reasoning_effort']!r}")
    if args.temperature != dec["temperature"]:
        raise RuntimeError(f"temperature {args.temperature} != protocol {dec['temperature']}")
    if abs(args.top_p - float(dec.get("top_p", 1.0))) > 1e-6:
        raise RuntimeError(f"top_p {args.top_p} != protocol {dec.get('top_p', 1.0)}")
    for suite in SUITES:
        actual = getattr(args, suite)
        expected = protocol["suites"][suite]["total"]
        if actual != expected:
            raise RuntimeError(f"Protocol mode requires {suite}={expected}, got {actual}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080")
    ap.add_argument("--model", default=None)
    ap.add_argument("--evaldata", default="/tmp/evaldata")
    ap.add_argument("--protocol", default=None, help="Path to a matching quality protocol manifest")
    ap.add_argument("--raw-answers-out", help="Required with --protocol: new private JSONL file outside Git")
    ap.add_argument("--gpqa", type=int, default=0)
    ap.add_argument("--mmlu-pro", type=int, default=0)
    ap.add_argument("--ifeval", type=int, default=0)
    ap.add_argument("--livecodebench", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--request-timeout", type=float, default=1800.0, help="Per-question socket timeout in seconds for HTTP connect/read waits (default: 1800.0)")
    ap.add_argument("--topology", default=None)
    ap.add_argument("--weights-revision", default=None)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--merge-diagnostic", default=None, help="Optional eval_fuego.py JSON to preserve diagnostic + parity fields")
    ap.add_argument("--label", default="broad")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not math.isfinite(args.request_timeout) or args.request_timeout <= 0:
        raise ValueError(f"--request-timeout must be finite > 0, got {args.request_timeout!r}")

    if args.protocol and not args.raw_answers_out:
        ap.error("--protocol requires --raw-answers-out")
    if args.raw_answers_out and not args.protocol:
        ap.error("--raw-answers-out requires --protocol")

    if args.protocol:
        raw_p = Path(args.protocol).read_bytes()
        protocol = json.loads(raw_p)
        enforce_protocol(protocol, args)
        grader = verify_grader(protocol["dependencies"])
        with open_private_answers(args.raw_answers_out, args.out) as raw_answers:
            os.fchmod(raw_answers.fileno(), 0o600)
            summary = evaluate(args, protocol, raw_answers)
        summary["grader_environment"] = grader
        protocol_sha256 = hashlib.sha256(raw_p).hexdigest()
        summary["protocol_sha256"] = protocol_sha256
        if args.weights_revision and args.quantization:
            summary["index_v1"] = {
                "protocol_sha256": protocol_sha256,
                "weights_revision": args.weights_revision,
                "quantization": args.quantization,
            }
    else:
        summary = evaluate(args, None, None)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
    print("\nSUMMARY_JSON:" + json.dumps(summary), flush=True)


def evaluate(args, protocol, raw_answers):
    max_tok_map = protocol["decoding"]["max_tokens"] if protocol else {
        "mmlu_pro": args.max_tokens,
        "gpqa": args.max_tokens,
        "livecodebench": max(args.max_tokens, 768),
        "ifeval": args.max_tokens,
    }

    suites = {}
    digests = {}
    for suite in SUITES:
        count = getattr(args, suite)
        if count > 0:
            rows = load_suite(Path(args.evaldata), suite, count, protocol)
            suites[suite] = rows
            digests[suite] = verify_task_ids_digest(suite, rows, protocol)

    model = args.model or detect_model(args.url)
    mode_name = ""
    scores = {}
    truncated_count = dict.fromkeys(suites, 0)
    modes = Counter()
    finish_reasons = Counter()
    seeded_requests = answer_count = answer_bytes = 0
    answer_digest = hashlib.sha256() if raw_answers is not None else None
    rsn_stats = {"requests": 0, "reported": 0, "nonzero": 0, "total_tokens": 0, "max_tokens": 0}
    tok_stats = {"requests": 0, "reported": 0, "input_tokens": 0, "output_tokens": 0, "max_input_tokens": 0}
    solve_ms_by_suite: dict[str, list[float]] = {}

    def capture(request, reply):
        nonlocal seeded_requests, answer_count, answer_bytes
        line = (json.dumps({"index": answer_count, "request": request, "reply": reply}) + "\n").encode("utf-8")
        raw_answers.write(line)
        raw_answers.flush()
        answer_digest.update(line)
        answer_bytes += len(line)
        answer_count += 1
        seeded_requests += "seed" in request

    def ask_question(suite_key, messages, seed):
        nonlocal mode_name
        resp, elapsed_ms = post_chat(
            args.url, model, messages, max_tokens=max_tok_map[suite_key], temperature=args.temperature,
            top_p=args.top_p, reasoning_effort=args.reasoning_effort, seed=seed, timeout=args.request_timeout,
            capture=capture if raw_answers is not None else None,
        )
        solve_ms_by_suite.setdefault(suite_key, []).append(float(elapsed_ms))
        mode = (resp.get("timings") or {}).get("mode")
        finish_reason = (resp.get("choices") or [{}])[0].get("finish_reason")
        if protocol is not None:
            if not isinstance(mode, str) or not mode:
                raise RuntimeError("Protocol requires timings.mode on every reply.")
            if mode_name and mode != mode_name:
                raise RuntimeError("Protocol requires one server mode throughout the run.")
            if finish_reason not in ("stop", "length"):
                raise RuntimeError("Protocol requires finish_reason stop or length on every reply.")
            modes[mode] += 1
            finish_reasons[finish_reason] += 1
        if mode is not None:
            mode_name = mode
        if finish_reason == "length":
            truncated_count[suite_key] += 1
        u = resp.get("usage") or {}
        rsn_stats["requests"] += 1
        tok_stats["requests"] += 1
        ctd = u.get("completion_tokens_details") or {}
        rt = ctd.get("reasoning_tokens") if isinstance(ctd, dict) and "reasoning_tokens" in ctd else u.get("reasoning_tokens")
        if rt is not None:
            rt = int(rt)
            rsn_stats["reported"] += 1
            rsn_stats["total_tokens"] += rt
            if rt > 0:
                rsn_stats["nonzero"] += 1
            if rt > rsn_stats["max_tokens"]:
                rsn_stats["max_tokens"] = rt
        if "prompt_tokens" in u and "completion_tokens" in u:
            pt = int(u["prompt_tokens"])
            ct = int(u["completion_tokens"])
            tok_stats["reported"] += 1
            tok_stats["input_tokens"] += pt
            tok_stats["output_tokens"] += ct
            if pt > tok_stats["max_input_tokens"]:
                tok_stats["max_input_tokens"] = pt
        return resp

    if "gpqa" in suites:
        rows = suites["gpqa"]
        ok = 0
        for i, r in enumerate(rows):
            msgs = [
                {"role": "system", "content": "Solve concisely and end with your final choice as \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}."},
                {"role": "user", "content": r["problem"]},
            ]
            seed = (1000 + i) if args.temperature > 0.0 else None
            resp = ask_question("gpqa", msgs, seed)
            ans = resp["choices"][0]["message"].get("content") or ""
            gold = extract_choice(r["solution"], "ABCD")
            pred = extract_choice(ans, "ABCD")
            if pred == gold and gold:
                ok += 1
            if (i + 1) % 15 == 0 or i == 0:
                print(f"[{args.label}] GPQA {i+1}/{len(rows)}: acc={ok}/{i+1} trunc={truncated_count['gpqa']}", flush=True)
        scores["gpqa"] = [ok, len(rows)]

    if "mmlu_pro" in suites:
        rows = suites["mmlu_pro"]
        letters = "ABCDEFGHIJ"
        ok = 0
        for i, r in enumerate(rows):
            opts = "\n".join(f"({letters[j]}) {opt}" for j, opt in enumerate(r["options"][:10]))
            msgs = [
                {"role": "system", "content": "Choose the single correct option letter. End with \\boxed{LETTER}."},
                {"role": "user", "content": f"{r['question']}\n\n{opts}"},
            ]
            seed = (2000 + i) if args.temperature > 0.0 else None
            resp = ask_question("mmlu_pro", msgs, seed)
            ans = resp["choices"][0]["message"].get("content") or ""
            gold = str(r["answer"]).strip().upper()
            pred = extract_choice(ans, letters[: len(r["options"])])
            if pred == gold and gold:
                ok += 1
            if (i + 1) % 15 == 0 or i == 0:
                print(f"[{args.label}] MMLU-Pro {i+1}/{len(rows)}: acc={ok}/{i+1} trunc={truncated_count['mmlu_pro']}", flush=True)
        scores["mmlu_pro"] = [ok, len(rows)]

    if "ifeval" in suites:
        rows = suites["ifeval"]
        ok = 0
        for i, r in enumerate(rows):
            msgs = [{"role": "user", "content": r["prompt"]}]
            seed = (3000 + i) if args.temperature > 0.0 else None
            resp = ask_question("ifeval", msgs, seed)
            ans = resp["choices"][0]["message"].get("content") or ""
            all_ok = True
            for iid, kw in zip(r["instruction_id_list"], r["kwargs"]):
                if not check_ifeval_instruction(iid, kw or {}, ans):
                    all_ok = False
                    break
            if all_ok:
                ok += 1
            if (i + 1) % 15 == 0 or i == 0:
                print(f"[{args.label}] IFEval {i+1}/{len(rows)}: strict_prompt={ok}/{i+1} trunc={truncated_count['ifeval']}", flush=True)
        scores["ifeval"] = [ok, len(rows)]

    if "livecodebench" in suites:
        rows = suites["livecodebench"]
        ok = 0
        for i, r in enumerate(rows):
            starter = (r.get("starter_code") or "").strip()
            if starter:
                sys_msg = "Complete the Python 3 solution using the given starter code. Output ONLY the complete code inside a ```python``` block."
                user_msg = f"{r['question_content']}\n\nStarter code:\n```python\n{starter}\n```"
            else:
                sys_msg = "Write a complete, standalone Python 3 solution reading from stdin and writing to stdout. Output ONLY the code inside a ```python``` block."
                user_msg = r["question_content"]
            msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
            seed = (4000 + i) if args.temperature > 0.0 else None
            resp = ask_question("livecodebench", msgs, seed)
            ans = resp["choices"][0]["message"].get("content") or ""
            code = extract_python_block(ans)
            if check_livecodebench(r, code):
                ok += 1
            if (i + 1) % 15 == 0 or i == 0:
                print(f"[{args.label}] LiveCodeBench {i+1}/{len(rows)}: pass@1={ok}/{i+1} trunc={truncated_count['livecodebench']}", flush=True)
        scores["livecodebench"] = [ok, len(rows)]

    all_solve_ms = [ms for values in solve_ms_by_suite.values() for ms in values]
    solve_time = None
    if all_solve_ms:
        sorted_ms = sorted(all_solve_ms)
        n_ms = len(sorted_ms)
        med_ms = (
            (sorted_ms[n_ms // 2 - 1] + sorted_ms[n_ms // 2]) / 2.0
            if n_ms % 2 == 0
            else sorted_ms[n_ms // 2]
        )
        p90_idx = max(0, min(n_ms - 1, math.ceil(0.90 * n_ms) - 1))
        total_ms = sum(sorted_ms)
        solve_time = {
            "clock": "http_submit_to_body",
            "requests": n_ms,
            "reported": n_ms,
            "total_ms": round(total_ms, 3),
            "mean_ms": round(total_ms / n_ms, 3),
            "median_ms": round(med_ms, 3),
            "p90_ms": round(sorted_ms[p90_idx], 3),
            "by_suite_mean_ms": {
                s: round(sum(solve_ms_by_suite[s]) / len(solve_ms_by_suite[s]), 3)
                for s in solve_ms_by_suite
            },
        }

    summary = {
        "label": args.label,
        "model": model,
        "mode": mode_name,
        "reasoning_effort": args.reasoning_effort,
        "scores": scores,
        "truncated_count": truncated_count,
        "reasoning_usage": rsn_stats,
        "token_usage": tok_stats,
        "task_ids_sha256": digests,
    }
    if solve_time is not None:
        summary["solve_time"] = solve_time
    if raw_answers is not None:
        answer_sha = answer_digest.hexdigest()
        verify_private_answers(raw_answers, answer_bytes, answer_sha)
        summary["raw_answers"] = {"count": answer_count, "sha256": answer_sha}
        summary["reply_tallies"] = {
            "modes": dict(modes),
            "finish_reasons": dict(finish_reasons),
            "seeded_requests": seeded_requests,
        }
    if args.topology:
        summary["topology"] = args.topology
    if args.merge_diagnostic:
        diag = json.loads(Path(args.merge_diagnostic).read_text(encoding="utf-8"))
        for k in (
            "gsm8k_correct", "gsm8k_total", "humaneval_pass", "humaneval_total",
            "exact_match_ar", "parity_matched", "parity_total",
        ):
            if k in diag:
                summary[k] = diag[k]
        if "gsm8k_correct" in diag and "gsm8k_total" in diag:
            summary["scores"]["gsm8k"] = [diag["gsm8k_correct"], diag["gsm8k_total"]]
        if "humaneval_pass" in diag and "humaneval_total" in diag:
            summary["scores"]["humaneval"] = [diag["humaneval_pass"], diag["humaneval_total"]]
    return summary


if __name__ == "__main__":
    main()
