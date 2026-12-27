#!/usr/bin/env python3
"""Score token IDs from an original DeepSeek V4.1 Flash checkpoint on one rank."""

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import time
import warnings
from contextlib import ExitStack, contextmanager
from pathlib import Path


INDEX_NAME = "model.safetensors.index.json"
RELEASE_PREFIXES = {"74b0686a3d28": "1017", "defec104573a": "1214"}
EXECUTION_MODE = "serial-singleton-v1"


def release_for_digest(digest):
    return RELEASE_PREFIXES.get(digest[:12], "unknown")


def canonical_name(name):
    # Match the text-backbone aliases in the official inference/convert.py.
    name = name.removeprefix("model.").replace("self_attn", "attn")
    if not name.startswith("vision."):
        name = name.replace("mlp", "ffn")
    return name.replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")


def read_json(stream, label):
    try:
        return json.load(stream)
    except (ValueError, RecursionError):
        raise ValueError(f"{label}: invalid JSON") from None


def load_json(path, label):
    with path.open("rb") as stream:
        return read_json(stream, label)


class Checkpoint:
    """Index-backed CPU tensors with lazy, layer-scoped safetensors mappings."""

    def __init__(self, directory):
        self.directory = Path(directory)
        with (self.directory / INDEX_NAME).open("rb") as index:
            self.index_sha256 = hashlib.file_digest(index, "sha256").hexdigest()
            index.seek(0)
            document = read_json(index, "checkpoint index")
        self.release = release_for_digest(self.index_sha256)
        weights = document.get("weight_map") if isinstance(document, dict) else None
        if not isinstance(weights, dict) or not weights:
            raise ValueError("checkpoint index: expected a nonempty weight_map")
        self._locations = {}
        self._layer = None
        for original, filename in weights.items():
            if (not isinstance(filename, str) or Path(filename).name != filename
                    or not filename.endswith(".safetensors")):
                raise ValueError("checkpoint index: expected a safetensors shard filename")
            name = canonical_name(original)
            if name in self._locations:
                raise ValueError("checkpoint index: duplicate canonical tensor name")
            self._locations[name] = (filename, original)

    def has(self, name):
        return name in self._locations

    @contextmanager
    def layer(self):
        with ExitStack() as stack:
            self._layer = (stack, {})
            try:
                yield
            finally:
                self._layer = None

    @contextmanager
    def _open(self, name):
        from safetensors import safe_open

        filename, original = self._locations[name]
        if self._layer is None:
            with safe_open(self.directory / filename, framework="pt", device="cpu") as shard:
                yield shard, original
        else:
            stack, shards = self._layer
            if filename not in shards:
                shards[filename] = stack.enter_context(
                    safe_open(self.directory / filename, framework="pt", device="cpu"))
            yield shards[filename], original

    def get(self, name):
        with self._open(name) as (shard, original):
            return shard.get_tensor(original)

    def rows(self, name, ids: list[int]):
        with self._open(name) as (shard, original):
            tensor = shard.get_slice(original)
            shape = tensor.get_shape()
            if not shape:
                raise ValueError("cannot select rows from a scalar tensor")
            if any(type(row) is not int or not 0 <= row < shape[0] for row in ids):
                raise IndexError("checkpoint row index out of bounds")
            if not ids:
                return tensor[:0]
            if all(row == ids[0] + offset for offset, row in enumerate(ids)):
                return tensor[ids[0]:ids[-1] + 1]

            destinations = {}
            for offset, row in enumerate(ids):
                destinations.setdefault(row, []).append(offset)
            unique = sorted(destinations)
            result = None
            start = 0
            while start < len(unique):
                stop = start + 1
                while stop < len(unique) and unique[stop] == unique[stop - 1] + 1:
                    stop += 1
                first = unique[start]
                block = tensor[first:unique[stop - 1] + 1]
                if result is None:
                    result = block.new_empty((len(ids), *shape[1:]))
                for offset in range(start, stop):
                    for position in destinations[unique[offset]]:
                        result[position].copy_(block[offset - start])
                start = stop
            return result


def validate_tokens(tokens, label, vocab_size=None):
    if not isinstance(tokens, list) or not tokens:
        raise ValueError(f"{label}: expected a nonempty token list")
    if any(type(token) is not int or token < 0 or
           (vocab_size is not None and token >= vocab_size) for token in tokens):
        raise ValueError(f"{label}: expected nonnegative integer token IDs within vocabulary")


@contextmanager
def private_output(path, mode="wb"):
    """Write a complete artifact at mode 0600, including when replacing a file."""
    encoding = "utf-8" if mode == "w" else None
    # Exclusive creation cannot reuse an input or output pathname.
    with tempfile.NamedTemporaryFile(dir=path.parent, mode=mode, encoding=encoding, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            os.fchmod(stream.fileno(), 0o600)
            yield stream
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def save_json(path, value):
    with private_output(path, mode="w") as output:
        json.dump(value, output, allow_nan=False, separators=(",", ":"))
        output.write("\n")


def validate_output_paths(outputs, *, inputs=(), checkpoint=None):
    """Reject output collisions using path and inode metadata, before opening artifacts."""
    def inode(path):
        try:
            info = path.stat()
        except FileNotFoundError:
            return None
        return info.st_dev, info.st_ino

    def reject(flag, other):
        raise ValueError(f"{flag} must not overlap {other}")

    input_paths = {source.resolve() for source in inputs if source is not None}
    input_files = {identity for source in input_paths if (identity := inode(source)) is not None}
    checkpoint_paths = () if checkpoint is None else (Path(os.path.abspath(checkpoint)), checkpoint.resolve())
    seen_paths, seen_files, destinations = set(), {}, {}
    for flag, output in outputs:
        if output is None:
            continue
        destination = output.parent.resolve() / output.name
        paths = {Path(os.path.abspath(output)), destination, output.resolve()}
        destinations[flag] = paths
        identity = inode(output)
        if paths & input_paths or identity in input_files:
            reject(flag, "an input file")
        if any(path.is_relative_to(root) for path in paths for root in checkpoint_paths):
            reject(flag, "the checkpoint directory")
        if paths & seen_paths or identity in seen_files:
            reject(flag, "another output file")
        seen_paths.update(paths)
        if identity is not None:
            seen_files[identity] = flag

    if checkpoint is None or not seen_paths:
        return

    # Existing outputs may alias checkpoint files from outside the tree.
    # Inspect entry metadata only; also account for symlinked subdirectories.
    def walk_error(error):
        if not isinstance(error, FileNotFoundError):
            raise error

    visited = set()
    for folder, dirs, filenames in os.walk(checkpoint, followlinks=True, onerror=walk_error):
        root = Path(folder).resolve()
        if root in visited:
            dirs.clear()
            continue
        visited.add(root)
        for flag, paths in destinations.items():
            if any(path.is_relative_to(root) for path in paths):
                reject(flag, "the checkpoint directory")
        if seen_files:
            for filename in filenames:
                if (identity := inode(root / filename)) in seen_files:
                    reject(seen_files[identity], "a checkpoint file")


def read_bitcmp(document, names, label, *, scores):
    entries = document.get("read") if isinstance(document, dict) else None
    if not isinstance(entries, dict):
        raise ValueError(f"{label}: expected a bitcmp read object")
    sequences = []
    for i, name in enumerate(names):
        entry = entries.get(name)
        if not isinstance(entry, dict):
            raise ValueError(f"{label}: missing read case {i}")
        row = {"name": name, "tokens": entry.get("ids")}
        if scores:
            values = entry.get("values")
            if not isinstance(values, list):
                raise ValueError(f"{label}: missing values for read case {i}")
            row["logprobs"] = [None, *values]
        sequences.append(row)
    return sequences


def score(args, *, reference_factory=None, mode=None):
    validate_output_paths((("--output", args.output), ("--hidden-output", args.hidden_output)),
                          inputs=(args.config, args.tokens, args.token_map), checkpoint=args.checkpoint)
    config = load_json(args.config, "inference config")
    if not isinstance(config, dict) or type(config.get("vocab_size")) is not int or config["vocab_size"] <= 0:
        raise ValueError("inference config: expected a positive integer vocab_size")
    tokens = load_json(args.tokens, "tokens")
    names = args.read_case
    if names and len(set(names)) != len(names):
        raise ValueError("--read-case names must be distinct")
    token_lists = [row["tokens"] for row in read_bitcmp(tokens, names, "tokens", scores=False)] if names else tokens
    if not isinstance(token_lists, list) or not token_lists:
        raise ValueError("tokens: expected a nonempty array of token lists")
    for number, tokens in enumerate(token_lists):
        validate_tokens(tokens, f"sequence {number}", config["vocab_size"])
    positions = tuple(args.position)
    if bool(positions) != (args.hidden_output is not None):
        raise ValueError("--hidden-output and at least one --position must be used together")
    hidden_sequence = None
    if args.hidden_case is not None:
        if not positions or args.hidden_case not in names:
            raise ValueError("--hidden-case needs an existing --read-case and hidden positions")
        hidden_sequence = names.index(args.hidden_case)
    if positions:
        if args.hidden_output.suffix != ".pt":
            raise ValueError("--hidden-output must use the .pt extension")
        shortest = min(map(len, token_lists)) if hidden_sequence is None else len(token_lists[hidden_sequence])
        if len(set(positions)) != len(positions) or min(positions) < 0 or max(positions) >= shortest:
            scope = "the hidden case" if hidden_sequence is not None else "every sequence"
            raise ValueError(f"--position must give unique 0-based indexes valid in {scope}")

    checkpoint = Checkpoint(args.checkpoint)
    rounding = not args.no_activation_rounding
    if mode is None:
        mode = "official" if rounding else "no-activation-rounding"
    print(f"checkpoint release={checkpoint.release} index_sha256={checkpoint.index_sha256} "
          f"mode={mode} execution_mode={EXECUTION_MODE}",
          file=sys.stderr, flush=True)
    if args.require_release and args.require_release != checkpoint.release:
        raise ValueError(f"checkpoint release does not match --require-release {args.require_release}")

    if reference_factory is None:
        from ds1214_reference_model import Reference
        reference_factory = Reference

    start = time.perf_counter()
    model = reference_factory(checkpoint, config, args.device, activation_rounding=rounding, token_map=args.token_map)
    sequences = model.score_many(token_lists, layers=args.layer_norms, positions=positions,
                                 hidden_sequence=hidden_sequence)
    elapsed = time.perf_counter() - start
    for number, sequence in enumerate(sequences):
        if names:
            sequence["name"] = names[number]
        print(f"sequence {number + 1}/{len(sequences)} complete (shared pass: {elapsed:.2f}s)",
              file=sys.stderr, flush=True)
    if positions:
        import torch

        hidden = []
        for sequence in sequences:
            tensor = sequence.pop("hidden", None)
            if tensor is None:
                hidden.append(None)
                continue
            tensor = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            # torch.save otherwise writes the entire backing storage of a view.
            if tensor.untyped_storage().nbytes() != tensor.numel() * tensor.element_size():
                tensor = tensor.clone()
            hidden.append(tensor)
        with private_output(args.hidden_output) as output:
            torch.save({"positions": list(positions), "sequences": hidden}, output)
    save_json(args.output, {
        "release": checkpoint.release,
        "checkpoint_index_sha256": checkpoint.index_sha256,
        "mode": mode,
        "execution_mode": EXECUTION_MODE,
        "activation_rounding": rounding,
        "sequences": sequences,
    })


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def score_rows(document, label, *, allow_missing_top5=False):
    sequences = document.get("sequences") if isinstance(document, dict) else None
    if not isinstance(sequences, list) or not sequences:
        raise ValueError(f"{label}: expected a nonempty sequences array")
    rows = []
    for number, sequence in enumerate(sequences):
        where = f"{label}, sequence {number}"
        if not isinstance(sequence, dict):
            raise ValueError(f"{where}: expected a sequence object")
        tokens = sequence.get("tokens")
        validate_tokens(tokens, where)
        logprobs, top5 = sequence.get("logprobs"), sequence.get("top5")
        has_top5 = "top5" in sequence or not allow_missing_top5
        required = (logprobs, top5) if has_top5 else (logprobs,)
        if any(not isinstance(values, list) or len(values) != len(tokens) for values in required):
            raise ValueError(f"{where}: logprobs and any supplied top5 must align with tokens")
        if logprobs[0] is not None or (has_top5 and top5[0] is not None):
            raise ValueError(f"{where}, position 0: first token must be unscored (null)")
        best_ids = [None]
        for position in range(1, len(tokens)):
            if not finite_number(logprobs[position]):
                raise ValueError(f"{where}, position {position}: expected a finite logprob")
            if not has_top5:
                best_ids.append(None)
                continue
            result = top5[position]
            if not isinstance(result, list) or not 1 <= len(result) <= 5:
                raise ValueError(f"{where}, position {position}: expected one to five ranked candidates")
            seen = set()
            previous = math.inf
            for candidate in result:
                token = candidate.get("token_id") if isinstance(candidate, dict) else None
                prob = candidate.get("logprob") if isinstance(candidate, dict) else None
                if (type(token) is not int or token < 0 or token in seen or
                        not finite_number(prob) or prob > previous):
                    raise ValueError(f"{where}, position {position}: invalid ranked candidate")
                seen.add(token)
                previous = prob
            best_ids.append(result[0]["token_id"])
        rows.append((tokens, logprobs, best_ids))
    return rows


def error_metrics(signed):
    if not signed:
        return {"scored_positions": 0, "sum_abs_delta": None, "mean_abs_delta": None,
                "median_abs_delta": None, "signed_mean_delta": None, "share_above_0_1_nat": None,
                "share_above_1_nat": None}
    absolute = list(map(abs, signed))
    total = math.fsum(absolute)
    n = len(absolute)
    return {"scored_positions": n, "sum_abs_delta": total, "mean_abs_delta": total / n,
            "median_abs_delta": statistics.median(absolute), "signed_mean_delta": math.fsum(signed) / n,
            "share_above_0_1_nat": sum(d > 0.1 for d in absolute) / n,
            "share_above_1_nat": sum(d > 1 for d in absolute) / n}


def nearest(totals):
    finite = [total for total in totals if total is not None]
    return [i for i, total in enumerate(totals, 1) if total == min(finite)] if finite else []


def warn_execution_modes(reference, candidate, label):
    """Only model-reference artifacts carry an execution mode, not engine outputs."""
    if not isinstance(candidate, dict) or not (
            "checkpoint_index_sha256" in candidate or "execution_mode" in candidate):
        return
    ref_mode = reference.get("execution_mode", "unmarked (possibly joined)")
    candidate_mode = candidate.get("execution_mode", "unmarked (possibly joined)")
    if ref_mode != candidate_mode:
        warnings.warn(f"{label}: different reference execution modes ({ref_mode} vs {candidate_mode}); "
                      "shape-dependent scores may not be comparable", stacklevel=2)


def compare_scores(reference, engines):
    if not 1 <= len(engines) <= 3:
        raise ValueError("compare expects one to three engine files")
    ref = score_rows(reference, "reference")
    names = [row.get("name") for row in reference["sequences"]]
    outputs, labels = [], []
    for i, document in enumerate(engines, 1):
        label = f"engine {i}"
        warn_execution_modes(reference, document, label)
        labels.append(document.get("label") if isinstance(document, dict) else None)
        if isinstance(document, dict) and "read" in document:
            if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
                raise ValueError(f"{label}: bitcmp comparison requires distinct read case names in reference")
            document = {"sequences": read_bitcmp(document, names, label, scores=True)}
        outputs.append(score_rows(document, label, allow_missing_top5=True))
    for i, output in enumerate(outputs, 1):
        if len(output) != len(ref):
            raise ValueError(f"engine {i}: sequence count does not match reference")
        for number, (expected, actual) in enumerate(zip(ref, output)):
            if len(actual[0]) != len(expected[0]):
                raise ValueError(f"engine {i}, sequence {number}: token count does not match reference")
            for position, (ref_id, actual_id) in enumerate(zip(expected[0], actual[0])):
                if actual_id != ref_id:
                    raise ValueError(f"engine {i}, sequence {number}, position {position}: token ID mismatch")

    positions, cases = [], []
    signed_all = [[] for _ in outputs]
    different_best = [0] * len(outputs)
    known_best = [0] * len(outputs)
    for number, (tokens, logprobs, best_ids) in enumerate(ref):
        signed_case = [[] for _ in outputs]
        for position in range(1, len(tokens)):
            distances = []
            for i, output in enumerate(outputs):
                _, engine_logprobs, engine_best = output[number]
                signed = float(engine_logprobs[position]) - float(logprobs[position])
                if not math.isfinite(signed):
                    raise ValueError(f"engine {i + 1}, sequence {number}, position {position}: nonfinite delta")
                distances.append(abs(signed))
                signed_case[i].append(signed)
                if engine_best[position] is not None:
                    known_best[i] += 1
                    different_best[i] += best_ids[position] != engine_best[position]
            positions.append({"sequence": number, "position": position, "nearest": nearest(distances)})
        summaries = []
        for i, signed in enumerate(signed_case):
            signed_all[i].extend(signed)
            largest = sorted(enumerate(signed, 1), key=lambda row: -abs(row[1]))[:3]
            summaries.append({"engine": i + 1, **error_metrics(signed),
                              "largest_deltas": [{"position": p, "engine_minus_reference": d} for p, d in largest]})
        cases.append({"sequence": number, "name": names[number], "token_count": len(tokens),
                      "nearest_by_sum_abs_delta": nearest([m["sum_abs_delta"] for m in summaries]),
                      "engines": summaries})
    summaries = [
        {"engine": i + 1, "label": labels[i], **error_metrics(signed),
         "best_token_comparable_positions": known_best[i],
         "share_best_token_disagreement": different_best[i] / known_best[i] if known_best[i] else None}
        for i, signed in enumerate(signed_all)]
    return {"engines": summaries, "cases": cases, "positions": positions,
            "nearest_by_sum_abs_delta": nearest([m["sum_abs_delta"] for m in summaries])}


def compare(args):
    if len(args.engines) > 3:
        raise ValueError("compare expects one to three engine files")
    validate_output_paths((("--output", args.output),), inputs=(args.reference, *args.engines))
    reference = load_json(args.reference, "reference")
    engines = [load_json(path, f"engine {i}") for i, path in enumerate(args.engines, 1)]
    result = compare_scores(reference, engines)
    if args.output is None:
        json.dump(result, sys.stdout, allow_nan=False, indent=2)
        print()
    else:
        save_json(args.output, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scoring = commands.add_parser("score", help="score token sequences from original weights")
    scoring.add_argument("--checkpoint", required=True, type=Path)
    scoring.add_argument("--require-release", choices=("1017", "1214"),
                         help="fail before reading weights if the checkpoint index is from another release")
    scoring.add_argument("--config", required=True, type=Path, help="official inference config JSON")
    scoring.add_argument("--tokens", required=True, type=Path, help="JSON token ID arrays, or a bitcmp artifact")
    scoring.add_argument("--read-case", action="append", default=[], help="take this named bitcmp read entry; repeatable")
    scoring.add_argument("--output", required=True, type=Path)
    scoring.add_argument("--device", default="cuda")
    scoring.add_argument("--token-map", type=Path, help="override tokenizer-derived Engram IDs with a sidecar")
    scoring.add_argument("--no-activation-rounding", action="store_true",
                         help="skip FP8/FP4 activation rounding; keep weights and BF16 casts unchanged")
    scoring.add_argument("--layer-norms", action="store_true", help="save per-token L2 norms after each layer")
    scoring.add_argument("--hidden-output", type=Path,
                         help="save BF16 [layer, position, lane, feature] tensors per sequence in a .pt file")
    scoring.add_argument("--position", type=int, action="append", default=[],
                         help="0-based hidden-state position, valid in the selected sequences; repeatable")
    scoring.add_argument("--hidden-case", help="limit hidden-state capture to this named bitcmp read case")
    scoring.set_defaults(run=score)

    comparison = commands.add_parser(
        "compare", help="compare one to three engine score files",
        description=("Compare aligned JSON score files, each with a sequences array. Each sequence "
                     "contains tokens (submitted IDs), logprobs, and optionally top5 for engines. "
                     "Position 0 is null; later rows predict the given token from its preceding prefix. "
                     "If an engine emits only prompt logprobs, omit top5; best-token disagreement "
                     "is reported only over positions with candidates. Bitcmp files use the case names from "
                     "the reference, regardless of record order. Signed deltas are engine minus reference."))
    comparison.add_argument("reference", type=Path)
    comparison.add_argument("engines", type=Path, nargs="+", help="score or bitcmp JSON, numbered in argument order")
    comparison.add_argument("--output", type=Path, help="write private comparison JSON instead of stdout")
    comparison.set_defaults(run=compare)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
