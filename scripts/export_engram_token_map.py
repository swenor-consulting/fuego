#!/usr/bin/env python3
"""Export DS1214 compressed token map (`engram_token_map.json`) from `tokenizer.json`.

Matches official `engram.py:build_compressed_token_map` bit-for-bit so Fuego's Rust
EngramHashState computes identical n-gram row IDs with zero Python runtime dependency.
"""
import argparse
import json
import os
from tokenizers import Regex, Tokenizer, normalizers


def build_token_map(tok_path):
    backend = Tokenizer.from_file(str(tok_path))
    vocab_len = backend.get_vocab_size(with_added_tokens=True)

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    key_to_new = {}
    lookup = [0] * vocab_len
    for tid in range(vocab_len):
        text = backend.decode([tid], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(tid)
        else:
            norm = normalizer.normalize_str(text)
            key = norm if norm else text
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[tid] = nid

    return lookup, len(key_to_new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tok_path = os.path.join(args.model_dir, "tokenizer.json")
    cfg_path = os.path.join(args.model_dir, "config.json")
    with open(cfg_path) as f:
        tc = json.load(f)["text_config"]

    lookup, comp_vocab = build_token_map(tok_path)
    expected = tc.get("engram_compressed_vocab_size", 0)
    if expected:
        assert comp_vocab == expected, f"compressed vocab mismatch: got {comp_vocab}, expected {expected}"
    pad_raw = tc.get("engram_pad_token_id", 2)
    pad_id = lookup[pad_raw]

    out_path = args.out or os.path.join(args.model_dir, "engram_token_map.json")
    with open(out_path, "w") as f:
        json.dump({"compressed_vocab_size": comp_vocab, "pad_id": pad_id, "token_map": lookup}, f)
    print(f"Wrote {out_path}: vocab_len={len(lookup)}, compressed_vocab_size={comp_vocab}, pad_id={pad_id}")


if __name__ == "__main__":
    main()
