#!/usr/bin/env python3
"""Export DS1214 compressed token map (`engram_token_map.json`) from `tokenizer.json`.

Matches official `engram.py:build_compressed_token_map` bit-for-bit so Fuego's Rust
EngramHashState computes identical n-gram row IDs with zero Python runtime dependency.
"""
import argparse
import json
import os


def build_token_map(tokenizer_json, text_config):
    from tokenizers import Regex, Tokenizer, normalizers

    backend = Tokenizer.from_str(tokenizer_json.decode("utf-8"))
    vocab_len = backend.get_vocab_size(with_added_tokens=True)
    expected_vocab = text_config["vocab_size"]
    if vocab_len != expected_vocab:
        raise ValueError(f"tokenizer vocabulary mismatch: got {vocab_len}, expected {expected_vocab}")
    pad_raw = text_config.get("engram_pad_token_id", 2)
    if not 0 <= pad_raw < vocab_len:
        raise ValueError(f"Engram pad token {pad_raw} is outside tokenizer vocabulary ({vocab_len})")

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
            if not text and backend.id_to_token(tid) is None:
                raise ValueError(f"tokenizer vocabulary is missing token ID {tid}")
            norm = normalizer.normalize_str(text)
            key = norm if norm else text
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[tid] = nid

    comp_vocab = len(key_to_new)
    expected = text_config["engram_compressed_vocab_size"]
    if comp_vocab != expected:
        raise ValueError(f"compressed vocabulary mismatch: got {comp_vocab}, expected {expected}")
    return {"compressed_vocab_size": comp_vocab, "pad_id": lookup[pad_raw], "token_map": lookup}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(os.path.join(args.model_dir, "config.json")) as f:
        cfg = json.load(f)["text_config"]
    with open(os.path.join(args.model_dir, "tokenizer.json"), "rb") as f:
        token_map = build_token_map(f.read(), cfg)
    out_path = args.out or os.path.join(args.model_dir, "engram_token_map.json")
    with open(out_path, "w") as f:
        json.dump(token_map, f)
    print(f"Wrote {out_path}: vocab_len={len(token_map['token_map'])}, "
          f"compressed_vocab_size={token_map['compressed_vocab_size']}, pad_id={token_map['pad_id']}")


if __name__ == "__main__":
    main()
