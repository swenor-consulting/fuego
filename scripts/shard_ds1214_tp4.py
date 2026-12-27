#!/usr/bin/env python3
"""Pre-shard DeepSeek-V4.1-Flash (DS1214) official checkpoint into fast TP4/TP8 Fuego safetensors packs.

Slices the text backbone and DSpark weights for each rank and packs routed experts into six
tensors per layer. Engram projections stay full-width for the loader to slice; the lookup
tables are visible only to the elected rank. --repair-engram adds Engram to existing packs
without re-sharding their backbone.
"""
import argparse
from contextlib import contextmanager, ExitStack, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import time

import numpy as np

from export_engram_token_map import build_token_map


INDEX = "model.safetensors.index.json"
CHECKPOINT = "fuego_checkpoint"
UNTAGGED = "fuego_untagged"
RELEASES = Path(__file__).resolve().parents[1] / "crates/model/deepseek_releases.json"
TOKEN_MAP = "engram_token_map.json"
BASE_KEYS = ("embed.weight", "norm.weight", "head.weight")
ENGRAM_SMALL = ("q_weight", "k_weight", "wkv.weight", "wkv.scale")
ENGRAM_TABLE = ("embed.weight", "embed.scale")
TABLE_FILE_PREFIX = "engram-table-"
SMALL_FILE = "engram-small.safetensors"
LAYER_KEY = re.compile(r"((?:layers|mtp)\.(?:0|[1-9][0-9]*))\.(.+)")
ROUTED_EXPERT = re.compile(r"\.ffn\.experts\.[0-9]+\.")
VISION_GLOBAL = re.compile(
    r"(?:vision\.patch_embed\.proj\.(?:weight|bias)|vision\.norm\.weight|"
    r"aligner\.w[12]\.(?:weight|bias)|image_(?:start|end|newline)|"
    r"vision\.blocks\.(?:[0-9]|[12][0-9]|3[01])\."
    r"(?:norm[12]\.weight|attn\.(?:wqkv|wo)\.(?:weight|bias)|mlp\.w[12]\.weight))"
)


def read_json(path):
    with path.open() as f:
        return json.load(f)


def read_safetensors_header(path, *, include_metadata=False):
    # Don't read into the first tensor as a side effect of buffered header reads.
    with open(path, "rb", buffering=0) as f:
        length = f.read(8)
        if len(length) != 8:
            raise ValueError(f"{path}: incomplete safetensors header")
        hlen = struct.unpack("<Q", length)[0]
        if hlen > min(100_000_000, path.stat().st_size - 8):
            raise ValueError(f"{path}: invalid safetensors header length {hlen}")
        hdr = json.loads(f.read(hlen))
    metadata = hdr.pop("__metadata__", {})
    if include_metadata:
        return 8 + hlen, hdr, metadata
    return 8 + hlen, hdr


def source_commit(directory, index_bytes, digest):
    index = directory / INDEX
    if (re.fullmatch(r"[a-f0-9]{40}", directory.name) and directory.parent.name == "snapshots"
            and directory.parent.parent.name.startswith("models--") and index.is_symlink()
            and index.resolve().parent == directory.parent.parent.resolve() / "blobs"):
        return directory.name
    metadata = directory / ".cache/huggingface/download" / f"{INDEX}.metadata"
    if metadata.is_file():
        lines = metadata.read_text().splitlines()
        if len(lines) >= 2 and re.fullmatch(r"[a-f0-9]{40}", lines[0]):
            etag = lines[1]
            if etag == digest or etag == hashlib.sha1(
                f"blob {len(index_bytes)}\0".encode() + index_bytes
            ).hexdigest():
                return lines[0]
    return None


def file_sample(path):
    """Fingerprint unchanged files, without reading a multi-GB table or shard."""
    with path.open("rb", buffering=0) as f:
        size = os.fstat(f.fileno()).st_size
        last = max(0, size - 4096)
        digest = hashlib.sha256(struct.pack("<Q", size))
        length = min(size, 4096)
        for offset in (0, last // 2, last):
            f.seek(offset)
            data = f.read(length)
            if len(data) != length:
                raise ValueError(f"{path}: short read sampling file")
            digest.update(data)
        return digest.hexdigest()


def match_checkpoint(first, second, component):
    if first is None or second is None:
        return
    if (first["index_sha256"] != second["index_sha256"]
            or (first.get("commit") and second.get("commit") and first["commit"] != second["commit"])):
        raise ValueError(f"{component}: DeepSeek checkpoint mismatch: {first} vs {second}")


def tag(checkpoint):
    return {} if checkpoint is None else {CHECKPOINT: checkpoint}


class Source:
    """Resolve individual tensors through the official index, not by file layout."""

    def __init__(self, directory, stack, *, packed_index=None):
        self.directory = directory.absolute()
        if packed_index is None:
            index_bytes = (directory / INDEX).read_bytes()
            self.weight_map = json.loads(index_bytes)["weight_map"]
            digest = hashlib.sha256(index_bytes).hexdigest()
            self.checkpoint = {"index_sha256": digest}
            if release := read_json(RELEASES).get(digest):
                self.checkpoint["release"] = release["release"]
            if commit := source_commit(self.directory, index_bytes, digest):
                self.checkpoint["commit"] = commit
        else:
            self.weight_map = packed_index["weight_map"]
        self.stack = stack
        self.headers = {}
        self.files = {}

    def header(self, filename):
        if filename not in self.headers:
            self.headers[filename] = read_safetensors_header(self.directory / filename)
        return self.headers[filename]

    def locate(self, name):
        filename = self.weight_map[name]
        base, header = self.header(filename)
        if name not in header:
            raise ValueError(f"{name} is indexed in {filename} but missing from its header")
        return filename, base, header[name]

    def read(self, name):
        filename, base, meta = self.locate(name)
        if filename not in self.files:
            self.files[filename] = self.stack.enter_context(
                (self.directory / filename).open("rb", buffering=0)
            )
        f = self.files[filename]
        start, end = meta["data_offsets"]
        f.seek(base + start)
        raw = f.read(end - start)
        if len(raw) != end - start:
            raise ValueError(f"short read for {name} in {filename}")
        return meta["dtype"], meta["shape"], raw


def write_safetensors(path, tensors, checkpoint=None):
    """tensors: dict[name -> (dtype_str, shape_list, bytes_or_bytearray)]"""
    header = {} if checkpoint is None else {"__metadata__": {CHECKPOINT: json.dumps(checkpoint)}}
    offset = 0
    ordered = sorted(tensors.items())
    for name, (dtype, shape, raw) in ordered:
        n = len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + n]}
        offset += n
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hbytes) % 8)) % 8
    hbytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for _, (_, _, raw) in ordered:
            f.write(raw)


def slice_rows_bytes(raw, row_bytes, r0, nr):
    return raw[r0 * row_bytes : (r0 + nr) * row_bytes]


def slice_cols_bytes(raw, rows, full_row_bytes, c0, nc):
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, full_row_bytes)
    return np.ascontiguousarray(arr[:, c0 : c0 + nc]).tobytes()


def dtype_itemsize(dt):
    return {"F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "U8": 1}[dt]


def shard_layer(source, names, prefix, n_experts, cfg, tp_size, out_dirs, weight_maps, shard_fname):
    remaining = set(names)

    def load(name):
        remaining.remove(name)
        return source.read(name)

    per_rank = [{} for _ in range(tp_size)]
    H = cfg["hidden_size"]
    inter_full = cfg["moe_intermediate_size"]
    inter_local = inter_full // tp_size
    n_q_local = cfg["num_attention_heads"] // tp_size
    n_og_local = cfg["o_groups"] // tp_size
    n_idx_local = cfg["index_n_heads"] // tp_size
    head_dim = cfg["head_dim"]
    o_lora = cfg["o_lora_rank"]
    idx_dim = cfg["index_head_dim"]

    def put_row_shard(name, rows_per_rank):
        if name not in remaining:
            return
        dt, sh, raw = load(name)
        if sh[0] != rows_per_rank * tp_size:
            raise ValueError(f"{name}: {sh[0]} rows do not match {rows_per_rank} per rank")
        row_b = len(raw) // sh[0]
        for r in range(tp_size):
            new_sh = [rows_per_rank] + sh[1:]
            per_rank[r][name] = (dt, new_sh, slice_rows_bytes(raw, row_b, r * rows_per_rank, rows_per_rank))

    def put_col_shard(name, cols_per_rank):
        if name not in remaining:
            return
        dt, sh, raw = load(name)
        if sh[1] != cols_per_rank * tp_size:
            raise ValueError(f"{name}: {sh[1]} columns do not match {cols_per_rank} per rank")
        es = dtype_itemsize(dt)
        full_rb = sh[1] * es
        c_rb = cols_per_rank * es
        for r in range(tp_size):
            per_rank[r][name] = (dt, [sh[0], cols_per_rank], slice_cols_bytes(raw, sh[0], full_rb, r * c_rb, c_rb))

    # Row/column-sharded attention, optional indexer and optional Markov head.
    put_row_shard(f"{prefix}.attn.attn_sink", n_q_local)
    put_row_shard(f"{prefix}.attn.wq_b.weight", n_q_local * head_dim)
    put_row_shard(f"{prefix}.attn.wq_b.scale", (n_q_local * head_dim) // 32)
    put_row_shard(f"{prefix}.attn.wo_a.weight", n_og_local * o_lora)
    put_row_shard(f"{prefix}.attn.wo_a.scale", (n_og_local * o_lora) // 32)
    put_col_shard(f"{prefix}.attn.wo_b.weight", n_og_local * o_lora)
    put_col_shard(f"{prefix}.attn.wo_b.scale", (n_og_local * o_lora) // 32)
    put_row_shard(f"{prefix}.attn.indexer.wq_b.weight", n_idx_local * idx_dim)
    put_row_shard(f"{prefix}.attn.indexer.wq_b.scale", (n_idx_local * idx_dim) // 32)
    put_row_shard(f"{prefix}.attn.indexer.weights_proj.weight", n_idx_local)
    put_row_shard(f"{prefix}.markov_head.head.weight", cfg["vocab_size"] // tp_size)

    # Shared experts (row-shard w1/w3, col-shard w2).
    put_row_shard(f"{prefix}.ffn.shared_experts.w1.weight", inter_local)
    put_row_shard(f"{prefix}.ffn.shared_experts.w1.scale", inter_local // 32)
    put_row_shard(f"{prefix}.ffn.shared_experts.w3.weight", inter_local)
    put_row_shard(f"{prefix}.ffn.shared_experts.w3.scale", inter_local // 32)
    put_col_shard(f"{prefix}.ffn.shared_experts.w2.weight", inter_local)
    put_col_shard(f"{prefix}.ffn.shared_experts.w2.scale", inter_local // 32)

    # Pack routed experts into six contiguous tensors per rank.
    w1_p = [bytearray(n_experts * inter_local * (H // 2)) for _ in range(tp_size)]
    s1_p = [bytearray(n_experts * inter_local * (H // 32)) for _ in range(tp_size)]
    w3_p = [bytearray(n_experts * inter_local * (H // 2)) for _ in range(tp_size)]
    s3_p = [bytearray(n_experts * inter_local * (H // 32)) for _ in range(tp_size)]
    w2_p = [bytearray(n_experts * H * (inter_local // 2)) for _ in range(tp_size)]
    s2_p = [bytearray(n_experts * H * (inter_local // 32)) for _ in range(tp_size)]

    w1_es, s1_es = inter_local * (H // 2), inter_local * (H // 32)
    w2_es, s2_es = H * (inter_local // 2), H * (inter_local // 32)
    for e in range(n_experts):
        ep = f"{prefix}.ffn.experts.{e}"
        _, _, bw1 = load(f"{ep}.w1.weight")
        _, _, bs1 = load(f"{ep}.w1.scale")
        _, _, bw3 = load(f"{ep}.w3.weight")
        _, _, bs3 = load(f"{ep}.w3.scale")
        _, _, bw2 = load(f"{ep}.w2.weight")
        _, _, bs2 = load(f"{ep}.w2.scale")
        for r in range(tp_size):
            w1_p[r][e * w1_es : (e + 1) * w1_es] = bw1[r * w1_es : (r + 1) * w1_es]
            s1_p[r][e * s1_es : (e + 1) * s1_es] = bs1[r * s1_es : (r + 1) * s1_es]
            w3_p[r][e * w1_es : (e + 1) * w1_es] = bw3[r * w1_es : (r + 1) * w1_es]
            s3_p[r][e * s1_es : (e + 1) * s1_es] = bs3[r * s1_es : (r + 1) * s1_es]
            w2_p[r][e * w2_es : (e + 1) * w2_es] = slice_cols_bytes(bw2, H, inter_full // 2, r * (inter_local // 2), inter_local // 2)
            s2_p[r][e * s2_es : (e + 1) * s2_es] = slice_cols_bytes(bs2, H, inter_full // 32, r * (inter_local // 32), inter_local // 32)

    # All other indexed text-layer tensors are replicated, except unsupported expert layouts.
    for k in sorted(remaining):
        if ".experts." not in k and ".shared_experts." not in k and ".experts_packed." not in k:
            tensor = load(k)
            for dst in per_rank:
                dst[k] = tensor
    if remaining:
        raise ValueError(f"unexpected omissions in {prefix}: {', '.join(sorted(remaining))}")

    pp = f"{prefix}.ffn.experts_packed"
    for r in range(tp_size):
        per_rank[r][f"{pp}.w1.weight"] = ("I8", [n_experts, inter_local, H // 2], w1_p[r])
        per_rank[r][f"{pp}.w1.scale"] = ("F8_E8M0", [n_experts, inter_local, H // 32], s1_p[r])
        per_rank[r][f"{pp}.w3.weight"] = ("I8", [n_experts, inter_local, H // 2], w3_p[r])
        per_rank[r][f"{pp}.w3.scale"] = ("F8_E8M0", [n_experts, inter_local, H // 32], s3_p[r])
        per_rank[r][f"{pp}.w2.weight"] = ("I8", [n_experts, H, inter_local // 2], w2_p[r])
        per_rank[r][f"{pp}.w2.scale"] = ("F8_E8M0", [n_experts, H, inter_local // 32], s2_p[r])
        write_safetensors(out_dirs[r] / shard_fname, per_rank[r], source.checkpoint)
        weight_maps[r].update(dict.fromkeys(per_rank[r], shard_fname))


def engram_names(cfg, source):
    layers = cfg.get("engram_layer_ids", [])
    if not layers or len(set(layers)) != len(layers) or any(not 0 <= lid < cfg["num_hidden_layers"] for lid in layers):
        raise ValueError("invalid engram_layer_ids")
    names = {
        f"layers.{lid}.engram.{suffix}"
        for lid in layers
        for suffix in ENGRAM_SMALL + ENGRAM_TABLE
    }
    missing = names - source.weight_map.keys()
    if missing:
        raise ValueError(f"missing Engram tensors from official index: {', '.join(sorted(missing))}")
    return names


def engram_specs(cfg, active_layers, *, include_tables):
    specs = {}
    if not active_layers:
        return specs
    hidden = cfg["hidden_size"]
    hc = cfg.get("hc_mult", 4)
    head = cfg["engram_head_dim"]
    rows = (hc + 1) * hidden
    cols = (cfg["engram_max_ngram_size"] - 1) * cfg["engram_n_heads"] * head
    layer_ids = cfg["engram_layer_ids"]
    table_rows = cfg["engram_num_embeddings"]
    if len(table_rows) != len(layer_ids):
        raise ValueError("engram_num_embeddings must have one row count per Engram layer")
    for lid, num_rows in zip(layer_ids, table_rows):
        if lid not in active_layers:
            continue
        specs.update({
            f"layers.{lid}.engram.{suffix}": (dtype, shape)
            for suffix, dtype, shape in (
                ("q_weight", "BF16", [hc, hidden]),
                ("k_weight", "BF16", [hc, hidden]),
                ("wkv.weight", "F8_E4M3", [rows, cols]),
                ("wkv.scale", "F8_E8M0", [rows // 32, cols // 32]),
            )
        })
        if include_tables:
            specs[f"layers.{lid}.engram.embed.weight"] = ("F8_E4M3", [num_rows, head])
            specs[f"layers.{lid}.engram.embed.scale"] = ("F8_E8M0", [num_rows, head // 32])
    return specs


def validate_tensor(name, meta, spec, payload_size):
    dtype, shape = spec
    start, end = meta["data_offsets"]
    size = shape[0] * shape[1] * dtype_itemsize(dtype)
    if (meta["dtype"], meta["shape"]) != (dtype, shape) or end - start != size:
        raise ValueError(f"{name}: expected {dtype} {shape} ({size} bytes), got {meta}")
    if not 0 <= start <= end <= payload_size:
        raise ValueError(f"{name}: invalid offsets or truncated payload")
    return start, end


def engram_plan(cfg, source, active_layers):
    """Validate metadata, and keep whole files only when they're dedicated to Engram."""
    tensors = {}
    for lid in active_layers:
        prefix = f"layers.{lid}.engram"
        weight_file, scale_file = (source.weight_map[f"{prefix}.{suffix}"] for suffix in ENGRAM_TABLE)
        if weight_file != scale_file:
            raise ValueError(f"{prefix}: embed.weight and embed.scale must share a source file")
    for name, spec in engram_specs(cfg, active_layers, include_tables=True).items():
        filename, base, meta = source.locate(name)
        validate_tensor(name, meta, spec, (source.directory / filename).stat().st_size - base)
        tensors[name] = filename

    tables = {name for name in tensors if ".engram.embed." in name}
    source_table_files = sorted({tensors[name] for name in tables})
    table_files = {filename: TABLE_FILE_PREFIX + Path(filename).name for filename in source_table_files}
    if len(set(table_files.values())) != len(table_files):
        raise ValueError("Engram table files have conflicting basenames")
    for filename in source_table_files:
        _, header = source.header(filename)
        if any(tensors.get(name) != filename for name in header):
            raise ValueError(f"{filename} is not a dedicated Engram file for the selected layers")
    return tensors, tables, table_files


@contextmanager
def atomic_output(path):
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".fuego-pack-") as tmp:
        pending = Path(tmp) / path.name
        yield pending
        pending.replace(path)


def write_json(path, data):
    with atomic_output(path) as pending, pending.open("w") as f:
        json.dump(data, f)


def engram_only_shard(path):
    _, header = read_safetensors_header(path)
    return bool(header) and all(".engram." in name for name in header)


def check_engram_destination(path):
    if path.is_file() and not engram_only_shard(path):
        raise ValueError(f"refusing to overwrite non-Engram shard {path}")
    return path


def table_current(src, dest, copy):
    if copy and dest.is_file() and not dest.is_symlink():
        old, new = dest.stat(), src.stat()
        if (old.st_size, old.st_mtime_ns) == (new.st_size, new.st_mtime_ns):
            return True  # A previous copy2 of this source is already in place.
    return not copy and dest.is_symlink() and dest.readlink() == src


def is_managed_file(filename):
    return filename == SMALL_FILE or (
        filename == Path(filename).name
        and filename.startswith(TABLE_FILE_PREFIX)
        and filename.endswith(".safetensors")
    )


def remove_stale_engram(directory, filenames, retain_tables=()):
    for filename in sorted(retain_tables):
        path = directory / filename
        if path.is_symlink() or path.is_file():
            print(f"[shard] kept {path}; remove it only after all ranks start with the new Engram owner")
    for filename in filenames - set(retain_tables):
        path = directory / filename
        if path.is_symlink() or (path.is_file() and engram_only_shard(path)):
            path.unlink()


def managed_engram_files(weight_map):
    return {filename for name, filename in weight_map.items()
            if ".engram." in name and is_managed_file(filename)} - {
        filename for name, filename in weight_map.items() if ".engram." not in name
    }


def stage_output(path, temporary_dir, queue):
    pending = temporary_dir / path.name
    backup = temporary_dir / (path.name + ".previous")
    if path.is_symlink():
        backup.symlink_to(path.readlink())
    elif path.exists():
        # Keep the original inode without duplicating multi-GB tables.
        os.link(path, backup)
    else:
        backup = None
    queue.append((pending, path, backup))
    return pending


def publish_outputs(files):
    with ExitStack() as rollback:
        for pending, path, backup in files:
            pending.replace(path)
            if backup is None:
                rollback.callback(path.unlink, missing_ok=True)
            else:
                rollback.callback(backup.replace, path)
        rollback.pop_all()


def install_engram(source, plan, token_map, out_dirs, indices, old_files, owner, copy,
                   config_updates=None, retain_tables=None):
    tensors, tables, table_files = plan
    config_updates = config_updates or {}
    retain_tables = retain_tables or {}
    small = {}
    keep = {}
    order = sorted(out_dirs, key=lambda rank: rank != owner)
    table_samples = {dest: file_sample(source.directory / original) for original, dest in table_files.items()}

    # Refuse collisions in every rank before copying tables or updating metadata.
    for rank in order:
        directory = out_dirs[rank]
        index = indices[rank]
        wm = index["weight_map"]
        meta = index.setdefault("metadata", {})
        backbone_files = set(wm.values())
        samples = {name: sample for name, sample in meta.get(UNTAGGED, {}).items() if name in backbone_files}
        if rank == owner:
            samples.update(table_samples)
        if samples:
            meta[UNTAGGED] = samples
        else:
            meta.pop(UNTAGGED, None)
        extracted = {
            name for name, filename in tensors.items()
            if name not in tables and (rank != owner or filename not in table_files)
        }
        keep[rank] = set()
        if rank == owner:
            for dest in table_files.values():
                check_engram_destination(directory / dest)
            wm.update((name, table_files[file]) for name, file in tensors.items() if file in table_files)
            keep[rank].update(table_files.values())
        if extracted:
            check_engram_destination(directory / SMALL_FILE)
            wm.update(dict.fromkeys(extracted, SMALL_FILE))
            keep[rank].add(SMALL_FILE)
            small[rank] = extracted

    with ExitStack() as staging:
        payloads, metadata = [], []
        extracted = {name: source.read(name) for name in set().union(*small.values())}
        for rank in order:
            directory = out_dirs[rank]
            tmp = Path(staging.enter_context(tempfile.TemporaryDirectory(
                dir=directory, prefix=".fuego-pack-",
            )))
            if rank == owner:
                for original, filename in table_files.items():
                    src, dest = source.directory / original, directory / filename
                    if (not table_current(src, dest, copy)
                            or (copy and file_sample(dest) != table_samples[filename])):
                        pending = stage_output(dest, tmp, payloads)
                        if copy:
                            shutil.copy2(src, pending)
                        else:
                            pending.symlink_to(src)
            if rank in small:
                pending = stage_output(directory / SMALL_FILE, tmp, payloads)
                write_safetensors(pending, {name: extracted[name] for name in small[rank]}, source.checkpoint)

            config_path = directory / "config.json"
            if config_path in config_updates:
                stage_output(config_path, tmp, metadata).write_text(json.dumps(config_updates[config_path]))
            if token_map is not None:
                stage_output(directory / TOKEN_MAP, tmp, metadata).write_text(json.dumps(token_map | tag(source.checkpoint)))
            stage_output(directory / INDEX, tmp, metadata).write_text(json.dumps(indices[rank]))

        publish_outputs(payloads + metadata)

    # The old owner keeps its files until all new payloads and indexes are committed.
    for rank in order:
        remove_stale_engram(out_dirs[rank], old_files[rank] - keep[rank], retain_tables.get(rank, ()))
        if tensors:
            print(f"[shard] r{rank}: wrote Engram index ({'table owner' if rank == owner else 'no tables'})", flush=True)


def layer_plan(cfg, source, selected, all_layers, engram):
    n_layers = cfg["num_hidden_layers"]
    n_mtp = cfg.get("num_nextn_predict_layers", 0)
    prefixes = [f"layers.{lid}" for lid in range(n_layers)] + [f"mtp.{mid}" for mid in range(n_mtp)]
    valid = set(prefixes)
    included = {f"layers.{lid}" for lid in selected}
    if all_layers:
        included.update(f"mtp.{mid}" for mid in range(n_mtp))
    names_by_layer = {prefix: [] for prefix in prefixes if prefix in included}
    omitted_vision, omitted_layers = 0, 0
    unexpected = []
    for name in source.weight_map:
        if name in BASE_KEYS:
            continue
        if VISION_GLOBAL.fullmatch(name):
            omitted_vision += 1
            continue
        match = LAYER_KEY.fullmatch(name)
        if not match or match[1] not in valid:
            unexpected.append(name)
        elif match[2] == "ffn.gate.bias_vl":
            omitted_vision += 1
        elif match[1] not in included:
            omitted_layers += 1
        elif name not in engram:
            if match[2].startswith("engram."):
                unexpected.append(name)
            else:
                names_by_layer[match[1]].append(name)
    if unexpected:
        raise ValueError(f"unexpected omissions from source index: {', '.join(sorted(unexpected))}")
    required = {*BASE_KEYS, *(f"{prefix}.attn_norm.weight" for prefix in names_by_layer)}
    if missing := required - source.weight_map.keys():
        raise ValueError(f"missing text tensors from source index: {', '.join(sorted(missing))}")
    return names_by_layer, omitted_vision, omitted_layers


def layer_filename(prefix):
    kind, lid = prefix.split(".")
    return f"{'layer' if kind == 'layers' else 'mtp'}_{int(lid):02d}.safetensors"


def audit_pack(out_dirs, names_by_layer, plan, owner):
    """Match the source-derived plan to both index entries and visible file headers."""
    backbone = dict.fromkeys(BASE_KEYS, "base.safetensors")
    for prefix, names in names_by_layer.items():
        packed = (ROUTED_EXPERT.sub(".ffn.experts_packed.", name) for name in names)
        backbone.update(dict.fromkeys(packed, layer_filename(prefix)))
    tensors, tables, table_files = plan
    for rank, directory in out_dirs.items():
        weights = read_json(directory / INDEX)["weight_map"]
        wanted = dict(backbone)
        for name, filename in tensors.items():
            if rank == owner and filename in table_files:
                wanted[name] = table_files[filename]
            elif name not in tables:
                wanted[name] = SMALL_FILE
        if weights != wanted:
            missing = sorted(wanted.keys() - weights.keys())
            extra = sorted(weights.keys() - wanted.keys())
            misplaced = sorted(name for name in wanted.keys() & weights.keys() if wanted[name] != weights[name])
            raise ValueError(f"r{rank} index audit: missing={missing}, extra={extra}, misplaced={misplaced}")
        by_file = {}
        for name, filename in wanted.items():
            by_file.setdefault(filename, set()).add(name)
        for filename, names in by_file.items():
            _, header = read_safetensors_header(directory / filename)
            if header.keys() != names:
                missing = sorted(names - header.keys())
                extra = sorted(header.keys() - names)
                raise ValueError(f"r{rank}/{filename} header audit: missing={missing}, extra={extra}")


def shard(args, cfg, source, engram):
    tp = args.tp if args.tp is not None else 4
    if args.engram_rank >= tp:
        raise ValueError(f"--engram-rank must be below --tp ({tp})")
    all_layers = args.layers == "all"
    selected = set(range(cfg["num_hidden_layers"])) if all_layers else {int(x) for x in args.layers.split(",")}
    if any(not 0 <= lid < cfg["num_hidden_layers"] for lid in selected):
        raise ValueError("--layers contains an out-of-range backbone layer")
    names_by_layer, omitted_vision, omitted_layers = layer_plan(cfg, source, selected, all_layers, engram)
    plan = engram_plan(cfg, source, selected & set(cfg.get("engram_layer_ids", [])))
    token_map = build_token_map(source.directory / "tokenizer.json", cfg) if plan[0] else None
    t0 = time.time()

    out_dirs = {rank: args.out_root / f"r{rank}" for rank in range(tp)}
    weight_maps = [{} for _ in range(tp)]
    old_files = {}
    for rank, directory in out_dirs.items():
        directory.mkdir(parents=True, exist_ok=True)
        index_path = directory / INDEX
        old_files[rank] = managed_engram_files(read_json(index_path)["weight_map"]) if index_path.is_file() else set()
        for filename in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            src = source.directory / filename
            if src.is_file():
                shutil.copy2(src, directory / filename)

    # Base tensors may live in three different official files.
    embed = source.read("embed.weight")
    norm = source.read("norm.weight")
    dtype, shape, raw = source.read("head.weight")
    v_local, rem = divmod(cfg["vocab_size"], tp)
    if rem or shape != [cfg["vocab_size"], cfg["hidden_size"]]:
        raise ValueError(f"head.weight shape {shape} does not match model vocabulary and TP{tp}")
    row_bytes = shape[1] * dtype_itemsize(dtype)
    for r, directory in out_dirs.items():
        base = {
            "embed.weight": embed,
            "norm.weight": norm,
            "head.weight": (dtype, [v_local, shape[1]], slice_rows_bytes(raw, row_bytes, r * v_local, v_local)),
        }
        write_safetensors(directory / "base.safetensors", base, source.checkpoint)
        weight_maps[r].update(dict.fromkeys(base, "base.safetensors"))
    del base, embed, norm, raw
    print(f"[shard] wrote base.safetensors for {tp} ranks ({time.time() - t0:.1f}s)", flush=True)

    for prefix, names in names_by_layer.items():
        experts = cfg["dspark_n_routed_experts"] if prefix.startswith("mtp.") else cfg["n_routed_experts"]
        shard_layer(source, names, prefix, experts, cfg, tp, out_dirs, weight_maps, layer_filename(prefix))
        print(f"[shard] {prefix} done ({time.time() - t0:.1f}s)", flush=True)

    indices = {
        r: {"metadata": {"format": "fuego-ds1214-tp", CHECKPOINT: source.checkpoint}, "weight_map": wm}
        for r, wm in enumerate(weight_maps)
    }
    install_engram(source, plan, token_map, out_dirs, indices, old_files, args.engram_rank, args.copy_engram_tables)
    audit_pack(out_dirs, names_by_layer, plan, args.engram_rank)
    total = len(source.weight_map)
    print(f"[shard] source index audit: {total - omitted_vision - omitted_layers}/{total} consumed; "
          f"{omitted_vision} intentionally omitted (vision-only); "
          f"{omitted_layers} intentionally omitted (--layers excludes other backbone layers and all MTP)", flush=True)


def repair_config(directory, rank, snapshot_config):
    cfg = snapshot_config["text_config"]
    path = directory / "config.json"
    if not path.is_file():
        return snapshot_config
    config = read_json(path)
    text = config["text_config"]
    for key, default in (("hidden_size", None), ("vocab_size", None), ("hc_mult", 4), ("num_hidden_layers", None)):
        if text.get(key, default) != cfg.get(key, default):
            raise ValueError(f"r{rank}/config.json: {key} does not match the official snapshot")
    corrected = {key: value for key, value in text.items() if not key.startswith("engram_")}
    corrected.update((key, value) for key, value in cfg.items() if key.startswith("engram_"))
    if corrected == text:
        return None
    config["text_config"] = corrected
    return config


def repair_index(directory, rank, cfg):
    index = read_json(directory / INDEX)
    original = index["weight_map"]
    old_files = managed_engram_files(original)
    index["weight_map"] = wm = {k: v for k, v in original.items() if ".engram." not in k}
    for filename in set(wm.values()):
        _, header = read_safetensors_header(directory / filename)
        if is_managed_file(filename) or any(".engram." in name for name in header):
            raise ValueError(f"cannot repair r{rank}: Engram shares backbone shard {filename}")
    layers = {lid for lid in cfg["engram_layer_ids"] if f"layers.{lid}.attn_norm.weight" in wm}
    old_tables = {file for name, file in original.items() if ".engram.embed." in name}
    return index, old_files, old_tables, layers


def export_small_engram(bundle, source, cfg, active_layers, token_map):
    prefix_keys = {"hidden_size", "vocab_size", "hc_mult", "num_hidden_layers"}
    snapshot = {key: val for key, val in cfg.items() if key in prefix_keys or key.startswith("engram_")}
    tensors = {name: source.read(name) for name in engram_specs(cfg, active_layers, include_tables=False)}
    bundle.mkdir(parents=True, exist_ok=True)
    with atomic_output(check_engram_destination(bundle / SMALL_FILE)) as pending:
        write_safetensors(pending, tensors, source.checkpoint)
    write_json(bundle / TOKEN_MAP, token_map | {"repair_text_config": snapshot} | tag(source.checkpoint))
    print(f"[shard] transfer {bundle / SMALL_FILE} and {bundle / TOKEN_MAP} to each non-owner")


def repair_from_small_engram(args):
    rank = args.repair_rank
    directory = args.out_root / f"r{rank}"
    if not (directory / "config.json").is_file():
        raise ValueError(f"offline repair requires an existing rank pack and config.json: {directory}")
    bundle = args.engram_small_from
    token_map = read_json(bundle / TOKEN_MAP)
    cfg = token_map.pop("repair_text_config")
    config = repair_config(directory, rank, {"text_config": cfg})
    index, old_files, old_tables, layers = repair_index(directory, rank, cfg)
    if not layers or layers != set(cfg["engram_layer_ids"]):
        raise ValueError(f"r{rank}: the pack does not contain all configured Engram layers")

    expected = engram_specs(cfg, layers, include_tables=False)
    payload = bundle / SMALL_FILE
    base, header, metadata = read_safetensors_header(payload, include_metadata=True)
    if header.keys() != expected.keys():
        raise ValueError(f"{payload}: Engram name mismatch: missing={sorted(expected.keys() - header.keys())}, "
                         f"extra={sorted(header.keys() - expected.keys())}")
    payload_size = payload.stat().st_size - base
    ranges = sorted(validate_tensor(name, header[name], spec, payload_size)
                    for name, spec in expected.items())
    cursor = 0
    for start, end in ranges:
        if start != cursor:
            raise ValueError(f"{payload}: noncontiguous Engram tensor offsets")
        cursor = end
    if cursor != payload_size:
        raise ValueError(f"{payload}: unexpected extra bytes after Engram tensors")

    ids = token_map["token_map"]
    comp = cfg["engram_compressed_vocab_size"]
    pad = cfg.get("engram_pad_token_id", 2)
    if (type(token_map["compressed_vocab_size"]) is not int or token_map["compressed_vocab_size"] != comp
            or not isinstance(ids, list) or len(ids) != cfg["vocab_size"]
            or any(type(i) is not int or not 0 <= i < comp for i in ids)
            or not 0 <= pad < len(ids) or type(token_map["pad_id"]) is not int
            or token_map["pad_id"] != ids[pad]):
        raise ValueError(f"{bundle / TOKEN_MAP}: invalid Engram vocabulary or pad mapping")

    small_checkpoint = json.loads(metadata[CHECKPOINT]) if CHECKPOINT in metadata else None
    map_checkpoint = token_map.get(CHECKPOINT)
    if (small_checkpoint is None) != (map_checkpoint is None):
        raise ValueError(f"{bundle}: Engram transfer is missing checkpoint identity in one of its two files")
    match_checkpoint(small_checkpoint, map_checkpoint, bundle)
    index_metadata = index.get("metadata", {})
    pack_checkpoint = index_metadata.get(CHECKPOINT)
    if pack_checkpoint is not None and small_checkpoint is None:
        raise ValueError("Engram transfer has no checkpoint identity; export it again from the original snapshot")
    match_checkpoint(pack_checkpoint, small_checkpoint, bundle)
    if UNTAGGED in index_metadata:
        used = set(index["weight_map"].values())
        index_metadata[UNTAGGED] = {name: sample for name, sample in index_metadata[UNTAGGED].items() if name in used}
    index["weight_map"].update(dict.fromkeys(expected, SMALL_FILE))
    check_engram_destination(directory / SMALL_FILE)
    with tempfile.TemporaryDirectory(dir=directory, prefix=".fuego-pack-") as tmp:
        tmp = Path(tmp)
        updates = []
        shutil.copyfile(payload, stage_output(directory / SMALL_FILE, tmp, updates))
        stage_output(directory / TOKEN_MAP, tmp, updates).write_text(json.dumps(token_map))
        if config is not None:
            stage_output(directory / "config.json", tmp, updates).write_text(json.dumps(config))
        stage_output(directory / INDEX, tmp, updates).write_text(json.dumps(index))
        publish_outputs(updates)
    remove_stale_engram(directory, old_files - {SMALL_FILE}, old_tables)
    print(f"[shard] r{rank}: repaired from {bundle} (no tables)")


def rank_dirs(args):
    local = {
        int(path.name[1:]): path for path in args.out_root.glob("r*")
        if re.fullmatch(r"r(?:0|[1-9][0-9]*)", path.name) and path.is_dir()
    }
    rank = args.repair_rank
    if rank is not None:
        if rank not in local:
            raise ValueError(f"rank directory r{rank} is not present under {args.out_root}")
        return {rank: local[rank]}
    count = args.tp if args.tp is not None else len(local)
    if not count or local.keys() != set(range(count)):
        raise ValueError("need local rank directories r0 through rN; use --repair-rank for one rank")
    return local


def repair_engram(args, official_config, source):
    cfg = official_config["text_config"]
    out_dirs = rank_dirs(args)
    if args.repair_rank is None and args.engram_rank not in out_dirs:
        raise ValueError("--engram-rank must be one of the pack's ranks")
    if args.repair_rank == args.engram_rank:
        for directory in args.out_root.glob("r*"):
            index_path = directory / INDEX
            if directory not in out_dirs.values() and index_path.is_file() and any(
                ".engram.embed." in key for key in read_json(index_path)["weight_map"]
            ):
                raise ValueError(f"{directory.name} still owns Engram tables; repair all ranks or demote it first")

    indices = {}
    old_files = {}
    rank_layers = []
    config_updates = {}
    retain_tables = {}
    for rank, directory in out_dirs.items():
        config = repair_config(directory, rank, official_config)
        if config is not None:
            config_updates[directory / "config.json"] = config
        indices[rank], old_files[rank], old_tables, layers = repair_index(directory, rank, cfg)
        match_checkpoint(indices[rank].get("metadata", {}).get(CHECKPOINT), source.checkpoint, directory)
        if args.repair_rank is not None and rank != args.engram_rank:
            retain_tables[rank] = old_tables
        rank_layers.append(layers)
    if any(layers != rank_layers[0] for layers in rank_layers[1:]):
        raise ValueError("local rank packs disagree on the presence of Engram layers")
    if args.export_engram_small is not None and rank_layers[0] != set(cfg["engram_layer_ids"]):
        raise ValueError("small Engram export requires all configured Engram layers")
    plan = engram_plan(cfg, source, rank_layers[0])
    token_map = build_token_map(source.directory / "tokenizer.json", cfg) if plan[0] else None
    install_engram(
        source, plan, token_map, out_dirs, indices, old_files, args.engram_rank,
        args.copy_engram_tables, config_updates, retain_tables,
    )
    if args.export_engram_small is not None:
        export_small_engram(args.export_engram_small, source, cfg, rank_layers[0], token_map)


def retrofit(args, cfg, source):
    out_dirs = rank_dirs(args)
    tp = args.tp if args.tp is not None else (4 if args.repair_rank is not None else len(out_dirs))
    with ExitStack() as staging:
        updates = []
        for rank, directory in out_dirs.items():
            index = read_json(directory / INDEX)
            index_metadata = index.setdefault("metadata", {})
            match_checkpoint(index_metadata.get(CHECKPOINT), source.checkpoint, directory)
            packed = Source(directory, staging, packed_index=index)
            verified = set()

            def compare(name, expected):
                if packed.read(name) != expected:
                    raise ValueError(f"r{rank}: {name} differs from the original checkpoint")
                verified.add(packed.weight_map[name])

            compare("norm.weight", source.read("norm.weight"))
            prefixes = sorted({
                match[1] for name in packed.weight_map if (match := LAYER_KEY.fullmatch(name))
                and match[2] == "attn_norm.weight"
            })
            if not any(prefix.startswith("layers.") for prefix in prefixes):
                raise ValueError(f"r{rank}: no backbone layers to verify")
            for prefix in prefixes:
                norm = f"{prefix}.attn_norm.weight"
                compare(norm, source.read(norm))
                # Compare the first routed expert's actual TP row slice, not just
                # norms, which may be unchanged between releases.
                original = f"{prefix}.ffn.experts.0.w1.weight"
                dtype, shape, raw = source.read(original)
                rows, rem = divmod(shape[0], tp)
                target = f"{prefix}.ffn.experts_packed.w1.weight"
                filename, base, meta = packed.locate(target)
                if (rem or meta["dtype"] != dtype or meta["shape"][1:] != [rows, *shape[1:]]
                        or rows == 0):
                    raise ValueError(f"r{rank}: {target} does not match TP{tp}")
                expected = slice_rows_bytes(raw, len(raw) // shape[0], rank * rows, rows)
                start, end = meta["data_offsets"]
                with (directory / filename).open("rb", buffering=0) as f:
                    f.seek(base + start)
                    if end - start < len(expected) or f.read(len(expected)) != expected:
                        raise ValueError(f"r{rank}: {target} expert 0 differs from the original checkpoint")
                verified.add(filename)

            table_samples = {}
            has_engram = False
            for name, filename in packed.weight_map.items():
                if ".engram." not in name:
                    continue
                has_engram = True
                if ".engram.embed." not in name:
                    compare(name, source.read(name))
                elif filename not in table_samples:
                    # Repair leaves the dedicated tables in their original
                    # safetensors layout; check them without copying or scanning them.
                    expected = file_sample(source.directory / source.weight_map[name])
                    if file_sample(directory / filename) != expected:
                        raise ValueError(f"r{rank}: {filename} differs from the original Engram table")
                    table_samples[filename] = expected
                    verified.add(filename)

            pending = Path(staging.enter_context(tempfile.TemporaryDirectory(
                dir=directory, prefix=".fuego-pack-",
            )))
            if has_engram:
                token_path = directory / TOKEN_MAP
                token_map = read_json(token_path)
                match_checkpoint(token_map.pop(CHECKPOINT, None), source.checkpoint, token_path)
                if token_map != build_token_map(source.directory / "tokenizer.json", cfg):
                    raise ValueError(f"r{rank}: {TOKEN_MAP} differs from the original checkpoint")
                stage_output(token_path, pending, updates).write_text(json.dumps(token_map | tag(source.checkpoint)))

            samples = {}
            recorded = index_metadata.get(UNTAGGED, {})
            for filename in sorted(set(packed.weight_map.values())):
                _, _, metadata = read_safetensors_header(directory / filename, include_metadata=True)
                embedded = CHECKPOINT in metadata
                if embedded:
                    match_checkpoint(json.loads(metadata[CHECKPOINT]), source.checkpoint, filename)
                elif filename not in verified:
                    raise ValueError(f"r{rank}: no source tensor witness for {filename}")
                if filename in recorded or not embedded:
                    sample = table_samples.get(filename) or file_sample(directory / filename)
                    if filename in recorded and sample != recorded[filename]:
                        raise ValueError(f"r{rank}: {filename} differs from its recorded file sample")
                    if not embedded:
                        samples[filename] = sample
            index_metadata[CHECKPOINT] = source.checkpoint
            index_metadata[UNTAGGED] = samples
            stage_output(directory / INDEX, pending, updates).write_text(json.dumps(index))
        publish_outputs(updates)
    print(f"[shard] recorded {source.checkpoint} in ranks {sorted(out_dirs)}; weight files unchanged")


class BuildLog:
    def __init__(self, file):
        self.file = file
        self.console = sys.stdout

    def write(self, text):
        self.file.write(text)
        return self.console.write(text)

    def flush(self):
        self.file.flush()
        self.console.flush()


def build_pack(args, cfg, source, engram):
    args.out_root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.out_root, prefix="pack-build-",
                                     suffix=".log", delete=False) as log:
        with redirect_stdout(BuildLog(log)):
            print(f"[shard] checkpoint {source.checkpoint}; build log {log.name}", flush=True)
            try:
                shard(args, cfg, source, engram)
            except (OSError, ValueError, KeyError) as e:
                print(f"[shard] build failed: {e}", flush=True)
                raise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--src-dir", type=Path, help="official checkpoint snapshot")
    source.add_argument("--engram-small-from", type=Path, help="transfer directory for offline non-owner repair")
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--tp", type=int, help="shard rank count (default: 4; repair discovers local ranks)")
    ap.add_argument("--layers", default="all", help="'all' or comma-separated backbone layers (skips MTP)")
    ap.add_argument("--engram-rank", default=0, type=int, help="sole Engram table owner (default: 0)")
    ap.add_argument("--copy-engram-tables", action="store_true", help="copy tables onto their owner instead of linking")
    operation = ap.add_mutually_exclusive_group()
    operation.add_argument("--repair-engram", action="store_true", help="add Engram to existing packs without rewriting backbone shards")
    operation.add_argument("--record-checkpoint", action="store_true", help="verify and record the original checkpoint without rewriting weights")
    ap.add_argument("--repair-rank", type=int, help="operate on only this locally present rank")
    ap.add_argument("--export-engram-small", type=Path, help="write the two transfer files while repairing the owner")
    args = ap.parse_args(argv)
    if args.tp is not None and args.tp < 1:
        ap.error("--tp must be positive")
    for rank in (args.engram_rank, args.repair_rank):
        if rank is not None and (rank < 0 or (args.tp is not None and rank >= args.tp)):
            ap.error("rank must be nonnegative and below --tp when specified")
    if args.repair_rank is not None and not (args.repair_engram or args.record_checkpoint):
        ap.error("--repair-rank requires --repair-engram or --record-checkpoint")
    if args.record_checkpoint and (args.src_dir is None or args.layers != "all" or args.copy_engram_tables):
        ap.error("--record-checkpoint requires --src-dir and does not change the existing layers or tables")
    if args.repair_engram and args.layers != "all":
        ap.error("--repair-engram uses the existing rank's layer selection, not --layers")
    if args.export_engram_small is not None and (
        not args.repair_engram or args.src_dir is None or args.repair_rank != args.engram_rank
    ):
        ap.error("--export-engram-small requires --src-dir and --repair-engram --repair-rank set to the table owner")
    if args.engram_small_from is not None and (
        not args.repair_engram or args.repair_rank is None or args.repair_rank == args.engram_rank
        or args.copy_engram_tables
    ):
        ap.error("--engram-small-from requires --repair-engram --repair-rank set to a non-owner, without table copying")

    try:
        if args.engram_small_from is not None:
            repair_from_small_engram(args)
            return
        official_config = read_json(args.src_dir / "config.json")
        cfg = official_config["text_config"]
        with ExitStack() as stack:
            source = Source(args.src_dir, stack)
            if args.record_checkpoint:
                retrofit(args, cfg, source)
            elif args.repair_engram:
                engram_names(cfg, source)
                repair_engram(args, official_config, source)
            else:
                build_pack(args, cfg, source, engram_names(cfg, source))
    except (OSError, ValueError, KeyError) as e:
        ap.error(str(e))


if __name__ == "__main__":
    main()
