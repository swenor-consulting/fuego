#!/usr/bin/env python3
"""Synthetic DS1214 pack and no-reshard repair tests; no model download or GPU."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from tokenizers import Tokenizer
from tokenizers.models import WordLevel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shard_ds1214_tp4 as pack


INDEX = "model.safetensors.index.json"
SMALL_SUFFIXES = {"q_weight", "k_weight", "wkv.weight", "wkv.scale"}
TABLE_SUFFIXES = {"embed.weight", "embed.scale"}


def tensor(dtype, shape, raw=None):
    if raw is None:
        raw = bytes(math.prod(shape) * {"BF16": 2, "F32": 4}.get(dtype, 1))
    return dtype, shape, raw


class TestDs1214Pack(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "official"
        self.src.mkdir()
        self.out = self.root / "pack"
        self.manifest = self.root / "manifest.json"
        self.commit = "1" * 40
        manifest = mock.patch.object(pack, "MANIFEST", self.manifest)
        manifest.start()
        self.addCleanup(manifest.stop)
        self.cfg = {
            "hidden_size": 32, "vocab_size": 8, "num_hidden_layers": 2,
            "n_routed_experts": 2, "num_nextn_predict_layers": 1, "dspark_n_routed_experts": 1,
            "num_attention_heads": 4, "moe_intermediate_size": 128, "o_groups": 4,
            "index_n_heads": 4, "head_dim": 32, "o_lora_rank": 32, "index_head_dim": 32,
            "hc_mult": 1, "engram_layer_ids": [0, 1], "engram_num_embeddings": [3, 5],
            "engram_max_ngram_size": 2, "engram_n_heads": 4, "engram_head_dim": 32,
            "engram_compressed_vocab_size": 7, "engram_pad_token_id": 2,
        }
        self.write_config()
        vocab = {token: idx for idx, token in enumerate(("A", "a", "b", "c", "d", "e", "f", "g"))}
        Tokenizer(WordLevel(vocab=vocab, unk_token="g")).save(str(self.src / "tokenizer.json"))
        (self.src / "tokenizer_config.json").write_text("{}")
        self.wm = {}
        self.source_file("embedding.safetensors", {"embed.weight": tensor("BF16", [8, 32])})
        self.source_file("norm.safetensors", {"norm.weight": tensor("BF16", [32], bytes([9]) * 64)})
        self.source_file("head.safetensors", {"head.weight": tensor("BF16", [8, 32], bytes(range(8)) * 64)})
        experts = {}
        for prefix, expert_count in (("layers.0", 2), ("layers.1", 2), ("mtp.0", 1)):
            self.source_file(f"{prefix}.safetensors", {
                f"{prefix}.attn_norm.weight": tensor("BF16", [32]),
                f"{prefix}.ffn.gate.bias_vl": tensor("F32", [2]),
                f"{prefix}.attn.attn_sink": tensor("F32", [4], bytes(range(16))),
                **({"vision.blocks.0.norm1.weight": tensor("BF16", [32])} if prefix == "layers.0" else {}),
            })
            for expert in range(expert_count):
                for w in ("w1", "w2", "w3"):
                    shape = [32, 64] if w == "w2" else [128, 16]
                    raw = b"".join(bytes([10 * expert + rank + 1]) * 16 for rank in range(4)) * 32
                    ep = f"{prefix}.ffn.experts.{expert}.{w}"
                    experts[ep + ".weight"] = tensor("I8", shape, raw)
                    experts[ep + ".scale"] = tensor("F8_E8M0", [32, 4] if w == "w2" else [128, 1])
        self.source_file("scattered-experts.safetensors", experts)
        self.table_files = []
        for lid, rows in enumerate(self.cfg["engram_num_embeddings"]):
            prefix = f"layers.{lid}.engram"
            filename = f"odd-source-name-{lid}.safetensors"
            self.table_files.append(self.source_file(filename, {
                f"{prefix}.embed.weight": tensor("F8_E4M3", [rows, 32], bytes([lid + 1]) * rows * 32),
                f"{prefix}.embed.scale": tensor("F8_E8M0", [rows, 1], bytes([5 + lid]) * rows),
                f"{prefix}.q_weight": tensor("BF16", [1, 32]),
                f"{prefix}.k_weight": tensor("BF16", [1, 32]),
                f"{prefix}.wkv.weight": tensor("F8_E4M3", [64, 128], bytes(range(128)) * 64),
                f"{prefix}.wkv.scale": tensor("F8_E8M0", [2, 4]),
            }))
        self.write_index()

    def write_config(self):
        (self.src / "config.json").write_text(json.dumps({"text_config": self.cfg}))

    def write_index(self):
        (self.src / INDEX).write_text(json.dumps({"weight_map": self.wm}))
        self.write_manifest()

    def write_manifest(self):
        filenames = {INDEX, *pack.MODEL_JSON, *self.wm.values()}
        self.manifest.write_text(json.dumps({
            "commit": self.commit,
            "sha256": {name: hashlib.sha256((self.src / name).read_bytes()).hexdigest() for name in filenames},
        }))

    def source_file(self, name, tensors):
        path = self.src / name
        pack.write_safetensors(path, tensors)
        self.wm.update(dict.fromkeys(tensors, name))
        return path

    def invoke(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            pack.main(["--src-dir", str(self.src), "--out-root", str(self.out), *args])
        return output.getvalue()

    def assert_rejected(self, message, *args):
        err = io.StringIO()
        with redirect_stderr(err), redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as exc:
            self.invoke(*args)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn(message, err.getvalue())

    def index(self, rank):
        return json.loads((self.out / f"r{rank}" / INDEX).read_text())

    def visible(self, rank):
        # The Rust store exposes the whole header of every referenced file.
        directory = self.out / f"r{rank}"
        tensors = {}
        for filename in set(self.index(rank)["weight_map"].values()):
            path = directory / filename
            base, header = pack.read_safetensors_header(path)
            tensors.update({name: (path, base, meta) for name, meta in header.items()})
        return tensors

    def raw(self, location):
        path, base, meta = location
        start, end = meta["data_offsets"]
        with path.open("rb") as f:
            f.seek(base + start)
            return f.read(end - start)

    def legacy_rank(self, rank):
        directory = self.out / f"r{rank}"
        directory.mkdir(parents=True)
        tensors = {f"layers.{lid}.attn_norm.weight": tensor("BF16", [32]) for lid in (0, 1)}
        backbone = directory / "legacy-backbone.safetensors"
        pack.write_safetensors(backbone, tensors)
        os.utime(backbone, ns=(1_000_000_000, 1_000_000_000))
        (directory / INDEX).write_text(json.dumps({
            "metadata": {"format": "fuego-ds1214-tp", "legacy": True},
            "weight_map": dict.fromkeys(tensors, backbone.name),
        }))
        return backbone

    def assert_engram_visibility(self, rank, owner):
        visible = self.visible(rank)
        got = {name for name in visible if ".engram." in name}
        suffixes = SMALL_SUFFIXES | TABLE_SUFFIXES if rank == owner else SMALL_SUFFIXES
        self.assertEqual(got, {f"layers.{lid}.engram.{s}" for lid in (0, 1) for s in suffixes})
        return visible

    def test_full_tp4_uses_index_packs_experts_and_links_only_on_owner(self):
        source_read = pack.Source.read

        def read_without_tables(source, name):
            self.assertNotIn(".engram.embed.", name)
            return source_read(source, name)

        with mock.patch.object(pack.Source, "read", read_without_tables):
            output = self.invoke("--link-engram-tables")
        self.assertIn("4 intentionally omitted (vision-only)", output)
        for r in range(4):
            with self.subTest(rank=r):
                visible = self.assert_engram_visibility(r, owner=0)
                self.assertEqual(self.raw(visible["norm.weight"]), bytes([9]) * 64)
                self.assertEqual(self.raw(visible["layers.0.attn.attn_sink"]), bytes(range(4 * r, 4 * (r + 1))))
                self.assertEqual(self.raw(visible["layers.0.engram.wkv.weight"]), bytes(range(128)) * 64)
                self.assertEqual({name for name in visible if ".ffn.experts_packed." in name}, {
                    f"{prefix}.ffn.experts_packed.w{w}.{kind}"
                    for prefix in ("layers.0", "layers.1", "mtp.0")
                    for w in (1, 2, 3) for kind in ("weight", "scale")
                })
                w2 = visible["layers.0.ffn.experts_packed.w2.weight"]
                self.assertEqual(w2[2]["shape"], [2, 32, 16])
                self.assertEqual(self.raw(w2), bytes([r + 1]) * 512 + bytes([r + 11]) * 512)
                self.assertFalse(any(".ffn.experts." in key or key.endswith("bias_vl")
                                     or key.startswith("vision.") for key in visible))
                table_paths = list((self.out / f"r{r}").glob("engram-table-*.safetensors"))
                if r == 0:
                    self.assertTrue(all(path.is_symlink() for path in table_paths))
                    self.assertEqual({path.resolve() for path in table_paths}, set(self.table_files))
                else:
                    self.assertEqual(table_paths, [])
                token_map = json.loads((self.out / f"r{r}" / "engram_token_map.json").read_text())
                token_map.pop(pack.CHECKPOINT)
                self.assertEqual(token_map, {
                    "compressed_vocab_size": 7, "pad_id": 1, "token_map": [0, 0, 1, 2, 3, 4, 5, 6],
                })

    def test_repair_keeps_backbone_and_copies_stamped_tables_by_default(self):
        old = {}
        for r in range(4):
            path = self.legacy_rank(r)
            old[r] = (path, path.stat().st_ino, path.stat().st_mtime_ns, path.read_bytes(), self.index(r))
        config = {k: v for k, v in self.cfg.items() if k != "engram_layer_ids"}
        config["max_position_embeddings"] = 1024
        config_path = self.out / "r2" / "config.json"
        config_path.write_text(json.dumps({"text_config": config}))
        unrelated = self.out / "r1" / "engram-table-unrelated.safetensors"
        pack.write_safetensors(unrelated, {"other.weight": tensor("BF16", [1])})
        args = ("--repair-engram", "--engram-rank", "2")
        self.invoke(*args)
        repaired = json.loads(config_path.read_text())["text_config"]
        self.assertEqual(repaired, config | {"engram_layer_ids": self.cfg["engram_layer_ids"]})
        table_paths = sorted((self.out / "r2").glob("engram-table-*.safetensors"))
        self.assertEqual(len(table_paths), 2)
        for copy, src in zip(table_paths, self.table_files):
            self.assertFalse(copy.is_symlink())
            base, header, metadata = pack.read_safetensors_header(copy, include_metadata=True)
            source_base, source_header = pack.read_safetensors_header(src)
            self.assertEqual(header, source_header)
            self.assertEqual(copy.read_bytes()[base:], src.read_bytes()[source_base:])
            self.assertEqual(json.loads(metadata[pack.CHECKPOINT])["commit"], self.commit)
        reusable, damaged = table_paths
        reusable_inode = reusable.stat().st_ino
        packed = damaged.read_bytes()
        damaged.write_bytes(packed[:-1] + bytes([packed[-1] ^ 1]))
        self.invoke(*args)
        self.assertEqual(reusable.stat().st_ino, reusable_inode)
        self.assertEqual(damaged.read_bytes(), packed)
        for r, (path, inode, mtime, raw, original_index) in old.items():
            with self.subTest(rank=r):
                self.assertEqual((path.stat().st_ino, path.stat().st_mtime_ns, path.read_bytes()), (inode, mtime, raw))
                idx = self.index(r)
                for field, value in original_index["metadata"].items():
                    self.assertEqual(idx["metadata"][field], value)
                self.assertEqual({k: v for k, v in idx["weight_map"].items() if ".engram." not in k},
                                 original_index["weight_map"])
                self.assert_engram_visibility(r, owner=2)
                if r != 2:
                    files = set((self.out / f"r{r}").glob("engram-table-*.safetensors"))
                    self.assertEqual(files, {unrelated} if r == 1 else set())
        self.invoke("--repair-engram")
        for path in table_paths:
            self.assertFalse(path.exists())
        self.assert_engram_visibility(0, owner=0)
        self.assert_engram_visibility(2, owner=0)

    def test_failed_table_owner_change_preserves_the_existing_pack(self):
        for rank in range(4):
            self.legacy_rank(rank)
        self.invoke("--repair-engram")
        old_tables = sorted((self.out / "r0").glob("engram-table-*.safetensors"))
        collision = self.out / "r2" / old_tables[0].name

        def pack_bytes():
            return {p.relative_to(self.out): p.read_bytes() for p in self.out.rglob("*") if p.is_file()}

        pack.write_safetensors(collision, {"foreign.weight": tensor("BF16", [1])})
        before = pack_bytes()
        switch_owner = ("--repair-engram", "--engram-rank", "2")
        self.assert_rejected("refusing to overwrite non-Engram shard", *switch_owner)
        self.assertTrue(pack_bytes() == before, "failed owner change modified the pack")
        self.assert_engram_visibility(0, owner=0)
        self.assert_engram_visibility(2, owner=0)

        collision.unlink()
        before = pack_bytes()
        replace = Path.replace

        def fail_index_commit(path, target):
            if path.name == INDEX and target == self.out / "r0" / INDEX:
                raise OSError("old owner index cannot be replaced")
            return replace(path, target)

        with mock.patch.object(Path, "replace", fail_index_commit):
            self.assert_rejected("old owner index cannot be replaced", *switch_owner)
        self.assertTrue(pack_bytes() == before, "failed owner change modified the pack")
        self.assert_engram_visibility(0, owner=0)
        self.assert_engram_visibility(2, owner=0)

    def test_demoting_an_isolated_owner_retains_its_table_copies(self):
        self.legacy_rank(0)
        self.invoke("--repair-engram", "--repair-rank", "0")
        directory = self.out / "r0"
        indexed = (directory / INDEX).read_bytes()
        tables = {p: p.read_bytes() for p in directory.glob("engram-table-*.safetensors")}
        self.assertEqual(len(tables), 2)

        # Simulate the new owner on a host where the old pack is not visible.
        original_out = self.out
        self.out = self.root / "other-host"
        self.legacy_rank(2)
        bundle = self.root / "transfer"
        self.invoke("--repair-engram", "--repair-rank", "2", "--engram-rank", "2",
                    "--export-engram-small", str(bundle))
        self.out = original_out

        options = ["--repair-engram", "--repair-rank", "0", "--engram-rank", "2"]
        for source_flags in (["--src-dir", str(self.src)], ["--engram-small-from", str(bundle)]):
            with self.subTest(source=source_flags[0]):
                (directory / INDEX).write_bytes(indexed)
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    pack.main([*source_flags, "--out-root", str(self.out), *options])
                self.assert_engram_visibility(0, owner=2)
                for path, data in tables.items():
                    self.assertFalse(path.is_symlink())
                    self.assertEqual(path.read_bytes(), data)
                    self.assertIn(f"kept {path}; remove it only after all ranks start", stdout.getvalue())

    def test_repair_explicit_nonowner_when_only_its_rank_is_local(self):
        self.legacy_rank(3)
        self.invoke("--repair-engram", "--repair-rank", "3", "--engram-rank", "2")
        self.assertEqual({path.name for path in self.out.iterdir()}, {"r3"})
        self.assert_engram_visibility(3, owner=2)

    def test_transferred_engram_repairs_a_nonowner_without_any_snapshot(self):
        self.legacy_rank(2)
        backbone = self.legacy_rank(0)
        untouched = (backbone.stat().st_ino, backbone.stat().st_mtime_ns, backbone.read_bytes())
        config = {k: v for k, v in self.cfg.items() if not k.startswith("engram_")}
        config["max_position_embeddings"] = 1024
        (backbone.parent / "config.json").write_text(json.dumps({"text_config": config}))

        bundle = self.root / "transfer"
        self.invoke("--repair-engram", "--repair-rank", "2", "--engram-rank", "2",
                    "--export-engram-small", str(bundle))
        self.assert_engram_visibility(2, owner=2)
        self.assertEqual({p.name for p in bundle.iterdir()}, {pack.SMALL_FILE, pack.TOKEN_MAP})
        owner_root = self.out
        self.out = self.root / "satellite"
        self.out.mkdir()
        backbone.parent.rename(self.out / "r0")

        # No usable official snapshot or owner pack on the receiving host.
        self.src.rename(self.root / "not-accessible")
        bundle_file = bundle / pack.SMALL_FILE
        original_payload = bundle_file.read_bytes()
        original_map = (bundle / pack.TOKEN_MAP).read_bytes()
        base, header = pack.read_safetensors_header(bundle_file)
        tensors = {}
        for name, meta in header.items():
            start, end = meta["data_offsets"]
            tensors[name] = (meta["dtype"], meta["shape"], original_payload[base + start:base + end])
        argv = ["--engram-small-from", str(bundle), "--out-root", str(self.out),
                "--repair-engram", "--repair-rank", "0", "--engram-rank", "2"]
        rank_dir = self.out / "r0"
        original_index = (rank_dir / INDEX).read_bytes()

        def rejects(message):
            stderr = io.StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as exc:
                pack.main(argv)
            self.assertEqual(exc.exception.code, 2)
            self.assertIn(message, stderr.getvalue())
            self.assertEqual((rank_dir / INDEX).read_bytes(), original_index)
            self.assertFalse((rank_dir / pack.SMALL_FILE).exists())

        target = "layers.0.engram.q_weight"
        _, _, raw = tensors[target]
        pack.write_safetensors(bundle_file, {k: v for k, v in tensors.items() if k != target})
        rejects("Engram name mismatch")
        pack.write_safetensors(bundle_file, tensors | {target: ("BF16", [32, 1], raw)})
        rejects("expected BF16 [1, 32]")
        pack.write_safetensors(bundle_file, tensors | {target: ("F16", [1, 32], raw)})
        rejects("expected BF16 [1, 32]")
        bundle_file.write_bytes(original_payload[:-1])
        rejects("truncated payload")
        bundle_file.write_bytes(original_payload)
        wrong_map = json.loads(original_map)
        wrong_map["token_map"][0] = wrong_map["compressed_vocab_size"]
        (bundle / pack.TOKEN_MAP).write_text(json.dumps(wrong_map))
        rejects("invalid Engram vocabulary")
        wrong_map["token_map"][0] = 2
        (bundle / pack.TOKEN_MAP).write_text(json.dumps(wrong_map))
        rejects("Engram transfer map SHA-256 mismatch")
        (bundle / pack.TOKEN_MAP).write_bytes(original_map)
        bundle_file.write_bytes(original_payload[:-1] + bytes([original_payload[-1] ^ 1]))
        rejects("Engram transfer payload SHA-256 mismatch")
        bundle_file.write_bytes(original_payload)

        with redirect_stdout(io.StringIO()):
            pack.main(argv)
        self.assert_engram_visibility(0, owner=2)
        installed = rank_dir / backbone.name
        self.assertEqual((installed.stat().st_ino, installed.stat().st_mtime_ns, installed.read_bytes()), untouched)
        installed_bundle = rank_dir / pack.SMALL_FILE
        installed_base, installed_header, metadata = pack.read_safetensors_header(installed_bundle, include_metadata=True)
        self.assertEqual(installed_header, header)
        self.assertEqual(installed_bundle.read_bytes()[installed_base:], original_payload[base:])
        exported = json.loads(original_map)[pack.CHECKPOINT]
        self.assertEqual(exported["rank"], 2)
        installed_stamp = json.loads(metadata[pack.CHECKPOINT])
        self.assertEqual(installed_stamp, exported | {"rank": 0})
        self.assertEqual(json.loads((rank_dir / pack.TOKEN_MAP).read_bytes())[pack.CHECKPOINT], installed_stamp)
        self.assertEqual(json.loads((rank_dir / "config.json").read_text())["text_config"],
                         self.cfg | {"max_position_embeddings": 1024})
        self.assertFalse(list(rank_dir.glob("engram-table-*")))
        self.assertFalse((owner_root / "r0").exists())

    def test_matching_source_stamps_every_output_and_logs_verification(self):
        index = (self.src / INDEX).read_bytes()
        self.out.mkdir()
        self.invoke()
        identity = {"index_sha256": hashlib.sha256(index).hexdigest(), "commit": self.commit}
        for rank in range(4):
            rank_index = self.index(rank)
            expected = identity | {"rank": rank, "tp_size": 4}
            self.assertEqual(rank_index["metadata"][pack.CHECKPOINT], expected)
            directory = self.out / f"r{rank}"
            for filename in set(rank_index["weight_map"].values()):
                _, _, metadata = pack.read_safetensors_header(directory / filename, include_metadata=True)
                self.assertEqual(json.loads(metadata[pack.CHECKPOINT]), expected, filename)
            self.assertEqual(json.loads((directory / pack.TOKEN_MAP).read_bytes())[pack.CHECKPOINT], expected)
        log, = self.out.glob("pack-build-*.log")
        contents = log.read_text()
        self.assertIn("source index audit:", contents)
        self.assertIn("verified 9 weight files", contents)
        self.assertIn(identity["index_sha256"], contents)

    def test_full_build_leaves_occupied_output_untouched(self):
        self.invoke()
        before = {path: path.read_bytes() for path in self.out.rglob("*") if path.is_file()}
        self.assert_rejected("a full build requires a new or empty output directory")
        self.assertEqual({path: path.read_bytes() for path in self.out.rglob("*") if path.is_file()}, before)

    def test_second_builder_cannot_enter_after_both_observe_empty_output(self):
        shard = pack.shard

        def build(args, *rest):
            # The second builder already observed the empty directory before
            # this first builder acquired the exclusive build log.
            with mock.patch.object(Path, "iterdir", return_value=iter(())):
                self.assert_rejected("use a new directory", "--allow-unverified")
            shard(args, *rest)

        with mock.patch.object(pack, "shard", side_effect=build) as called:
            self.invoke()
        self.assertEqual(called.call_count, 1)
        self.assertIn(pack.CHECKPOINT, self.index(0)["metadata"])

    def test_rejects_changed_or_missing_selected_source_without_publishing(self):
        selected = self.src / "embedding.safetensors"
        raw = selected.read_bytes()
        selected.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        self.assert_rejected("embedding.safetensors: source SHA-256 does not match")
        self.assertFalse(list(self.out.glob("r*")))
        self.out = self.root / "missing-weight-pack"
        selected.unlink()
        self.assert_rejected("embedding.safetensors")
        self.assertFalse(list(self.out.glob("r*")))
        self.out = self.root / "changed-json-pack"
        selected.write_bytes(raw)
        config = self.src / "tokenizer_config.json"
        config.write_bytes(config.read_bytes() + b"\n")
        self.assert_rejected("tokenizer_config.json: source SHA-256 does not match")
        self.assertFalse(list(self.out.glob("r*")))

    def test_allow_unverified_builds_and_transfers_without_stamps(self):
        bundle = self.root / "unverified-transfer"
        selected = self.src / "embedding.safetensors"
        raw = selected.read_bytes()
        selected.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        self.invoke("--allow-unverified")
        self.assertNotIn(pack.CHECKPOINT, self.index(0)["metadata"])
        for filename in set(self.index(0)["weight_map"].values()):
            _, _, metadata = pack.read_safetensors_header(self.out / "r0" / filename, include_metadata=True)
            self.assertNotIn(pack.CHECKPOINT, metadata)
        self.assertNotIn(pack.CHECKPOINT, json.loads((self.out / "r0" / pack.TOKEN_MAP).read_bytes()))
        self.invoke("--allow-unverified", "--repair-engram", "--repair-rank", "0",
                    "--export-engram-small", str(bundle))
        self.assertNotIn(pack.CHECKPOINT, json.loads((bundle / pack.TOKEN_MAP).read_bytes()))
        _, _, metadata = pack.read_safetensors_header(bundle / pack.SMALL_FILE, include_metadata=True)
        self.assertNotIn(pack.CHECKPOINT, metadata)
        repair = ["--engram-small-from", str(bundle), "--out-root", str(self.out),
                  "--repair-engram", "--repair-rank", "1"]
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as exc:
            pack.main(repair)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("Engram transfer has no checkpoint identity", stderr.getvalue())
        with redirect_stdout(io.StringIO()):
            pack.main([*repair, "--allow-unverified"])

    def test_repair_refuses_wrong_table_without_inheriting_destination_stamp(self):
        self.invoke()
        destination = self.out / "r1" / pack.SMALL_FILE
        old_small = destination.read_bytes()
        old_index = (destination.parent / INDEX).read_bytes()
        source_table = self.table_files[0]
        raw = source_table.read_bytes()
        source_table.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        self.assert_rejected(f"{source_table.name}: source SHA-256 does not match", "--repair-engram")
        self.assertEqual(destination.read_bytes(), old_small)
        self.invoke("--repair-engram", "--allow-unverified")
        _, _, metadata = pack.read_safetensors_header(destination, include_metadata=True)
        self.assertNotIn(pack.CHECKPOINT, metadata)
        self.assertEqual((destination.parent / INDEX).read_bytes(), old_index)

    def test_refuses_near_miss_vision_name_instead_of_silently_excluding_it(self):
        name = "vision.blocks.32.norm1.weight"
        self.wm[name] = self.wm["vision.blocks.0.norm1.weight"]
        self.write_index()
        self.assert_rejected(f"unexpected omissions from source index: {name}")

    def test_audit_rejects_unindexed_tensor_visible_in_rank_header(self):
        write = pack.write_safetensors

        def write_with_extra(path, tensors, checkpoint):
            if path == self.out / "r3" / "base.safetensors":
                tensors = {**tensors, "unindexed.weight": tensor("BF16", [1])}
            write(path, tensors, checkpoint)

        with mock.patch.object(pack, "write_safetensors", write_with_extra):
            self.assert_rejected("r3/base.safetensors header audit: missing=[], extra=['unindexed.weight']")

    def test_refuses_split_engram_table_files(self):
        name = "layers.0.engram.embed.scale"
        self.source_file("split-scale.safetensors", {name: tensor("F8_E8M0", [3, 1])})
        self.write_index()
        self.assert_rejected("layers.0.engram: embed.weight and embed.scale must share a source file")

    def test_repair_rejects_backbone_file_exposing_hidden_engram_table(self):
        path = self.legacy_rank(3)
        pack.write_safetensors(path, {
            "layers.0.attn_norm.weight": tensor("BF16", [32]),
            "layers.1.attn_norm.weight": tensor("BF16", [32]),
            "layers.0.engram.embed.weight": tensor("F8_E4M3", [3, 32]),
        })
        self.assert_rejected("cannot repair r3: Engram shares backbone shard", "--repair-engram", "--repair-rank", "3")

    def test_refuses_unconsumed_expert_name(self):
        name = "layers.0.ffn.experts.2.w1.weight"
        self.wm[name] = "scattered-experts.safetensors"
        self.write_index()
        self.assert_rejected(f"unexpected omissions in layers.0: {name}")

    def test_partial_pack_excludes_unselected_backbone_and_mtp(self):
        self.invoke("--layers", "0")
        visible = self.visible(0)
        self.assertIn("layers.0.engram.embed.weight", visible)
        self.assertFalse(any(name.startswith(("layers.1.", "mtp.")) for name in visible))

    def test_requires_all_six_engram_names_per_configured_layer(self):
        name = "layers.1.engram.k_weight"
        del self.wm[name]
        self.write_index()
        self.assert_rejected(f"missing Engram tensors from official index: {name}", "--layers", "0")

    def test_rejects_raw_vocabulary_mismatch(self):
        self.cfg["vocab_size"] = 12
        self.write_config()
        self.assert_rejected("tokenizer vocabulary mismatch: got 8, expected 12", "--allow-unverified")

    def test_rejects_mismatched_compressed_vocabulary(self):
        self.cfg["engram_compressed_vocab_size"] = 8
        self.write_config()
        self.assert_rejected("compressed vocabulary mismatch: got 7, expected 8", "--allow-unverified")


if __name__ == "__main__":
    unittest.main()
