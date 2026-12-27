#!/usr/bin/env python3
"""CPU tests for the original-checkpoint reader and score artifact comparison."""

import hashlib
import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import ds1214_reference as cli  # noqa: E402


def envelope(logprobs=(-3, -4), best=(8, 9)):
    return {"sequences": [
        {
            "tokens": [1, 2, 3],
            "logprobs": [None, *logprobs],
            "top5": [None, *[
                [{"token_id": token, "logprob": -0.5}, {"token_id": 0, "logprob": -2}]
                for token in best
            ]],
        },
        {"tokens": [4], "logprobs": [None], "top5": [None]},
    ]}


class CompareTests(unittest.TestCase):
    def test_metrics_and_three_way_position_comparison(self):
        result = cli.compare_scores(envelope(), [
            envelope((-2, -6), (8, 7)),
            envelope((-4, -4), (6, 9)),
            envelope((-6, -5), (6, 7)),
        ])
        self.assertEqual(result["positions"], [
            {"sequence": 0, "position": 1, "nearest": [1, 2]},
            {"sequence": 0, "position": 2, "nearest": [2]},
        ])
        self.assertEqual([
            (engine["scored_positions"], engine["mean_abs_delta"],
             engine["share_above_1_nat"], engine["share_best_token_disagreement"])
            for engine in result["engines"]
        ], [(2, 1.5, 0.5, 0.5), (2, 0.5, 0.0, 0.5), (2, 2.0, 0.5, 1.0)])

    def test_no_scored_positions_has_no_rates(self):
        single = {"sequences": envelope()["sequences"][1:]}
        comparison = cli.compare_scores(single, [single])
        summary = comparison["engines"][0]
        self.assertEqual(summary["scored_positions"], 0)
        self.assertIsNone(summary["mean_abs_delta"])
        self.assertIsNone(summary["median_abs_delta"])
        self.assertIsNone(summary["share_above_1_nat"])
        self.assertEqual(comparison["nearest_by_sum_abs_delta"], [])
        self.assertEqual(comparison["positions"], [])

    def test_bitcmp_alignment_and_case_metrics(self):
        ref = envelope((-3, -4))
        ref["sequences"][0]["name"] = "varied 3"
        ref["sequences"][1]["name"] = "repeated 1"
        engine = {"label": "N1", "read": {
            "repeated 1": {"ids": [4], "values": []},
            "varied 3": {"ids": [1, 2, 3], "values": [-3.25, -2.0]},
            "ignored 2": {"ids": [9, 8], "values": [-10]},
        }, "write": {"0": ["ignored text", "stop", 12]}}
        close = envelope((-3.25, -4))
        result = cli.compare_scores(ref, [engine, close])
        self.assertEqual(result["engines"][0]["label"], "N1")
        self.assertEqual(result["nearest_by_sum_abs_delta"], [2])
        case = result["cases"][0]
        self.assertEqual((case["name"], case["token_count"]), ("varied 3", 3))
        metric = case["engines"][0]
        self.assertEqual([metric[key] for key in ("mean_abs_delta", "median_abs_delta", "share_above_0_1_nat",
                                                  "share_above_1_nat", "signed_mean_delta")],
                         [1.125, 1.125, 1.0, 0.5, 0.875])
        self.assertEqual(metric["largest_deltas"], [
            {"position": 2, "engine_minus_reference": 2.0},
            {"position": 1, "engine_minus_reference": -0.25},
        ])
        self.assertEqual(result["positions"][0]["nearest"], [1, 2])
        engine["read"]["varied 3"]["ids"][1] = 33
        with self.assertRaisesRegex(ValueError, "position 1: token ID mismatch"):
            cli.compare_scores(ref, [engine])
        del engine["read"]["varied 3"]
        with self.assertRaisesRegex(ValueError, "missing read case 0"):
            cli.compare_scores(ref, [engine])

    def test_native_prompt_scores_can_lack_best_tokens(self):
        engine = envelope((-2, -6))
        del engine["sequences"][0]["top5"]
        result = cli.compare_scores(envelope(), [engine])["engines"][0]
        self.assertEqual(result["mean_abs_delta"], 1.5)
        self.assertEqual(result["best_token_comparable_positions"], 0)
        self.assertIsNone(result["share_best_token_disagreement"])

    def test_rejects_misaligned_sequences_and_ids(self):
        short_batch = envelope()
        short_batch["sequences"].pop()
        short_sequence = envelope()
        for field in ("tokens", "logprobs", "top5"):
            short_sequence["sequences"][0][field].pop()
        changed_id = envelope()
        changed_id["sequences"][1]["tokens"][0] = 5
        for corrupted, message in (
            (short_batch, "sequence count"),
            (short_sequence, "token count"),
            (changed_id, "position 0: token ID mismatch"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                cli.compare_scores(envelope(), [corrupted])

    def test_rejects_misaligned_or_missing_scores(self):
        for field, scores, message in (
            ("logprobs", [-3, -4], "must align"),
            ("logprobs", [-7, -3, -4], "first token must be unscored"),
            ("logprobs", [None, None, -4], "finite logprob"),
            ("logprobs", [None, float("nan"), -4], "finite logprob"),
            ("top5", None, "must align"),
            ("top5", [None, [], []], "ranked candidates"),
            ("top5", [None, [{"token_id": True, "logprob": -1}], []], "invalid ranked candidate"),
        ):
            with self.subTest(field=field, message=message), self.assertRaisesRegex(ValueError, message):
                corrupted = envelope()
                corrupted["sequences"][0][field] = scores
                cli.compare_scores(envelope(), [corrupted])

    def test_compare_warns_when_mixing_reference_execution_modes(self):
        serial = dict(envelope(), checkpoint_index_sha256="fixture", execution_mode=cli.EXECUTION_MODE)
        legacy = dict(envelope(), checkpoint_index_sha256="fixture")
        with self.assertWarnsRegex(UserWarning, r"serial-singleton-v1 vs unmarked"):
            comparison = cli.compare_scores(serial, [legacy])
        self.assertEqual(comparison["engines"][0]["mean_abs_delta"], 0)

    def test_compare_cli_without_site_packages_replaces_output_privately(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            reference, engine, output = (folder / name for name in ("ref.json", "engine.json", "cmp.json"))
            reference.write_text(json.dumps(envelope()), encoding="utf-8")
            engine.write_text(json.dumps(envelope((-3, -5))), encoding="utf-8")
            output.write_text("old", encoding="utf-8")
            output.chmod(0o644)
            command = [sys.executable, "-S", str(SCRIPTS / "ds1214_reference.py"), "compare",
                       str(reference), str(engine), "--output", str(output)]
            run = subprocess.run(command, capture_output=True, text=True, timeout=5)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(output.read_text())["engines"][0]["mean_abs_delta"], 0.5)
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)

    def test_compare_rejects_four_engine_files_before_opening_them(self):
        command = [sys.executable, "-S", str(SCRIPTS / "ds1214_reference.py"), "compare",
                   "ref.json", "a.json", "b.json", "c.json", "d.json"]
        run = subprocess.run(command, capture_output=True, text=True, timeout=5)
        self.assertEqual(run.returncode, 2)
        self.assertIn("one to three engine files", run.stderr)


class OutputPathTests(unittest.TestCase):
    def test_rejects_output_collisions_before_reading_any_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            checkpoint = folder / "checkpoint"
            checkpoint.mkdir()
            external = folder / "external"
            external.mkdir()
            linked_dir = checkpoint / "linked"
            linked_dir.symlink_to(external, target_is_directory=True)
            checkpoint_alias = folder / "checkpoint-alias"
            checkpoint_alias.symlink_to(checkpoint, target_is_directory=True)
            cfg, tokens, token_map, ref, a, b, c, other_output = (
                folder / name for name in ("config", "tokens", "map", "ref", "a", "b", "c", "scores.pt"))
            tokenizer = checkpoint / "tokenizer.json"
            checkpoint_inputs = (checkpoint / cli.INDEX_NAME, tokenizer,
                                 checkpoint / "model.safetensors", external / "weights.safetensors")
            inputs = (cfg, tokens, token_map, ref, a, b, c, other_output, *checkpoint_inputs)
            for path in inputs:
                path.write_bytes(b"not valid input")
            main = [sys.executable, "-B", "-S", str(SCRIPTS / "ds1214_reference.py")]
            score = main + ["score", "--checkpoint", str(checkpoint), "--config", str(cfg),
                            "--tokens", str(tokens), "--token-map", str(token_map)]
            hidden = score + ["--output", str(other_output), "--position", "0"]
            new_in_tree = (checkpoint / "new.pt", checkpoint_alias / "new.pt", external / "new.pt")
            table = (
                (score, "--output", (cfg, tokens, token_map), "an input file"),
                (hidden, "--hidden-output", (cfg, tokens, token_map), "an input file"),
                (score, "--output", checkpoint_inputs, "(the checkpoint directory|a checkpoint file)"),
                (hidden, "--hidden-output", checkpoint_inputs, "(the checkpoint directory|a checkpoint file)"),
                (score, "--output", new_in_tree, "the checkpoint directory"),
                (hidden, "--hidden-output", new_in_tree, "the checkpoint directory"),
                (hidden, "--hidden-output", (other_output,), "another output file"),
                (main + ["compare", str(ref), str(a), str(b), str(c)], "--output",
                 (ref, a, b, c), "an input file"),
                ([*main[:-1], str(SCRIPTS / "ds1214_reference_pilot.py"), "--tokenizer", str(tokenizer)],
                 "--output", (tokenizer,), "an input file"),
            )
            for command, flag, targets, diagnostic in table:
                for target in targets:
                    aliases = [target, Path("checkpoint/../" + str(target.relative_to(folder)))]
                    if target in inputs:
                        symbolic, hard = folder / "symbolic.pt", folder / "hard.pt"
                        symbolic.symlink_to(target)
                        hard.hardlink_to(target)
                        aliases += [symbolic, hard]
                    for output in aliases:
                        with self.subTest(command=command, flag=flag, output=output):
                            run = subprocess.run(command + [flag, str(output)], cwd=folder,
                                                 capture_output=True, text=True, timeout=5)
                            self.assertEqual(run.returncode, 2, run.stderr)
                            self.assertRegex(run.stderr, f"{flag} must not overlap {diagnostic}")
                            if target in inputs:
                                self.assertEqual(target.read_bytes(), b"not valid input")
                            else:
                                self.assertFalse(target.exists())
                    if target in inputs:
                        self.assertTrue(symbolic.is_symlink())
                        self.assertTrue(hard.samefile(target))
                        symbolic.unlink()
                        hard.unlink()
            self.assertEqual(other_output.read_bytes(), b"not valid input")


class ScoreInputTests(unittest.TestCase):
    def test_require_release_refuses_unknown_index_before_weight_io(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            checkpoint = folder / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / cli.INDEX_NAME).write_text('{"weight_map":{"not_loaded":"missing.safetensors"}}')
            (folder / "config.json").write_text('{"vocab_size":2}')
            (folder / "tokens.json").write_text('[[1]]')
            command = [sys.executable, "-S", str(SCRIPTS / "ds1214_reference.py"), "score",
                       "--checkpoint", str(checkpoint), "--require-release", "1017",
                       "--config", str(folder / "config.json"), "--tokens", str(folder / "tokens.json"),
                       "--output", str(folder / "out.json")]
            run = subprocess.run(command, capture_output=True, text=True, timeout=5)
            self.assertEqual(run.returncode, 2)
            self.assertIn("release=unknown", run.stderr)
            self.assertIn("does not match --require-release 1017", run.stderr)

    def test_rejects_invalid_tokens_and_hidden_positions_before_checkpoint_io(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            config, tokens = folder / "config.json", folder / "tokens.json"
            config.write_text('{"vocab_size": 10}', encoding="utf-8")
            command = [sys.executable, "-S", str(SCRIPTS / "ds1214_reference.py"), "score",
                       "--config", str(config), "--tokens", str(tokens), "--checkpoint", str(folder / "checkpoint"),
                       "--output", str(folder / "scores.json")]
            for value, options, diagnostic in (
                ([[True]], [], "integer token IDs"),
                ([[10]], [], "within vocabulary"),
                ([[]], [], "nonempty token list"),
                ([[1]], ["--position", "0"], "must be used together"),
                ([[1], [1, 2]], ["--hidden-output", str(folder / "hidden.pt"), "--position", "1"],
                 "valid in every sequence"),
            ):
                with self.subTest(value=value, options=options):
                    tokens.write_text(json.dumps(value), encoding="utf-8")
                    run = subprocess.run(command + options, capture_output=True, text=True, timeout=5)
                    self.assertEqual(run.returncode, 2)
                    self.assertIn(diagnostic, run.stderr)


class CheckpointTests(unittest.TestCase):
    def test_release_comes_from_original_index_bytes(self):
        self.assertEqual(cli.release_for_digest("74b0686a3d28" + "0" * 52), "1017")
        self.assertEqual(cli.release_for_digest("defec104573a" + "0" * 52), "1214")
        with tempfile.TemporaryDirectory() as directory:
            index = b'{"weight_map": {"embed.weight": "model.safetensors"}}\n'
            (Path(directory) / cli.INDEX_NAME).write_bytes(index)
            checkpoint = cli.Checkpoint(directory)
            self.assertEqual(checkpoint.index_sha256, hashlib.sha256(index).hexdigest())
            self.assertEqual(checkpoint.release, "unknown")

    def test_mmap_aliases_and_rows_across_shards(self):
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError as error:
            self.skipTest(f"requires torch and safetensors: {error.name}")

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            table = torch.arange(24, dtype=torch.float32).reshape(8, 3).to(torch.bfloat16)
            weight_name = "model.layers.1.self_attn.engram.embed.weight"
            scale_name = "model.layers.1.self_attn.engram.embed.weight_scale_inv"
            bias_name = "layers.1.mlp.gate.e_score_correction_bias"
            save_file({weight_name: table}, folder / "a.safetensors")
            save_file({scale_name: torch.ones(8, 1), bias_name: torch.tensor([2.0, 1.0])},
                      folder / "b.safetensors")
            (folder / cli.INDEX_NAME).write_text(json.dumps({"weight_map": {
                weight_name: "a.safetensors", scale_name: "b.safetensors", bias_name: "b.safetensors",
            }}), encoding="utf-8")
            checkpoint = cli.Checkpoint(folder)
            table_name = "layers.1.attn.engram.embed.weight"
            self.assertTrue(checkpoint.has("layers.1.attn.engram.embed.scale"))
            self.assertFalse(checkpoint.has("layers.0.attn.engram.embed.scale"))
            torch.testing.assert_close(checkpoint.get("layers.1.ffn.gate.bias"), torch.tensor([2.0, 1.0]))
            torch.testing.assert_close(checkpoint.rows(table_name, [6, 2, 3, 6, 4]), table[[6, 2, 3, 6, 4]])
            torch.testing.assert_close(checkpoint.rows(table_name, [6, 7]), table[6:])
            torch.testing.assert_close(checkpoint.rows(table_name, []), table[:0])
            for indices in ([-1], [8], [False]):
                with self.subTest(indices=indices), self.assertRaises(IndexError):
                    checkpoint.rows(table_name, indices)


if __name__ == "__main__":
    unittest.main()
