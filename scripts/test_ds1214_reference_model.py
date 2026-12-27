import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ds1214_reference import Checkpoint, main as cli_main
from ds1214_reference_model import Reference, engram_ids, engram_layout, sparse_attention


class ReferenceModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def fixture(self, path, *, shape_sensitive=False):
        cfg = dict(vocab_size=99092, dim=32, n_layers=4, n_heads=2, head_dim=32, rope_head_dim=16,
                   q_lora_rank=32, o_groups=2, o_lora_rank=32, norm_eps=1e-20, window_size=3,
                   compress_ratios=[0, 2, 1, 1], kv_source_layers=[1, 2], index_source_layers=[1, 2, 3],
                   index_n_heads=2, index_head_dim=32, index_topk=2, candidate_source_layer=2,
                   candidate_topk_blocks=2, candidate_block_size=2, rope_theta=10000, compress_rope_theta=160000,
                   original_seq_len=65536, rope_factor=16, beta_fast=32, beta_slow=1,
                   hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=20, swiglu_limit=1.5,
                   n_routed_experts=3, n_activated_experts=2, route_scale=1.5, score_func='sqrtsoftplus',
                   engram_layer_ids=[1], engram_num_embeddings=[23], engram_vocab_size=5, engram_n_heads=1,
                   engram_head_dim=32, engram_max_ngram_size=4, engram_compressed_vocab_size=99092, engram_pad_id=2)
        rng = torch.Generator().manual_seed(410)
        weights = {}
        weight_map = {}

        def gaussian(shape, scale=0.15):
            return torch.randn(shape, generator=rng) * scale

        def plain(name, shape, dtype=torch.bfloat16):
            weights[name] = gaussian(shape).to(dtype)

        def norm(name):
            weights[name + '.weight'] = (1 + gaussian((32,))).bfloat16()

        def quant(name, n, k, fp4=False):
            if fp4:
                code = torch.randint(-128, 128, (n, k // 2), dtype=torch.int8, generator=rng)
                scales = (n, k // 32)
                exponent = 122
            else:
                code = gaussian((n, k), 64).to(torch.float8_e4m3fn)
                scales = (n // 32, k // 32)
                exponent = 118
            weights[name + '.weight'] = code
            weights[name + '.scale'] = torch.full(scales, exponent, dtype=torch.uint8)

        def flush(filename):
            save_file(weights, path / filename)
            weight_map.update({name: filename for name in weights})
            weights.clear()

        plain('embed.weight', (cfg['vocab_size'], 32))
        if shape_sensitive:
            weights['embed.weight'][[27, 8]] = 1
        plain('head.weight', (cfg['vocab_size'], 32))
        norm('norm')
        flush('shared.safetensors')
        for lid, ratio in enumerate(cfg['compress_ratios']):
            layer = f'layers.{lid}'
            attn = layer + '.attn'
            plain(attn + '.attn_sink', (2,), torch.float32)
            for name in ('wq_a', 'wkv'):
                quant(f'{attn}.{name}', 32, 32)
            quant(attn + '.wq_b', 64, 32)
            quant(attn + '.wo_a', 64, 32)
            quant(attn + '.wo_b', 32, 64)
            norm(attn + '.q_norm')
            norm(attn + '.kv_norm')
            if lid in cfg['kv_source_layers']:
                plain(attn + '.compressor.wkv.weight', (32, 32))
                if ratio == 2:
                    plain(attn + '.compressor.wgate.weight', (32, 32))
                norm(attn + '.compressor.norm')
                plain(attn + '.indexer.wk.weight', (32, 32))
                norm(attn + '.indexer.k_norm')
            if lid in cfg['index_source_layers']:
                quant(attn + '.indexer.wq_b', 64, 32)
                plain(attn + '.indexer.weights_proj.weight', (2, 32))
            for name in ('attn', 'ffn'):
                norm(f'{layer}.{name}_norm')
                plain(f'{layer}.hc_{name}_fn', (24, 128), torch.float32)
                plain(f'{layer}.hc_{name}_scale', (3,), torch.float32)
                plain(f'{layer}.hc_{name}_base', (24,), torch.float32)
                if shape_sensitive and lid == 0 and name == 'attn':
                    # Cancellation makes different GEMM reduction orders observable.
                    mix = weights[f'{layer}.hc_{name}_fn'][4:8].zero_()
                    mix[:, [0, 7, 8]] = torch.tensor([2**25, 1, -(2**25)], dtype=torch.float32)
                    weights[f'{layer}.hc_{name}_scale'][1] = 1
            ffn = layer + '.ffn'
            plain(ffn + '.gate.weight', (3, 32))
            plain(ffn + '.gate.bias', (3,), torch.float32)
            for expert in ('shared_experts', 'experts.0', 'experts.1', 'experts.2'):
                for name in ('w1', 'w2', 'w3'):
                    quant(f'{ffn}.{expert}.{name}', 32, 32, fp4=expert.startswith('experts.'))
            if lid == 1:
                engram = layer + '.engram'
                weights[engram + '.embed.weight'] = gaussian((23, 32), 32).to(torch.float8_e4m3fn)
                weights[engram + '.embed.scale'] = torch.full((23, 1), 119, dtype=torch.uint8)
                quant(engram + '.wkv', 160, 96)
                plain(engram + '.q_weight', (4, 32))
                plain(engram + '.k_weight', (4, 32))
            flush(f'layer{lid}.safetensors')
        (path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}))
        sidecar = path / 'test-map.json'
        sidecar.write_text(json.dumps({'token_map': list(range(cfg['vocab_size']))}))
        return cfg, sidecar

    def test_exact_checkpoint_text_pass(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()) as progress:
            path = Path(tmp) / 'checkpoint'
            path.mkdir()
            cfg, sidecar = self.fixture(path)
            ckpt = Checkpoint(path)
            model = Reference(ckpt, cfg, 'cpu', token_map=sidecar)
            text = [27, 8, 314, 105, 71, 19, 62]
            # Keep key counts fixed when perturbing the suffix; official topk's
            # tie choices can change with matrix width even with a causal mask.
            # The isolated one-token input has no completed ratio-2 group.
            result, alternate, single = model.score_many([text, text[:4] + [120, 48, 73], [2]],
                                                         layers=True, positions=[0])
            full = model.score(text, layers=True, positions=[0, 3, 6])
            self.assertEqual(full['tokens'], text)
            self.assertIsNone(full['logprobs'][0])
            self.assertIsNone(full['top5'][0])
            self.assertEqual(full['hidden'].shape, (4, 3, 4, 32))
            self.assertEqual(full['hidden'].dtype, torch.bfloat16)
            self.assertEqual(single['logprobs'], [None])
            self.assertEqual(single['top5'], [None])
            torch.testing.assert_close(full['hidden'][:, 0], result['hidden'][:, 0])
            torch.testing.assert_close(torch.tensor(result['logprobs'][1:4]), torch.tensor(alternate['logprobs'][1:4]))
            torch.testing.assert_close(torch.tensor(full['logprobs'][1:]), torch.tensor(result['logprobs'][1:]))
            self.assertNotEqual(alternate['logprobs'][4], result['logprobs'][4])
            torch.testing.assert_close(torch.tensor(full['layer_norms'])[:, [0, 3, 6]],
                                       full['hidden'].float().flatten(-2).norm(dim=-1))
            self.assertTrue(all(len(row) == 5 for row in full['top5'][1:]))
            for row in full['top5'][1:]:
                values = [entry['logprob'] for entry in row]
                self.assertEqual(values, sorted(values, reverse=True))
            raw = Reference(ckpt, cfg, 'cpu', activation_rounding=False, token_map=sidecar).score(text, positions=[0, 6])
            self.assertGreater((raw['hidden'].float() - full['hidden'][:, [0, 2]].float()).abs().max().item(), 0.001)

            config_file, tokens_file, output, hidden = (
                path.parent / n for n in ('cfg.json', 'tokens.json', 'output.json', 'hidden.pt'))
            config_file.write_text(json.dumps(cfg))
            tokens_file.write_text(json.dumps({'read': {'varied 7': {'ids': text}, 'varied 1': {'ids': [2]}}}))
            # Same identity mapping as the sidecar used above; the CLI must
            # derive it from tokenizer.json when no override is given.
            Tokenizer(WordLevel({f'token{i}': i for i in range(cfg['vocab_size'])})).save(
                str(path / 'tokenizer.json'))
            cli_main(['score', '--checkpoint', str(path), '--config', str(config_file), '--tokens', str(tokens_file),
                      '--read-case', 'varied 1', '--read-case', 'varied 7', '--output', str(output),
                      '--device', 'cpu', '--layer-norms',
                      '--hidden-output', str(hidden), '--hidden-case', 'varied 7', '--position', '6'])
            payload = json.loads(output.read_text())
            self.assertEqual(payload['release'], 'unknown')
            self.assertEqual(payload['mode'], 'official')
            self.assertEqual(payload['execution_mode'], 'serial-singleton-v1')
            self.assertEqual([s['name'] for s in payload['sequences']], ['varied 1', 'varied 7'])
            self.assertEqual(payload['sequences'][1]['logprobs'], full['logprobs'])
            self.assertNotIn('hidden', payload['sequences'][1])
            dump = torch.load(hidden, weights_only=True)
            self.assertEqual(dump['positions'], [6])
            self.assertIsNone(dump['sequences'][0])
            torch.testing.assert_close(dump['sequences'][1], full['hidden'][:, 2:3])
            self.assertIn('first-three-layer estimate:', progress.getvalue())
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            self.assertEqual(hidden.stat().st_mode & 0o777, 0o600)

    def test_text_scores_and_hidden_are_independent_of_other_cases(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            path = Path(tmp)
            cfg, sidecar = self.fixture(path, shape_sensitive=True)
            model = Reference(Checkpoint(path), cfg, 'cpu', token_map=sidecar)
            a = [27, 8]
            b = [301 + (i * 31) % 739 for i in range(41)]
            c = [101 + (i * 17) % 919 for i in range(67)]
            positions = [0, 1]
            texts = (a, b, c)
            alone = [model.score(text, layers=True, positions=positions) for text in texts]
            for layout in ((0, 1, 2), (2, 1, 0), (1, 0, 2, 0, 1)):
                with self.subTest(layout=layout):
                    results = model.score_many([texts[i] for i in layout], layers=True, positions=positions)
                    for i, record in zip(layout, results, strict=True):
                        self.assertTrue(torch.equal(record.pop('hidden'), alone[i]['hidden']))
                        self.assertEqual(record, {k: v for k, v in alone[i].items() if k != 'hidden'})

    def test_engram_sidecar_rejects_noninteger_ids_before_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cfg, sidecar = self.fixture(path)
            checkpoint = Checkpoint(path)
            payload = json.loads(sidecar.read_text())
            for value in (4.5, True, -1):
                with self.subTest(value=value):
                    payload['token_map'][3] = value
                    sidecar.write_text(json.dumps(payload))
                    with self.assertRaisesRegex(ValueError, 'Engram token map does not match'):
                        Reference(checkpoint, cfg, 'cpu', token_map=sidecar)

    def test_engram_offsets_and_left_padding(self):
        cfg = dict(engram_layer_ids=[1], engram_num_embeddings=[23], engram_vocab_size=5,
                   engram_n_heads=1, engram_max_ngram_size=4, engram_compressed_vocab_size=99092)
        meta = engram_layout(cfg)[1]
        # Independent arithmetic for two positions; each successive n-gram has
        # disjoint row numbers, and no last sequence token is used as padding.
        expected = []
        m = [76632096046245, 4839876093313, 35959672319349, 73987337458391]
        for context in ([7, 2, 2, 2], [6, 7, 2, 2]):
            p = [a*b for a, b in zip(context, m)]
            expected.append([(p[0] ^ p[1]) % 5, 5 + (p[0] ^ p[1] ^ p[2]) % 7,
                             12 + (p[0] ^ p[1] ^ p[2] ^ p[3]) % 11])
        self.assertEqual(engram_ids(torch.tensor([7, 6]), torch.arange(20), 2, meta).tolist(), expected)

    def test_sparse_attention_sink_and_tile_rounding(self):
        q = torch.tensor([[[2.0]]], dtype=torch.bfloat16)
        kv = torch.tensor([[-0.625], [0.25], [2.125]], dtype=torch.bfloat16)
        indices = torch.tensor([[0] + [-1]*62 + [1, 2]])
        sink = torch.tensor([0.75])
        # Tile 0 produces exps relative to 0.5. Tile 1 updates max to 4.25.
        a, b, rescale = torch.tensor([-1.75, 0, -3.75]).exp()
        numer = (-0.625 * a.bfloat16().float() + 0.25 * b) * rescale + 2.125
        denom = (a+b)*rescale + 1 + torch.tensor(-3.5).exp()
        self.assertEqual(sparse_attention(q, kv, sink, indices).item(), (numer/denom).bfloat16().item())
        self.assertEqual(sparse_attention(q, kv, sink, torch.tensor([[-1]])).item(), 0)


if __name__ == '__main__':
    unittest.main()
