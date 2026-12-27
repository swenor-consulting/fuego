"""CPU arithmetic tests for the DeepSeek reference, without a model checkpoint."""

import math
import unittest

import torch

from scripts.ds1214_reference_math import act4, act8, decode_e8m0, decode_weight, rms, rope_freqs, rotate


class ReferenceMathTests(unittest.TestCase):
    def assertExact(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_act8_rounds_ties_per_row_and_group(self):
        x = torch.zeros((2, 64), dtype=torch.bfloat16)
        x[0, :6] = torch.tensor([448, 1.0625, 1.1875, 2**-10, 3 * 2**-10, -2**-10])
        x[0, 32:36] = torch.tensor([224, 2**-10, 0.53125, 0.59375])
        x[1, :2] = torch.tensor([225, 2**-10])
        got = act8(x)
        expected = torch.zeros(x.shape, dtype=torch.float32)
        expected[0, :6] = torch.tensor([448, 1, 1.25, 0, 2**-8, -0.0])
        expected[0, 32:36] = torch.tensor([224, 2**-10, 0.5, 0.625])
        expected[1, 0] = 224  # Just above 448 * 2^-1; round the scale up to 1.
        self.assertExact(got, expected)
        self.assertTrue(torch.signbit(got[0, 5]).item())

    def test_act8_floor_and_disable(self):
        x = torch.zeros(32, dtype=torch.bfloat16)
        x[:4] = torch.tensor([2**-32, 3 * 2**-32, -2**-32, -0.0])
        # ceil(log2(1e-4/448)) = -22, so the first quantization step is 2^-31.
        expected = torch.zeros(32, dtype=torch.float32)
        expected[:4] = torch.tensor([0.0, 2**-30, -0.0, -0.0])
        got = act8(x)
        self.assertExact(got, expected)
        self.assertExact(torch.signbit(got), torch.signbit(expected))
        self.assertExact(act8(x, enabled=False), x.float())

    def test_act4_even_codes_at_every_midpoint(self):
        x = torch.tensor([6, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], dtype=torch.bfloat16)
        x = torch.stack((x, -x))
        expected = torch.tensor([6, 0, 1, 1, 2, 2, 4, 4], dtype=torch.bfloat16)
        expected = torch.stack((expected, -expected))
        for e4m3 in (False, True):
            with self.subTest(e4m3=e4m3):
                got = act4(x, 8, e4m3=e4m3)
                self.assertExact(got, expected)
                self.assertExact(torch.signbit(got), torch.signbit(expected))

    def test_act4_e8m0_scale_floor_and_round_up(self):
        x = torch.tensor(
            [2**-128, -3 * 2**-128, 0, -0.0, 6, 0.5, 0.75, -0.75, 6.03125, 0.5, 0.75, -0.75],
            dtype=torch.bfloat16,
        )
        expected = torch.tensor([0, -2**-126, 0, -0.0, 6, 0.5, 1, -1, 6, 0, 1, -1], dtype=x.dtype)
        self.assertExact(act4(x, 4, e4m3=False), expected)
        self.assertExact(act4(x, 4, e4m3=False, enabled=False), x)

    def test_act4_e4m3_scale_ties_floor_and_saturation(self):
        # The first scales sit exactly halfway between E4M3 values. The last
        # group exercises the finite-saturating E4M3 scale and E2M1 value casts.
        x = torch.tensor([6.375, 0.75, 7.125, 0.9375, 2**-11, 3 * 2**-11, 6000, -6000])
        expected = torch.tensor([6.0, 1.0, 7.5, 1.25, 0.0, 2**-9, 2688, -2688])
        self.assertExact(act4(x, 2, e4m3=True), expected)

    def test_decode_e8m0_includes_zero_byte_and_nan(self):
        x = torch.arange(256, dtype=torch.uint8).reshape(16, 16).T
        expected = torch.tensor([math.ldexp(1, i - 127) for i in range(255)] + [math.nan]).reshape(16, 16).T
        encodings = (x, x.view(torch.int8))
        if hasattr(torch, "float8_e8m0fnu"):
            encodings += (x.view(torch.float8_e8m0fnu),)
        for encoded in encodings:
            with self.subTest(dtype=encoded.dtype):
                torch.testing.assert_close(decode_e8m0(encoded), expected, rtol=0, atol=0, equal_nan=True)

    def test_decode_e4m3_scales_both_matrix_axes(self):
        scales = torch.tensor([[126, 128], [129, 130]], dtype=torch.uint8)
        for block in (32, 128):
            with self.subTest(block=block):
                weight = torch.ones((2 * block, 2 * block))
                weight[block - 1, block - 1] = -448
                weight[block, block] = 2**-9
                weight[block, block - 1] = -2
                got = decode_weight(weight.to(torch.float8_e4m3fn), scales)
                expected = torch.full_like(weight, 0.5)
                expected[:block, block:] = 2
                expected[block:, :block] = 4
                expected[block:, block:] = 8
                expected[block - 1, block - 1] = -224
                expected[block, block] = 2**-6
                expected[block, block - 1] = -8
                self.assertExact(got, expected)

    def test_decode_e2m1_nibble_order_and_k32_scales(self):
        pattern = [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]
        weight = torch.tensor([pattern * 4, [0xF1] * 32], dtype=torch.uint8).view(torch.int8)
        scales = torch.tensor([[127, 128], [126, 129]], dtype=torch.uint8)
        got = decode_weight(weight, scales)
        codes = [0.0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
        expected = torch.tensor([codes * 2 + [2 * v for v in codes] * 2, [0.25, -3] * 16 + [2, -24] * 16])
        self.assertExact(got, expected)
        self.assertExact(torch.signbit(got), torch.signbit(expected))

    def test_quantizers_accept_empty_dimensions_and_reject_bad_groups(self):
        for shape in ((0, 64), (2, 0)):
            with self.subTest(shape=shape):
                x = torch.empty(shape, dtype=torch.bfloat16)
                self.assertExact(act8(x), x.float())
                self.assertExact(act4(x, 16, e4m3=True), x)
        with self.assertRaises(ValueError):
            act8(torch.ones(31))
        with self.assertRaises(ValueError):
            act4(torch.ones(8), 0, e4m3=False)
        with self.assertRaises(ValueError):
            decode_weight(torch.zeros((2, 16), dtype=torch.int8), torch.zeros((1, 1), dtype=torch.uint8))

    def test_rms_uses_epsilon_inside_root_and_applies_weight_after(self):
        x = torch.tensor([[3, 4], [-4, 3]], dtype=torch.bfloat16)
        weights = torch.tensor([2, -0.5], dtype=torch.bfloat16)
        expected = torch.tensor([[1.5, -0.5], [-2, -0.375]], dtype=x.dtype)
        self.assertExact(rms(x, weights, eps=3.5), expected)

    def test_rope_freqs_use_compressed_base_and_yarn_ramp(self):
        cfg = dict(rope_head_dim=8, rope_theta=256, compress_rope_theta=16, original_seq_len=32,
                   rope_factor=4, beta_fast=4, beta_slow=1)
        for compressed, angular in ((False, [1, 0.25, 0.0625, 0.015625]),
                                    (True, [1, 0.375, 0.125, 0.03125])):
            with self.subTest(compressed=compressed):
                # In the compressed case, beta_fast gives low=0 and beta_slow high=3.
                expected = torch.tensor([[complex(math.cos(p * v), math.sin(p * v)) for v in angular]
                                         for p in range(4)], dtype=torch.complex64)
                torch.testing.assert_close(rope_freqs(cfg, 4, compressed, "cpu"), expected)
        self.assertExact(rope_freqs(cfg, 0, False, "cpu"), torch.empty((0, 4), dtype=torch.complex64))

    def test_rotate_preserves_prefix_and_broadcasts_across_heads(self):
        freqs = torch.tensor([[1j, -1j], [-1, 1j]], dtype=torch.complex64)
        x = torch.tensor([[99, 2, 3, 4, 5], [98, 6, 7, 8, 9]], dtype=torch.float32)
        expected = torch.tensor([[99, -3, 2, 5, -4], [98, -6, -7, -9, 8]], dtype=x.dtype)
        self.assertExact(rotate(x, freqs), expected)
        self.assertExact(rotate(expected, freqs, inverse=True), x)
        heads = torch.stack((x, x * 2), dim=1).bfloat16()
        both = torch.stack((expected, expected * 2), dim=1).bfloat16()
        self.assertExact(rotate(heads, freqs), both)
        self.assertExact(rotate(heads.unsqueeze(0), freqs), both.unsqueeze(0))


if __name__ == "__main__":
    unittest.main()
