#!/usr/bin/env python3
"""Compare reference operations with a local copy of official inference/kernel.py on CUDA.

This diagnostic requires compatible Torch, TileLang and CUDA; reference score
and comparison do not import TileLang. It uses synthetic inputs and no weights.
"""

import argparse
import importlib.util
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-inference', type=Path, required=True,
                        help='local inference directory at the published official revision')
    args = parser.parse_args()

    import torch
    from ds1214_reference_math import act4, act8
    from ds1214_reference_model import quantized_linear, sparse_attention

    if not torch.cuda.is_available():
        parser.error('CUDA is required for the official TileLang kernels')
    spec = importlib.util.spec_from_file_location('ds1214_official_kernel', args.official_inference / 'kernel.py')
    official = importlib.util.module_from_spec(spec)
    # This stdout-only helper must not create bytecode in the supplied source tree.
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(official)
    finally:
        sys.dont_write_bytecode = old_bytecode

    torch.set_default_dtype(torch.bfloat16)  # generate.py uses BF16 output buffers
    torch.set_float32_matmul_precision('highest')
    rng = torch.Generator(device='cuda').manual_seed(410)
    bf16, e4m3, e8m0 = torch.bfloat16, torch.float8_e4m3fn, torch.float8_e8m0fnu
    failures = []

    def randn(*shape):
        return torch.randn(shape, dtype=torch.float32, device='cuda', generator=rng)

    def report(name, actual, expected, tolerance=0):
        delta = (actual.float() - expected.float()).abs()
        relative = (delta.norm() / expected.float().norm().clamp_min(1e-20)).item()
        equal = actual.eq(expected).sum().item()
        print(f'{name}: exact={equal}/{delta.numel()} relative_l2={relative:.6g} '
              f'max_abs={delta.max().item():.6g}', flush=True)
        if not relative <= tolerance:
            failures.append(name)

    with torch.inference_mode():
        x = randn(64, 96).to(bf16)
        x[0] = 0
        x[1] *= 1e-5
        x[2, :6] = torch.tensor([6, 0.25, 0.75, 1.25, -2.5, 5], device='cuda')
        ref = official.act_quant(x.clone(), 32, 'ue8m0', e8m0, True)
        report('E4M3/32 UE8M0 round-trip', act8(x).to(bf16), ref)
        for group, scale in ((32, e8m0), (16, e4m3)):
            ref = official.fp4_act_quant(x.clone(), group, True, scale)
            report(f'E2M1/{group} round-trip', act4(x, group, e4m3=scale == e4m3), ref)

        codes, scales = official.act_quant(x, 32, 'ue8m0', e8m0)
        w8 = (randn(128, 96) * 32).clamp_(-448, 448).to(e4m3)
        w8_scale = torch.randint(119, 124, (4, 3), dtype=torch.uint8, device='cuda', generator=rng).view(e8m0)
        expected = official.fp8_gemm(codes, scales, w8, w8_scale, e8m0, block_size=32)
        report('FP8 × FP8 scaled K32 GEMM', quantized_linear(x, w8, w8_scale), expected, 3e-3)
        w4 = torch.randint(-128, 128, (128, 48), dtype=torch.int8, device='cuda', generator=rng)
        w4_scale = torch.randint(119, 124, (128, 3), dtype=torch.uint8, device='cuda', generator=rng).view(e8m0)
        expected = official.fp4_gemm(codes, scales, w4.view(torch.float4_e2m1fn_x2), w4_scale, e8m0,
                                     act_block_size=32)
        report('FP8 × FP4 scaled K32 GEMM', quantized_linear(x, w4, w4_scale), expected, 3e-3)

        q, kv, sink = randn(9, 16, 128).to(bf16), randn(140, 128).to(bf16), randn(16)
        ids = torch.arange(129, dtype=torch.int32, device='cuda').expand(9, -1).clone()
        ids[0] = -1
        ids[1, 21:71:2] = -1
        expected = official.sparse_attn(q[None], kv[None], sink, ids[None], 128**-0.5)[0]
        report('BF16 sparse attention, sink and multi-tile online softmax',
               sparse_attention(q, kv, sink, ids.long()), expected, 3e-3)

    if failures:
        raise SystemExit('outside comparison tolerance: ' + ', '.join(failures))


if __name__ == '__main__':
    main()
