#!/usr/bin/env python3
"""Run the production TP4 BF16 reducer on a CPU cancellation fixture."""
import argparse
from pathlib import Path
import subprocess
import tempfile


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--baseline', action='store_true', help='run against the old local-first kernel')
args = parser.parse_args()
source = (Path(__file__).resolve().parents[1] / 'csrc/ds_kernels.cu').read_text()
start = source.index('__global__ void __launch_bounds__(256) ds_bf16_add4_inplace_kernel(')
end = source.index('\nvoid fuego_launch_ds_bf16_add4_inplace(', start)
fixture = r'''
#include <bit>
#include <cstdint>
#include <cstdio>
#define __global__
#define __launch_bounds__(n)
#define __restrict__
struct __nv_bfloat16 { uint16_t bits; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
struct float2 { float x, y; };
struct Dim { int x; } blockIdx{}, blockDim{256}, threadIdx{};
float __bfloat162float(__nv_bfloat16 x) { return std::bit_cast<float>(uint32_t(x.bits) << 16); }
float2 __bfloat1622float2(__nv_bfloat162 x) { return {__bfloat162float(x.x), __bfloat162float(x.y)}; }
__nv_bfloat16 __float2bfloat16(float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    return {uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16)};
}
__nv_bfloat162 __floats2bfloat162_rn(float x, float y) { return {__float2bfloat16(x), __float2bfloat16(y)}; }
'''
# The old caller presents its local buffer first, rotating the three peers.
call = '''ds_bf16_add4_inplace_kernel(partials[rank], partials[(rank + 1) % 4],
                partials[(rank + 2) % 4], partials[(rank + 3) % 4], 3);''' if args.baseline else '''
            ds_bf16_add4_inplace_kernel(partials[rank], partials[0], partials[1], partials[2], partials[3], 3);'''
main = '''
int main() {
    int failures = 0;
    for (int rank = 0; rank < 4; ++rank) {
        alignas(4) __nv_bfloat16 partials[4][4];
        constexpr float values[] = {16777216.0f, 1.0f, -16777216.0f, 1.0f};
        for (int r = 0; r < 4; ++r)
            for (int i = 0; i < 4; ++i) partials[r][i] = __float2bfloat16(values[r]);
        for (threadIdx.x = 0; threadIdx.x < 2; ++threadIdx.x) {
            CALL
        }
        for (int i = 0; i < 3; ++i) {
            if (partials[rank][i].bits != 0x3f80) {
                std::fprintf(stderr, "rank %d element %d: expected BF16 0x3f80, got 0x%04x\\n", rank, i, partials[rank][i].bits);
                ++failures;
            }
        }
    }
    return failures != 0;
}
'''.replace('CALL', call)
with tempfile.TemporaryDirectory() as temp:
    cpp = Path(temp, 'rank_reduce.cpp')
    binary = cpp.with_suffix('')
    cpp.write_text(fixture + source[start:end] + main)
    subprocess.run(['c++', '-std=c++20', '-O2', '-fno-strict-aliasing', str(cpp), '-o', str(binary)], check=True)
    subprocess.run([binary], check=True)
print('TP4 BF16 reducer: all ranks agree on paired values and the scalar tail')
