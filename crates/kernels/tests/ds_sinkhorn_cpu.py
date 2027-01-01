"""Run the production mHC finish functions on the CPU: python3 crates/kernels/tests/ds_sinkhorn_cpu.py."""

import os
from pathlib import Path
import subprocess
import tempfile


SOURCE = Path(__file__).resolve().parents[1] / "csrc/ds_kernels.cu"
FUNCTIONS = (
    "ds_mhc_sinkhorn_sum4",
    "ds_mhc_sinkhorn_finish",
    "ds_mhc_sinkhorn_finish_split_kernel",
    "ds_mhc_sinkhorn_finish_kernel",
)


def run(source, prelude):
    bodies = []
    for name in FUNCTIONS:
        start = source.index(f" {name}(")
        start = source.rindex("\n", 0, start) + 1
        if name == "ds_mhc_sinkhorn_sum4":
            start = source.rindex("static constexpr unsigned DS_MHC_MATRIX_LANES", 0, start)
        end = source.index("\n}\n", start) + 2
        bodies.append(source[start:end])
    with tempfile.TemporaryDirectory() as tmp:
        cpp = Path(tmp) / "test.cc"
        exe = Path(tmp) / "test"
        cpp.write_text(prelude + "\n".join(bodies) + CASES)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-ffp-contract=off",
                        "-pthread", str(cpp), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=10)


# Emulate warp and subwarp shuffles. The barrier after the read prevents the
# next shuffle from overwriting what a slower lane can still see.
HOST = r"""
#include <array>
#include <barrier>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <thread>
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
thread_local struct { int x; } threadIdx, blockIdx;
std::barrier matrix_barrier(16), warp_barrier(32);
float matrix_lanes[32], warp_lanes[32];
float __shfl_sync(unsigned mask, float value, int src) {
    bool full = mask == 0xFFFFFFFFu;
    if ((!full && mask != 0x00FFFF00u) || src < 0 || src >= 32 ||
        (!full && (src < 8 || src >= 24 || threadIdx.x < 8 || threadIdx.x >= 24))) std::abort();
    auto& barrier = full ? warp_barrier : matrix_barrier;
    float* lanes = full ? warp_lanes : matrix_lanes;
    lanes[threadIdx.x] = value;
    barrier.arrive_and_wait();
    float out = lanes[src];
    barrier.arrive_and_wait();
    return out;
}
float rsqrtf(float x) { return 1.0f / sqrtf(x); }
"""

CASES = r"""
struct Mix { std::array<float, 4> pre, post; std::array<float, 16> comb; };
void check(float got, float expected, float tol, const char* field) {
    if (!(std::fabs(got - expected) <= tol)) {
        std::cerr << field << ": expected " << expected << ", got " << got << "\n";
        std::exit(1);
    }
}
int main() {
    constexpr float eps = 1e-6f;
    float scale[] = {1, 0.5f, 1};
    float base[24] = {};
    // Row offsets of +100 and -100 must cancel in the initial row softmax.
    // The asymmetric matrix distinguishes column-last from row-last.
    float raw[] = {-120, 0, 1, -3, 0, 2, -2, 4,
                   102, 101, 100, 99, -101, -100, -99, -98,
                   0, 2, -1, 1, -2, 0, 1, 2, 0.5f};
    float partials[4 * 25] = {};
    for (int lane = 0; lane < 24; ++lane) {
        partials[lane] = raw[lane];
        partials[25 + lane] = raw[lane];
        raw[lane] *= 2;
    }
    for (int part = 0; part < 4; ++part) partials[25 * part + 24] = 4;
    for (int iterations : {1, 20}) {
        Mix split{}, ordinary{}, ordinary_sumsq{};
        {
            std::array<std::jthread, 32> warp;
            for (int lane = 0; lane < 32; ++lane) warp[lane] = std::jthread([&, lane] {
                threadIdx.x = lane;
                ds_mhc_sinkhorn_finish_split_kernel(raw, raw + 24, scale, base,
                    split.pre.data(), split.post.data(), split.comb.data(), 1, iterations, eps);
                ds_mhc_sinkhorn_finish_kernel(raw, scale, base, ordinary.pre.data(),
                    ordinary.post.data(), ordinary.comb.data(), 1, iterations, eps, 4, 0, 0);
                ds_mhc_sinkhorn_finish_kernel(partials, scale, base, ordinary_sumsq.pre.data(),
                    ordinary_sumsq.post.data(), ordinary_sumsq.comb.data(), 1, iterations, eps, 4, 0, 1);
            });
        }
        // FP64 evaluation of the pinned reference at the fixture above.
        check(split.pre[0], 0.000001f, 0, "closed pre gate");
        check(split.pre[1], 0.500001f, 0, "pre gate epsilon");
        check(split.post[1], 1.46211716f, 1.2e-7f, "scaled post gate");
        check(split.comb[0], iterations == 1 ? 0.83068709f : 0.74894206f, 2e-6f, "comb[0,0]");
        check(split.comb[13], iterations == 1 ? 0.08415970f : 0.10165969f, 2e-6f, "comb[3,1]");
        for (const Mix* other : {&ordinary, &ordinary_sumsq}) {
            for (int i = 0; i < 4; ++i) {
                check(split.pre[i], other->pre[i], 0, "pre layout parity");
                check(split.post[i], other->post[i], 0, "post layout parity");
            }
            for (int i = 0; i < 16; ++i) check(split.comb[i], other->comb[i], 0, "comb layout parity");
        }
    }
}
"""

if __name__ == "__main__":
    run(SOURCE.read_text(), HOST)
    print("PASS: Sinkhorn pre/post/comb, packed and split-K layouts (1 and 20 iterations)")
