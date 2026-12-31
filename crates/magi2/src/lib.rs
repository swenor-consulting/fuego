pub mod check;
pub mod config;
pub mod pack;
pub mod stage;
#[cfg(any(feature = "cuda", test))]
mod frame;
#[cfg(any(feature = "cuda", test))]
mod routing;
#[cfg(any(feature = "cuda", test))]
mod sampler;

#[cfg(feature = "cuda")]
pub mod adapters;
#[cfg(feature = "cuda")]
pub mod cuda_ffi;
#[cfg(feature = "cuda")]
mod daemon_watch;
#[cfg(feature = "cuda")]
pub mod engine;
#[cfg(feature = "cuda")]
pub mod ring_a2a;
#[cfg(feature = "cuda")]
pub mod serve;
#[cfg(feature = "cuda")]
pub mod weights;

/// Exact CPU FP64 reference of MAGI-2's ConvRot H_256 = (H_4 ⊗ H_4 ⊗ H_4 ⊗ H_4) / 16.
pub fn convrot256_ref_f64(x: &[f64; 256]) -> [f64; 256] {
    let mut buf = *x;
    for stride in [1usize, 4, 16, 64] {
        let block = stride * 4;
        for base in (0..256).step_by(block) {
            for off in 0..stride {
                let i0 = base + off;
                let i1 = i0 + stride;
                let i2 = i1 + stride;
                let i3 = i2 + stride;
                let (a, b, c, d) = (buf[i0], buf[i1], buf[i2], buf[i3]);
                let s = a + b + c + d;
                buf[i0] = s - 2.0 * d;
                buf[i1] = s - 2.0 * c;
                buf[i2] = s - 2.0 * b;
                buf[i3] = s - 2.0 * a;
            }
        }
    }
    for v in &mut buf {
        *v /= 16.0;
    }
    buf
}

/// Scalar oracle for the unrounded INT4 product used in the W4A16 benchmark.
/// `x` is BF16 in the rotated basis; packed even columns are in the low nibble.
pub fn w4_dot_ref(x: &[u16], packed: &[i8], scale: f32) -> f32 {
    assert_eq!(x.len(), packed.len() * 2);
    let mut acc = 0.0f64;
    for (pair, &packed) in x.chunks_exact(2).zip(packed) {
        let b = i32::from(packed);
        let lo = ((b & 15) ^ 8) - 8;
        let hi = b >> 4;
        acc += f64::from(bf16_to_f32(pair[0])) * f64::from(lo);
        acc += f64::from(bf16_to_f32(pair[1])) * f64::from(hi);
    }
    (acc * f64::from(scale)) as f32
}

/// Exact CPU FP64 reference of MAGI-2's 20-iteration 4x4 Sinkhorn mHC mixing matrix.
pub fn mhc_sinkhorn20_ref_f64(logits: &[f64; 16]) -> [f64; 16] {
    let eps = 1e-12_f64;
    let mut m = [0.0_f64; 16];
    for i in 0..4 {
        let mut rmax = f64::NEG_INFINITY;
        for j in 0..4 {
            rmax = rmax.max(logits[i * 4 + j]);
        }
        let mut rsum = 0.0;
        for j in 0..4 {
            let e = (logits[i * 4 + j] - rmax).exp();
            m[i * 4 + j] = e;
            rsum += e;
        }
        for j in 0..4 {
            m[i * 4 + j] = m[i * 4 + j] / rsum + eps;
        }
    }
    for _ in 0..20 {
        for j in 0..4 {
            let s = m[j] + m[4 + j] + m[8 + j] + m[12 + j] + eps;
            for i in 0..4 {
                m[i * 4 + j] /= s;
            }
        }
        for i in 0..4 {
            let s = m[i * 4] + m[i * 4 + 1] + m[i * 4 + 2] + m[i * 4 + 3] + eps;
            for j in 0..4 {
                m[i * 4 + j] /= s;
            }
        }
    }
    m
}

#[inline]
pub fn bf16_to_f32(u: u16) -> f32 {
    f32::from_bits(u32::from(u) << 16)
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int4_even_low_nibble_signed_with_per_row_scale() {
        // [1, 2, 4, 8] dot [-8, 7, 3, -1] = 10.
        let x = [0x3f80, 0x4000, 0x4080, 0x4100];
        let packed = [0x78_i8, 0xf3_u8 as i8];
        assert_eq!(w4_dot_ref(&x, &packed, 0.25), 2.5);
        assert_eq!(w4_dot_ref(&x, &packed, 1.5), 15.0);
    }

    #[test]
    fn convrot256_is_symmetric_orthogonal_involution() {
        // Construct dense H_256 explicitly via Kronecker product and compare with Radix-4 butterfly!
        let h4 = [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ];
        let mut h16 = [[0.0; 16]; 16];
        for r1 in 0..4 {
            for c1 in 0..4 {
                for r2 in 0..4 {
                    for c2 in 0..4 {
                        h16[r1 * 4 + r2][c1 * 4 + c2] = h4[r1][c1] * h4[r2][c2];
                    }
                }
            }
        }
        let mut x = [0.0; 256];
        for i in 0..256 {
            x[i] = ((i as f64) * 0.137).sin();
        }
        let y_fast = convrot256_ref_f64(&x);
        let mut y_dense = [0.0; 256];
        for c in 0..256 {
            let (c1, c2) = (c / 16, c % 16);
            let mut sum = 0.0;
            for r in 0..256 {
                let (r1, r2) = (r / 16, r % 16);
                sum += x[r] * (h16[r1][c1] * h16[r2][c2]) / 16.0;
            }
            y_dense[c] = sum;
        }
        for i in 0..256 {
            assert!(
                (y_fast[i] - y_dense[i]).abs() < 1e-12,
                "mismatch at {i}: {} vs {}",
                y_fast[i],
                y_dense[i]
            );
        }
        // Involution: applying H_256 twice returns x!
        let x2 = convrot256_ref_f64(&y_fast);
        for i in 0..256 {
            assert!((x2[i] - x[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn sinkhorn20_is_doubly_stochastic() {
        let logits = [
            0.3, -1.2, 0.7, 2.1, -0.5, 1.4, -0.8, 0.2, 1.1, 0.0, -1.7, 0.9, -2.0, 0.6, 1.8, -0.3,
        ];
        let m = mhc_sinkhorn20_ref_f64(&logits);
        for i in 0..4 {
            let rsum: f64 = (0..4).map(|j| m[i * 4 + j]).sum();
            let csum: f64 = (0..4).map(|j| m[j * 4 + i]).sum();
            assert!((rsum - 1.0).abs() < 1e-6, "row {i} sum = {rsum}");
            assert!((csum - 1.0).abs() < 1e-6, "col {i} sum = {csum}");
        }
    }
}
