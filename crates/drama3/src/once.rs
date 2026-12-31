//! BF16 products of the prompt passes, every sum rounded once.
//!
//! From 16 rows on they go through cuBLASLt. With a BF16 output it cuts the inputs of some shapes into parts and rounds
//! after each, for example eight times for the 4096 x 2048 weights of the linear attention at 17 to 32 rows, which doubles
//! the error. There it gives FP32 instead, and that is rounded. At all other shapes the library's own BF16 output has the
//! same bytes in 13.1.1 and is kept, because it is quicker.

use crate::ffi::*;
use fuego_kernels::*;
use std::ffi::c_void;

/// Rows of the FP32 buffer. cuBLASLt 13.1.1 rounds between at 96 rows and less only; more would go in pieces.
const ROWS: usize = 128;
/// The most outputs a weight has.
const OUTPUTS: usize = 9216;

/// The runner has no other way to a BF16 product of several rows, so the test here takes the way of the engine.
pub(crate) struct Products {
    wide: DeviceBuf,
    stream: CudaStream,
    /// See `Drama3Runner::join_prompts`.
    pub joined: bool,
}

impl Products {
    pub fn new(stream: CudaStream) -> Result<Self, String> {
        Ok(Self { wide: try_alloc(ROWS * OUTPUTS * 4)?, stream, joined: false })
    }

    /// y [t, m] = x [t, k] w [m, k]^T
    pub fn linear(&self, w: &DeviceBuf, x: *const c_void, y: *mut c_void, m: usize, k: usize, t: usize) {
        if self.joined && t > 1 {
            let rc = unsafe { fuego_d3_join_product(w.ptr, x, y, m as i32, k as i32, t as i32, self.stream) };
            assert_eq!(rc, 0, "the joined product {m} x {k} of {t} rows did not start");
            return;
        }
        assert!(m <= OUTPUTS);
        // Fewer rows do not go through the library.
        if t < 16 || unsafe { fuego_d3_rounds_between(m as i32, k as i32, t as i32) } == 0 {
            return unsafe { fuego_launch_ds_bf16_linear(w.ptr, x, std::ptr::null_mut(), y, m as i32, k as i32, t as i32, 1.0, self.stream) };
        }
        let wide = self.wide.ptr as *mut f32;
        for first in (0..t).step_by(ROWS) {
            let n = ROWS.min(t - first);
            unsafe {
                let (x, y) = ((x as *const u8).add(first * k * 2), (y as *mut u8).add(first * m * 2));
                fuego_launch_ds_bf16_linear(w.ptr, x as *const c_void, wide, std::ptr::null_mut(), m as i32, k as i32, n as i32, 1.0, self.stream);
                fuego_launch_d3_round(wide, y as *mut c_void, (n * m) as i32, self.stream);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 13.1.1
    const KNOWN: usize = 130101;

    fn device(host: &[u8]) -> DeviceBuf {
        let b = DeviceBuf::alloc(host.len());
        assert_eq!(unsafe { spark_cuda_memcpy_h2d(b.ptr, host.as_ptr() as *const c_void, host.len()) }, 0);
        b
    }

    /// What `run` writes over NaN.
    fn output(bytes: usize, run: impl FnOnce(*mut c_void)) -> Vec<u8> {
        let (b, mut host) = (device(&vec![0xFF; bytes]), vec![0u8; bytes]);
        run(b.ptr);
        assert_eq!(unsafe { spark_cuda_stream_sync(std::ptr::null_mut()) }, 0);
        assert_eq!(unsafe { fuego_cuda_last_error() }, 0);
        assert_eq!(unsafe { spark_cuda_memcpy_d2h(host.as_mut_ptr() as *mut c_void, b.ptr, bytes) }, 0);
        host
    }

    fn numbers(bytes: &[u8]) -> Vec<u16> {
        bytes.chunks_exact(2).map(|b| u16::from_ne_bytes([b[0], b[1]])).collect()
    }

    fn value(bits: u16) -> f64 {
        f32::from_bits((bits as u32) << 16) as f64
    }

    /// The BF16 number nearest to `x`, ties to even, straight from float64.
    fn nearest(x: f64) -> u16 {
        // Eight bits from 2^e on, as BF16 has them; below its smallest normal number they get fewer.
        let e = (((x.abs().to_bits() >> 52) as i32) - 1023).max(-126);
        let steps = (x.abs() * 2f64.powi(7 - e)).round_ties_even() as u16;
        assert!(e < 127 && steps <= 256, "{x} has no BF16 number");
        // 256 steps are the first number of the next exponent, and so are the bits.
        (x.is_sign_negative() as u16) << 15 | (((e + 126) as u16) << 7) + steps
    }

    #[test]
    fn nearest_is_the_only_rounding() {
        for bits in (0..0x7F00).chain(0x8000..0xFF00) {
            assert_eq!(nearest(value(bits)), bits);
            // The middle to the number after it goes to the even one, and the least bit beside the middle decides.
            let (here, next) = (value(bits), value(bits + 1));
            let middle = (here + next) / 2.0;
            assert_eq!(nearest(middle), bits + (bits & 1), "{bits:04x}");
            assert_eq!([nearest(f64::from_bits(middle.to_bits() - 1)), nearest(f64::from_bits(middle.to_bits() + 1))], [bits, bits + 1], "{bits:04x}");
        }
    }

    /// In the worst row, the share of numbers that are the exact sum rounded once.
    fn worst_row(y: &[u8], sums: &[f64], m: usize) -> f64 {
        numbers(y).chunks(m).zip(sums.chunks(m)).map(|(y, sums)| {
            y.iter().zip(sums).filter(|(&y, &sum)| y == nearest(sum)).count() as f64 / m as f64
        }).fold(1.0, f64::min)
    }

    /// `Products::linear` is what the runner calls. The library alone fails this at the shapes that round between.
    #[test]
    #[ignore = "needs a GPU"]
    fn every_product_is_rounded_once() {
        let mut state = 1u64;
        // Both signs, from 2^-7 to just below 2^-5.
        let mut made_up = |n: usize| -> Vec<u8> {
            (0..n).flat_map(|_| { state ^= state << 13; state ^= state >> 7; state ^= state << 17; (0x3C00 | (state & 0x80FF) as u16).to_ne_bytes() }).collect()
        };
        let (products, known) = (Products::new(std::ptr::null_mut()).unwrap(), unsafe { cublasLtGetVersion() } == KNOWN);
        for (m, k, t, between) in [
            (4096, 2048, 17, true), (4096, 2048, 30, true), (4096, 2048, 32, true), (2048, 4096, 48, true), (2048, 4096, 80, true),
            (2048, 6144, 48, true), (2048, 6144, 80, true), (512, 2048, 16, true),
            (4096, 2048, 15, false), (4096, 2048, 33, false), (4096, 2048, 194, false), (2048, 4096, 32, false), (2048, 4096, 97, false),
            (8192, 2048, 30, false), (9216, 2048, 30, false), (6144, 2048, 48, false), (2048, 512, 30, false), (512, 2048, 17, false), (32, 2048, 30, false),
        ] {
            let (w, x) = (made_up(m * k), made_up(t * k));
            let (dw, dx) = (device(&w), device(&x));
            let [w, x] = [w, x].map(|v| numbers(&v).into_iter().map(value).collect::<Vec<_>>());
            // Exact: every product is a multiple of 2^-28 and the sum is below 2^3.
            let sums: Vec<f64> = x.chunks(k).flat_map(|x| w.chunks(k).map(|w| w.iter().zip(x).map(|(w, x)| w * x).sum()).collect::<Vec<f64>>()).collect();
            let ours = output(t * m * 2, |y| products.linear(&dw, dx.ptr, y, m, k, t));
            let library = output(t * m * 2, |y| unsafe { fuego_launch_ds_bf16_linear(dw.ptr, dx.ptr, std::ptr::null_mut(), y, m as i32, k as i32, t as i32, 1.0, std::ptr::null_mut()) });
            let [a, b] = [&ours, &library].map(|y| worst_row(y, &sums, m));
            println!("{m} x {k}, {t} rows: rounded once {a:.4} of the worst row, by the library alone {b:.4}");
            // `max` below passes over NaN.
            assert!(numbers(&ours).into_iter().all(|y| value(y).is_finite()), "{m} x {k}, {t} rows: a number was not written");
            // The rest are sums that FP32 brings over the middle between two numbers. No number is further off than that.
            let far = numbers(&ours).iter().zip(&sums).map(|(&y, &sum)| (value(y) - sum).abs() - (value(nearest(sum)) - sum).abs()).fold(0.0, f64::max);
            assert!(far <= 1e-6, "{m} x {k}, {t} rows: a number is {far:e} further from the sum than the nearest");
            // 1 of the 32 numbers of the smallest weights is 3 %.
            assert!(a >= if m == 32 { 0.9 } else { 0.98 }, "{m} x {k}, {t} rows: not rounded once");
            // Another version may round between at other shapes.
            if !known { continue }
            if between {
                assert!(b < 0.9, "{m} x {k}, {t} rows: the library rounds once as well, so this shows nothing");
            } else {
                assert!(ours == library, "{m} x {k}, {t} rows: other bytes than the library's, which rounds once here");
            }
        }
    }

    /// Where cuBLASLt 13.1.1 rounds between.
    #[test]
    #[ignore = "needs a GPU"]
    fn the_library_rounds_between_at_known_shapes_only() {
        let version = unsafe { cublasLtGetVersion() };
        assert!(
            version == KNOWN,
            "cuBLASLt {version}, and this list is for {KNOWN}. The engine asks the library and still rounds once, but prompts may get other bytes than with {KNOWN}.",
        );
        for (m, k, known) in [
            (8192, 2048, 0..0), (4096, 2048, 17..33), (32, 2048, 0..0), (9216, 2048, 0..0), (512, 2048, 16..17),
            (6144, 2048, 0..0), (2048, 4096, 33..97), (2048, 512, 0..0), (2048, 6144, 33..97),
        ] {
            for t in 16..=1024 {
                assert_eq!(unsafe { fuego_d3_rounds_between(m, k, t) }, known.contains(&t) as i32, "{m} x {k}, {t} rows");
            }
        }
    }
}
