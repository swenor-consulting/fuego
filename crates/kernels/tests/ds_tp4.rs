use fuego_kernels::{
    fuego_launch_ds_bf16_sum4, fuego_launch_ds_bf16_to_wire_fp8,
    fuego_launch_ds_mhc_post_combine_tp4_fp8, fuego_launch_ds_wire_fp8_sum4_bf16,
    spark_cuda_stream_sync, DeviceBuf,
};

fn upload<const N: usize>(data: [u16; N]) -> DeviceBuf {
    let buf = DeviceBuf::alloc(N * 2);
    buf.copy_from_slice(unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), N * 2) });
    buf
}

#[test]
#[ignore = "requires a DGX Spark"]
fn ranked_collectives_round_each_fp8_partial_and_sum_in_rank_order() {
    const D: usize = 64;
    fn rows(first: u16, second: u16) -> [u16; D] {
        std::array::from_fn(|i| if i < 32 { first } else { second })
    }
    let rank = [
        upload(rows(0x3f80, 0x3f8a)), // 1, 1.078125 (wire rounds to 1.125)
        upload(rows(0x3300, 0x3300)), // 2^-25
        upload(rows(0xbf80, 0xbf90)), // -1, -1.125
        upload(rows(0, 0)),
    ];
    let wire: [DeviceBuf; 4] = std::array::from_fn(|_| DeviceBuf::alloc(D + D / 32));
    let dst = DeviceBuf::alloc(D * 2);
    let hidden = DeviceBuf::alloc_zeroed(4 * D * 2);
    let post = upload([0, 0x3f80, 0, 0x3f80, 0, 0x3f80, 0, 0x3f80]); // four f32 ones
    let comb = DeviceBuf::alloc_zeroed(16 * 4);
    let out = DeviceBuf::alloc(4 * D * 2);
    let stream = std::ptr::null_mut();
    unsafe {
        let [a, b, c, d] = rank.each_ref().map(|x| x.ptr);
        fuego_launch_ds_bf16_sum4(dst.ptr, a, b, c, d, D as i32, stream);
        assert_eq!(spark_cuda_stream_sync(stream), 0);
        let mut got = [0u8; D * 2];
        dst.copy_to_slice(&mut got);
        assert_eq!(got[..64], [0; 64]);
        assert!(got[64..].chunks_exact(2).all(|x| x == [0x40, 0xbd]));
    }
    unsafe {
        for (src, dst) in rank.iter().zip(&wire) {
            fuego_launch_ds_bf16_to_wire_fp8(src.ptr, dst.ptr, D as i32, stream);
        }
        let [a, b, c, d] = wire.each_ref().map(|x| x.ptr);
        fuego_launch_ds_wire_fp8_sum4_bf16(dst.ptr, a, b, c, d, D as i32, stream);
        fuego_launch_ds_mhc_post_combine_tp4_fp8(
            a, b, c, d, hidden.ptr, post.ptr.cast(), comb.ptr.cast(), out.ptr, 1, D as i32, stream,
        );
        assert_eq!(spark_cuda_stream_sync(stream), 0);
    }
    let mut sum = [0xffu8; D * 2];
    let mut combined = [0xffu8; 4 * D * 2];
    dst.copy_to_slice(&mut sum);
    out.copy_to_slice(&mut combined);
    assert_eq!(sum, [0; D * 2]);
    assert_eq!(combined, [0; 4 * D * 2]);
}
