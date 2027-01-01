use fuego_kernels::{
    DeviceBuf, fuego_launch_ds_wire_fp8_reduce_bf16,
    fuego_launch_ds_wire_fp8_reduce4_and_bcast_fp8, spark_cuda_stream_sync,
};

#[test]
fn switch_fp8_owner_matches_overwrite_decoder_bitwise() {
    const BLOCK: usize = 32;
    // All byte codes (including both NaN encodings and signed zeros) at every
    // UE8M0 scale the packers can emit. 255 is reserved and never emitted.
    const N_CODES: usize = 256;
    const N_SCALES: usize = 255;
    const N: usize = N_CODES * N_SCALES + 3 * BLOCK;
    let mut rx = vec![0u8; N + N / BLOCK];
    for scale in 0..N_SCALES {
        let first = scale * N_CODES;
        for (code, byte) in rx[first..first + N_CODES].iter_mut().enumerate() {
            *byte = code as u8;
        }
        rx[N + first / BLOCK..N + (first + N_CODES) / BLOCK].fill(scale as u8);
    }
    let mut owners = vec![0u8; N * 2];
    for elem in owners[..N_CODES * N_SCALES * 2].chunks_exact_mut(2) {
        elem.copy_from_slice(&0x3f86u16.to_le_bytes()); // Not representable by the resulting FP8 wire rounding.
    }
    let first_special = N_CODES * N_SCALES;
    for (offset, bits) in [(1, 0x8000u16), (BLOCK, 0x7fc1), (BLOCK + 1, 0xffc1), (2 * BLOCK, 0x7f80)] {
        let case = 2 * (first_special + offset);
        owners[case..case + 2].copy_from_slice(&bits.to_le_bytes());
    }

    let d_owner = DeviceBuf::alloc(owners.len());
    let d_rx = DeviceBuf::alloc(rx.len());
    let d_zero_1 = DeviceBuf::alloc(rx.len());
    let d_zero_2 = DeviceBuf::alloc(rx.len());
    let tx: [DeviceBuf; 3] = std::array::from_fn(|_| DeviceBuf::alloc(rx.len()));
    let d_peer = DeviceBuf::alloc(owners.len());
    d_owner.copy_from_slice(&owners);
    d_rx.copy_from_slice(&rx);
    rx.fill(0);
    d_zero_1.copy_from_slice(&rx);
    d_zero_2.copy_from_slice(&rx);

    let stream = std::ptr::null_mut();
    unsafe {
        fuego_launch_ds_wire_fp8_reduce4_and_bcast_fp8(
            d_owner.ptr, d_rx.ptr, d_zero_1.ptr, d_zero_2.ptr,
            tx[0].ptr, tx[1].ptr, tx[2].ptr, N as i32, stream,
        );
        assert_eq!(spark_cuda_stream_sync(stream), 0);
    }
    d_owner.copy_to_slice(&mut owners);
    tx[0].copy_to_slice(&mut rx);
    assert_eq!(rx[N + first_special / BLOCK], 0, "zero block wire scale");
    assert_eq!(rx[N + first_special / BLOCK + 2], 254, "infinity block wire scale");
    assert_eq!(rx[first_special + BLOCK] & 0x7f, 0x7f, "wire NaN code");

    let mut peer = vec![0u8; owners.len()];
    for (rank, wire) in tx.iter().enumerate() {
        unsafe {
            fuego_launch_ds_wire_fp8_reduce_bf16(d_peer.ptr, wire.ptr, N as i32, 1, stream);
            assert_eq!(spark_cuda_stream_sync(stream), 0);
        }
        d_peer.copy_to_slice(&mut peer);
        if let Some((i, (a, b))) = owners.chunks_exact(2).zip(peer.chunks_exact(2))
            .enumerate().find(|(_, (a, b))| a != b)
        {
            panic!("peer {rank} element {i}: owner {a:02x?} != decoded {b:02x?}");
        }
    }
}
