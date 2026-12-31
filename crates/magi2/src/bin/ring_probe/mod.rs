use fuego_magi2::{cuda_ffi::DevBuf, ring_a2a::RingAllToAll};
use std::{ffi::c_void, ptr, thread, time::Duration};

unsafe extern "C" {
    fn cudaLaunchHostFunc(
        stream: *mut c_void,
        callback: extern "C" fn(*mut c_void),
        data: *mut c_void,
    ) -> i32;
}

extern "C" fn delay_stream(_: *mut c_void) {
    // CUDA host callbacks must not call CUDA APIs. Only this test callback sleeps.
    thread::sleep(Duration::from_millis(250));
}

fn fixture_word(seed: u64, src: usize, dst: usize, word: usize) -> [u8; 8] {
    // Mix both ranks and the full offset, including bits that differ across slot boundaries.
    let mut x = seed ^ ((src as u64) << 62) ^ ((dst as u64) << 60) ^ word as u64;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    (x ^ (x >> 31)).to_le_bytes()
}

pub(super) fn run(ring: &mut RingAllToAll, rank: usize, max_slot: usize, credits: bool) -> Result<(), String> {
    let world = 4;
    let mut failure = None;
    let mode = if credits { "credits" } else { "no-credits control" };
    println!("[rank {rank}] Synthetic device probe: {mode}");
    for chunk_bytes in [1, 17, max_slot + 3, 3 * max_slot + 3] {
        let tx = DevBuf::alloc(world * chunk_bytes)?;
        let rx = DevBuf::alloc(world * chunk_bytes)?;
        let mut staging = vec![0; world * chunk_bytes];
        let mut geometry_failure = None;
        for seed in [0x18b6_4ce7_750f_0f4e, 0x59d3_97a1_2b68_0e57] {
            for (dst, chunk) in staging.chunks_mut(chunk_bytes).enumerate() {
                for (word, bytes) in chunk.chunks_mut(8).enumerate() {
                    let value = fixture_word(seed, rank, dst, word);
                    bytes.copy_from_slice(&value[..bytes.len()]);
                }
            }
            tx.upload(&staging)?;
            staging.fill(0);
            rx.upload(&staging)?;
            let mut launch_status = 0;
            ring.probe_device_exchange(tx.ptr, rx.ptr, chunk_bytes, credits, || {
                if rank == 0 {
                    launch_status = unsafe { cudaLaunchHostFunc(ptr::null_mut(), delay_stream, ptr::null_mut()) };
                }
            })?;
            if launch_status != 0 {
                let error = format!("rank {rank}: test stream delay could not be queued, rc={launch_status}");
                eprintln!("{error}");
                failure.get_or_insert(error);
            }
            rx.download(&mut staging)?;
            for (src, chunk) in staging.chunks(chunk_bytes).enumerate() {
                for (word, bytes) in chunk.chunks(8).enumerate() {
                    let value = fixture_word(seed, src, rank, word);
                    if bytes != &value[..bytes.len()] {
                        geometry_failure.get_or_insert_with(|| {
                            let byte = bytes.iter().zip(value)
                                .position(|(&actual, expected)| actual != expected)
                                .unwrap();
                            format!(
                                "rank {rank}: {mode}: {chunk_bytes}-byte device payload mismatch from rank {src} at byte {} (seed {seed:016x})",
                                word * 8 + byte,
                            )
                        });
                    }
                }
            }
        }
        // Finish the same exchanges on all ranks even if one rank sees a local byte mismatch.
        if let Some(error) = geometry_failure {
            eprintln!("{error}");
            failure.get_or_insert(error);
        } else {
            println!("[rank {rank}] Device {mode}: matched {chunk_bytes} bytes/chunk (two seeds, all bytes checked)");
        }
    }
    failure.map_or(Ok(()), Err)
}
