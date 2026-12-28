use super::{
    check, cudaEventElapsedTime, cudaEventSynchronize, fuego_cublaslt_workspace_bytes,
    h3_workspace_bytes, spark_cuda_sync, CudaUpload, DeviceSequence, Event, Input,
};
use crate::stack::{Stack, BLOCKS};
use fuego_bundle::{digest_hex, MemoryBudget, STAGING_BYTES};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, DirBuilder, File},
    io::Write,
    os::unix::fs::DirBuilderExt,
    path::Path,
};

const LAST: usize = BLOCKS - 1;
const WITNESSES: [usize; 3] = [0, 25, LAST];

#[derive(Clone, Copy, Eq, PartialEq)]
pub enum Checkpoints {
    None,
    Digest,
    Files,
}

pub struct StackReport {
    pub peak_buffer_bytes: u64,
    pub device_ms: Option<f32>,
    pub final_digest: [u8; 64],
    pub checkpoints: Vec<(usize, [u8; 64])>,
}

pub struct StackRun<'a> {
    pub stack: &'a Stack,
    pub input: Input<'a>,
    /// Sample before allocating the packed host input. The run charges it along
    /// with all device buffers, readback scratch and resident weights.
    pub budget: MemoryBudget,
    pub output_dir: &'a Path,
    pub checkpoints: Checkpoints,
}

impl StackRun<'_> {
    pub fn run(self) -> Result<StackReport, String> {
        let recipe = self.stack.recipe();
        let rows = self.input.check(recipe)?;
        let state_bytes = self.input.hidden.len();
        let metadata = self.input.tags.len() + self.input.rope.len() + self.input.modulation.len();
        let work_bytes = unsafe { h3_workspace_bytes(rows as i32, self.input.levels.len() as i32) };
        let projection_bytes = unsafe { fuego_cublaslt_workspace_bytes() };
        let transfer_bytes = STAGING_BYTES.min(state_bytes);
        let run_bytes =
            (3 * state_bytes + 2 * metadata + work_bytes + projection_bytes + transfer_bytes)
                as u64;
        let reservation = self.stack.reservation(run_bytes)?;
        // Reserve the entire stack before opening the output directory or uploading.
        self.budget.admit(reservation)?;
        let mut output = Output::create(self.output_dir)?;
        let mut backend = CudaUpload;
        let weights = self.stack.load(&mut backend, self.budget, run_bytes)?;
        let device = DeviceSequence::new(&mut backend, recipe, &self.input, rows, work_bytes)?;
        let mut buf = vec![0; transfer_bytes];
        let events = if self.checkpoints == Checkpoints::None {
            let events = (Event::new()?, Event::new()?);
            events.0.record()?;
            Some(events)
        } else {
            None
        };
        let mut receipts = Vec::new();
        for (i, block) in weights.iter().enumerate() {
            let source = i & 1;
            device
                .forward(block, source)
                .map_err(|e| format!("H3 stack b{i:02}: {e}"))?;
            if i != LAST && self.checkpoints != Checkpoints::None && WITNESSES.contains(&i) {
                let write_file = self.checkpoints == Checkpoints::Files;
                let digest =
                    output.read(&device, source ^ 1, state_bytes, &mut buf, i, write_file)?;
                receipts.push((i, digest));
            }
        }
        let device_ms = if let Some((start, end)) = events {
            end.record()?;
            check(
                unsafe { cudaEventSynchronize(end.0) },
                "H3 stack synchronization",
            )?;
            let mut ms = 0.0;
            check(
                unsafe { cudaEventElapsedTime(&mut ms, start.0, end.0) },
                "H3 stack timing",
            )?;
            Some(ms)
        } else {
            None
        };
        let final_digest = output.read(&device, BLOCKS & 1, state_bytes, &mut buf, LAST, true)?;
        if self.checkpoints != Checkpoints::None {
            receipts.push((LAST, final_digest));
        }
        output.keep = true;
        Ok(StackReport {
            peak_buffer_bytes: reservation.peak_bytes,
            device_ms,
            final_digest,
            checkpoints: receipts,
        })
    }
}

// Own only the new private directory and the files we create in it. Failed
// loads, forwards and writes do not leave a partial output labeled successful.
struct Output<'a> {
    dir: &'a Path,
    created: Vec<usize>,
    keep: bool,
}

impl<'a> Output<'a> {
    fn create(dir: &'a Path) -> Result<Self, String> {
        DirBuilder::new()
            .mode(0o700)
            .create(dir)
            .map_err(|e| format!("H3 output directory: {e}"))?;
        Ok(Self {
            dir,
            created: Vec::new(),
            keep: false,
        })
    }

    fn read(
        &mut self,
        device: &DeviceSequence,
        slot: usize,
        bytes: usize,
        buf: &mut [u8],
        ordinal: usize,
        write_file: bool,
    ) -> Result<[u8; 64], String> {
        check(
            unsafe { spark_cuda_sync() },
            "H3 checkpoint synchronization",
        )?;
        let mut file = if write_file {
            let file = File::create_new(self.dir.join(format!("b{ordinal:02}.bf16")))
                .map_err(|e| format!("H3 checkpoint b{ordinal:02}: {e}"))?;
            self.created.push(ordinal);
            Some(file)
        } else {
            None
        };
        let mut hash = Sha256::new();
        for offset in (0..bytes).step_by(buf.len()) {
            let count = buf.len().min(bytes - offset);
            let chunk = &mut buf[..count];
            device.read_slot(slot, offset, chunk)?;
            if !bf16_chunk_is_finite(chunk) {
                return Err(format!(
                    "H3 checkpoint b{ordinal:02}: nonfinite BF16 output"
                ));
            }
            hash.update(&*chunk);
            if let Some(f) = &mut file {
                f.write_all(chunk)
                    .map_err(|e| format!("H3 checkpoint write: {e}"))?;
            }
        }
        if let Some(file) = file {
            file.sync_all()
                .map_err(|e| format!("H3 checkpoint sync: {e}"))?;
        }
        Ok(digest_hex(hash.finalize().as_ref()))
    }
}

fn bf16_chunk_is_finite(chunk: &[u8]) -> bool {
    chunk
        .chunks_exact(2)
        .all(|x| u16::from_le_bytes([x[0], x[1]]) & 0x7f80 != 0x7f80)
}

#[cfg(test)]
mod tests {
    use super::bf16_chunk_is_finite;

    #[test]
    fn readback_refuses_nonfinite_bf16_even_at_the_end() {
        let [a, b] = 0x7f7fu16.to_le_bytes();
        let [c, d] = 0xff7fu16.to_le_bytes();
        assert!(bf16_chunk_is_finite(&[a, b, c, d]));
        for bits in [0x7f80u16, 0xff80, 0x7fc0] {
            let [x, y] = bits.to_le_bytes();
            assert!(!bf16_chunk_is_finite(&[x, y, a, b]), "{bits:04x} first");
            assert!(!bf16_chunk_is_finite(&[c, d, x, y]), "{bits:04x} last");
        }
    }
}

impl Drop for Output<'_> {
    fn drop(&mut self) {
        if !self.keep {
            for i in &self.created {
                let _ = fs::remove_file(self.dir.join(format!("b{i:02}.bf16")));
            }
            let _ = fs::remove_dir(self.dir);
        }
    }
}
