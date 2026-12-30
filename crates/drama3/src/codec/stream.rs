//! Decoding a line piece by piece while its codes are still being made.
//!
//! The joined samples are those of `decode` over the whole line, up to rounding: every operation gets
//! the rows it had before from the stream's own memory, so nothing is faded or smoothed at a seam.

use super::{decoder, ops, Codec, FRAME_SAMPLES, MAX_FRAMES, MAX_STREAMS};
use crate::ffi::try_alloc;
use fuego_kernels::DeviceBuf;

/// One line being decoded. Streams of one codec share no memory; dropping one frees it.
#[derive(Default)]
pub struct StreamState {
    /// Allocated and cleared by the first call.
    memory: Option<DeviceBuf>,
    frames: usize,
    /// A call failed halfway, so the memory may belong to different frames.
    broken: bool,
}

impl StreamState {
    /// Frames decoded so far.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// GPU memory held, in bytes: 0 before the first call.
    pub fn bytes(&self) -> usize {
        self.memory.as_ref().map_or(0, |m| m.bytes)
    }

    /// Whether `frames` more frames can follow, in a codec whose streams hold `bytes`; changes nothing.
    fn check(&self, bytes: usize, frames: usize) -> Result<(), String> {
        if self.broken {
            return Err("this stream failed in an earlier call; start a new one".into());
        }
        if frames > MAX_FRAMES - self.frames {
            return Err(format!("{frames} more frames after {}; a stream takes at most {MAX_FRAMES}", self.frames));
        }
        if self.memory.as_ref().is_some_and(|m| m.bytes != bytes) {
            return Err("this stream belongs to a codec of another precision".into());
        }
        Ok(())
    }
}

/// Gives `step` every line's memory of `bytes` and the frames it has had, and the next frames of all lines,
/// line after line and at most CHUNK in all, until all are done. `step` returns their samples in the same
/// order. An error of `step` ends every line of the call; one before it changes none.
fn advance(
    lines: &mut [(&mut StreamState, &[[u16; 10]])], bytes: usize, clear: impl Fn(&DeviceBuf) -> Result<(), String>,
    mut step: impl FnMut(Vec<(&DeviceBuf, usize)>, &[[u16; 10]]) -> Result<Vec<f32>, String>,
) -> Result<Vec<Vec<f32>>, String> {
    let n = lines.first().map_or(0, |l| l.1.len());
    if lines.len() > MAX_STREAMS {
        return Err(format!("{} streams in one call; at most {MAX_STREAMS}", lines.len()));
    }
    if let Some(l) = lines.iter().find(|l| l.1.len() != n) {
        return Err(format!("streams decoded together need the same number of frames; got {n} and {}", l.1.len()));
    }
    for (st, _) in lines.iter() {
        st.check(bytes, n)?;
    }
    let mut samples = vec![Vec::with_capacity(n * FRAME_SAMPLES); lines.len()];
    if n == 0 {
        return Ok(samples);
    }
    let new = lines.iter().filter(|l| l.0.memory.is_none()).map(|_| try_alloc(bytes)).collect::<Result<Vec<_>, _>>()?;
    new.iter().try_for_each(&clear)?;
    for ((st, _), memory) in lines.iter_mut().filter(|l| l.0.memory.is_none()).zip(new) {
        st.memory = Some(memory);
    }
    lines.iter_mut().for_each(|l| l.0.broken = true);
    let most = ops::CHUNK / lines.len();
    for from in (0..n).step_by(most) {
        let to = (from + most).min(n);
        let joined: Vec<[u16; 10]> = lines.iter().flat_map(|l| &l.1[from..to]).copied().collect();
        let made = step(lines.iter().map(|l| (l.0.memory.as_ref().unwrap(), l.0.frames)).collect(), &joined)?;
        for (i, piece) in made.chunks_exact(made.len() / lines.len()).enumerate() {
            samples[i].extend(piece);
            lines[i].0.frames += to - from;
        }
    }
    lines.iter_mut().for_each(|l| l.0.broken = false);
    Ok(samples)
}

impl Codec {
    /// A new line, from silence.
    pub fn stream(&self) -> StreamState {
        StreamState::default()
    }

    /// The `frames.len() * FRAME_SAMPLES` samples that follow those `st` has had. As in `decode`, a code
    /// beyond its codebook is no error: it sounds as the last entry. An end marker passed on by mistake
    /// would be 46 ms of wrong sound, so the caller must check the codes and leave the end marker out.
    ///
    /// After an error in the middle of a call the stream cannot go on, and the samples of that call are
    /// lost. Other streams are not affected.
    pub fn decode_next(&mut self, st: &mut StreamState, frames: &[[u16; 10]]) -> Result<Vec<f32>, String> {
        Ok(self.decode_together(&mut [(st, frames)])?.remove(0))
    }

    /// `decode_next` for up to MAX_STREAMS streams at once, each with the same number of frames; returns the
    /// samples of each. Reads the weights once for all of them. A stream hears nothing of the others, but
    /// the matrix products round by the number of rows: with others it gives the sound it gives alone, not
    /// the same bytes. In calls of the same shape its bytes do not depend on who the others are.
    ///
    /// A call that is refused changes no stream. After an error in the middle of a call none of its streams
    /// can go on.
    pub fn decode_together(&mut self, lines: &mut [(&mut StreamState, &[[u16; 10]])]) -> Result<Vec<Vec<f32>>, String> {
        let _idle = self.gpu.idle_at_end(); // the caller may drop the streams after an error
        // After an error new memory goes at once, and an earlier piece of it may still be being cleared.
        let clear = |m: &DeviceBuf| self.gpu.clear(m).inspect_err(|_| drop(self.gpu.idle_at_end()));
        advance(lines, decoder::stream_bytes(self.decoder.precision()), clear, |streams, frames| {
            self.decoder.decode_next(&self.gpu, streams, frames, &mut self.trace)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::ops::{tests::{noise, noise_conv}, *};
    use super::*;

    /// A stream of one convolution, with a real error after its memory has changed.
    #[test]
    #[ignore = "needs a GPU"]
    fn an_error_ends_its_stream_and_no_other() {
        const C: usize = 16;
        let gpu = Gpu::new().unwrap();
        let conv = noise_conv(C, TAPS, DILATIONS[2]);
        let (x, y) = (Buf::new(&gpu, (LEAD + CHUNK) * C).unwrap(), Buf::new(&gpu, CHUNK * C).unwrap());
        let next = |st: &mut StreamState, frames: &[[u16; 10]], fail: bool| {
            advance(&mut [(st, frames)], LEAD * C * 4, |m| gpu.clear(m), |streams, piece| {
                let t = piece.len();
                let rows: Vec<f32> = piece.iter().flat_map(|f| (0..C).map(|c| f[c % 10] as f32 / 1024.0)).collect();
                let at = x.rows(LEAD, t, C) as *mut std::ffi::c_void;
                gpu.send(at, &to_bytes(&rows, f32::to_ne_bytes))?;
                Carry::new(streams).swap(&gpu, at, LEAD, t, C * 4)?;
                // What the convolution does not write stays NaN.
                gpu.send(y.rows(0, t, C) as *mut _, &to_bytes(&vec![f32::NAN; t * C], f32::to_ne_bytes))?;
                // A history no buffer has room for is refused.
                conv.apply(&gpu, at, y.rows(0, t, C) as *mut _, t, if fail { HEAD } else { LEAD }, false)?;
                gpu.download(y.rows(0, t, C), t * C)
            }).map(|mut v| v.remove(0))
        };
        let line = |seed: usize| (0..200).map(|t| std::array::from_fn(|c| ((t * 37 + c * 101 + seed * 13) % 1024) as u16)).collect::<Vec<[u16; 10]>>();
        let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let (a, b) = (line(1), line(2));
        let alone = |frames: &[[u16; 10]]| {
            let mut st = StreamState::default();
            bits(frames.chunks(20).flat_map(|p| next(&mut st, p, false).unwrap()).collect())
        };
        let (alone_a, alone_b) = (alone(&a), alone(&b));
        assert_eq!(bits(next(&mut StreamState::default(), &a, false).unwrap()), alone_a, "pieces are the whole");
        // The convolution of the whole line on the CPU, with the numbers of `noise_conv`. Before the line there is silence.
        let (w, bias) = (noise(TAPS * C * C, 2), noise(C, 3));
        for (what, line, got) in [("a", &a, &alone_a), ("b", &b, &alone_b)] {
            for (at, got) in got.iter().enumerate() {
                let (t, o) = (at / C, at % C);
                let mut want = bias[o] as f64;
                for k in 0..TAPS {
                    let Some(row) = t.checked_sub((TAPS - 1 - k) * DILATIONS[2]) else { continue };
                    want += (0..C).map(|i| (w[(k * C + o) * C + i] / (TAPS * C) as f32) as f64 * (line[row][i % 10] as f32 / 1024.0) as f64).sum::<f64>();
                }
                let got = f32::from_bits(*got) as f64;
                assert!((got - want).abs() <= 1e-6, "stream {what}, frame {t}, channel {o}: {got} {want}");
            }
        }
        assert_ne!(alone_a, alone_b, "two lines with the same sound would hide a mix-up");

        let (mut st_a, mut st_b, mut got_a, mut got_b) = (StreamState::default(), StreamState::default(), Vec::new(), Vec::new());
        for (i, (pa, pb)) in a.chunks(20).zip(b.chunks(20)).enumerate() {
            match i {
                0..4 => got_a.extend(next(&mut st_a, pa, false).unwrap()),
                4 => assert!(next(&mut st_a, pa, true).unwrap_err().contains("earlier rows")),
                // The same piece again, later ones and an empty one.
                _ => {
                    for piece in [&a[80..100], pa, &[]] {
                        assert!(next(&mut st_a, piece, false).unwrap_err().contains("failed in an earlier call"));
                    }
                }
            }
            got_b.extend(next(&mut st_b, pb, false).unwrap());
        }
        assert_eq!((st_a.frames(), st_b.frames()), (80, 200));
        assert_eq!(bits(got_a), alone_a[..80 * C], "before the error");
        assert_eq!(bits(got_b), alone_b, "the other stream");
        drop(st_a);
        assert_eq!(alone(&a), alone_a, "a new stream after the error");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn an_error_before_the_first_step_gives_no_line_memory() {
        let gpu = Gpu::new().unwrap();
        let frames = [[0; 10]; 2];
        let sound = |streams: Vec<(&DeviceBuf, usize)>, _: &[[u16; 10]]| Ok(vec![0.0; streams.len()]);
        let (mut old, mut first, mut second) = (StreamState::default(), StreamState::default(), StreamState::default());
        advance(&mut [(&mut old, &frames)], 4096, |m| gpu.clear(m), sound).unwrap();
        let cleared = std::cell::Cell::new(0);
        let fails_later = |m: &DeviceBuf| {
            cleared.set(cleared.get() + 1);
            if cleared.get() == 2 { Err("planted".into()) } else { gpu.clear(m) }
        };
        let mut lines = [(&mut old, &frames[..]), (&mut first, &frames[..]), (&mut second, &frames[..])];
        assert_eq!(advance(&mut lines, 4096, fails_later, |_, _| panic!("nothing is to be decoded")), Err("planted".into()));
        let state = |st: &StreamState| (st.frames(), st.bytes(), st.broken);
        assert_eq!([&old, &first, &second].map(state), [(2, 4096, false), (0, 0, false), (0, 0, false)]);
        let mut lines = [(&mut old, &frames[..]), (&mut first, &frames[..]), (&mut second, &frames[..])];
        advance(&mut lines, 4096, |m| gpu.clear(m), sound).unwrap();
        assert_eq!([&old, &first, &second].map(state), [(4, 4096, false), (2, 4096, false), (2, 4096, false)]);
    }

    #[test]
    fn a_full_or_empty_call_changes_nothing() {
        let mut st = StreamState { frames: MAX_FRAMES - 1, ..Default::default() };
        let mut never = |frames: &[[u16; 10]]| advance(&mut [(&mut st, frames)], 16, |_| panic!("nothing is to be cleared"), |_, _| panic!("nothing is to be decoded"));
        assert!(never(&[[0; 10]; 2]).unwrap_err().contains("2 more frames after 4095; a stream takes at most 4096"));
        assert_eq!(never(&[]), Ok(vec![Vec::new()]));
        assert_eq!((st.frames(), st.bytes(), st.broken), (MAX_FRAMES - 1, 0, false));
    }

    #[test]
    fn a_refused_call_leaves_every_stream_as_it_was() {
        let new = StreamState::default;
        let (mut good, mut full, mut broken) = (new(), StreamState { frames: MAX_FRAMES, ..new() }, StreamState { broken: true, ..new() });
        let frames = [[0; 10]; 2];
        let mut refused = |lines: &mut [(&mut StreamState, &[[u16; 10]])]| advance(lines, 16, |_| panic!("nothing is to be cleared"), |_, _| panic!("nothing is to be decoded")).unwrap_err();
        assert!(refused(&mut [(&mut good, &frames), (&mut full, &frames)]).contains("at most 4096"));
        assert!(refused(&mut [(&mut good, &frames), (&mut broken, &frames)]).contains("failed in an earlier call"));
        assert!(refused(&mut [(&mut good, &frames), (&mut new(), &frames[..1])]).contains("got 2 and 1"));
        let mut many: Vec<_> = (0..=MAX_STREAMS).map(|_| new()).collect();
        let mut lines: Vec<_> = many.iter_mut().map(|st| (st, &frames[..])).collect();
        assert!(refused(&mut lines).contains("13 streams in one call; at most 12"));
        assert_eq!((good.frames(), good.bytes(), good.broken, full.broken), (0, 0, false, false));
    }
}
