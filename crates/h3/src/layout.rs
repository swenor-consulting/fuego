//! Row order, positions, and modulation routing of an H3 latent step.

use crate::{bundle::Recipe, fixture::MAX_ROWS, sampler::NoiseLevels};
use std::ops::Range;

pub(crate) const MOD_KINDS: usize = 3;
pub const MAX_TIME_LEVELS: usize = 4;
pub const ROPE_FREQUENCIES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Video {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
}

#[derive(Clone, Copy, Debug)]
pub enum Reference {
    Image { height: usize, width: usize },
    Clip { video: Video, audio_frames: usize },
    Audio { frames: usize },
}

#[derive(Clone, Copy)]
pub enum Conditioning<'a> {
    /// Target-shaped keyframes, ordered by pixel frame index within the target clip.
    Keyframes(&'a [usize]),
    References(&'a [Reference]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextKind {
    Text,
    Visual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Text,
    Keyframe(usize),
    ReferenceVideo(usize),
    ReferenceAudio(usize),
    TargetAudio,
    TargetVideo,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub source: Source,
    pub rows: Range<usize>,
}

#[derive(Clone, Copy, Debug)]
pub struct Times {
    pub video: f32,
    pub audio: f32,
    pub reference_video: f32,
    pub reference_audio: f32,
}

impl Times {
    pub fn from_noise(noise: NoiseLevels) -> Result<Self, String> {
        if [noise.video, noise.audio]
            .iter()
            .any(|s| !(0.0..=1.0).contains(s))
        {
            return Err("H3 noise levels must be in [0,1]".into());
        }
        let video = 1.0 - noise.video;
        let audio = 1.0 - noise.audio;
        Ok(Self {
            video,
            audio,
            reference_video: video.max(0.999),
            reference_audio: 1.0,
        })
    }
}

#[derive(Debug)]
pub struct Routing {
    pub levels: Vec<f32>,
    pub tags: Vec<u8>,
}

#[derive(Debug)]
pub struct Layout {
    recipe: Recipe,
    segments: Vec<Segment>,
    positions: Vec<[f64; 3]>,
    text_kinds: Vec<TextKind>,
}

#[derive(Clone, Copy)]
struct Grid {
    columns: usize,
    lines: usize,
    h: Axis,
    w: Axis,
}

#[derive(Clone, Copy)]
struct Axis {
    start: f64,
    increment: f64,
}

impl Axis {
    fn new(patches: usize, normalized_size: f64) -> Self {
        Self {
            start: (1.0 - normalized_size) / 2.0,
            increment: normalized_size / patches as f64,
        }
    }

    fn at(self, i: usize) -> f64 {
        (self.start + i as f64 * self.increment) * 32.0
    }
}

impl Grid {
    fn new(height: usize, width: usize) -> Result<Self, String> {
        if height % 2 != 0 || width % 2 != 0 {
            return Err("H3 video requires even latent height and width".into());
        }
        let (lines, columns) = (height / 2, width / 2);
        let patch_rows = lines.checked_mul(columns).ok_or("H3 grid is too large")?;
        if !(1..=MAX_ROWS).contains(&patch_rows) {
            return Err("invalid H3 spatial shape".into());
        }
        let (height, width) = (height as f64, width as f64);
        let area = (height * width).sqrt();
        Ok(Self {
            lines,
            columns,
            h: Axis::new(lines, height / area),
            w: Axis::new(columns, width / area),
        })
    }

    fn stereo_widths(self) -> [f64; 2] {
        [self.w.at(0), self.w.at(self.columns - 1)]
    }
}

impl Layout {
    pub fn new(
        recipe: Recipe,
        text_kinds: Vec<TextKind>,
        video: Video,
        audio_frames: usize,
        conditioning: Conditioning<'_>,
    ) -> Result<Self, String> {
        if let (Recipe::Fl2va, Conditioning::Keyframes(indices)) = (recipe, conditioning) {
            if indices.len() > 2 || indices.windows(2).any(|p| p[0] >= p[1]) {
                return Err("H3 FL2VA expects up to two ordered keyframes".into());
            }
            // The target timeline uses one pixel frame at the start of each
            // five-latent group and four for each other latent (see `video`).
            let frames = video.frames as u128;
            let pixels = 4 * frames - 3 * frames.div_ceil(5);
            if indices.iter().any(|&i| i as u128 >= pixels) {
                return Err("H3 FL2VA keyframe index outside target clip".into());
            }
        }
        let target = Grid::new(video.height, video.width)?;
        let mut layout = Self {
            recipe,
            segments: Vec::new(),
            positions: Vec::new(),
            text_kinds,
        };
        let mut origin = layout.text_kinds.len() as f64;
        let text = layout.segment(Source::Text, layout.text_kinds.len())?;
        for (t, position) in text.iter_mut().enumerate() {
            *position = [t as f64, 0.0, 0.0];
        }
        match (recipe, conditioning) {
            (Recipe::Fl2va, Conditioning::Keyframes(indices)) => {
                for (i, &pixel_frame) in indices.iter().enumerate() {
                    layout.video(Source::Keyframe(i), 1, target, origin + scaled(pixel_frame))?;
                }
            }
            (Recipe::Singularity, Conditioning::References(refs)) => {
                for (i, &reference) in refs.iter().enumerate() {
                    origin += match reference {
                        Reference::Image { height, width } => {
                            let grid = Grid::new(height, width)?;
                            layout.video(Source::ReferenceVideo(i), 1, grid, origin)?;
                            1.0
                        }
                        Reference::Clip {
                            video,
                            audio_frames,
                        } => {
                            let grid = Grid::new(video.height, video.width)?;
                            if audio_frames != 0 {
                                layout.audio(
                                    Source::ReferenceAudio(i),
                                    audio_frames,
                                    grid,
                                    origin,
                                )?;
                            }
                            layout
                                .video(Source::ReferenceVideo(i), video.frames, grid, origin)?
                                .max(audio_frames as f64)
                        }
                        Reference::Audio { frames } => {
                            layout.audio(Source::ReferenceAudio(i), frames, target, origin)?;
                            frames as f64
                        }
                    };
                }
            }
            _ => return Err("H3 conditioning does not match the recipe".into()),
        }
        layout.audio(Source::TargetAudio, audio_frames, target, origin)?;
        layout.video(Source::TargetVideo, video.frames, target, origin)?;
        Ok(layout)
    }

    pub fn recipe(&self) -> Recipe {
        self.recipe
    }

    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn require_recipe(&self, weights: Recipe) -> Result<(), String> {
        if self.recipe() != weights {
            return Err(format!(
                "H3 front recipe mismatch: layout {}, weights {}",
                self.recipe().variant(),
                weights.variant()
            ));
        }
        Ok(())
    }

    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    pub fn positions(&self) -> &[[f64; 3]] {
        &self.positions
    }

    pub fn routing(&self, times: Times) -> Result<Routing, String> {
        let time_for = |source| match source {
            Source::Text | Source::TargetVideo => times.video,
            Source::TargetAudio => times.audio,
            Source::Keyframe(_) | Source::ReferenceVideo(_) => times.reference_video,
            Source::ReferenceAudio(_) => times.reference_audio,
        };
        let mut levels = Vec::with_capacity(MAX_TIME_LEVELS);
        for segment in &self.segments {
            let time = time_for(segment.source);
            if !(0.0..=1.0).contains(&time) {
                return Err("H3 modulation time must be in [0,1]".into());
            }
            if !levels.contains(&time) {
                levels.push(time);
            }
        }
        levels.sort_unstable_by(f32::total_cmp);
        let mut tags = Vec::with_capacity(self.positions.len());
        for segment in &self.segments {
            let time = time_for(segment.source);
            let i = levels.iter().position(|&t| t == time).unwrap();
            let base = (i * MOD_KINDS) as u8;
            match segment.source {
                Source::Text => tags.extend(
                    self.text_kinds
                        .iter()
                        .map(|kind| base + u8::from(*kind == TextKind::Text)),
                ),
                Source::TargetAudio | Source::ReferenceAudio(_) => {
                    tags.resize(segment.rows.end, base + 2);
                }
                _ => tags.resize(segment.rows.end, base),
            }
        }
        Ok(Routing { levels, tags })
    }

    /// Interleaved BF16 `[cos, sin]` for each axis and frequency.
    pub fn rope_pairs(&self, inv_freq: &[f32; ROPE_FREQUENCIES]) -> Result<Vec<u8>, String> {
        if inv_freq
            .iter()
            .any(|f| !f.is_finite() || !(0.0..=1.0).contains(f))
        {
            return Err("invalid H3 rotary frequencies".into());
        }
        let mut pairs = Vec::with_capacity(self.positions.len() * 3 * ROPE_FREQUENCIES * 4);
        for position in &self.positions {
            for &axis in position {
                for &frequency in inv_freq {
                    let angle = axis as f32 * frequency;
                    let (sine, cosine) = angle.sin_cos();
                    pairs.extend_from_slice(&bf16(cosine).to_le_bytes());
                    pairs.extend_from_slice(&bf16(sine).to_le_bytes());
                }
            }
        }
        Ok(pairs)
    }

    fn segment(&mut self, source: Source, len: usize) -> Result<&mut [[f64; 3]], String> {
        let start = self.positions.len();
        if len == 0 || len > MAX_ROWS - start {
            return Err(format!(
                "H3 {source:?} rows exceed the 1..={MAX_ROWS} packed limit"
            ));
        }
        let end = start + len;
        self.segments.push(Segment {
            source,
            rows: start..end,
        });
        self.positions.resize(end, [0.0; 3]);
        Ok(&mut self.positions[start..end])
    }

    fn video(
        &mut self,
        source: Source,
        frames: usize,
        grid: Grid,
        origin: f64,
    ) -> Result<f64, String> {
        let patches = grid.lines * grid.columns;
        let rows = frames
            .checked_mul(patches)
            .ok_or("H3 video shape is too large")?;
        let positions = self.segment(source, rows)?;
        let mut elapsed = 0.0;
        for (frame, plane) in positions.chunks_exact_mut(patches).enumerate() {
            let t = origin + elapsed;
            for (p, pos) in plane.iter_mut().enumerate() {
                *pos = [t, grid.h.at(p / grid.columns), grid.w.at(p % grid.columns)];
            }
            elapsed += scaled(if frame % 5 == 0 { 1 } else { 4 });
        }
        Ok(elapsed)
    }

    fn audio(
        &mut self,
        source: Source,
        frames: usize,
        grid: Grid,
        origin: f64,
    ) -> Result<(), String> {
        let rows = frames.checked_mul(2).ok_or("H3 audio shape is too large")?;
        let positions = self.segment(source, rows)?;
        for (side, width) in positions.chunks_exact_mut(frames).zip(grid.stereo_widths()) {
            for (t, pos) in side.iter_mut().enumerate() {
                *pos = [origin + t as f64, 0.0, width];
            }
        }
        Ok(())
    }
}

fn scaled(frames: usize) -> f64 {
    (5.0 / 3.0) * frames as f64
}

pub(crate) fn bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if bits & 0x7fff_ffff > 0x7f80_0000 {
        // Preserve the sign and retained payload, with the BF16 quiet bit set.
        return (bits >> 16) as u16 | 0x0040;
    }
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

#[cfg(test)]
mod tests;
