//! LongLive-H3's chunked autoregressive sampler, as geometry
//! (`Andyson/LongLive-H3`, `h3_inference/{geometry,sampler}.py`): the clip
//! is split into chunks of 5 latent frames (the last one 2) and the matching
//! slices of the soundtrack; chunk `c` is denoised in `nfe` evaluations while
//! the earlier chunks sit beside it as clean context.
//!
//! * Video chunk edges `[0, 5, 10, …, 5n, 5n + 2]` (124 frames: 37 latents,
//!   8 chunks); audio edges `ceil(i · 85 / 3)` per channel, then the total
//!   (`[0, 29, 57, 85, 114, 142, 170, 199, 207]`).
//! * A chunk attends to the text, chunk 0, the two chunks before it and
//!   itself ([`ChunkGeometry::retained`]); text attends to text only. Every
//!   attention group is a set of whole chunks, so a finished chunk's keys and
//!   values never change: the K/V cache in `h3_model::chunked` is the
//!   release's recompute-everything forward, exactly.
//! * Clocks: text and every context chunk at [`CONTEXT_CLOCK`] (0.999), the
//!   current chunk at `1 − σ` per modality, σ from [`chunk_sigmas`].
//! * Rotary time of video latent `i`: `L + shift + ⌊i/5⌋·85/3 + 5/3·Σ(1, 4,
//!   4, 4, 4)[: i mod 5]` (f64, the release's closed form; text rows
//!   `[i, 0, 0]`, audio rows as the base layout's, `+ shift`).
//! * Memory pictures (Agentic LongLive's G / M images, NVlabs/LongLive
//!   `agentic_longlive/workers/longlive_h3`): picture `j` is one latent frame
//!   of rows at time `L + offsets[j]` on the first latent frame's spatial
//!   grid, pinned right after the text in every pass's attention. The sink
//!   layout puts the pictures at `40 · ref_seconds[j]` ticks and the
//!   generated media at `40 · video_start_seconds` ([`memory_layout`]).

use crate::{
    Error, Result,
    packing::{self, AUDIO_CHANNELS, Layout, TEXT_TAG},
};

/// One chunk's rotary positions (`[t, h, w]` per row, audio rows first).
pub type ChunkPositions = Vec<[f64; 3]>;
/// `ChunkGeometry::positions_with`'s result: the text rows, the memory rows
/// (picture-major) and every chunk's rows.
pub type Positioned = (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<ChunkPositions>);

/// The clean clock of text and of every finished (context) chunk; a context
/// chunk's input is `0.999 · clean + (1 − 0.999) · context noise` (f32).
pub const CONTEXT_CLOCK: f32 = 0.999;

/// H3's rotary clock: ticks per second of video (`TICKS_PER_SECOND`).
pub const TICKS_PER_SECOND: f64 = 40.0;

/// Seed of the noise mixed into the memory latents at the context clock
/// (`MEMORY_NOISE_SEED`; its own generator, apart from the request's).
pub const MEMORY_NOISE_SEED: u64 = 20261019;

/// Seed of the VAE posterior sample of a memory picture (`PICTURE_VAE_SEED`).
pub const PICTURE_VAE_SEED: u64 = 20261020;

/// Agentic LongLive's defaults: picture times and the shot's start after a cut.
pub const DEFAULT_REF_SECONDS: [f64; 3] = [0.0, 0.25, 0.5];
pub const DEFAULT_VIDEO_START_SECONDS: f64 = 2.0;

/// A memory-picture cell: 32 pixels, one packed video row of a latent frame.
pub const TOKEN_CELL: usize = 32;
/// The fraction of a cell's mask that keeps its token (`token_keep`).
pub const TOKEN_KEEP_MIN_FRAC: f32 = 0.1;

/// Which of the worker's layouts a request falls in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryLayoutKind {
    /// Pictures at `40 · ref_seconds[j]`, media at `40 · video_start_seconds`.
    Sink,
    /// Pictures at `j`, media after the pictures (no `ref_seconds`).
    Ref2va,
    /// No pictures, media at `40 · video_start_seconds`.
    Shift,
    /// No pictures, media at the text's end.
    T2va,
}

impl MemoryLayoutKind {
    pub fn name(self) -> &'static str {
        match self {
            MemoryLayoutKind::Sink => "sink",
            MemoryLayoutKind::Ref2va => "ref2va",
            MemoryLayoutKind::Shift => "shift",
            MemoryLayoutKind::T2va => "t2va",
        }
    }
}

/// Where the memory pictures and the generated media sit after the text, in
/// rotary ticks (`memory_layout`).
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryLayout {
    /// Picture `j` at `text + offsets[j]`.
    pub offsets: Vec<f64>,
    /// The generated media start at `text + shift`.
    pub shift: f64,
    pub kind: MemoryLayoutKind,
}

/// The worker's rule (`memory_layout`): with pictures and `ref_seconds`, the
/// sink layout (`video_start_seconds` required, offsets non-decreasing and
/// all below the shift); with pictures and no `ref_seconds` (none or
/// empty), the ref2va layout; without pictures, a shift when
/// `video_start_seconds > 0`, else plain T2VA.
pub fn memory_layout(
    n_refs: usize,
    ref_seconds: Option<&[f64]>,
    video_start_seconds: Option<f64>,
) -> Result<MemoryLayout> {
    if n_refs > 0 {
        if let Some(secs) = ref_seconds.filter(|s| !s.is_empty()) {
            let Some(start) = video_start_seconds else {
                return Err(Error::Config(
                    "sink layout without video_start_seconds".into(),
                ));
            };
            let offsets: Vec<f64> = secs.iter().map(|s| TICKS_PER_SECOND * s).collect();
            let shift = TICKS_PER_SECOND * start;
            let sorted = offsets.windows(2).all(|w| w[0] <= w[1]);
            if offsets.len() != n_refs
                || !sorted
                || offsets.iter().any(|o| !o.is_finite())
                || !shift.is_finite()
                || offsets[offsets.len() - 1] >= shift
            {
                return Err(Error::Config(format!(
                    "bad sink layout {offsets:?} / {shift} ({n_refs} pictures: one time each, non-decreasing, all before video_start_seconds)"
                )));
            }
            return Ok(MemoryLayout {
                offsets,
                shift,
                kind: MemoryLayoutKind::Sink,
            });
        }
        return Ok(MemoryLayout {
            offsets: (0..n_refs).map(|j| j as f64).collect(),
            shift: n_refs as f64,
            kind: MemoryLayoutKind::Ref2va,
        });
    }
    let start = video_start_seconds.unwrap_or(0.0);
    if start > 0.0 {
        return Ok(MemoryLayout {
            offsets: vec![],
            shift: TICKS_PER_SECOND * start,
            kind: MemoryLayoutKind::Shift,
        });
    }
    Ok(MemoryLayout {
        offsets: vec![],
        shift: 0.0,
        kind: MemoryLayoutKind::T2va,
    })
}

/// Frame counts a chunked shot takes: `17k + 5` from `min` to `max`.
pub fn shot_frames(min: usize, max: usize) -> Vec<usize> {
    (min..=max)
        .filter(|n| n % packing::FRAMES_PER_CHUNK == packing::LATENTS_PER_CHUNK)
        .collect()
}

/// The worker's `token_keep` on a mask already cover-resized and cropped to
/// the canvas: `mask` is `height × width` row-major foreground in `[0, 1]`,
/// and a cell of `cell × cell` pixels keeps its token when its mean is at
/// least `min_frac`. Returns `(height / cell) · (width / cell)` bools,
/// row-major (the packed video rows of one latent frame).
pub fn token_keep(
    mask: &[f32],
    width: usize,
    height: usize,
    cell: usize,
    min_frac: f32,
) -> Result<Vec<bool>> {
    if mask.len() != width * height || cell == 0 {
        return Err(Error::Geometry(format!(
            "token_keep: a {width}x{height} mask has {} values, got {}",
            width * height,
            mask.len()
        )));
    }
    let (gh, gw) = (height / cell, width / cell);
    let mut keep = Vec::with_capacity(gh * gw);
    for cy in 0..gh {
        for cx in 0..gw {
            let mut sum = 0.0f32;
            for y in cy * cell..(cy + 1) * cell {
                for x in cx * cell..(cx + 1) * cell {
                    sum += mask[y * width + x];
                }
            }
            keep.push(sum / (cell * cell) as f32 >= min_frac);
        }
    }
    Ok(keep)
}

/// The worker's `memory_keep`: one bool per memory row (`count · per`,
/// picture-major), or `None` when no picture has a mask. A picture without a
/// mask, or whose mask keeps no token, keeps all of its rows.
pub fn memory_keep(
    masks: &[Option<Vec<bool>>],
    count: usize,
    per: usize,
) -> Result<Option<Vec<bool>>> {
    if !masks.iter().take(count).any(|m| m.is_some()) {
        return Ok(None);
    }
    let mut keep = vec![true; count * per];
    for (j, m) in masks.iter().take(count).enumerate() {
        if let Some(k) = m {
            if k.len() != per {
                return Err(Error::Geometry(format!(
                    "picture {j}'s keep grid has {} cells, the canvas {per}",
                    k.len()
                )));
            }
            if k.iter().any(|&b| b) {
                keep[j * per..(j + 1) * per].copy_from_slice(k);
            }
        }
    }
    Ok(Some(keep))
}

/// Latent frames per chunk (one native 17-frame VAE block).
pub const CHUNK_LATENTS: usize = packing::LATENTS_PER_CHUNK;

/// The release's evaluations per chunk (`inference_config.json`); 4 is its
/// "equivalence check" setting.
pub const DEFAULT_NFE: usize = 3;

/// `nfe + 1` sigmas `s·b / (1 + (s − 1)·b)` over `b = (nfe − i) / nfe`,
/// computed in f64 and rounded to f32 (`sampler.sigma_grids`).
pub fn chunk_sigmas(nfe: usize, shift: f64) -> Result<Vec<f32>> {
    if !(1..=8).contains(&nfe) {
        return Err(Error::Config(format!(
            "evaluations per chunk must be 1–8 (the release runs 3), got {nfe}"
        )));
    }
    Ok((0..=nfe)
        .map(|i| {
            let b = (nfe - i) as f64 / nfe as f64;
            (shift * b / (1.0 + (shift - 1.0) * b)) as f32
        })
        .collect())
}

/// Chunk boundaries of one clip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkGeometry {
    /// Latent-frame edges, `chunks + 1` values.
    pub video_edges: Vec<usize>,
    /// Audio-latent edges per channel, `chunks + 1` values.
    pub audio_edges: Vec<usize>,
    /// Packed video rows per latent frame.
    pub rows_per_frame: usize,
}

impl ChunkGeometry {
    /// `latent_t = 5n + 2` latent frames (`17(n + 1) + 5` pixel frames) and
    /// `audio_latents` per channel.
    pub fn new(latent_t: usize, audio_latents: usize, rows_per_frame: usize) -> Result<Self> {
        if latent_t < CHUNK_LATENTS + 2 || latent_t % CHUNK_LATENTS != 2 {
            return Err(Error::Geometry(format!(
                "chunked sampling needs 5n + 2 latent frames (n ≥ 1), got {latent_t}"
            )));
        }
        let full = latent_t / CHUNK_LATENTS;
        let mut video_edges: Vec<usize> = (0..=full).map(|i| i * CHUNK_LATENTS).collect();
        video_edges.push(latent_t);
        // ceil(i · 85 / 3): the soundtrack's 40 latents per second over a
        // native block's 17 frames at 24 fps.
        let mut audio_edges: Vec<usize> = (0..=full).map(|i| (i * 85).div_ceil(3)).collect();
        if audio_latents <= *audio_edges.last().unwrap() {
            return Err(Error::Geometry(format!(
                "{audio_latents} audio latents leave the last chunk empty"
            )));
        }
        audio_edges.push(audio_latents);
        if rows_per_frame == 0 {
            return Err(Error::Geometry("empty latent frame".into()));
        }
        Ok(Self {
            video_edges,
            audio_edges,
            rows_per_frame,
        })
    }

    pub fn chunks(&self) -> usize {
        self.video_edges.len() - 1
    }
    pub fn latent_frames(&self) -> usize {
        *self.video_edges.last().unwrap()
    }
    pub fn audio_latents(&self) -> usize {
        *self.audio_edges.last().unwrap()
    }
    /// Latent frames of chunk `c`.
    pub fn frames(&self, c: usize) -> std::ops::Range<usize> {
        self.video_edges[c]..self.video_edges[c + 1]
    }
    /// Packed video rows of chunk `c` (frame-major).
    pub fn video_rows(&self, c: usize) -> std::ops::Range<usize> {
        self.video_edges[c] * self.rows_per_frame..self.video_edges[c + 1] * self.rows_per_frame
    }
    /// Audio latents of chunk `c`, per channel.
    pub fn audio(&self, c: usize) -> std::ops::Range<usize> {
        self.audio_edges[c]..self.audio_edges[c + 1]
    }
    /// Rows of chunk `c` in its pass: both channels' audio, then the video.
    pub fn rows(&self, c: usize) -> usize {
        AUDIO_CHANNELS * self.audio(c).len() + self.video_rows(c).len()
    }
    /// The largest chunk's rows.
    pub fn max_rows(&self) -> usize {
        (0..self.chunks()).map(|c| self.rows(c)).max().unwrap()
    }

    /// The earlier chunks chunk `c` attends to: chunk 0 and the two before
    /// `c` (`p == 0 or p ≥ c − 2`), ascending.
    pub fn retained(c: usize) -> Vec<usize> {
        (0..c).filter(|&p| p == 0 || p + 2 >= c).collect()
    }

    /// The most keys any pass of a `text`-row prompt attends to.
    pub fn max_keys(&self, text: usize) -> usize {
        (0..self.chunks())
            .map(|c| {
                text + self.rows(c)
                    + Self::retained(c)
                        .into_iter()
                        .map(|p| self.rows(p))
                        .sum::<usize>()
            })
            .max()
            .unwrap()
    }

    /// Rotary positions of the text rows and of every chunk's rows (in the
    /// pass order of [`ChunkGeometry::rows`]), from the base T2VA layout at
    /// the canvas's latent size; the media start at the text's end.
    pub fn positions(
        &self,
        text: usize,
        latent_h: usize,
        latent_w: usize,
        patch: (usize, usize, usize),
    ) -> Result<(Vec<[f64; 3]>, Vec<ChunkPositions>)> {
        let (t, _, c) = self.positions_with(text, latent_h, latent_w, patch, 0.0, &[])?;
        Ok((t, c))
    }

    /// [`ChunkGeometry::positions`] with the media shifted by `shift` ticks
    /// (video and audio times alike) and one latent frame of memory rows per
    /// `mem_offsets[j]` at time `text + mem_offsets[j]` on the first latent
    /// frame's spatial grid (the release's `positions`). Returns the text
    /// rows, the memory rows (picture-major) and every chunk's rows.
    pub fn positions_with(
        &self,
        text: usize,
        latent_h: usize,
        latent_w: usize,
        patch: (usize, usize, usize),
        shift: f64,
        mem_offsets: &[f64],
    ) -> Result<Positioned> {
        let n = self.audio_latents();
        let layout: Layout = packing::build_layout(
            &vec![TEXT_TAG; text],
            self.latent_frames(),
            latent_h,
            latent_w,
            n,
            patch,
            &[],
        )?;
        let s = self.rows_per_frame;
        if layout.num_target_video_rows() != self.latent_frames() * s {
            return Err(Error::Geometry(format!(
                "{} video rows per latent frame, the canvas has {}",
                s,
                layout.num_target_video_rows() / self.latent_frames()
            )));
        }
        let pos = &layout.position_ids;
        let text_pos: Vec<[f64; 3]> = layout
            .text_indices
            .iter()
            .map(|&i| pos[i as usize])
            .collect();
        let audio0 = layout.audio_indices[0] as usize;
        let video0 = layout.video_indices[0] as usize;
        let chunks = (0..self.chunks())
            .map(|c| {
                let mut out = Vec::with_capacity(self.rows(c));
                for ch in 0..AUDIO_CHANNELS {
                    for i in self.audio(c) {
                        let p = pos[audio0 + ch * n + i];
                        out.push([p[0] + shift, p[1], p[2]]);
                    }
                }
                for f in self.frames(c) {
                    let t = video_time(text, f) + shift;
                    for j in 0..s {
                        let p = pos[video0 + f * s + j];
                        out.push([t, p[1], p[2]]);
                    }
                }
                out
            })
            .collect();
        let mut mem = Vec::with_capacity(mem_offsets.len() * s);
        for off in mem_offsets {
            for j in 0..s {
                let p = pos[video0 + j];
                mem.push([text as f64 + off, p[1], p[2]]);
            }
        }
        Ok((text_pos, mem, chunks))
    }
}

/// The release's rotary time of video latent `index` after `text` prompt rows.
pub fn video_time(text: usize, index: usize) -> f64 {
    const SPANS: [usize; 5] = [1, 4, 4, 4, 4];
    let within: usize = SPANS[..index % 5].iter().sum();
    text as f64 + (index / 5) as f64 * (85.0 / 3.0) + 5.0 / 3.0 * within as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The release's `inference_config.json`.
    #[test]
    fn matches_the_released_config() {
        let g = ChunkGeometry::new(37, 207, 1008).unwrap();
        assert_eq!(g.video_edges, [0, 5, 10, 15, 20, 25, 30, 35, 37]);
        assert_eq!(g.audio_edges, [0, 29, 57, 85, 114, 142, 170, 199, 207]);
        assert_eq!(g.chunks(), 8);
        assert_eq!(
            chunk_sigmas(3, 12.0).unwrap(),
            [1.0, 0.96, 0.857_142_87, 0.0]
        );
        assert_eq!(chunk_sigmas(3, 3.0).unwrap(), [1.0, 0.857_142_87, 0.6, 0.0]);
        // 124 frames at the release's canvas give these latents.
        assert_eq!(packing::video_latent_frames(124).unwrap(), 37);
        assert_eq!(packing::audio_latents(124), 207);
    }

    #[test]
    fn retained_is_first_and_two_previous() {
        assert_eq!(ChunkGeometry::retained(0), Vec::<usize>::new());
        assert_eq!(ChunkGeometry::retained(1), [0]);
        assert_eq!(ChunkGeometry::retained(2), [0, 1]);
        assert_eq!(ChunkGeometry::retained(3), [0, 1, 2]);
        assert_eq!(ChunkGeometry::retained(4), [0, 2, 3]);
        assert_eq!(ChunkGeometry::retained(7), [0, 5, 6]);
    }

    #[test]
    fn video_time_is_the_base_grid() {
        let base = packing::temporal_position_grid(37, 9.0);
        for (i, t) in base.iter().enumerate() {
            assert!((video_time(9, i) - t).abs() < 1e-12, "{i}");
        }
        assert_eq!(video_time(9, 5), 9.0 + 85.0 / 3.0);
    }

    #[test]
    fn positions_cover_each_chunk() {
        // 39 frames: 12 latents, 65 audio latents, a 4×6 latent canvas.
        let g = ChunkGeometry::new(12, packing::audio_latents(39), 6).unwrap();
        assert_eq!(g.video_edges, [0, 5, 10, 12]);
        assert_eq!(g.audio_edges, [0, 29, 57, 65]);
        assert_eq!(g.rows(2), 2 * 8 + 12);
        assert_eq!(g.max_keys(4), 4 + g.rows(0) + g.rows(1) + g.rows(2));
        let (text, chunks) = g.positions(4, 4, 6, (1, 2, 2)).unwrap();
        assert_eq!(text[3], [3.0, 0.0, 0.0]);
        let layout = packing::build_layout(&[TEXT_TAG; 4], 12, 4, 6, 65, (1, 2, 2), &[]).unwrap();
        for (c, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.len(), g.rows(c));
            // Channel 1's first audio row of the chunk.
            let a = g.audio(c);
            assert_eq!(chunk[a.len()], layout.position_ids[4 + 65 + a.start]);
            // The chunk's first video row: the base spatial grid.
            let v = layout.position_ids[4 + 130 + g.video_rows(c).start];
            let p = chunk[2 * a.len()];
            assert_eq!((p[1], p[2]), (v[1], v[2]));
            assert!((p[0] - v[0]).abs() < 1e-12);
        }
        assert!(ChunkGeometry::new(11, 65, 6).is_err());
        assert!(ChunkGeometry::new(12, 57, 6).is_err());
    }

    /// The release's `positions(g, text_len, mem_offsets, shift)`: media
    /// times `+ shift`, picture `j` at `text_len + offsets[j]` on frame 0's grid.
    #[test]
    fn shifted_positions_and_memory_rows() {
        let g = ChunkGeometry::new(12, packing::audio_latents(39), 6).unwrap();
        let (text, mem, chunks) = g
            .positions_with(4, 4, 6, (1, 2, 2), 80.0, &[0.0, 10.0])
            .unwrap();
        let (_, plain) = g.positions(4, 4, 6, (1, 2, 2)).unwrap();
        assert_eq!(text[3], [3.0, 0.0, 0.0]);
        for (c, chunk) in chunks.iter().enumerate() {
            for (p, q) in chunk.iter().zip(&plain[c]) {
                assert!((p[0] - q[0] - 80.0).abs() < 1e-12);
                assert_eq!((p[1], p[2]), (q[1], q[2]));
            }
        }
        // The first video row of chunk 0 is at text + shift.
        assert!((chunks[0][2 * g.audio(0).len()][0] - 84.0).abs() < 1e-12);
        assert_eq!(mem.len(), 12);
        for j in 0..6 {
            let frame0 = plain[0][2 * g.audio(0).len() + j];
            assert_eq!(mem[j], [4.0, frame0[1], frame0[2]]);
            assert_eq!(mem[6 + j], [14.0, frame0[1], frame0[2]]);
        }
    }

    /// The worker's `memory_layout` rules and refusals.
    #[test]
    fn memory_layouts_of_the_worker() {
        let sink = memory_layout(3, Some(&[0.0, 0.25, 0.5]), Some(2.0)).unwrap();
        assert_eq!(sink.kind, MemoryLayoutKind::Sink);
        assert_eq!(sink.offsets, [0.0, 10.0, 20.0]);
        assert_eq!(sink.shift, 80.0);
        // No ref_seconds (or an empty list): ref2va layout, video_start ignored.
        let r = memory_layout(2, None, Some(2.0)).unwrap();
        assert_eq!((r.kind, r.shift), (MemoryLayoutKind::Ref2va, 2.0));
        assert_eq!(r.offsets, [0.0, 1.0]);
        assert_eq!(
            memory_layout(2, Some(&[]), None).unwrap().kind,
            MemoryLayoutKind::Ref2va
        );
        let s = memory_layout(0, Some(&[0.0]), Some(1.5)).unwrap();
        assert_eq!((s.kind, s.shift), (MemoryLayoutKind::Shift, 60.0));
        assert!(s.offsets.is_empty());
        let t = memory_layout(0, None, Some(0.0)).unwrap();
        assert_eq!((t.kind, t.shift), (MemoryLayoutKind::T2va, 0.0));
        assert_eq!(
            memory_layout(0, None, None).unwrap().kind,
            MemoryLayoutKind::T2va
        );
        // Refusals: no video start, a count mismatch, out of order, a picture
        // at or after the shot's start.
        assert!(memory_layout(1, Some(&[0.0]), None).is_err());
        assert!(memory_layout(2, Some(&[0.0]), Some(2.0)).is_err());
        assert!(memory_layout(2, Some(&[0.5, 0.25]), Some(2.0)).is_err());
        assert!(memory_layout(2, Some(&[0.0, 2.0]), Some(2.0)).is_err());
        // Equal times are allowed (non-decreasing).
        assert!(memory_layout(2, Some(&[0.5, 0.5]), Some(2.0)).is_ok());
        assert_eq!(shot_frames(124, 200), [124, 141, 158, 175, 192]);
    }

    /// `token_keep` on hand values, and `memory_keep`'s fall-backs.
    #[test]
    fn token_keep_and_memory_keep() {
        // A 4×2 canvas of 2-pixel cells: 2×1 cells.
        let mask = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(token_keep(&mask, 4, 2, 2, 0.25).unwrap(), [true, false]);
        assert_eq!(token_keep(&mask, 4, 2, 2, 0.26).unwrap(), [false, false]);
        assert!(token_keep(&mask, 4, 3, 2, 0.1).is_err());
        // 64×32 canvas, 32-pixel cells: 2 cells; the left one 12.5 % foreground
        // (kept at 0.1), the right one 0 %.
        let mut m = vec![0.0f32; 64 * 32];
        for y in 0..4 {
            for x in 0..32 {
                m[y * 64 + x] = 1.0;
            }
        }
        assert_eq!(
            token_keep(&m, 64, 32, TOKEN_CELL, TOKEN_KEEP_MIN_FRAC).unwrap(),
            [true, false]
        );
        assert_eq!(memory_keep(&[None, None], 2, 2).unwrap(), None);
        // Picture 0 drops its second cell; picture 1 (no mask) keeps all;
        // a mask keeping nothing keeps all.
        let k = memory_keep(&[Some(vec![true, false]), None], 2, 2).unwrap();
        assert_eq!(k, Some(vec![true, false, true, true]));
        let k = memory_keep(&[Some(vec![false, false]), Some(vec![false, true])], 2, 2).unwrap();
        assert_eq!(k, Some(vec![true, true, false, true]));
        assert!(memory_keep(&[Some(vec![true])], 1, 2).is_err());
    }
}
