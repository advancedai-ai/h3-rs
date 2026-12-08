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
//! * Rotary time of video latent `i`: `L + ⌊i/5⌋·85/3 + 5/3·Σ(1, 4, 4, 4,
//!   4)[: i mod 5]` (f64, the release's closed form; text rows `[i, 0, 0]`,
//!   audio rows as the base layout's).

use crate::{
    Error, Result,
    packing::{self, AUDIO_CHANNELS, Layout, TEXT_TAG},
};

/// One chunk's rotary positions (`[t, h, w]` per row, audio rows first).
pub type ChunkPositions = Vec<[f64; 3]>;

/// The clean clock of text and of every finished (context) chunk; a context
/// chunk's input is `0.999 · clean + (1 − 0.999) · context noise` (f32).
pub const CONTEXT_CLOCK: f32 = 0.999;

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
    /// the canvas's latent size.
    pub fn positions(
        &self,
        text: usize,
        latent_h: usize,
        latent_w: usize,
        patch: (usize, usize, usize),
    ) -> Result<(Vec<[f64; 3]>, Vec<ChunkPositions>)> {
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
                        out.push(pos[audio0 + ch * n + i]);
                    }
                }
                for f in self.frames(c) {
                    let t = video_time(text, f);
                    for j in 0..s {
                        let p = pos[video0 + f * s + j];
                        out.push([t, p[1], p[2]]);
                    }
                }
                out
            })
            .collect();
        Ok((text_pos, chunks))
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
}
