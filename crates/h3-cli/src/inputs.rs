//! Conditioning inputs once decoded (keyframe images, reference images /
//! frames / soundtracks, the continuation clip) and their sizing to the
//! model's contracts: keyframes at the canvas, reference images at the
//! reference short edge, reference videos at H3's canvas rule, the
//! continuation at the canvas; LongLive-H3's memory pictures (and their
//! masks) cover-cropped to the canvas. `generate` fills them from files and
//! `serve` from a request's base64 fields; both hand [`prepare`]'s result to
//! the pipeline, so the two paths cannot drift apart.

use anyhow::{Result, bail};
use h3_core::{
    chunked::{TOKEN_CELL, TOKEN_KEEP_MIN_FRAC, token_keep},
    packing::{self, Anchor, Geometry},
    variant::Task,
};
use h3_model::{
    pipeline::{Continuation, MemoryRequest, Reference},
    vae::Volume,
};
use h3_text::{
    PresentedRef,
    image::{Filter, Image},
};

/// The shortest reference video: one full causal-VAE chunk after the first
/// latent frame (`trim_reference_frames` keeps `17n + 5` frames, n ≥ 1).
pub const MIN_REFERENCE_FRAMES: usize = packing::FRAMES_PER_CHUNK + packing::LATENTS_PER_CHUNK;

/// One Ref2VA reference as decoded.
pub enum RefInput {
    Image(Image),
    Video {
        frames: Vec<Image>,
        /// The container's frame rate when it states one (H3 assumes 24).
        fps: Option<f64>,
        audio: Option<[Vec<f32>; 2]>,
    },
    /// 32 kHz stereo.
    Audio([Vec<f32>; 2]),
}

impl RefInput {
    pub fn kind(&self) -> &'static str {
        match self {
            RefInput::Image(_) => "image",
            RefInput::Video { .. } => "video",
            RefInput::Audio(_) => "audio",
        }
    }
}

/// Everything a request conditions on besides its prompt.
#[derive(Default)]
pub struct Inputs {
    /// In anchor order.
    pub keyframes: Vec<(Anchor, Image)>,
    pub refs: Vec<RefInput>,
    /// 5 / 22 / 39 frames and an optional 32 kHz stereo soundtrack.
    pub continuation: Option<(Vec<Image>, Option<[Vec<f32>; 2]>)>,
    /// LongLive-H3's memory layout: one foreground mask or `None` per
    /// reference (may be shorter), the pictures' times and the shot's start.
    pub ref_masks: Vec<Option<Image>>,
    pub ref_seconds: Option<Vec<f64>>,
    pub video_start_seconds: Option<f64>,
}

impl Inputs {
    pub fn is_empty(&self) -> bool {
        self.keyframes.is_empty() && self.refs.is_empty() && self.continuation.is_none()
    }

    /// Whether any of the chunked sampler's memory fields is set.
    pub fn has_memory_fields(&self) -> bool {
        !self.ref_masks.is_empty()
            || self.ref_seconds.is_some()
            || self.video_start_seconds.is_some()
    }

    /// The task these inputs imply: references or a continuation make a
    /// Ref2VA run, keyframes an FL2VA run, nothing a T2VA run.
    pub fn implied_task(&self) -> Task {
        if !self.refs.is_empty() || self.continuation.is_some() {
            Task::Ref2va
        } else if !self.keyframes.is_empty() {
            Task::Fl2va
        } else {
            Task::T2va
        }
    }
}

impl std::fmt::Debug for Inputs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Inputs")
            .field(
                "keyframes",
                &self.keyframes.iter().map(|(a, _)| *a).collect::<Vec<_>>(),
            )
            .field(
                "refs",
                &self.refs.iter().map(RefInput::kind).collect::<Vec<_>>(),
            )
            .field(
                "continuation",
                &self
                    .continuation
                    .as_ref()
                    .map(|(fr, a)| (fr.len(), a.is_some())),
            )
            .field(
                "ref_masks",
                &self
                    .ref_masks
                    .iter()
                    .map(Option::is_some)
                    .collect::<Vec<_>>(),
            )
            .field("ref_seconds", &self.ref_seconds)
            .field("video_start_seconds", &self.video_start_seconds)
            .finish()
    }
}

/// How references are sized.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sizing {
    /// The release contracts: images at `ref_short_edge` (2048 for H3,
    /// Pika's tier value), videos at H3's canvas rule (768 short edge).
    Release { ref_short_edge: usize },
    /// Everything at the target canvas: the tiny synthetic pipeline, whose
    /// VAE cannot afford a 2048-pixel reference.
    Canvas,
    /// LongLive-H3's memory pictures (Agentic LongLive's `cover_resize`):
    /// reference images cover-scaled (bicubic) and centre-cropped to the
    /// canvas, their masks likewise (bilinear) into keep grids; nothing is
    /// presented to the conditioner, and videos / soundtracks are refused.
    Memory,
}

/// Inputs sized for the pipeline and for the conditioner.
pub struct Prepared {
    pub keyframes: Vec<(Anchor, Volume)>,
    /// The keyframes at the canvas, for the conditioner (FL2VA).
    pub kf_images: Vec<Image>,
    pub references: Vec<Reference>,
    /// The references as the conditioner sees them (Ref2VA).
    pub presented: Vec<PresentedRef>,
    pub continuation: Option<Continuation>,
    /// The chunked sampler's memory layout (empty elsewhere).
    pub memory: MemoryRequest,
}

/// The worker's `token_keep`: the mask as PIL's `L`, cover-resized
/// (bilinear) and centre-cropped to the canvas, one bool per 32-pixel cell
/// whose mean is at least 10 % foreground (row-major: the packed video rows
/// of one latent frame).
pub fn mask_keep(mask: &Image, g: Geometry) -> Result<Vec<bool>> {
    let m = mask
        .to_gray()
        .cover_canvas(g.width, g.height, Filter::Bilinear);
    let gray: Vec<f32> = m.rgb.chunks_exact(3).map(|p| p[0] as f32 / 255.0).collect();
    Ok(token_keep(
        &gray,
        g.width,
        g.height,
        TOKEN_CELL,
        TOKEN_KEEP_MIN_FRAC,
    )?)
}

/// Size the inputs for canvas `g`. `pika`: Pika's keyframe rule (the first
/// frame is letterboxed to the canvas, not stretched).
pub fn prepare(inputs: Inputs, g: Geometry, pika: bool, sizing: Sizing) -> Result<Prepared> {
    if inputs.has_memory_fields() && sizing != Sizing::Memory {
        bail!(
            "ref_seconds / video_start_seconds / reference masks belong to LongLive-H3's memory pictures (--variant longlive-h3)"
        );
    }
    if inputs.ref_masks.len() > inputs.refs.len() {
        bail!(
            "{} reference masks for {} references",
            inputs.ref_masks.len(),
            inputs.refs.len()
        );
    }
    let memory = if sizing == Sizing::Memory {
        let mut keep = Vec::with_capacity(inputs.ref_masks.len());
        for (j, m) in inputs.ref_masks.iter().enumerate() {
            keep.push(match m {
                Some(im) => {
                    Some(mask_keep(im, g).map_err(|e| anyhow::anyhow!("reference mask {j}: {e}"))?)
                }
                None => None,
            });
        }
        MemoryRequest {
            ref_seconds: inputs.ref_seconds.clone(),
            video_start_seconds: inputs.video_start_seconds,
            keep,
        }
    } else {
        MemoryRequest::default()
    };
    let mut keyframes = Vec::new();
    let mut kf_images = Vec::new();
    for (anchor, im) in inputs.keyframes {
        let stretch = anchor == Anchor::First && !pika;
        let im = im.fit_canvas(g.width, g.height, stretch);
        keyframes.push((anchor, im.to_volume()));
        kf_images.push(im);
    }
    let mut references = Vec::new();
    let mut presented = Vec::new();
    for r in inputs.refs {
        match r {
            RefInput::Image(im) => {
                let im = match sizing {
                    Sizing::Release { ref_short_edge } => {
                        let (h, w) =
                            packing::reference_image_size(im.width, im.height, ref_short_edge)?;
                        im.resize(w, h, Filter::Lanczos)
                    }
                    Sizing::Canvas => im.fit_canvas(g.width, g.height, false),
                    Sizing::Memory => {
                        references.push(Reference::Image(
                            im.cover_canvas(g.width, g.height, Filter::Bicubic)
                                .to_volume(),
                        ));
                        continue;
                    }
                };
                references.push(Reference::Image(im.to_volume()));
                presented.push(PresentedRef::Image(im));
            }
            RefInput::Video { .. } | RefInput::Audio(_) if sizing == Sizing::Memory => {
                bail!(
                    "LongLive-H3 takes memory pictures (images) only, not a {} reference",
                    r.kind()
                );
            }
            RefInput::Video { frames, fps, audio } => {
                if frames.len() < MIN_REFERENCE_FRAMES {
                    bail!(
                        "a reference video needs at least {MIN_REFERENCE_FRAMES} frames (17n + 5 at 24 fps), got {}",
                        frames.len()
                    );
                }
                if fps.is_some_and(|f| (f - 24.0).abs() > 1e-6) {
                    eprintln!(
                        "warning: a reference video is {:.2} fps; H3 treats reference frames as 24 fps (resample with ffmpeg -r 24)",
                        fps.unwrap()
                    );
                }
                let n = packing::trim_reference_frames(frames.len().min(g.frames));
                let (h, w) = match sizing {
                    Sizing::Release { .. } => packing::canvas_size(
                        frames[0].width as f64,
                        frames[0].height as f64,
                        packing::SHORT_EDGE,
                        packing::MAX_PIXELS,
                    )?,
                    Sizing::Canvas | Sizing::Memory => (g.height, g.width),
                };
                let fr: Vec<Image> = frames[..n]
                    .iter()
                    .map(|f| f.resize(w, h, Filter::Lanczos))
                    .collect();
                references.push(Reference::Video {
                    pixels: Image::frames_to_volume(&fr),
                    audio: audio.clone(),
                });
                presented.push(PresentedRef::Video {
                    frames: fr,
                    has_audio: audio.is_some(),
                });
            }
            RefInput::Audio(a) => {
                references.push(Reference::Audio(a));
                presented.push(PresentedRef::Audio);
            }
        }
    }
    let continuation = match inputs.continuation {
        Some(_) if sizing == Sizing::Memory => {
            bail!("LongLive-H3 takes no continuation clip (memory pictures carry the context)")
        }
        Some((frames, audio)) => {
            if !packing::CONTINUATION_FRAMES.contains(&frames.len()) {
                bail!(
                    "a continuation clip has 5, 22 or 39 frames, got {}",
                    frames.len()
                );
            }
            let fr: Vec<Image> = frames
                .iter()
                .map(|f| f.fit_canvas(g.width, g.height, false))
                .collect();
            Some(Continuation {
                pixels: Image::frames_to_volume(&fr),
                audio,
            })
        }
        None => None,
    };
    Ok(Prepared {
        keyframes,
        kf_images,
        references,
        presented,
        continuation,
        memory,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn im(w: usize, h: usize) -> Image {
        Image::new(w, h, vec![100; w * h * 3])
    }

    #[test]
    fn inputs_imply_their_task() {
        let mut i = Inputs::default();
        assert_eq!(i.implied_task(), Task::T2va);
        i.keyframes.push((Anchor::Last, im(4, 4)));
        assert_eq!(i.implied_task(), Task::Fl2va);
        i.refs.push(RefInput::Image(im(4, 4)));
        assert_eq!(i.implied_task(), Task::Ref2va);
        assert!(!i.is_empty());
    }

    #[test]
    fn prepare_sizes_everything_to_its_contract() {
        let g = Geometry {
            width: 64,
            height: 32,
            frames: 124,
        };
        let inputs = Inputs {
            keyframes: vec![(Anchor::First, im(10, 10)), (Anchor::Last, im(100, 20))],
            refs: vec![
                RefInput::Image(im(30, 20)),
                RefInput::Video {
                    frames: vec![im(8, 8); 24],
                    fps: Some(24.0),
                    audio: None,
                },
                RefInput::Audio([vec![0.0; 100], vec![0.0; 100]]),
            ],
            continuation: Some((vec![im(8, 6); 5], None)),
            ..Default::default()
        };
        let p = prepare(inputs, g, false, Sizing::Canvas).unwrap();
        assert_eq!(p.keyframes.len(), 2);
        for (_, v) in &p.keyframes {
            assert_eq!((v.t, v.h, v.w), (1, 32, 64));
        }
        assert_eq!(p.kf_images.len(), 2);
        assert_eq!(p.references.len(), 3);
        match &p.references[0] {
            Reference::Image(v) => assert_eq!((v.h, v.w), (32, 64)),
            _ => panic!("image first"),
        }
        match &p.references[1] {
            // 24 frames trim to 17 + 5.
            Reference::Video { pixels, audio } => {
                assert_eq!((pixels.t, pixels.h, pixels.w), (22, 32, 64));
                assert!(audio.is_none());
            }
            _ => panic!("video second"),
        }
        // A reference video shorter than a chunk is refused, not trimmed up.
        let inputs = Inputs {
            refs: vec![RefInput::Video {
                frames: vec![im(8, 8); 7],
                fps: None,
                audio: None,
            }],
            ..Default::default()
        };
        assert!(prepare(inputs, g, false, Sizing::Canvas).is_err());
        assert!(matches!(p.presented[2], PresentedRef::Audio));
        let c = p.continuation.unwrap();
        assert_eq!((c.pixels.t, c.pixels.h, c.pixels.w), (5, 32, 64));

        // The release rule puts a reference image on the 32-pixel grid at the
        // short edge.
        let inputs = Inputs {
            refs: vec![RefInput::Image(im(30, 20))],
            ..Default::default()
        };
        let p = prepare(inputs, g, false, Sizing::Release { ref_short_edge: 64 }).unwrap();
        match &p.references[0] {
            Reference::Image(v) => assert_eq!((v.h, v.w), (64, 96)),
            _ => panic!("image"),
        }
        // A continuation of the wrong length is refused.
        let inputs = Inputs {
            continuation: Some((vec![im(8, 6); 6], None)),
            ..Default::default()
        };
        assert!(prepare(inputs, g, false, Sizing::Canvas).is_err());
    }

    /// LongLive-H3's memory pictures: cover-cropped to the canvas and kept
    /// from the conditioner; masks become keep grids by the worker's rule;
    /// videos, soundtracks, a continuation and memory fields on another
    /// sampler are refused.
    #[test]
    fn memory_pictures_are_cover_cropped_and_masked() {
        let g = Geometry {
            width: 64,
            height: 32,
            frames: 124,
        };
        // A 64×32 mask whose left cell is 1/8 foreground, the right one black.
        let mut rgb = vec![0u8; 64 * 32 * 3];
        for y in 0..4 {
            for x in 0..32 {
                rgb[(y * 64 + x) * 3..(y * 64 + x) * 3 + 3].copy_from_slice(&[255, 255, 255]);
            }
        }
        let mask = Image::new(64, 32, rgb);
        assert_eq!(mask_keep(&mask, g).unwrap(), [true, false]);
        // A 2× larger mask of the same picture gives the same grid; a blank
        // one keeps nothing (the pipeline then keeps the whole picture).
        let big = mask.resize(128, 64, Filter::Bilinear);
        assert_eq!(mask_keep(&big, g).unwrap(), [true, false]);
        let black = Image::new(8, 8, vec![0; 8 * 8 * 3]);
        assert_eq!(mask_keep(&black, g).unwrap(), [false, false]);
        let inputs = Inputs {
            refs: vec![RefInput::Image(im(30, 20)), RefInput::Image(im(300, 100))],
            ref_masks: vec![Some(mask.clone())],
            ref_seconds: Some(vec![0.0, 0.25]),
            video_start_seconds: Some(2.0),
            ..Default::default()
        };
        let p = prepare(inputs, g, false, Sizing::Memory).unwrap();
        assert_eq!(p.references.len(), 2);
        for r in &p.references {
            match r {
                Reference::Image(v) => assert_eq!((v.t, v.h, v.w), (1, 32, 64)),
                _ => panic!("image"),
            }
        }
        assert!(p.presented.is_empty());
        assert_eq!(
            p.memory,
            MemoryRequest {
                ref_seconds: Some(vec![0.0, 0.25]),
                video_start_seconds: Some(2.0),
                keep: vec![Some(vec![true, false])],
            }
        );
        let refused = |inputs: Inputs, sizing: Sizing| prepare(inputs, g, false, sizing).is_err();
        assert!(refused(
            Inputs {
                refs: vec![RefInput::Audio([vec![0.0; 10], vec![0.0; 10]])],
                ..Default::default()
            },
            Sizing::Memory
        ));
        assert!(refused(
            Inputs {
                refs: vec![RefInput::Video {
                    frames: vec![im(8, 8); 22],
                    fps: None,
                    audio: None
                }],
                ..Default::default()
            },
            Sizing::Memory
        ));
        assert!(refused(
            Inputs {
                continuation: Some((vec![im(8, 6); 5], None)),
                ..Default::default()
            },
            Sizing::Memory
        ));
        assert!(refused(
            Inputs {
                refs: vec![RefInput::Image(im(8, 8))],
                ref_masks: vec![None, None],
                ..Default::default()
            },
            Sizing::Memory
        ));
        assert!(refused(
            Inputs {
                video_start_seconds: Some(2.0),
                ..Default::default()
            },
            Sizing::Canvas
        ));
    }
}
