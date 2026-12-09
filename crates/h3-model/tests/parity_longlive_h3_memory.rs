//! LongLive-H3 with Agentic LongLive's memory pictures against the
//! reference's own K/V-cached sampler (NVlabs/LongLive
//! `Agentic-LongLive/agentic_longlive/workers/longlive_h3/core.py`;
//! `scripts/reference/make_longlive_h3_memory_fixture.py`): two pictures in
//! the sink layout (ticks 0 and 10, the media shifted 80) with a keep mask
//! dropping two rows of picture 0, over a tiny diffusers
//! `MiniMaxH3Transformer3DModel`. The sampler replays the fixture's torch
//! draws (the memory generator's first) and is held to every evaluation's
//! velocity and to the final latents. Skips when the fixture is absent.

use h3_core::{
    chunked::ChunkGeometry,
    config::H3Config,
    schedule::Shifts,
    weights::{SafetensorsDir, WeightSource},
};
use h3_cpu::Cpu;
use h3_model::{
    chunked::{ChunkPlan, ChunkRun, MemoryInput, Replay},
    dit::{Attention, H3Dit, LoadOptions},
    vae::Volume,
};
use std::path::PathBuf;

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) + 1e-6;
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

fn get(src: &SafetensorsDir, name: &str) -> Vec<f32> {
    let (_, shape, _) = src.raw(name).unwrap();
    src.get(name, &shape).unwrap()
}

#[test]
fn longlive_h3_memory_pictures_match_the_reference() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/longlive_h3_memory_tiny.safetensors");
    if !p.is_file() {
        eprintln!(
            "skipped: {} is absent (run scripts/reference/make_longlive_h3_memory_fixture.py)",
            p.display()
        );
        return;
    }
    let src = SafetensorsDir::open(&p).unwrap();
    let be = Cpu;
    let cfg = H3Config {
        in_channels: 24,
        audio_in_channels: 32,
        ..H3Config::tiny()
    };
    let dit = H3Dit::load(&be, cfg.clone(), &src, &LoadOptions::default(), &[]).unwrap();
    // 96×64 canvas: a 4×6 latent, 6 rows per latent frame; 124 frames.
    let g = ChunkGeometry::new(37, 207, 6).unwrap();
    let plan = ChunkPlan::new(3, Shifts::H3).unwrap();
    let text_rows = 5;
    let text = dit.refine_text(
        &be,
        &src.get("input.text", &[text_rows, cfg.text_dim]).unwrap(),
    );
    let tables = dit
        .adaln_tables(&be, &src, &[], &plan.clocks(), None)
        .unwrap();
    let memory = Volume::from_data(24, 2, 4, 6, get(&src, "input.memory"));
    let keep: Vec<bool> = get(&src, "input.keep").iter().map(|&k| k > 0.5).collect();
    assert_eq!(keep.iter().filter(|k| **k).count(), 10);
    let offsets = get(&src, "input.offsets")
        .iter()
        .map(|&o| o as f64)
        .collect::<Vec<_>>();
    let shift = get(&src, "input.shift")[0] as f64;
    assert_eq!((offsets.as_slice(), shift), ([0.0, 10.0].as_slice(), 80.0));
    // The worker's layout for ref_seconds [0, 0.25] at video_start 2 s.
    let layout = h3_core::chunked::memory_layout(2, Some(&[0.0, 0.25]), Some(2.0)).unwrap();
    assert_eq!(
        (layout.offsets.as_slice(), layout.shift),
        (offsets.as_slice(), shift)
    );
    // The memory generator's draw, the clip's four, then two per evaluation.
    let mut replay = Replay((0..53).map(|i| get(&src, &format!("draw.{i}"))).collect());
    let run = ChunkRun {
        geometry: &g,
        latent_hw: (4, 6),
        plan: &plan,
        attention: Attention::Dense {
            qk8: false,
            pv8: false,
        },
        ffn_chunk: usize::MAX,
        shift,
        memory: Some(MemoryInput {
            latents: &memory,
            offsets: &offsets,
            keep: Some(&keep),
        }),
    };
    let mut worst = 0f32;
    let mut seen = 0;
    let out = dit
        .sample_chunked(
            &be,
            &tables,
            &text,
            text_rows,
            &run,
            &mut replay,
            &mut |e| {
                let (rv, ra) = (
                    rel(e.video, &get(&src, &format!("fwd.{}.video", e.index))),
                    rel(e.audio, &get(&src, &format!("fwd.{}.audio", e.index))),
                );
                eprintln!(
                    "chunk {} evaluation {}: video {rv:.2e} audio {ra:.2e}",
                    e.chunk, e.stage
                );
                assert!(
                    rv < 1e-4 && ra < 1e-4,
                    "chunk {} evaluation {}: video {rv:.2e} audio {ra:.2e}",
                    e.chunk,
                    e.stage
                );
                worst = worst.max(rv).max(ra);
                seen += 1;
            },
        )
        .unwrap();
    assert_eq!(seen, 24);
    assert!(replay.0.is_empty(), "{} draws left over", replay.0.len());
    let (rv, ra) = (
        rel(&out.video, &get(&src, "expected.video")),
        rel(&out.audio, &get(&src, "expected.audio")),
    );
    eprintln!("final: video {rv:.2e} audio {ra:.2e}, worst evaluation {worst:.2e}");
    assert!(
        rv < 1e-4 && ra < 1e-4,
        "final video {rv:.2e} audio {ra:.2e}"
    );

    // Without the keep mask, or at the unshifted positions, the pictures'
    // rows are others: the test sees the mask and the layout.
    for (name, keep, shift) in [
        ("no keep mask", None, shift),
        ("no shift", Some(&keep[..]), 0.0),
    ] {
        let mut replay = Replay((0..53).map(|i| get(&src, &format!("draw.{i}"))).collect());
        let run = ChunkRun {
            shift,
            memory: Some(MemoryInput {
                latents: &memory,
                offsets: &offsets,
                keep,
            }),
            ..run
        };
        let other = dit
            .sample_chunked(
                &be,
                &tables,
                &text,
                text_rows,
                &run,
                &mut replay,
                &mut |_| {},
            )
            .unwrap();
        let rv = rel(&other.video, &get(&src, "expected.video"));
        eprintln!("{name}: final video {rv:.2e}");
        assert!(rv > 1e-3, "{name}: {rv:.2e}");
    }
}
