//! LongLive-H3's chunked sampler against the release's own runtime
//! (`scripts/reference/make_longlive_h3_fixture.py`: `generate_sample` with
//! `ChunkedH3Runtime`, recompute-everything attention groups, over a tiny
//! diffusers `MiniMaxH3Transformer3DModel`). The K/V-cached sampler replays
//! the fixture's torch draws and is held to every evaluation's velocity,
//! chunk by chunk, and to the final latents. Skips when the fixture is absent.

use h3_core::{
    chunked::ChunkGeometry,
    config::H3Config,
    schedule::Shifts,
    weights::{SafetensorsDir, WeightSource},
};
use h3_cpu::Cpu;
use h3_model::{
    chunked::{ChunkPlan, ChunkRun, Replay},
    dit::{Attention, H3Dit, LoadOptions},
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
fn longlive_h3_chunked_sampler_matches_the_release() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/longlive_h3_tiny.safetensors");
    if !p.is_file() {
        eprintln!(
            "skipped: {} is absent (run scripts/reference/make_longlive_h3_fixture.py)",
            p.display()
        );
        return;
    }
    let src = SafetensorsDir::open(&p).unwrap();
    let be = Cpu;
    // The tiny DiT at the release's latent widths (the sampler hard-codes 24 / 32).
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
    let mut replay = Replay((0..52).map(|i| get(&src, &format!("draw.{i}"))).collect());
    let run = ChunkRun {
        geometry: &g,
        latent_hw: (4, 6),
        plan: &plan,
        attention: Attention::Dense {
            qk8: false,
            pv8: false,
        },
        ffn_chunk: usize::MAX,
        shift: 0.0,
        memory: None,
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
}
