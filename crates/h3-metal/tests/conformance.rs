//! Every op and the tiny models against the CPU reference
//! (`h3_model::check::run_all`). Runs on Apple Silicon only; anywhere else
//! the backend fails to construct and the test skips:
//!
//! ```text
//! cargo test -p h3-metal
//! ```
//!
//! Tolerance 2e-3 (relative to the output's max magnitude): weights are
//! stored as f16 pairs, which is ~5e-4 per weight and accumulates to ~1e-3
//! over a long reduction; the dequantized-int formats are exact.

fn open() -> Option<h3_metal::Metal> {
    match h3_metal::Metal::new() {
        Ok(b) => Some(b),
        Err(e) => {
            eprintln!("skipping: {e}");
            None
        }
    }
}

#[test]
fn metal_matches_cpu_reference() {
    let Some(be) = open() else { return };
    eprintln!("{}", h3_core::Backend::name(&be));
    let results = h3_model::check::run_all(&be, 2e-3);
    let mut bad = Vec::new();
    for r in &results {
        eprintln!(
            "{:<56} rel {:.2e} {}",
            r.name,
            r.rel_err,
            if r.ok { "ok" } else { "FAIL" }
        );
        if !r.ok {
            bad.push(r.name.clone());
        }
    }
    assert!(bad.is_empty(), "failed: {bad:?}");
}

/// Ops only (fast): the same cases without the tiny-model forwards.
#[test]
fn metal_ops_match_cpu_reference() {
    let Some(be) = open() else { return };
    let results = h3_model::check::run_ops(&be, 2e-3);
    let bad: Vec<_> = results
        .iter()
        .filter(|r| !r.ok)
        .map(|r| format!("{} {:.2e}", r.name, r.rel_err))
        .collect();
    assert!(bad.is_empty(), "failed: {bad:?}");
}

/// The stub reports Metal as unavailable off macOS, instead of panicking
/// or claiming a device.
#[test]
fn metal_unavailable_off_macos() {
    if cfg!(target_os = "macos") {
        return;
    }
    assert!(h3_metal::Metal::new().is_err());
    assert!(!h3_metal::is_available());
}
