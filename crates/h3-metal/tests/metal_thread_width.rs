//! Linux-runnable guard for the Metal thread-position width rule.
//!
//! Metal requires that all thread-position input declarations in one
//! kernel be either all scalars or all vectors of the same width
//! (e.g. `uint3 tg [[threadgroup_position_in_grid]]` together with
//! scalar `uint tid [[thread_position_in_threadgroup]]` fails to compile
//! on-device with "expecting input declarations with either all scalar
//! types or all vector types with the same number of elements").
//! `cargo check --target aarch64-apple-darwin` cannot catch this — MSL
//! only compiles on a Mac — so this test parses every `.metal` kernel
//! signature in `src/shaders/` and asserts one width per kernel.
//! Regression: `h3 check --backend metal` failed on NoMac (Dec 2026)
//! at `fw_box_rows` for exactly this reason; 16 further kernels shared
//! the pattern.

use std::path::{Path, PathBuf};

/// Thread-position attributes Metal's one-width rule applies to.
const THREAD_ATTRS: [&str; 4] = [
    "thread_position_in_threadgroup",
    "threadgroup_position_in_grid",
    "threadgroups_per_grid",
    "thread_position_in_grid",
];

/// One thread-position declaration found in a kernel signature.
#[derive(Debug)]
struct ThreadDecl {
    name: String,
    attr: &'static str,
    width: usize,
}

/// Strip `//` line comments (the MSL sources use no `//` in strings).
fn strip_comments(src: &str) -> String {
    src.lines()
        .map(|line| match line.find("//") {
            Some(i) => &line[..i],
            None => line,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The parameter block of `kernel void <name>(...)`, plus the kernel name.
/// Returns `None` when no kernel header is found at/after `start`.
fn next_kernel(src: &str, start: usize) -> Option<(String, String, usize)> {
    let kw = src[start..].find("kernel void ")?;
    let mut i = start + kw + "kernel void ".len();
    let name_start = i;
    while i < src.len() && (src.as_bytes()[i].is_ascii_alphanumeric() || src.as_bytes()[i] == b'_')
    {
        i += 1;
    }
    let name = src[name_start..i].to_string();
    let open = src[i..].find('(')? + i;
    let mut depth = 0usize;
    let mut j = open;
    while j < src.len() {
        match src.as_bytes()[j] {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some((name, src[open + 1..j].to_string(), j + 1));
                }
            }
            _ => {}
        }
        j += 1;
    }
    None
}

/// Width of a `uint` / `uintN` type token: 1 for the scalar, N otherwise.
fn type_width(ty: &str) -> Option<usize> {
    match ty {
        "uint" => Some(1),
        "uint2" => Some(2),
        "uint3" => Some(3),
        "uint4" => Some(4),
        _ => None,
    }
}

/// Check one MSL source: one error string per kernel whose
/// thread-position declarations mix widths.
fn check_source(src: &str, file: &str) -> Vec<String> {
    let src = strip_comments(src);
    let mut errors = Vec::new();
    let mut pos = 0usize;
    while let Some((name, params, next)) = next_kernel(&src, pos) {
        pos = next;
        let mut decls: Vec<ThreadDecl> = Vec::new();
        for param in params.split(',') {
            let Some(attr) = THREAD_ATTRS.iter().find(|a| param.contains(**a)).copied() else {
                continue;
            };
            let param = param.trim();
            let ty = param.split_whitespace().next().unwrap_or("");
            let Some(width) = type_width(ty) else {
                errors.push(format!(
                    "{file}: kernel {name}: unrecognised thread-position type `{ty}`"
                ));
                continue;
            };
            let decl_name = param
                .split_whitespace()
                .nth(1)
                .unwrap_or("?")
                .trim_end_matches(&[']', ')'][..])
                .to_string();
            decls.push(ThreadDecl {
                name: decl_name,
                attr,
                width,
            });
        }
        if decls.len() > 1 {
            let first = decls[0].width;
            if decls.iter().any(|d| d.width != first) {
                let detail = decls
                    .iter()
                    .map(|d| format!("{}:uint{} ({})", d.name, d.width, d.attr))
                    .collect::<Vec<_>>()
                    .join(", ");
                errors.push(format!(
                    "{file}: kernel {name} mixes thread-position widths: {detail}"
                ));
            }
        }
    }
    errors
}

/// Check every `.metal` file in `dir`.
fn check_dir(dir: &Path) -> Vec<String> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read shaders dir {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "metal"))
        .collect();
    files.sort();
    let mut errors = Vec::new();
    for file in files {
        let src = std::fs::read_to_string(&file)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", file.display()));
        let name = file
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        errors.extend(check_source(&src, &name));
    }
    errors
}

fn shaders_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join("shaders")
}

#[test]
fn metal_thread_position_widths_are_uniform() {
    let errors = check_dir(&shaders_dir());
    assert!(
        errors.is_empty(),
        "mixed-width thread-position declarations:\n{}",
        errors.join("\n")
    );
}

#[test]
fn guard_flags_mixed_width_kernel() {
    let src = r#"
kernel void fw_synthetic(
    device float *out [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    out[tg.x] = float(tid);
}
"#;
    let errors = check_source(src, "synthetic.metal");
    assert_eq!(errors.len(), 1, "guard should flag the kernel: {errors:?}");
    assert!(
        errors[0].contains("fw_synthetic"),
        "error should name the kernel: {}",
        errors[0]
    );
}

#[test]
fn guard_flags_original_box_rows() {
    // The pre-fix fw_box_rows signature (uint3 tg/grid + scalar tid),
    // verbatim from the Dec 2026 NoMac failure.
    let src = r#"
kernel void fw_box_rows(
    constant uint *p [[buffer(0)]],
    device float *g [[buffer(1)]],
    device float *pk [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint i = (tg.y * grid.x + tg.x) * 256u + tid;
    if (i >= p[0]) { return; }
}
"#;
    let errors = check_source(src, "box_rows.metal");
    assert_eq!(
        errors.len(),
        1,
        "guard should flag old box_rows: {errors:?}"
    );
    assert!(errors[0].contains("fw_box_rows"));
}
