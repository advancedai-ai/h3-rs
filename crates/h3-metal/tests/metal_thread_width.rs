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
//!
//! The same file also guards a second on-device failure class: MSL type
//! names used as identifiers. `fw_head_split` declared `uint half`,
//! but `half` is a reserved MSL type name, so the shader failed to
//! compile with "cannot combine with previous 'type-name' declaration
//! specifier" — masked in the first NoMac run because compilation
//! panicked at `fw_box_rows` first. `cargo check --target
//! aarch64-apple-darwin` cannot catch either class — MSL only compiles
//! on a Mac — so both guards parse the `.metal` sources on Linux.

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

/// MSL scalar / vector type names. A token from this set is legal only
/// as a *type* (a declaration, a cast, a template argument, a pointer
/// parameter); used as a variable, parameter or function name it makes
/// the Metal compiler reject the shader.
const RESERVED_IDENTIFIERS: [&str; 40] = [
    "half", "float", "int", "uint", "bool", "char", "uchar", "short", "ushort", "long", "ulong",
    "void", "double", "half2", "half3", "half4", "float2", "float3", "float4", "int2", "int3",
    "int4", "uint2", "uint3", "uint4", "bool2", "bool3", "bool4", "char2", "char3", "char4",
    "short2", "short3", "short4", "long2", "long3", "long4", "uchar2", "uchar3", "uchar4",
];

/// Address-space / storage qualifiers that precede a pointer type.
const QUALIFIERS: [&str; 4] = ["device", "constant", "threadgroup", "thread"];

/// Identifier tokens of `src` (comment-stripped) with byte offsets.
fn tokens(src: &str) -> Vec<(String, usize)> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphanumeric() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push((src[start..i].to_string(), start));
        } else {
            i += 1;
        }
    }
    out
}

/// Is the reserved word at `idx` used as a type (legal) rather than as
/// an identifier? Decided from the characters around the token, not
/// from the next identifier: in `uint half = p[8] / 2u` the next
/// identifier after `half` is `p`, but the `=` right after `half` is
/// what proves it is a variable name.
/// A reserved word is a type use when the next non-space character
/// starts an identifier (a declaration like `uint x`), is `(` (a cast
/// like `float(x)`), `<` / `>` (a template argument like
/// `as_type<float>`), `[` (an array type), or `*` after an
/// address-space qualifier (a pointer parameter like `device float *w`);
/// or when it follows `.` (a member access). Anything else — an
/// operator, `;`, `,`, `)`, `]`, `=` — means the word stands where an
/// identifier stands.
fn is_type_use(src: &str, toks: &[(String, usize)], idx: usize) -> bool {
    let (tok, off) = &toks[idx];
    let before = src[..*off].trim_end();
    if before.ends_with('.') {
        return true;
    }
    let after = src[off + tok.len()..].trim_start();
    let next_ch = after.chars().next();
    let prev_tok = idx
        .checked_sub(1)
        .and_then(|i| toks.get(i))
        .map(|t| t.0.as_str());
    // C-style cast: `(uint)rint(...)`, `(float)v.x` — the word is
    // bracketed by `(` ... `)`.
    if before.ends_with('(') && next_ch == Some(')') {
        return true;
    }
    match next_ch {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => true,
        Some('(') | Some('<') | Some('>') | Some('[') => true,
        Some('*') => prev_tok.is_some_and(|p| QUALIFIERS.contains(&p)),
        _ => false,
    }
}

/// Check one MSL source for reserved type names used as identifiers.
/// One error string per offending use, with file and line number.
fn check_reserved_identifiers(src: &str, file: &str) -> Vec<String> {
    let src = strip_comments(src);
    let toks = tokens(&src);
    let mut errors = Vec::new();
    for (idx, (tok, off)) in toks.iter().enumerate() {
        if !RESERVED_IDENTIFIERS.contains(&tok.as_str()) {
            continue;
        }
        if is_type_use(&src, &toks, idx) {
            continue;
        }
        let line = src[..*off].matches('\n').count() + 1;
        errors.push(format!(
            "{file}:{line}: reserved MSL type name `{tok}` used as an identifier"
        ));
    }
    errors
}

/// Check every `.metal` file in `dir` for reserved identifiers.
fn check_dir_reserved(dir: &Path) -> Vec<String> {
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
        errors.extend(check_reserved_identifiers(&src, &name));
    }
    errors
}

#[test]
fn metal_reserved_type_names_not_used_as_identifiers() {
    let errors = check_dir_reserved(&shaders_dir());
    assert!(
        errors.is_empty(),
        "reserved MSL type names used as identifiers:\n{}",
        errors.join("\n")
    );
}

#[test]
fn guard_flags_reserved_identifier() {
    // The pre-fix fw_head_split declaration, verbatim from the Dec 2026
    // NoMac failure (program_source:167: `uint half = p[8] / 2u;`).
    let src = r#"
kernel void fw_head_split(
    constant uint *p [[buffer(0)]],
    device float *src [[buffer(1)]],
    uint3 t [[thread_position_in_threadgroup]])
{
    uint half = p[8] / 2u;
    float x = src[t.x];
    if (x < half) { x = x + half; }
}
"#;
    let errors = check_reserved_identifiers(src, "head_split.metal");
    assert!(
        errors.iter().any(|e| e.contains("`half`")),
        "guard should flag `half`: {errors:?}"
    );
}

#[test]
fn guard_allows_legal_type_uses() {
    // Casts, template arguments, vector types, pointer parameters and
    // ordinary declarations must not trip the guard.
    let src = r#"
inline float e4m3_decode(uint b) {
    float sign = 1.0f;
    uint u = as_type<uint>(b);
    int e = int((b >> 3u) & 0xFu);
    half2 v = half2(1.0h, 2.0h);
    return sign * (1.0f + float(e - 7));
}
kernel void fw_ok(
    device float *w [[buffer(0)]],
    device uint *q [[buffer(1)]],
    uint3 t [[thread_position_in_threadgroup]])
{
    float x = e4m3_decode(q[t.x]);
    w[t.x] = x;
}
"#;
    let errors = check_reserved_identifiers(src, "synthetic.metal");
    assert!(errors.is_empty(), "guard must allow legal uses: {errors:?}");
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
