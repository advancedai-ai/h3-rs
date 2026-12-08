//! MSL sources (the WGSL twins live in `h3-wgpu/src/shaders/`). `COMMON`
//! is prepended to every compiled unit. Kernels that read weights use the
//! `LOAD_W(i)` macro, defined per weight storage by [`stamp_weight`].

pub const COMMON: &str = include_str!("shaders/common.metal");
pub const ELEMENTWISE: &str = include_str!("shaders/elementwise.metal");
pub const NORM: &str = include_str!("shaders/norm.metal");
pub const LINEAR: &str = include_str!("shaders/linear.metal");
pub const HEAD_SPLIT: &str = include_str!("shaders/head_split.metal");
pub const ATTENTION: &str = include_str!("shaders/attention.metal");
pub const ATTN_QK8: &str = include_str!("shaders/attn_qk8.metal");
pub const ATTN_PV8: &str = include_str!("shaders/attn_pv8.metal");
pub const VSA: &str = include_str!("shaders/vsa.metal");
pub const CONV2D: &str = include_str!("shaders/conv2d.metal");
pub const CONV3D: &str = include_str!("shaders/conv3d.metal");
pub const CONV3D_DIRECT: &str = include_str!("shaders/conv3d_direct.metal");
pub const CONV1D: &str = include_str!("shaders/conv1d.metal");
pub const CONVT1D: &str = include_str!("shaders/conv_transpose1d.metal");
pub const GROUP_NORM: &str = include_str!("shaders/group_norm.metal");
pub const MX_NV: &str = include_str!("shaders/mx_nv.metal");
pub const BOX_ROWS: &str = include_str!("shaders/box_rows.metal");

/// Weight storage of a [`crate::MWeight`]: which `LOAD_W` expansion a
/// stamped kernel needs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WKind {
    F32,
    F16,
    Q8,
    Q4,
}

impl WKind {
    pub fn suffix(self) -> &'static str {
        match self {
            WKind::F32 => "f32",
            WKind::F16 => "f16",
            WKind::Q8 => "q8",
            WKind::Q4 => "q4",
        }
    }
}

/// Stamp `src` (which declares kernel `func` and uses `LOAD_W(i)`) into one
/// function per weight storage, `func_suffix`, with the matching `LOAD_W`
/// definition. `group_param` is the `p[...]` index holding the Q8/Q4 scale
/// group size (the GEMM's `p[7]`); kernels without quantized weights pass
/// 0 and only stamp `F32` / `F16`.
pub fn stamp_weight(src: &str, func: &str, kind: WKind, group_param: usize) -> String {
    let define = match kind {
        WKind::F32 => "#define LOAD_W(i) load_w_f32(w, (i))".to_string(),
        WKind::F16 => "#define LOAD_W(i) load_w_f16(w, (i))".to_string(),
        WKind::Q8 => format!("#define LOAD_W(i) load_w_q8(w, wscale, (i), p[{group_param}])"),
        WKind::Q4 => format!("#define LOAD_W(i) load_w_q4(w, wsz, (i), p[{group_param}])"),
    };
    let renamed = src.replacen(
        &format!("kernel void {func}"),
        &format!("kernel void {func}_{}", kind.suffix()),
        1,
    );
    format!("{define}\n{renamed}")
}
