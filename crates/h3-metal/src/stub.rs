//! Stub for non-macOS platforms: the crate compiles and `Metal::new`
//! fails with a clear error, so `--backend metal` on Linux reports that
//! Metal needs a Mac instead of failing to build.

use h3_core::backend::{
    Act, Backend, BoxRows, Conv1dShape, Conv3dShape, ConvEpilogue, ConvShape, ConvT1dShape,
    FlowStep, Gate, HeadNorm, Modulation, Rope, Snake,
};
use h3_core::quant::{Mxfp8, Q4, Q8};
use h3_core::vsa::VsaSpec;

/// A flat device buffer of activations (length only: no device here).
#[derive(Clone, Debug)]
pub struct MBuf {
    len: usize,
}

/// A `[rows, cols]` matrix in the backend's storage precision.
#[derive(Clone, Debug)]
#[allow(dead_code)] // Shape is recorded for `weight_bytes`; nothing reads it here.
pub struct MWeight {
    rows: usize,
    cols: usize,
}

/// Device state of [`Backend::vsa_attention`] for one layout.
#[derive(Debug)]
pub struct MVsa {
    _private: (),
}

/// The Metal backend handle. Always fails to construct off macOS.
pub struct Metal;

#[derive(Debug)]
pub struct MetalError(pub String);

impl std::fmt::Display for MetalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for MetalError {}

impl Metal {
    pub fn new() -> Result<Self, MetalError> {
        Err(MetalError(
            "Metal requires macOS (Apple Silicon): this build has no Metal device".into(),
        ))
    }

    pub fn device_name(&self) -> String {
        "unavailable (not macOS)".into()
    }
}

fn unavailable() -> ! {
    unimplemented!("Metal backend requires macOS")
}

impl Backend for Metal {
    type Buf = MBuf;
    type Vsa = MVsa;
    type Weight = MWeight;

    fn name(&self) -> String {
        "metal (unavailable on this platform)".into()
    }

    fn alloc(&self, len: usize) -> MBuf {
        MBuf { len }
    }
    fn upload(&self, data: &[f32]) -> MBuf {
        MBuf { len: data.len() }
    }
    fn upload_u32(&self, data: &[u32]) -> MBuf {
        MBuf { len: data.len() }
    }
    fn write(&self, _buf: &MBuf, _data: &[f32]) {
        unavailable()
    }
    fn download(&self, _buf: &MBuf) -> Vec<f32> {
        unavailable()
    }
    fn buf_len(&self, buf: &MBuf) -> usize {
        buf.len
    }
    fn copy(&self, _src: &MBuf, _so: usize, _dst: &MBuf, _d: usize, _len: usize) {
        unavailable()
    }
    fn fill(&self, _buf: &MBuf, _off: usize, _len: usize, _value: f32) {
        unavailable()
    }
    fn box_rows(&self, _grid: &MBuf, _packed: &MBuf, _b: &BoxRows, _scatter: bool) {
        unavailable()
    }
    fn weight(&self, _data: &[f32], rows: usize, cols: usize) -> MWeight {
        MWeight { rows, cols }
    }
    fn weight_q8(&self, q: &Q8) -> MWeight {
        MWeight {
            rows: q.rows,
            cols: q.cols,
        }
    }
    fn weight_q4(&self, q: &Q4) -> MWeight {
        MWeight {
            rows: q.rows,
            cols: q.cols,
        }
    }
    fn weight_mxfp8(&self, q: &Mxfp8) -> MWeight {
        MWeight {
            rows: q.rows,
            cols: q.cols,
        }
    }
    fn weight_bytes(&self, _w: &MWeight) -> usize {
        0
    }
    fn sync(&self) {}

    fn linear(
        &self,
        _x: &MBuf,
        _x_row: usize,
        _rows: usize,
        _w: &MWeight,
        _bias: Option<&MBuf>,
        _act: Act,
        _y: &MBuf,
        _y_row: usize,
    ) {
        unavailable()
    }
    fn swiglu(&self, _x: &MBuf, _rows: usize, _dim: usize, _out: &MBuf) {
        unavailable()
    }
    fn rms_norm(
        &self,
        _x: &MBuf,
        _rows: usize,
        _dim: usize,
        _w: Option<&MBuf>,
        _modulation: Modulation<'_, MBuf>,
        _eps: f32,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn residual_rms_norm(
        &self,
        _h: &MBuf,
        _a: &MBuf,
        _rows: usize,
        _dim: usize,
        _gate: Gate<'_, MBuf>,
        _w: Option<&MBuf>,
        _modulation: Modulation<'_, MBuf>,
        _eps: f32,
        _normed: &MBuf,
    ) {
        unavailable()
    }
    fn gate_residual(
        &self,
        _h: &MBuf,
        _a: &MBuf,
        _rows: usize,
        _dim: usize,
        _gate: Gate<'_, MBuf>,
    ) {
        unavailable()
    }
    fn layer_norm(
        &self,
        _x: &MBuf,
        _rows: usize,
        _dim: usize,
        _w: Option<&MBuf>,
        _b: Option<&MBuf>,
        _eps: f32,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn head_split(
        &self,
        _src: &MBuf,
        _rows: usize,
        _src_stride: usize,
        _col_off: usize,
        _heads: usize,
        _head_dim: usize,
        _norm: Option<HeadNorm<'_, MBuf>>,
        _rope: Option<Rope<'_, MBuf>>,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn attention(
        &self,
        _q: &MBuf,
        _k: &MBuf,
        _v: &MBuf,
        _heads: usize,
        _kv_heads: usize,
        _sq: usize,
        _sk: usize,
        _head_dim: usize,
        _causal: bool,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn attention_qk8(
        &self,
        _q: &MBuf,
        _k: &MBuf,
        _v: &MBuf,
        _heads: usize,
        _kv_heads: usize,
        _sq: usize,
        _sk: usize,
        _head_dim: usize,
        _causal: bool,
        _pv8: bool,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn vsa_prepare(&self, _spec: &VsaSpec) -> MVsa {
        unavailable()
    }
    fn vsa_attention(
        &self,
        _q: &MBuf,
        _k: &MBuf,
        _v: &MBuf,
        _gate: Option<&MBuf>,
        _vsa: &MVsa,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn patchify(
        &self,
        _latent: &MBuf,
        _c: usize,
        _t: usize,
        _h: usize,
        _w: usize,
        _patch: (usize, usize, usize),
        _out: &MBuf,
        _out_row: usize,
    ) {
        unavailable()
    }
    fn unpatchify(
        &self,
        _x: &MBuf,
        _x_row: usize,
        _x_stride: usize,
        _col: usize,
        _c: usize,
        _t: usize,
        _h: usize,
        _w: usize,
        _patch: (usize, usize, usize),
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn flow_step(
        &self,
        _x: &MBuf,
        _off: usize,
        _v: &MBuf,
        _v_off: usize,
        _noise: Option<&MBuf>,
        _n: usize,
        _step: FlowStep,
    ) {
        unavailable()
    }
    fn axpby(&self, _y: &MBuf, _off: usize, _a: f32, _x: &MBuf, _x_off: usize, _b: f32, _n: usize) {
        unavailable()
    }
    fn channel_affine(
        &self,
        _x: &MBuf,
        _c: usize,
        _inner: usize,
        _scale: &MBuf,
        _shift: Option<&MBuf>,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn conv2d(
        &self,
        _a: &MBuf,
        _b: Option<&MBuf>,
        _shape: &ConvShape,
        _w: &MWeight,
        _bias: Option<&MBuf>,
        _epilogue: ConvEpilogue<'_, MBuf>,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn conv3d(
        &self,
        _x: &MBuf,
        _shape: &Conv3dShape,
        _w: &MWeight,
        _bias: Option<&MBuf>,
        _epilogue: ConvEpilogue<'_, MBuf>,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn conv1d(
        &self,
        _x: &MBuf,
        _shape: &Conv1dShape,
        _w: &MWeight,
        _bias: Option<&MBuf>,
        _epilogue: ConvEpilogue<'_, MBuf>,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn replicate_pad1d(
        &self,
        _x: &MBuf,
        _c: usize,
        _len: usize,
        _left: usize,
        _right: usize,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn conv_transpose1d(
        &self,
        _x: &MBuf,
        _shape: &ConvT1dShape,
        _w: &MWeight,
        _bias: Option<&MBuf>,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn group_norm(
        &self,
        _x: &MBuf,
        _c: usize,
        _t: usize,
        _hw: usize,
        _groups: usize,
        _per_frame: bool,
        _w: &MBuf,
        _b: &MBuf,
        _eps: f32,
        _act: Act,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn snake(&self, _x: &MBuf, _c: usize, _len: usize, _snake: Snake<'_, MBuf>) {
        unavailable()
    }
    fn trilinear_resize(
        &self,
        _x: &MBuf,
        _c: usize,
        _t: usize,
        _h: usize,
        _w: usize,
        _t2: usize,
        _h2: usize,
        _w2: usize,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn pixel_shuffle(
        &self,
        _x: &MBuf,
        _frames: usize,
        _c: usize,
        _h: usize,
        _w: usize,
        _r: usize,
        _out: &MBuf,
    ) {
        unavailable()
    }
    fn tanh_clamp(&self, _x: &MBuf, _n: usize, _s: f32) {
        unavailable()
    }
    fn clamp(&self, _x: &MBuf, _n: usize, _lo: f32, _hi: f32) {
        unavailable()
    }
}
