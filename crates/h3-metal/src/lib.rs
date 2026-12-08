//! Native Metal backend for H3: the [`Backend`] trait implemented directly
//! on Apple's Metal API, not through WebGPU.
//!
//! Activations are f32 (as on CPU / WebGPU); weights are f16 pairs packed
//! in `u32` (or int8 / 4-bit codes with per-group scales, dequantized
//! in-kernel), and NVFP4 / MXFP8 weights are stored dequantized with the
//! activation rounding the CPU reference specifies. Every op is one MSL
//! kernel (or a short host-orchestrated sequence of them) in `src/shaders/`.
//!
//! macOS only: on any other platform [`Metal::new`] fails and the crate
//! still compiles, so the workspace checks on Linux. The real
//! implementation lives in `macos.rs`, the stub in `stub.rs`.
//!
//! Environment: `H3_PROFILE=1` is accepted and ignored (no timestamp
//! queries yet); `H3_METAL_DUMP_LIB=1` writes the assembled MSL source of
//! a kernel to the current directory when its compile fails, for debugging
//! on a Mac.

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
mod shaders;
#[cfg(target_os = "macos")]
pub use macos::{MBuf, MVsa, MWeight, Metal, MetalError};

#[cfg(not(target_os = "macos"))]
mod stub;
#[cfg(not(target_os = "macos"))]
pub use stub::{MBuf, MVsa, MWeight, Metal, MetalError};

/// Whether this build can run Metal at all.
pub fn is_available() -> bool {
    cfg!(target_os = "macos")
}
