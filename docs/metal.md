# Metal backend (`h3-metal`)

Native Apple Metal implementation of the `h3_core::Backend` trait, for
Apple Silicon Macs. WGSL shaders were ported to MSL one-for-one from
`crates/h3-wgpu/src/shaders/*.wgsl`; the Rust dispatch mirrors
`crates/h3-wgpu/src/lib.rs`. The CPU backend remains the reference — GPU
code is trusted only after `h3 check --backend metal` passes on a Mac.

```bash
cargo build --release --features metal      # macOS
./target/release/h3 check --backend metal   # tolerance 1e-2 (f16 weights)
```

On Linux the crate builds as a stub: `Metal::new()` errors with "Metal
requires macOS (Apple Silicon)", so the workspace still `cargo check`s and
the CLI reports a clear message instead of failing to build.

## Design

- **Activations f32**, exactly as on CPU/WebGPU. **Weights f16 pairs**
  packed in `u32` words (iff all |v| ≤ 65000 and cols even), otherwise f32.
  Q8 (4 codes/word) and Q4 (8 codes/word, interleaved [scale, zero] f16
  pairs) are dequantized **in-kernel**; NVFP4 / MXFP8 weights are stored
  dequantized, with `linear` rounding the activations through NVFP4 /
  MXFP8 first, exactly like the CPU reference.
- **Params as `constant uint *p` word arrays** (floats as bits) — no
  Rust/MSL struct-layout agreement needed. `set_bytes(0, 128, ...)` with
  32-word arrays; buffers at indices 1+.
- **Buffers `StorageModeShared`**; downloads are sync + memcpy.
  `alloc` is zero-filled on the host (Metal does not zero-fill).
  `write` flushes + waits, then host memcpy. `copy` via a blit encoder
  (temp alloc for same-buffer copies).
- **Dispatch**: one command encoder, submitted in batches of 64; host
  read/write flushes first, so queue order matches program order. No
  binding-size chunking for most ops (Metal buffers are far larger than
  WebGPU's), but `linear` and `head_split` keep the row-chunked path keyed
  off `device.max_buffer_length()`, with 256-byte-aligned `sub_range`
  bindings.
- **Weight-load abstraction**: kernels use a `LOAD_W(i)` macro; the Rust
  side stamps one function per storage (`fw_linear4_f32/_f16/_q8/_q4`,
  same for conv kernels) via `shaders::stamp_weight`. Conv weights are
  never quantized (host asserts).

## Kernel map

| MSL file | WGSL twin / notes |
| --- | --- |
| `common.metal` | shared helpers (activations, e4m3, e2m1, `div_rn`, `load_w_*`) |
| `elementwise.metal` | `elementwise.wgsl` ops 0–20 + trilinear default |
| `norm.metal` | `norm.wgsl` (rms / residual-rms / layer, gates, modulation) |
| `linear.metal` | `linear4.wgsl` (128×128 tiles, BK=16) |
| `head_split.metal` | `head_split.wgsl` (per-head RMS, rotate-half RoPE) |
| `attention.metal` | `attention.wgsl` — **fallback online-softmax kernel** (BK=16, head_dim ≤ 128), not the flash3 kernel: correct first, fused second |
| `attn_qk8.metal` | `attn_qk8.wgsl` modes 0–4 |
| `attn_pv8.metal` | `attn_pv8.wgsl` (log2 scores, E4M3 P·V) |
| `vsa.metal` | `vsa_pool` + `vsa_coarse` (faithful port, threadgroup atomics + bitmask + threshold binary search) + `vsa_qk8` + new `fw_vsa_fine` (one thread per query row/head, online softmax over selected tiles; pv8 two-pass) |
| `conv2d.metal` / `conv3d.metal` / `conv3d_direct.metal` / `conv1d.metal` / `conv_transpose1d.metal` | the conv WGSL kernels, one file per kernel |
| `group_norm.metal` | `group_norm.wgsl` |
| `mx_nv.metal` | `fw_mx_act`, `fw_nv_amax` (CHUNK=4096 tree, no atomics), `fw_nv_act` |
| `box_rows.metal` | `box_rows.wgsl` |

VSA dense plans use the dense attention path plus the gated pooled branch
(`out += coarse[h][tile_of_row] · gate[h][token]`, elementwise op 20);
sparse plans use `fw_vsa_fine` plus the same gate add. The gate term is
the same op the dense path uses, run after the fine kernel (verified
equivalent to flash3's in-kernel gate add).

## Precision

- `h3 check --backend metal` tolerance is 1e-2 (same as WebGPU); the
  `h3-metal` conformance tests use 2e-3.
- f16 weight storage is ~5e-4 per weight and accumulates to ~1e-3 over a
  long reduction. Q8/Q4 dequantization is exact (same codes/scales as
  CPU). NVFP4/MXFP8 activation rounding matches the CPU reference
  (`bf16_round` / E4M3 saturation with ties-to-even).

## Known v1 limits

- Attention is the fallback online-softmax kernel, not flash3 — slower
  than the CUDA flash path, but correct; a fused flash3 port is future
  work.
- Convolutions are the direct/implicit-GEMM kernels, no Winograd.
- VSA selection is on-GPU (coarse), but the fine stage is one thread per
  (query row, head) rather than a fused flash kernel.
- No profiling yet (`profile_report` is the trait default).
- `h3 check --backend metal` has **not yet run on a Mac** — see
  `docs/nomac-test.md`. Do not claim Metal passes until it does.
