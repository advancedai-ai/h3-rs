# 2026-12-08: LongLive-H3 on real weights (RTX PRO 6000 Server Edition)

RunPod EU-RO-1, one pod on the EU weights volume (`fv-weights-h3-ltx-500`),
the LongLive suite's GPU round (run `llsuite-gpu-…`, shared with longlive-rs's
`docs/runs/2026-12-08-runpod-pro6000-suite`). The `h3` binary was built from
this branch at 208aaf1 (`--features cuda`).

Card: NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120), driver
595.112.07, 600 W power limit, 2430 MHz max SM clock, 97.9 GB.

## Checks

`h3 check --backend cuda`: **204 / 204** at 3e-2 in 13 s, the LongLive-H3
chunked cases (dense, streamed == resident, qk8, pv8) included.

## Inputs

`longlive-h3` (Andyson/LongLive-H3 @ 73faf0f2f78e, 66.3 GB) staged onto the
container disk in 26 s (2.5 GB/s), h3-base's `text_encoder`, `tokenizer`,
`vae`, `audio_vae` (77.8 GB) in 52 s (1.5 GB/s). `h3 adaln-tables --variant
longlive-h3`: 12 timesteps (the chunked ladder, 0.999 and 1.0), 116 MB, 141 s.

## Runs (`cmd3.log`)

T2VA, 124 frames at 1344×768 plus 32 kHz stereo, seed 0, `--tables`, one
prompt (a street drummer on buckets in a plaza, a crowd clapping), the text
encoder streamed (bf16). 24 DiT evaluations (8 chunks × 3); each chunk's
first evaluation also writes the previous chunk at clock 0.999, so it costs
about twice the other two.

| run | flags | denoise | decode | audio | total after prompt | peak (nvidia-smi) |
|---|---|---|---|---|---|---|
| bf16 | — | 28.40 s | 8.88 s | 0.18 s | 37.7 s | 66.3 GB |
| MXFP8 | `--weights mxfp8` | 23.03 s | 8.75 s | 0.18 s | 32.2 s | 50.5 GB |
| INT8 Q·Kᵀ | `--qk8` | 26.45 s | 8.82 s | 0.18 s | 35.7 s | 66.7 GB |
| FP8 P·V | `--pv8` | 25.41 s | 8.66 s | 0.18 s | 34.5 s | 66.8 GB |
| fast | `--weights mxfp8 --pv8 --fast-vae …/vae_fast` | **20.05 s** | **2.51 s** | 0.20 s | **23.0 s** | 49.5 GB |
| streamed | `--stream-blocks` | 31.28 s | 8.74 s | 0.18 s | 41.1 s | **31.2 GB** |

Loads were 65–84 s from the staged disk; the prompt 12–16 s (streamed
encoder). The fast run is 4.4× the clip's length (5.2 s at 24 fps).

Quality (`llh3-sheets.jpg`, rows in the table's order, frames 0 / 30 / 60 /
90 / 123): every run is a clean, coherent clip of the prompt, the drummers
and the clapping crowd holding across all eight chunks, no seams at the
chunk boundaries; every clip has audio (mean −25 to −29 dB, peaks −3.6 to
−7.2 dBFS). The streamed clip is byte-identical to the resident one (PSNR
∞, same audio levels). Against the bf16 clip: `--qk8` 18.2 dB, `--pv8`
17.4 dB, MXFP8 14.2 dB, the fast recipe 14.6 dB: other samples of the same
scene (MXFP8 moves the camera to a different pair of drummers), the 8-bit
bands h3's other variants show.

`H3_PROFILE=1` on the fast recipe without the fast VAE: denoise 20.61 s,
decode 9.62 s (the profile syncs per op); the decode table is the released
decoder's. (The denoise table was cut by the command's `tail`.)

## Not done

- No comparison with the release's own `infer.py` on the same prompt.
- 4-NFE chunks (`--steps 4`) not run.
