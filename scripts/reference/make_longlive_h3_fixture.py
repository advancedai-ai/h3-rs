"""LongLive-H3's chunked sampler on a tiny random-weight H3 transformer.

The release (`Andyson/LongLive-H3`, rev 73faf0f2f78e2a411ceb0ac79a6bbee15099bb88,
Apache-2.0 inference code: `h3_inference/{geometry,runtime,sampler}.py`) is
run as it ships, *its own* recompute-everything runtime (`ChunkedH3Runtime`:
every forward re-runs the text and every earlier chunk under the
"text + first chunk + previous two chunks + current chunk" attention groups),
around diffusers' `MiniMaxH3Transformer3DModel` with tiny random weights. The
Rust side (`crates/h3-model/tests/parity_longlive_h3.rs`) runs its K/V-cached
form of the same sampler and is held to every forward's velocity and to the
final rows, chunk by chunk.

Run on CPU, isolated (`-I`: the release's code is third-party; nothing from
the working directory or the environment is imported), with the release's
directory as the argument:

    python3 -I scripts/reference/make_longlive_h3_fixture.py /path/to/LongLive-H3

What produced the committed fixture (2026-12-08): torch 2.15.0+cpu, diffusers
0.43.0, safetensors 0.8.0, the release at rev 73faf0f.

Three shims, all outside the sampler's arithmetic:

* The release pins a diffusers git revision (b88b343) whose
  `MiniMaxH3PrepareLayoutStep.build_packed_sequence` takes the T2VA layout
  without the `audio_channels` / `audio_tag` / `video_tag` arguments 0.43.0
  requires; `geometry.make_base_t2va_layout` is re-bound to pass H3's values
  (2 channels, audio tag 2, video tag 0).
* diffusers 0.43.0's `modular_pipelines.minimax_h3` imports a
  `MiniMaxH3LoraLoaderMixin` that wheel's `diffusers.loaders` lacks; an empty
  class stands in (only the layout builder is used).
* `torch.randn` is wrapped to record every draw in order (the sampler draws
  the video noise, the audio noise, their context twins, then after every
  evaluation one video and one audio tensor); the Rust test replays them.

The tiny transformer is `H3Config::tiny()` with the release's latent widths
(24 video channels, 32 audio channels: the sampler hard-codes them), on a
96×64 canvas (6 rows per latent frame) at the release's 124 frames: 37 latent
frames, 207 audio latents per channel, 8 chunks × 3 evaluations.

Writes crates/h3-model/tests/fixtures/longlive_h3_tiny.safetensors: the
weights (f32, Diffusers names), `input.text` [L, text_dim], `draw.N` (every
noise draw, native shape), `fwd.N.video` / `fwd.N.audio` (the current chunk's
velocity at evaluation N: `[rows, 96]`, `[2, n, 32]`), `expected.video`
[37·6, 96] and `expected.audio` [414, 32].
"""
import pathlib
import sys
import types

release = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(release))

import torch
from safetensors.torch import save_file
import diffusers.loaders
from diffusers import MiniMaxH3Transformer3DModel

# diffusers 0.43.0's wheel names a LoRA mixin its loaders package does not
# define; the layout builder never touches it.
diffusers.loaders.MiniMaxH3LoraLoaderMixin = type("MiniMaxH3LoraLoaderMixin", (), {})
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep

import h3_inference.geometry as geometry
from h3_inference import ChunkGeometry, ChunkedH3Runtime, generate_sample

root = pathlib.Path(__file__).resolve().parents[2]
torch.manual_seed(0)


def make_base_t2va_layout(**kwargs):
    result = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        **kwargs, audio_channels=2, audio_tag=2, video_tag=0, keyframe_anchors=())
    if result[5:] != (0, 0):
        raise ValueError("Unexpected reference media rows")
    return types.SimpleNamespace(position_ids=result[0], token_tags=result[1],
                                 video_indices=result[2], audio_indices=result[3], text_indices=result[4])


geometry.make_base_t2va_layout = make_base_t2va_layout


def jitter(model):
    """As make_fixtures.py: weights of a scale that keeps a tiny stack well conditioned."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
            elif "adaln" in name or "norm_out.linear" in name:
                p.copy_(0.02 * torch.randn_like(p))
            else:
                fan_in = p.shape[1:].numel() if p.ndim > 1 else 1
                p.copy_(torch.randn_like(p) / fan_in**0.5)


model = MiniMaxH3Transformer3DModel(
    num_attention_heads=2, attention_head_dim=16, hidden_size=32, num_layers=2, num_refiner_layers=1,
    ffn_dim=48, in_channels=24, audio_in_channels=32, patch_size=(1, 2, 2), text_dim=24, freq_dim=16,
    time_embed_hidden_dim=32, time_embed_dim=24, rope_freq_dim=2, rope_theta=10000.0,
    norm_eps=1e-5, qk_norm_eps=1e-5, final_norm_eps=1e-5).float().eval()
jitter(model)
runtime = ChunkedH3Runtime(model, checkpoint_blocks=False)

geo = ChunkGeometry(width=96, height=64)
rows = geo.spatial_rows
text = torch.randn(1, 5, 24)
seed = 20262020

draws = []
forwards = []
original_randn = torch.randn


def recording_randn(*args, **kwargs):
    value = original_randn(*args, **kwargs)
    draws.append(value.detach().clone())
    return value


class Recorder:
    """The runtime, recording the current chunk's velocity of every evaluation."""

    def __init__(self, inner):
        self.inner = inner
        self.model = inner.model

    def __call__(self, video, audio, prompt, plan):
        output = self.inner(video, audio, prompt, plan)
        block = len(forwards) // 3
        v0, v1 = (edge * rows for edge in geo.video_edges[block:block + 2])
        a0, a1 = geo.audio_edges[block:block + 2]
        forwards.append((output.sample[0, v0:v1].detach().clone(),
                         output.audio_sample.reshape(2, a1, 32)[:, a0:a1].detach().clone()))
        return output


torch.randn = recording_randn
try:
    with torch.no_grad():
        video, audio = generate_sample(Recorder(runtime), geo, {"prompt_embeds": text}, seed, nfe=3)
finally:
    torch.randn = original_randn

assert len(forwards) == 24, len(forwards)
assert len(draws) == 4 + 2 * 24, len(draws)
extra = {"input.text": text[0], "expected.video": video, "expected.audio": audio}
extra.update({f"draw.{i}": d for i, d in enumerate(draws)})
for i, (v, a) in enumerate(forwards):
    extra[f"fwd.{i}.video"] = v
    extra[f"fwd.{i}.audio"] = a
sd = {k: v.detach().float().contiguous().clone() for k, v in model.state_dict().items()}
sd.update({k: v.detach().float().contiguous() for k, v in extra.items()})
out = root / "crates/h3-model/tests/fixtures/longlive_h3_tiny.safetensors"
save_file(sd, out)
print("longlive-h3", video.shape, audio.shape, len(draws), "draws", out)
