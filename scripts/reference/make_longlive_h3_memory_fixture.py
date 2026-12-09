"""LongLive-H3 with Agentic LongLive's memory pictures, on a tiny random-weight H3 transformer.

The reference is NVlabs/LongLive (`Agentic-LongLive/agentic_longlive/workers/
longlive_h3/core.py`, rev 9fc80b27a31313917241b39b9fb121af2e233508, Apache-2.0):
its exact K/V-cached sampler of LongLive-H3 (`KVRuntime` + `generate`) with
memory pictures pinned after the text in the sink layout. It is run as it ships
around diffusers' `MiniMaxH3Transformer3DModel` with tiny random weights; the
Rust side (`crates/h3-model/tests/parity_longlive_h3_memory.rs`) runs its own
K/V-cached sampler with the same pictures, layout and keep mask, replays the
recorded draws and is held to every evaluation's velocity and the final rows.

Run on CPU, isolated (`-I`: the reference is third-party; nothing from the
working directory or the environment is imported), with the Agentic-LongLive
directory as the argument:

    python3 -I scripts/reference/make_longlive_h3_memory_fixture.py /path/to/Agentic-LongLive

What produced the committed fixture (2026-12-09): torch 2.15.0+cpu, diffusers
0.43.0, safetensors 0.8.0, the reference at rev 9fc80b2.

Shims, all outside the sampler's arithmetic:

* `core.py` is loaded from its file (its package imports PIL / numpy and the
  worker's relative modules, which the sampler never uses).
* `torch.cuda.synchronize` / `empty_cache` are no-ops: the generators and the
  cache live on the CPU (`torch.Generator(device=cpu)` is what `core.py` builds
  when the device is the CPU).
* The attention context `sdpa_kernel([FLASH, EFFICIENT])` is widened to the
  MATH backend, the reference implementation of SDPA, for f32 on the CPU.
* `core.positions` calls diffusers' `MiniMaxH3PrepareLayoutStep.
  build_packed_sequence` without the `audio_channels` / `audio_tag` /
  `video_tag` arguments 0.43.0 requires; the static method is wrapped to pass
  H3's values (2 channels, audio tag 2, video tag 0).
* diffusers 0.43.0's `modular_pipelines.minimax_h3` imports a
  `MiniMaxH3LoraLoaderMixin` that wheel's `diffusers.loaders` lacks; an empty
  class stands in (only the layout builder is used).
* `torch.randn` is wrapped to record every draw in order: the memory
  generator's draw (after the text pass), the video noise, the audio noise,
  their context twins, then after every evaluation one video and one audio
  tensor; `KVRuntime.forward` is wrapped to record the velocity of every
  evaluation. The Rust test replays the draws.

The tiny transformer is `H3Config::tiny()` with the release's latent widths
(24 video channels, 32 audio channels: the sampler hard-codes them), on a
96×64 canvas (a 4×6 latent, 6 rows per latent frame) at 124 frames: 37 latent
frames, 207 audio latents per channel, 8 chunks × 3 evaluations. Two random
normalised memory latents sit at ticks 0 and 10 (`ref_seconds` 0 / 0.25 s),
the media shifted 80 ticks (`video_start_seconds` 2 s), and picture 0's keep
mask drops two of its six rows.

Writes crates/h3-model/tests/fixtures/longlive_h3_memory_tiny.safetensors: the
weights (f32, Diffusers names), `input.text` [L, text_dim], `input.memory`
[24, 2, 4, 6], `input.keep` [12] (0 / 1), `input.offsets` [2], `input.shift`
[1], `draw.N` (every noise draw, native shape), `fwd.N.video` / `fwd.N.audio`
(the current chunk's velocity at evaluation N: `[rows, 96]`, `[2, n, 32]`),
`expected.video` [37·6, 96] and `expected.audio` [414, 32].
"""
import importlib.util
import pathlib
import sys

reference = pathlib.Path(sys.argv[1]).resolve()
core_path = reference / "agentic_longlive" / "workers" / "longlive_h3" / "core.py"

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from safetensors.torch import save_file
import diffusers.loaders
from diffusers import MiniMaxH3Transformer3DModel

# diffusers 0.43.0's wheel names a LoRA mixin its loaders package does not
# define; the layout builder never touches it.
diffusers.loaders.MiniMaxH3LoraLoaderMixin = type("MiniMaxH3LoraLoaderMixin", (), {})
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep

_build = MiniMaxH3PrepareLayoutStep.build_packed_sequence


def build_packed_sequence(**kwargs):
    return _build(**kwargs, audio_channels=2, audio_tag=2, video_tag=0)


MiniMaxH3PrepareLayoutStep.build_packed_sequence = staticmethod(build_packed_sequence)

# The sampler runs on the CPU here.
torch.cuda.synchronize = lambda *args, **kwargs: None
torch.cuda.empty_cache = lambda: None

spec = importlib.util.spec_from_file_location("longlive_h3_core", core_path)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
core.sdpa_kernel = lambda backends: sdpa_kernel([SDPBackend.MATH])

root = pathlib.Path(__file__).resolve().parents[2]
torch.manual_seed(0)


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
# The state dict before KVRuntime drops the adaln_proj weights (the Rust side
# computes the same tables from them).
sd = {k: v.detach().float().contiguous().clone() for k, v in model.state_dict().items()}

device = torch.device("cpu")
geo = core.Geometry(frames=124, width=96, height=64)
rows = geo.spatial_rows
text = torch.randn(1, 5, 24)
memory = torch.randn(24, 2, geo.lh, geo.lw)
offsets, shift = [0.0, 10.0], 80.0  # memory_layout(2, [0, 0.25], 2.0)
keep = torch.tensor([1, 0, 1, 1, 0, 1] + [1] * 6, dtype=torch.bool)
seed = 20262021

runtime = core.KVRuntime(model, device, nfe=3)

draws = []
forwards = []
original_randn = torch.randn


def recording_randn(*args, **kwargs):
    value = original_randn(*args, **kwargs)
    draws.append(value.detach().clone())
    return value


original_forward = runtime.forward


def recording_forward(hidden, pos, clock_idx, tags, store=None, outputs=None):
    out = original_forward(hidden, pos, clock_idx, tags, store=store, outputs=outputs)
    if outputs is not None:
        na, nv = outputs
        video, audio = out
        block = len(forwards) // 3
        a0, a1 = geo.audio_edges[block:block + 2]
        assert video.shape[1] == nv and audio.shape[1] == na == 2 * (a1 - a0), (video.shape, audio.shape)
        forwards.append((video[0].detach().float().clone(),
                         audio[0].detach().float().reshape(2, a1 - a0, 32).clone()))
    return out


runtime.forward = recording_forward
torch.randn = recording_randn
timing = {}
try:
    with torch.no_grad():
        video, audio = core.generate(runtime, geo, text, seed, mem_latents=memory, mem_offsets=offsets,
                                     shift=shift, timing=timing, mem_keep=keep)
finally:
    torch.randn = original_randn

assert len(forwards) == 24, len(forwards)
assert len(draws) == 1 + 4 + 2 * 24, len(draws)
assert tuple(draws[0].shape) == (24, 2, geo.lh, geo.lw), draws[0].shape
assert timing["memory_rows"] == 10, timing
extra = {"input.text": text[0], "input.memory": memory, "input.keep": keep.float(),
         "input.offsets": torch.tensor(offsets), "input.shift": torch.tensor([shift]),
         "expected.video": video, "expected.audio": audio}
extra.update({f"draw.{i}": d for i, d in enumerate(draws)})
for i, (v, a) in enumerate(forwards):
    extra[f"fwd.{i}.video"] = v
    extra[f"fwd.{i}.audio"] = a
sd.update({k: v.detach().float().contiguous() for k, v in extra.items()})
out = root / "crates/h3-model/tests/fixtures/longlive_h3_memory_tiny.safetensors"
save_file(sd, out)
print("longlive-h3 memory", tuple(video.shape), tuple(audio.shape), len(draws), "draws", out)
