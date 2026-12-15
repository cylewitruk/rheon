"""Reference of Gemma 4's "proportional" rotation, from transformers' modeling_rope_utils.py
(_compute_proportional_rope_parameters) and modeling_gemma4.py (rotate_half, apply_rotary_pos_emb,
Gemma4TextRotaryEmbedding.forward). Writes inputs and expected outputs as JSON."""

import json
import sys

import numpy as np


def inv_freq(head_dim, theta, factor, dtype):
    # rope_angles = int(rope_proportion * head_dim // 2)
    rope_angles = int(factor * head_dim // 2)
    exps = np.arange(0, 2 * rope_angles, 2).astype(dtype) / dtype(head_dim)
    rotated = dtype(1.0) / (dtype(theta) ** exps)
    nope = head_dim // 2 - rope_angles
    return np.concatenate([rotated, np.zeros(nope, dtype=dtype)]).astype(dtype)


def rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply(x, positions, freqs, dtype):
    # x: [rows, heads, head_dim]; emb = cat(freqs, freqs) over the full head dim.
    f = positions.astype(dtype)[:, None] * freqs[None, :]
    emb = np.concatenate([f, f], axis=-1).astype(dtype)
    cos, sin = np.cos(emb)[:, None, :], np.sin(emb)[:, None, :]
    return (x * cos + rotate_half(x) * sin).astype(dtype)


def case(head_dim, heads, theta, factor, positions, seed):
    rng = np.random.default_rng(seed)
    pos = np.array(positions)
    x = rng.uniform(-1.0, 1.0, size=(len(pos), heads, head_dim)).astype(np.float32)
    f32 = inv_freq(head_dim, theta, factor, np.float32)
    f64 = inv_freq(head_dim, theta, factor, np.float64)
    ref32 = apply(x, pos, f32, np.float32)
    ref64 = apply(x.astype(np.float64), pos, f64, np.float64)
    # Channels the reference leaves alone: those of zero frequency, both halves.
    unchanged = np.isclose(ref64, x).all(axis=(0, 1))
    return {
        "head_dim": head_dim,
        "heads": heads,
        "theta": theta,
        "factor": factor,
        "positions": positions,
        "x": x.ravel().tolist(),
        "inv_freq": f32.tolist(),
        "ref32": ref32.ravel().tolist(),
        "ref64": ref64.ravel().tolist(),
        "unchanged_channels": int(unchanged.sum()),
    }


positions = [0, 1, 5, 37, 1000, 8191]
cases = [
    case(512, 2, 1e6, 0.25, positions, 1),
    case(32, 2, 1e6, 0.25, positions, 2),
]
for c in cases:
    print(f"head {c['head_dim']}: nonzero freqs {sum(f != 0 for f in c['inv_freq'])}/{len(c['inv_freq'])}, "
          f"unchanged channels {c['unchanged_channels']}", file=sys.stderr)
json.dump(cases, open(sys.argv[1], "w"))
