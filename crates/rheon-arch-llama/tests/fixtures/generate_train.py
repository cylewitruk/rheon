# /// script
# requires-python = "==3.12.*"
# dependencies = ["torch==2.15.0", "transformers==5.26.0", "numpy==2.5.5", "safetensors==0.8.0"]
# ///
"""The `plain_f32` Llama with LoRA on each product and on its head, as PEFT's `Linear` computes it (`base(x) + lora_B(lora_A(x)) *
scaling`), trained one step by its authors' public code and `torch.optim.Adam`, on the CPU, in f32, with made-up values.

    uv run generate_train.py

Writes `train_plain_f32.safetensors` beside this file. For each term, by its product's address in the model (`parts.0.keys.queries`,
`parts.1.gate`, `ends.head`): its factors `….a` (`[rank, inputs]`) and `….b` (`[outputs, rank]`), their gradients of the update's
mean cross-entropy `….da` and `….db`, and their values after one step of `torch.optim.Adam` (`….a1`, `….b1`). The update's two
sequences, `seq{n}.tokens`, `….targets` and `….mask` (as floats), and its mean loss, `loss`. The rank is 2 and the scale 0.5.
"""

import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

HERE = Path(__file__).parent
RANK, SCALE, RATE = 2, 0.5, 1e-2
rng = np.random.default_rng(38)
out = {}


def normal(*shape, std=1.0):
    return torch.tensor(rng.normal(0.0, std, size=shape), dtype=torch.float32)


class Lora(torch.nn.Module):
    def __init__(self, base, name):
        super().__init__()
        self.base, self.name = base, name
        outputs, inputs = base.weight.shape
        self.a = torch.nn.Parameter(normal(RANK, inputs, std=0.3))
        self.b = torch.nn.Parameter(normal(outputs, RANK, std=0.3))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * SCALE


with safe_open(HERE / "model_plain_f32.safetensors", "pt") as f:
    config = LlamaConfig.from_dict(json.loads(f.metadata()["config"]))
    weights = {k[2:]: f.get_tensor(k) for k in f.keys() if k.startswith("w.")}
config._attn_implementation = "eager"
model = LlamaForCausalLM(config)
model.load_state_dict(weights)
model.requires_grad_(False)

terms = {}
for layer, block in enumerate(model.model.layers):
    attention, feed = 2 * layer, 2 * layer + 1
    for name, address in [("q_proj", "queries"), ("k_proj", "keys"), ("v_proj", "values"), ("o_proj", "output")]:
        term = Lora(getattr(block.self_attn, name), f"parts.{attention}.keys.{address}")
        setattr(block.self_attn, name, term)
        terms[term.name] = term
    for name, address in [("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")]:
        term = Lora(getattr(block.mlp, name), f"parts.{feed}.{address}")
        setattr(block.mlp, name, term)
        terms[term.name] = term
model.lm_head = Lora(model.lm_head, "ends.head")
terms["ends.head"] = model.lm_head

for name, term in terms.items():
    out[f"{name}.a"], out[f"{name}.b"] = term.a.detach().clone(), term.b.detach().clone()

# Two sequences; the second's middle target doesn't count either, so their masks are unequal.
sequences = []
for n, length in enumerate([7, 5]):
    tokens = torch.tensor(rng.integers(0, config.vocab_size, size=length))
    targets = torch.cat([tokens[1:], torch.tensor([0])])
    mask = torch.ones(length, dtype=torch.bool)
    mask[-1] = False
    if n == 1:
        mask[2] = False
    sequences.append((tokens, targets, mask))
    out[f"seq{n}.tokens"], out[f"seq{n}.targets"], out[f"seq{n}.mask"] = tokens.float(), targets.float(), mask.float()

counted = sum(int(mask.sum()) for _, _, mask in sequences)
loss = 0
for tokens, targets, mask in sequences:
    logits = model(tokens[None]).logits[0]
    picked = F.log_softmax(logits, -1).gather(-1, targets[:, None])[:, 0]
    loss = loss - (picked * mask).sum() / counted
loss.backward()
out["loss"] = loss.detach().reshape(1)
for name, term in terms.items():
    out[f"{name}.da"], out[f"{name}.db"] = term.a.grad.clone(), term.b.grad.clone()

params = [p for term in terms.values() for p in (term.a, term.b)]
torch.optim.Adam(params, lr=RATE, foreach=False).step()
for name, term in terms.items():
    out[f"{name}.a1"], out[f"{name}.b1"] = term.a.detach().clone(), term.b.detach().clone()

save_file(out, HERE / "train_plain_f32.safetensors", metadata={"torch": torch.__version__})
