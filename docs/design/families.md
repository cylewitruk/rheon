# Model families

rheon is for language models of *any* family: DeepSeek, Gemma, GLM, gpt-oss, Kimi, Llama, Mamba, MiniMax, Mistral, Nemotron, Qwen
and those that come next. Five run today: GLM-5 and Qwen4 on real checkpoints, DeepSeek-V4.1 on its real checkpoint by token
ids only, Qwen3.5 with experts and Llama made-up (see [status](../status.md)).

The models built first make it easy to take their habits for rules. This page is the reminder.

## Rules

1. **Core, plans, backends and the builder know no family.** Names, constants, orders and roundings of a model come from its
   `arch-*` crate, as values; so do its models for the builder, and that crate depends on the engine, never the engine on it. A dense
   model of pieces with descriptions needs no such crate: it can be [composed in code](composition.md#models-composed-in-code), of
   rheon's pieces and its own. Where a family has one, a model that is its spec takes its loading from the builder's contract
   (`Specced`), dense or with routed experts, and writes none; its config may be given in code.
2. **Layers are named for what they do,** not for the model that has them.
3. **One model's finding is a finding about that model** until another family shows it, too.
4. **A change that sets a shared contract** (in core, plans or `rheon-layers`) **is held against three unlike families** in its design:
   which would fit, which wouldn't, and why that is all right. Pick them from different rows below, for example Llama (plain), Gemma
   (unusual norms and inputs) and Mamba (no attention).

## Checkpoint errors

A family owns its settings and validation errors. At an execution boundary, settings rejected by
the family produce a request error. A layer's own check keeps its classification, including
mismatched dimensions and unsupported capabilities.

The builder reads the JSON value with
`Config::try_from` so a malformed document and a rejected setting remain distinguishable in the
error chain. MLX affine and block-float formats apply the same rule to quantization sections. Their
layout errors identify the stored operands separately from the declared format.

Execution uses the [shared failure contract](execution.md#execution-failures). Family operations
attach their own state, layer or tensor details without adding a family dependency to core.

## What families need

[Ready-made parts](ready-made.md) lists the same by slot, with the types. Names are examples, from the public code; variants of a
family differ. "All backends" is CPU, Metal and CUDA; CUDA's kernels haven't run on a GPU yet.

| Need | For example | In rheon |
| ---- | ---- | ---- |
| **Reading the past** | | |
| Attention with shared key heads, and positions by rotation | Gemma, gpt-oss, Llama, MiniMax, Mistral, Nemotron, Qwen | Built, all backends. Llama, Qwen3.5, Qwen4 |
| A learned score beside those of the keys (a sink) | DeepSeek-V4.1, gpt-oss | Built, all backends. DeepSeek-V4.1 |
| A cache that several layers share | DeepSeek-V4.1, Gemma 3n | Built: a state has one layer that writes it and any that read it, named in a spec. DeepSeek-V4.1 (all backends) |
| Norms of queries and keys | Gemma 3, MiniMax-M2, Qwen3 | Built (RMS per head). Qwen3.5, Qwen4 |
| A window that slides, in some layers | DeepSeek-V4.1, Gemma 3, gpt-oss | Built, all backends. DeepSeek-V4.1 |
| Latent attention | DeepSeek-V3, GLM-5, Kimi K2 | Built, without positions, all backends. GLM-5 |
| Attention to keys that an index chooses | DeepSeek-V3.2, DeepSeek-V4.1, GLM-5, Mistral Large 4, MiniMax-M3 | Three kinds: GLM-5's pooled blocks (all backends), Qwen4's mean keys of blocks (CPU, Metal), DeepSeek-V4.1's compressed entries with candidate blocks (all backends) |
| Recurrent layers: selective scans | Mamba, Mamba 2, Nemotron-H | Not built |
| Recurrent layers: others | GLM-5, Kimi Linear, Qwen3-Next, MiniMax-01 | Delta (GLM-5) and gated delta (Qwen3.5, Qwen4), all backends |
| **Layers** | | |
| Attention, then feed-forward | Most | Built |
| One part per layer | Mamba, Nemotron-H | Built: a decoder's layout is a list of parts. No model does it |
| Attention and a recurrent part side by side | Falcon-H1 | Not built: a layout has no place for parts side by side |
| A norm before *and* after a part | Gemma 2 and 3 | Not built: a residual has one norm, before |
| One stream | Most | Built, all backends |
| Several streams | DeepSeek-V4, DeepSeek-V4.1, GLM-5, Qwen4 | Built: GLM-5's hyper-connections (all backends), DeepSeek-V4.1's with `pre` carried (all backends), in its spec (`HyperSpec`); Qwen4's gated streams (CPU, Metal), in its spec (`GatedStreamsSpec`) |
| **Feed-forward and experts** | | |
| Gated, SiLU | Most | Built, all backends |
| Gated, GELU | Gemma | Not built |
| No gate, squared ReLU | Nemotron | Not built as a ready-made kind; can be written as an expert in steps |
| Experts picked by softmax of all scores | Mixtral, Qwen3 | Built. Qwen3.5, Qwen4 |
| Experts picked by score, then softmax of the picks | gpt-oss | Built. No model uses it |
| Experts picked by the token itself | DeepSeek-V4 | Built. No model uses it |
| Experts picked by sigmoid | DeepSeek-V3, GLM-5, MiniMax-M2 | Built, all backends. GLM-5 |
| Experts picked by the root of softplus, with a bias to pick by | DeepSeek-V4.1 | Built, on the host. DeepSeek-V4.1, in its spec |
| Shared experts | DeepSeek, GLM-5, Kimi, Qwen | Built, plain (GLM-5), in the routed experts' `f32` sum (DeepSeek-V4.1, in its spec) and gated (Qwen3.5, Qwen4) |
| **Around the layers** | | |
| Embeddings that are also the head | Gemma, small Llama and Qwen | Built |
| Scaled embeddings, squashed scores | Gemma | Not built |
| Inputs that go to every layer | Gemma 3n, Gemma 4 | Not built |
| Embeddings of a row's last tokens (n-grams) | DeepSeek-V4.1, Qwen4 | Built: Qwen4 (CPU, Metal), DeepSeek-V4.1 of compressed ids, tables from the host (all backends). Qwen4's in its spec (`NGramsSpec`); DeepSeek-V4.1's in its spec (its own `NGramsSpec`) |
| An extra layer that guesses the next token | DeepSeek-V3, GLM-5, Qwen4 | Built. GLM-5, Qwen4 (in its spec, `Spec::draft`) |
| Biases in products | gpt-oss | Built |
| Other norms | gpt-oss, Nemotron | Not built |

## Where we lean towards the first models

| Lean | What would fix it |
| ---- | ---- |
| `OnDemand`'s slots have the size of its largest record, unless asked otherwise | [Packed slots](experts.md#packed-slots), for a model that mixes experts of different sizes: built, a layout of the builder's cache, and [replayed](../benchmarks/experts/packed-slots.md); no real model has run on it |
| Metal runs only SwiGLU experts | Metal's steps for experts written in steps, as the CPU and CUDA have |
| Latent attention has no positions, and isn't a choice of `Attention` | Latent keys as a `Keys` choice, with a rotated part |
| A residual has one norm, before | A second, optional one, with the first model that has it |
| GLM-5's attention of both kinds is its crate's own mixers: delta attention one op, latent attention composed of parts shared with DeepSeek-V4.1 and Qwen4 | Latent keys as a `Keys` choice, as above |
