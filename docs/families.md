# Model families

rheon is for language models of *any* family: DeepSeek, Gemma, GLM, gpt-oss, Kimi, Llama, Mamba, MiniMax, Mistral, Nemotron, Qwen and those that come next. This is the goal, not what works today: only a small made-up GLM-5 runs so far.

One model is built first, so it's easy to take its habits for rules. This page is the reminder.

## Rules

1. **Core, plans and backends know no family.** Names, constants, orders and roundings of a model come from its `arch-*` crate, as values.
2. **Layers are named for what they do,** not for the model that has them.
3. **One model's finding is a finding about that model** until another family shows it, too.
4. **A change that sets a shared contract** (in core, plans or `layers-*`) **is held against three unlike families** in its design: which would fit, which wouldn't, and why that is all right. Pick them from different rows below, for example Llama (plain), Gemma (unusual norms and inputs) and Mamba (no attention).

## What families need

[Ready-made parts](ready-made.md) lists the same by slot, with names.

Names are examples, from the public code. Variants of a family differ.

| Need | For example | In rheon |
| ---- | ---- | ---- |
| **Reading the past** | | |
| Attention with shared key heads, and positions by rotation | Gemma, gpt-oss, Llama, MiniMax, Mistral, Nemotron, Qwen | Built on the CPU, for Llama |
| A learned score beside those of the keys (a sink) | gpt-oss | Open |
| A cache that several layers share | Gemma 3n | States can be shared, on the CPU. No model does it |
| Norms of queries and keys | Gemma 3, MiniMax-M2, Qwen3 | Open |
| A window that slides, in some layers | Gemma 3, gpt-oss | Built on the CPU. No model uses it |
| Latent attention | DeepSeek-V3, GLM-5, Kimi K2 | Built, without positions |
| Attention to keys that an index chooses | DeepSeek-V3.2, GLM-5, Mistral Large 4, MiniMax-M3 | Built, for one kind |
| Recurrent layers: selective scans | Mamba, Mamba 2, Nemotron-H | Open |
| Recurrent layers: others | GLM-5, Kimi Linear, Qwen3-Next, MiniMax-01 | Built, for one kind |
| **Layers** | | |
| Attention, then feed-forward | Most | Built |
| One part per layer | Mamba, Nemotron-H | Plans allow it; no model does it |
| Attention and a recurrent part side by side | Falcon-H1 | Plans allow it; no model does it |
| A norm before *and* after a part | Gemma 2 and 3 | Open: today a residual has one |
| One stream | Most | Built on the CPU |
| Several streams | DeepSeek-V4, GLM-5 | Built on the CPU. On Metal it's [piece 7](design.md#build-order) |
| **Feed-forward and experts** | | |
| Gated, SiLU | Most | Built |
| Gated, GELU | Gemma | Open |
| No gate, squared ReLU | Nemotron | Open |
| Experts picked by softmax of all scores | Mixtral, Qwen3 | Built on the CPU |
| Experts picked by score, then softmax of the picks | gpt-oss | Built on the CPU |
| Experts picked by the token itself | DeepSeek-V4 | Built on the CPU |
| Experts picked by sigmoid | DeepSeek-V3, GLM-5, MiniMax-M2 | Built |
| Shared experts | DeepSeek, GLM-5, Kimi | Built |
| **Around the layers** | | |
| Embeddings that are also the head | Gemma, small Llama and Qwen | Built on the CPU |
| Scaled embeddings, squashed scores | Gemma | Open |
| Inputs that go to every layer | Gemma 3n, Gemma 4 | Open: plans have no role for them |
| Biases in products, other norms | gpt-oss, Nemotron | Open |

## Where we lean towards the first model

The first two would be expensive to change late, so they are settled when plan inputs and caches get their shared contracts.

| Lean | What would fix it |
| ---- | ---- |
| **Only the embedding and routers read tokens, and nothing reads positions** | Tokens and positions as plan inputs that any stage may read |
| **A layer owns its own cache** | Caches named by the model, which layers refer to. One may have dropped rows that another layer still needs |
| A store's slots have the size of its largest record | [Mixed experts](plans/15-composable-models.md#mixed-experts) |
| Metal has one way to route | [Experts as parts](plans/16-expert-parts.md) has the others, on the CPU |
| Metal runs one kind of expert | [Experts as parts](plans/16-expert-parts.md): on the CPU, any that can be written in steps, or that brings what runs it. Nemotron-H's projection around its experts, and what it adds up in, are later |
| A residual has one norm, before | A second, optional one, with the first model that has it |
| Attention has no positions | Positions are part of a step's input from step 2b on |
| Nearly every test's model is a GLM-5 | The second family's tests, and toy models for core: one without attention, one with parts side by side |
