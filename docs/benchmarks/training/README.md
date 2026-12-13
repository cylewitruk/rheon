# Benchmarks: training

Backward passes and updates, on the CPU. Each record is a step under
[where the plan stands](../../plans/35-backward.md#where-it-stands) until the plan is closed or cut down.

| Record | What was measured |
| ---- | ---- |
| [Step 2: gradients against autograd and numerical gradients](../../plans/35-backward.md#where-it-stands) | Each base family's backward: its distance from `torch`'s autograd and from numerical gradients at several shapes, against their bounds |
| [Step 3: LoRA's forward](../../plans/35-backward.md#where-it-stands) | A product with a LoRA term against PEFT's forward on the CPU, and Metal's against the CPU's; a made-up Qwen4's and GLM-5's products, each with its term alone, against the model with that matrix merged |
| [Step 4: terms' and parts' backward](../../plans/35-backward.md#where-it-stands) | LoRA's own gradients against autograd of PEFT's forward and numerical gradients at three shapes; the feed with LoRA on each product, against the same two; attention with LoRA on every product, against autograd, and its first variant numerically; the head with terms, in blocks against the whole chunk and against numerical gradients |
| [Step 4: the trainer](../../plans/35-backward.md#where-it-stands) | LoRA on a made-up Llama against its authors' code differentiated by `torch`: the loss, every term's gradient, one update against `torch.optim.Adam`'s, and three terms against numerical gradients |
| [Step 4, piece 5: stacked `A`s and `h` kept](../../plans/35-backward.md#where-it-stands) | One LoRA update of a made-up Llama of 4 layers, three arms: terms one by one, stacked with nothing kept (no measurable change), and stacked with `x · Aᵀ` kept for the backward (1.9% faster); median update, heap and low-rank operations |
