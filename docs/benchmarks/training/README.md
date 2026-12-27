# Benchmarks: training

Gradients against their references, and an update's time, on the CPU but where a record says Metal. How it works is in
[training](../../design/training.md); what isn't measured yet, real checkpoints first, is in
[backward passes' plan](https://github.com/cylewitruk/rheon/issues/330).

| Record | What was measured |
| ---- | ---- |
| [Gradients of the base families](base-gradients.md) | Each base family's backward: its distance from `torch`'s autograd and from numerical gradients at several shapes, against their bounds |
| [LoRA's forward](lora-forward.md) | A product and a feed-forward layer with LoRA terms against PEFT's forward on the CPU, and Metal's against the CPU's; a made-up Qwen4's and GLM-5's products, each with its term alone, against the model with that matrix merged |
| [Gradients of LoRA and of a model's parts](lora-gradients.md) | LoRA's own gradients, the gated feed's and attention's with LoRA on every product, in `f32` and `bf16`, and the head's with terms, against autograd of PEFT's forward, numerical gradients, or both |
| [A LoRA update of a made-up Llama](a-llama-update.md) | The loss, every term's gradient and one Adam update against the authors' code in `torch`, and every factor against numerical gradients, three of them whole |
| [LoRA's `A`s stacked, and `x · Aᵀ` kept](stacked-terms.md) | One update of a made-up Llama of 4 layers, three arms: terms one by one, stacked with nothing kept (no measurable change), and stacked with `x · Aᵀ` kept for the backward (1.9% faster); time, heap and low-rank operations; and the heap of a step in segments, at 4 and 12 layers |
