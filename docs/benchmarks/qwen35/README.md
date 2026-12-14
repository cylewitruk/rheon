# Benchmarks: Qwen3.5

Qwen3.5 with experts, made-up. Its real checkpoint hasn't run, and no speed is measured yet ([what is open](../../plans/24-qwen35.md)).

| Record | What was measured |
| ---- | ---- |
| [The made-up model against the authors' code](against-the-authors-code.md) | On the CPU, in *Native*: logits after each layer, their distance from the authors', and the greedy picks; and the same model as a 4-bit converter writes it, against the authors' code with the weights dequantized |
