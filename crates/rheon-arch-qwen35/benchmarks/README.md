# Measured: Qwen3.5

Qwen3.5 with experts, made-up. Its real checkpoint hasn't run, and no speed is measured yet ([what is open](../../../docs/plans/24-qwen35.md)).

The family's own records are here; the others were measured on it under a [subject](../../../docs/benchmarks/README.md).

| Record | What was measured |
| ---- | ---- |
| [The made-up model against the authors' code](against-the-authors-code.md) | On the CPU, in *Native*: logits after each layer, their distance from the authors', and the greedy picks; and the same model as a 4-bit converter writes it, against the authors' code with the weights dequantized |
