# Benchmarks: the decoder

How `rheon-decoder` holds and runs a model's parts, measured on made-up weights.

| Record | What was measured |
| ---- | ---- |
| [Weights shared by `Arc`](shared-weights.md) | A made-up Llama on the CPU and Metal: its parts' weights each its own against held by `Arc`; construction, allocations, prompt and decode steps |
