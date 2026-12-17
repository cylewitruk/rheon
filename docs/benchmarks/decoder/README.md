# Benchmarks: the decoder

How `rheon-decoder` holds and runs a model's parts.

| Record | What was measured |
| ---- | ---- |
| [Routed experts by spec](routed-experts-by-spec.md) | Qwen3.5 and Qwen4 with their routed experts described: the lines their crates lost, what a next routed family writes, and Qwen4's speed and memory through `rheon run` against the program before, on Metal |
| [Weights shared by `Arc`](shared-weights.md) | A made-up Llama on the CPU and Metal: its parts' weights each its own against held by `Arc`; construction, allocations, prompt and decode steps |
