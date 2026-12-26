# Benchmarks: the decoder

How `rheon-decoder` holds and runs a model's parts.

| Record | What was measured |
| ---- | ---- |
| [GLM-5 by spec](glm5-by-spec.md) | GLM-5 made its spec: the lines each crate lost or gained over the plan's pull requests, and what moved where; its capture and speed on two hosts not measured yet |
| [DeepSeek-V4.1 by spec](deepseek4-by-spec.md) | DeepSeek-V4.1 made its spec: the lines its crate and adapter lost or gained, what moved where, what a next family with pieces of its own writes; its checkpoint's capture bitwise its loader's; its speed and memory against the loader: no slowdown found |
| [Qwen4 by spec](qwen4-by-spec.md) | Both Qwen4s made its spec: the lines its crate lost, what a next family of several models writes; its speed and memory against the loader before: no slowdown found beyond the spread of runs, decode's interval reaching +2% |
| [Routed experts by spec](routed-experts-by-spec.md) | Qwen3.5 and Qwen4 with their routed experts described: the lines their crates lost, what a next routed family writes, and Qwen4's speed and memory through `rheon run` against the program before, on Metal |
| [Weights shared by `Arc`](shared-weights.md) | A made-up Llama on the CPU and Metal: its parts' weights each its own against held by `Arc`; construction, allocations, prompt and decode steps |
