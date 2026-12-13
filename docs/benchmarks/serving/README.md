# Benchmarks: serving

`rheon serve` under agent harnesses. No speed is measured yet: the record below is of runs that completed.
[Agent benchmarks](../../plans/31-agent-benchmarks.md) plans the measurements.

| Record | What was measured |
| ---- | ---- |
| [Agent harnesses on real checkpoints](../../plans/30-server.md#where-it-stands) | Codex CLI over Responses, and Pi and mini-swe-agent over Chat Completions, each completing a task with tool calls on Qwen4 and GLM-5.3-Flash, on one host and two: requests answered, prompts reused across turns, and what a lost serving rank does (step 5) |
