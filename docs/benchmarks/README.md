# Benchmarks

rheon's measured records, a folder a subject. What measures a model itself, how far it is from its authors' code, its checkpoint and its own
parts, is in its family's crate (`crates/rheon-arch-*/docs/`), whose readme also lists what was measured on that model under a
subject here. What a plan's step measures moves into one of these in the change that finishes the step.

| Subject | Holds |
| ---- | ---- |
| [Experts](experts/README.md) | Reading experts from disk, what a store keeps, guesses of experts, copies and their encodings |
| [Backends](backends/README.md) | Kernels, launches and products, measured alone |
| [The decoder](decoder/README.md) | How the decoder holds and runs a model's parts |
| [Two hosts](two-hosts/README.md) | One exchange, the engine split over two hosts, and the trial it replaced |
| [Hosts over routed sets](routed-hosts/README.md) | Ranks on hosts of either platform through `jaccl-rs`'s routed sets: every byte of their exchanges |
| [GLM-5](../../crates/rheon-arch-glm5/README.md#measured) | Its family's crate: against the authors' code, and what was measured on GLM-5.3-Flash |
| [Qwen4](../../crates/rheon-arch-qwen4/README.md#measured) | Its family's crate: its checkpoint on one host and two, its parts alone, against the authors' code |
| [Qwen3.5](../../crates/rheon-arch-qwen35/README.md#measured) | Its family's crate: its made-up model against the authors' code |
| [DeepSeek-V4.1](../../crates/rheon-arch-deepseek4/README.md#measured) | Its family's crate: its device work alone, its made-up model and a cut of its real checkpoint against the authors' code |
| [Training](training/README.md) | Gradients against their references, and an update's time |
| [Text](text/README.md) | Choosing tokens, and the `rheon` program from text to text |
| [Serving](serving/README.md) | `rheon serve` under agent harnesses |

## What a record carries

- **What it measures,** before its table: the test, the setup, the baseline, and what each column means.
- **Workload:** the model, its precision and revision, the prompt and its length, the tokens decoded, the window that is timed, the
  cache state, and settings that differ from the defaults.
- **Hardware:** each host's chip and memory ("an Apple M4 Max (64 GB)"), and how hosts are linked. Never a machine's name.
- **Revision:** the commit of rheon that ran. An older record that has none stays as it was recorded.

A record is a file in its subject's folder, or its family's, named for what it measures and listed in that folder's `README.md`. The
[measuring skill](../../.agents/skills/bench-protocol/SKILL.md) says how a number is measured and its
[template](../../.agents/skills/bench-protocol/assets/results.md) how it is written. A design document keeps the conclusion and
links the record; [status](../status.md) gives the latest numbers.
