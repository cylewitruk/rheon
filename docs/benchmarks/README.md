# Benchmarks

rheon's measured records, a folder a subject. A plan's measured sections move here whole in the change that closes the plan or cuts
it down; until then a subject's `README.md` indexes them where they are. A record may be a speed or a distance: how far outputs are
from the model authors' code is indexed with the family it was measured on.

| Subject | Holds |
| ---- | ---- |
| [Experts](experts/README.md) | Reading experts from disk, what a store keeps, guesses of experts, copies and their encodings |
| [Backends](backends/README.md) | Kernels, launches and products, measured alone |
| [GLM-5](glm5/README.md) | GLM-5.3-Flash's checkpoint, on one host and two |
| [Qwen4](qwen4/README.md) | Qwen4-35B-A3B's checkpoint, on one host and two, and its parts measured alone |
| [Qwen3.5](qwen35/README.md) | Its made-up model against the authors' code |
| [DeepSeek-V4.1](deepseek4/README.md) | Its device work, measured alone; its made-up model and a cut of its real checkpoint against the authors' code |
| [Training](training/README.md) | Gradients against their references, and an update's time |
| [Text](text/README.md) | Choosing tokens, and the `rheon` program from text to text |
| [Serving](serving/README.md) | `rheon serve` under agent harnesses |

## What a record carries

- **What it measures,** before its table: the test, the setup, the baseline, and what each column means.
- **Workload:** the model, its precision and revision, the prompt and its length, the tokens decoded, the window that is timed, the
  cache state, and settings that differ from the defaults.
- **Hardware:** each host's chip and memory ("an Apple M4 Max (64 GB)"), and how hosts are linked. Never a machine's name.
- **Revision:** the commit of rheon that ran. An older record that has none stays as it was recorded.

A record is a file in its subject's folder, named for what it measures and listed in the subject's `README.md`. The
[measuring skill](../../.agents/skills/bench-protocol/SKILL.md) says how a number is measured and its
[template](../../.agents/skills/bench-protocol/assets/results.md) how it is written. A design document keeps the conclusion and
links the record; [status](../status.md) gives the latest numbers.
