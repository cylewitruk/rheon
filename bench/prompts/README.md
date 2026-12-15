# Prompt sets

Measurements name their prompts by set and name. Each prompt is a user's turn as text, `NN-name.txt`, and some keep the ids earlier
measurements read beside it, `NN-name.FAMILY.tok` (decimal ids, one a line): the replay input that keeps a new run comparable with
those. The measuring skill's scripts run a set through `rheon` and compare `.tok` outputs
([bench-protocol](../../.agents/skills/bench-protocol/SKILL.md)).

## `reference`

The two prompts Qwen4's measurements read, kept as Qwen4 ids: `01-short` (33 ids) and `02-long` (2,266 ids). Their ids decode to
one user's turn with Qwen4's defaults: a system turn setting the reasoning effort to `high`, no tools, and the generation prefix
`<think>`. That text through Qwen4's format (`Qwen/Qwen4-35B-A3B@849378c8`) gives the kept ids, every one, so the text and the ids
are the same workload. `02-long` pastes the first 9,000 characters of `docs/design.md` as of `7ccc2c2`. The same texts as
DeepSeek-V4.1's ids (`.deepseek.tok`, 15 and 2,192) are the input of [a cut of its
checkpoint](../../crates/rheon-arch-deepseek4/benchmarks/a-cut-of-the-checkpoint.md).

## `mixed`

The 24 prompts of other kinds: 16 short questions (26 to 72 ids) and 8 that paste a file (681 to 2,277 ids), kept as the text the
set was made from, with the GLM-5.3-Flash ids that [paletted copies](../../docs/benchmarks/experts/paletted-two-hosts.md#the-mixed-prompts) were measured
with (`.glm5.tok`). Those ids were made outside the engine, without the
system turn GLM-5's template now writes first (`Reasoning Effort: Max`): through GLM-5's format, each text gives the same ids with
that turn's 7 after `[gMASK]<sop>`, and the format gives the ids transformers gives with the checkpoint's template
(`zai-org/GLM-5.3-Flash@46a050be`). The kept ids stay those measurements' replay input; the text, run through the format, is that
workload with the system turn.

The pasted files, each its first 8,000 characters (white space at the end left out), as of `7ccc2c2` unless said:

| Prompt | File |
| ---- | ---- |
| `17-review` | `crates/rheon-experts/src/keep.rs` |
| `18-summary` | `docs/design.md` |
| `19-explain` | `crates/rheon-predict/src/lib.rs` |
| `20-tests` | `crates/rheon-transport/src/lib.rs` (whole but its last newline) |
| `21-plan` | `docs/plans/06-loading-experts.md` |
| `22-refactor` | `crates/rheon-settings/src/lib.rs` |
| `23-security` | `crates/rheon-experts-ssd/src/lib.rs`, a state before stacked tensors that no commit in the repository's history holds |
| `24-docs` | `crates/rheon-parallel-expert/src/placement.rs` (whole but its last newline) |
