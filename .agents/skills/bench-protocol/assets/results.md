<!-- A measured result, as it goes into docs/benchmarks/<subject>/ or a family crate's docs/, linked from docs/status.md, and from an open plan step that still depends on it. Use the form that
fits; delete the other and the comments.
Name raw results by a public-safe identifier; private run-folder names stay in the step record. -->

## A whole model

Measured on <chip, memory and topology>, source `<revision>`, checkpoint `<repository>@<revision>` (<precision or
converted artifact>), arithmetic <profile and choices>. Compared with <baseline> over <runs per arm and order>.
Used <prompt set, text or kept ids, length and kind>, <greedy or sampled>, <tokens out>, <starting cache state>,
<timing window> and <settings changed from defaults>. Confirmed each path by <counter or trace>.

| Arm | <Room or placement> | ms a token | tok/s | Prompt | Peak memory | <Hit rate / disk bytes> |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| <arm> | | <low to high> | | <cold time to first token, or warmed tok/s> | <per host> | |

Answers: <which arms gave the same tokens, and where any part, with the reason (another arithmetic, a near tie)>.

What it shows: <one or two sentences>. Not measured yet: <…>. Raw results: <identifier>.

## A component

Measured on <hardware by chip and memory>, source `<revision>`, arithmetic <profile and choices>, <warm-up and cache
state>, <blocks or repetitions and order>, <timing unit and statistic>. For paired blocks give <candidate / baseline
elapsed time, 95% interval, worth threshold and verdict>. In the engine, <effect on decode and prefill, or unmeasured>.

| Form | Case (shape) | Dtype and layout | Elapsed time (unit, statistic) | Checker |
| ---- | ---- | ---- | ---- | ---- |
| <form> | <sizes> | <e.g. `bf16`, scattered rows> | <range> | <passed: exact bytes, or within bound> |

Diagnostic timings (GPU time, phases from launches run apart) go in a separate table and get no verdict.

What it shows: <which form wins where, and what is kept>. Not measured yet: <…>. Raw results: <identifier>.
