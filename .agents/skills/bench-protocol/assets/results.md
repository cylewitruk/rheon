<!-- A measured result, as it goes into docs/benchmarks/<subject>/ or a family crate's docs/, linked from docs/status.md, and from an open plan step that still depends on it. Use the form that
fits; delete the other and the comments.
Name raw results by a public-safe identifier; private run-folder names stay in the step record. -->

## A whole model

Measured on <hardware by chip, memory and topology>, source `<revision>`, checkpoint `<repository>@<revision>` (<precision, or the
converted artifact's identity>), arithmetic profile <profile>; <prompt: length and kind>, <greedy or sampled>, <tokens out>; <runs>
runs an arm, arms alternating, <cold or warm>; <the timing window, e.g. ms a token over the last 128>. Settings that differ from the
defaults: <…>.

| Arm | <Room or placement> | ms a token | tok/s | Prompt | Peak memory | <Hit rate / disk bytes> |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| <arm> | | <low to high> | | <cold time to first token, or warmed tok/s> | <per host> | |

Answers: <which arms gave the same tokens, and where any part, with the reason (another arithmetic, a near tie)>.

What it shows: <one or two sentences>. Not measured yet: <…>. Raw results: <identifier>.

## A component

Measured on <hardware by chip and memory>, source `<revision>`, arithmetic profile <profile>; <runs> runs a form, forms alternating;
<the timing unit and statistic, e.g. µs elapsed a call, p50 and p95>.

| Form | Case (shape) | Dtype and layout | Elapsed time (unit, statistic) | Checker |
| ---- | ---- | ---- | ---- | ---- |
| <form> | <sizes> | <e.g. `bf16`, scattered rows> | <range> | <passed: exact bytes, or within bound> |

Diagnostic timings (GPU time, phases from launches run apart) go in a separate table and get no verdict.

What it shows: <which form wins where, and what is kept>. Not measured yet: <…>. Raw results: <identifier>.
