# Escaped experts

A `bf16` weight's exponent carries far fewer than its 8 bits, so an [escaped](../design/experts.md#escaped-matrices) copy of
Qwen4's experts takes about 72% of their bytes: more experts fit in the same room, and each read is smaller. It is opt-in, and
changes no byte of any output.

**Built.** The codec and copies ([design](../design/experts.md#escaped-matrices)); products on the CPU, on Metal, which reads
escaped matrices in place or decodes them first, and on CUDA, which decodes first ([how a matrix is
stored](../design/backends.md#what-every-backend-provides)); dense experts, plain and escaped, in one launch a projection and
[routed on the device](../design/backends.md#which-kernel); ranks of plain and escaped experts, with one plain rank's bytes.
**Measured** on Qwen4: [copies](../benchmarks/experts/escaped-experts.md), [products](../benchmarks/backends/escaped-products.md),
and [a call's experts together](../benchmarks/backends/dense-experts-together.md).

What follows is open.

## What is open

| | What | Settles |
| ---- | ---- | ---- |
| 1 | [The 24 mixed prompts](../../bench/prompts/README.md), plain copies against escaped ones at the budget's slots, on each host class alone and on two hosts at 24 GiB each | Whether the preset's copies become escaped, for a host class, and for two hosts: only where escaped ones win there too. Two hosts holding every plain expert stay plain |
| 2 | A 64 GB host that holds every escaped expert: about 44 GiB, if its GPU may use that much, which is a setting of the host's | What residency is worth. It changes the route and turns the guesser of experts off, so those are reported by layer, and a claim about room alone holds them fixed |
| 3 | On that host, the same escaped copy, slots and guessing, every expert held: its routes landed against [finished on the device](../design/execution.md#cuts-and-landings) | What the route on the device is worth for dense experts. Two hosts' split layers always land |
| 4 | CUDA's decoder: its [device tests](25-cuda.md#device-evidence), run so far with the CPU in the device's place, which checks the tests and not the kernels | That it works at all |

**Not yet reported** for the [runs there are](../benchmarks/experts/escaped-experts.md#through-the-engine), and wanted in the
next: two hosts' launches and steps a token; loads, and reads straight into slots, per disk; the GPU's waits for experts; the rows
each expert served per prompt chunk; the routing host's cached pages; time to the first token cold; the peak of a call's own
scratch when it decodes first. Not looked into: why escaped products of 12 rows an expert [take longer in place than
16](../benchmarks/backends/escaped-products.md#in-place-against-decoded-first-as-built), and the replay of the store's recordings
at the slots that records as built give (5,617 and 8,894, where it was run for 5,657 and 8,958).

**Tests not written yet.** Both work in parts today:

- *Copies:* escaped and mixed records read as whole records. Their tests read parts; the whole-record test uses a plain copy.
- *Metal's decode first:* the grouped turns on escaped matrices, as transposed, biased and embedding products are tested; and that a
  call decodes each distinct matrix once and gives its scratch back.

## Measuring

As the [measuring skill](../../.agents/skills/bench-protocol/SKILL.md) says, Qwen4-35B-A3B in `bf16` at the ready-made tuning, the
same token ids in every run, each host's file cache purged before every run where the host allows it, else its cached pages
reported.

- **Arms:** A plain copies; B escaped copies at exactly A's slots (`store.slots`), for smaller reads and other products at equal
  room; C escaped copies at the budget's slots, which is what a user sees.
- **C wins a workload** if the 95% interval of its difference from A lies below zero, beyond the drift between A's runs, and the
  interval of prompts' relative change excludes a loss of more than 1%.

## Not in this plan

- **Huffman-coded and delta-coded exponents,** and Huffman-coded 4-bit weights of GLM-5.3: [tried, not
  kept](../benchmarks/experts/escaped-experts.md#encodings-tried-and-not-kept).
- **A product arithmetic chosen for a faster decode** (other lanes or sums): a separate decision under [numbers](../design/numbers.md).
- **Escaped weights that aren't experts',** which are read once and resident, and **two tiers** of records, which give back the
  room.
