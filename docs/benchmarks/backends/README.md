# Benchmarks: backends

Kernels, launches and products, measured alone on made-up weights unless a row says otherwise. Each record is where its plan has it
until the plan is closed or cut down.

| Record | What was measured |
| ---- | ---- |
| [The harness's first results](../../plans/17-benchmarks.md#first-results) | One layer's routed experts on Metal against MLX, in paired blocks: time over MLX's, back to back and after a pause |
| [Launches on Metal](../../plans/19-metal-launches.md#what-was-measured) | One layer's experts for one token, 8 of 288, 4 bits: rheon's ways of launching against MLX, back to back and after a pause, and where a call waits |
| [Launch alternatives](../../plans/19-metal-launches.md#4-ideas-to-test) | The same benchmark, each idea as a switch, time over the time without it: a launch an expert, nothing run together, tables in buffers, no zeroing, a residency set, untracked memory, relaxed and fast math, waiting on a shared event, thread classes |
| [Experts the GPU finds itself](../../plans/20-experts-on-the-gpu.md#what-was-measured) | The experiment before building, with known picks: a chain of 8 layers (a router, 8 of 288 experts, a sum), rheon stopping for each layer's picks against no stops and starting early on some of them, and MLX |
| [The GPU finds the experts, as built](../../plans/20-experts-on-the-gpu.md#way-1-as-built) | The same chain with every expert loaded: a submission ending after each router or each layer, against rheon before and MLX |
| [Starting early from a list, as built](../../plans/20-experts-on-the-gpu.md#way-2-as-built) | The same chain, each layer with a list of loaded experts holding none to all of the 8 picked ones; and, for none, 4 and 6 of them, with a sleep of 2.4 ms standing in for a load in each layer that misses an expert |
| [A model's layers](../../plans/21-microseconds.md#a-models-layers-measured) | Four layers of GLM-5's sizes, a token at a time: time a token, GPU time, host time and launches, by kind of layer |
| [Memory for the next states](../../plans/21-microseconds.md#memory-for-the-next-states-measured) | Layers with delta attention: freed memory used again, and states not cleared |
| [Maps of heads in one launch](../../plans/21-microseconds.md#maps-of-heads-in-one-launch-measured) | Layers with latent attention: maps of heads one by one, at once, and in one launch |
| [The GPU's clock](../../plans/21-microseconds.md#the-gpus-clock-measured) | Four latent layers decoding with a pause after each token: time a token and the GPU's clock, by pause |
| [Something to do for the GPU](../../plans/21-microseconds.md#something-to-do-for-the-gpu-measured) | GLM-5.3-Flash on two hosts: each rank's GPU kept awake or not; ms a token, clock and power |
| [Rows of a prompt in latent attention](../../plans/21-microseconds.md#rows-of-a-prompt-in-latent-attention-measured) | A 1,973-token prompt on two hosts: each row's read in a launch of its own against rows together |
| [Products of several rows](../../plans/21-microseconds.md#products-of-several-rows-measured) | 133 experts of 4096 by 2048, 4 bits: `Stored` against `Fused`, at 28 rows and at 1, on both host classes |
| [Rows in place](../../plans/22-rows-in-place.md#what-was-measured) | One layer of latent attention for one token, 2,048 keys chosen in blocks: rows from one prompt and a buffer for each row against rows in place |
| [Why shared reads](../../plans/38-shared-reads.md#why-measured) | A prototype on rheon's kernel source and real Qwen4 experts: dense products that read each weight once for several rows, and fast math |
| [Shared reads](../../plans/38-shared-reads.md#measured) | Qwen4-35B-A3B `bf16` through the engine, against the build before, alternating. Two builds: shared reads at every row count, prompts on each host alone and on two hosts; and the kept one, `gemv` below three rows, decode on the 48 GB host and on two hosts and a prompt on the 48 GB host only |
| [What the palette costs the GPU](../../plans/34-paletted-scales.md#why-measured) | The fused picked kernel against a copy that reads scales and biases through a palette: 300 recorded decode selections a rank replayed on 48 real experts, on both hosts |
| [Palettes decoded before the product](../../plans/34-paletted-scales.md#measured-decoding-before-the-product) | 256 made-up experts of Qwen4's shapes on Metal: products of plain matrices against paletted ones decoded first |
| [Embeddings and dispatch with palettes](../../plans/34-paletted-scales.md#measured-decoding-before-the-product) | An embedding table of 151,936 rows: plain against paletted rows read in place, at 1 and 64 tokens, and the whole table decoded for one token; and plain products' encoding and GPU time on this work against the build before it, 48 pairs (`bench/src/bin/dispatch.rs`) |
| [Escaped products by rows](../../plans/39-escaped-experts.md#why-measured) | One layer's eight Qwen4 experts as the engine launches them: plain against escaped products that decode in registers, GPU time at 1 to 16 rows an expert, on both host classes |
| [Escaped experts read in place or decoded first](../../plans/39-escaped-experts.md#step-4b-measured) | GPU time of 16 escaped experts' gate projections, read in place against decoded first, by rows, on both host classes |
| [Uses of one memory](../../design/backends.md#gpu-queues-rheon-queue) | The host's time to begin and end a layer's 256 reads of one memory beside as many standing uses as a large store's tables hold, looking at each use against only those around it (the ignored test `uses_beside_a_large_stores`). Recorded only there |
| [A launch's cost](../../status.md#latest-numbers) | GPU time of a command buffer of `gemv`s over their count, when each launch reads the one before and when none does (the ignored test `launch_cost`). Recorded only in status |
