# Measured: Qwen4

Qwen4-35B-A3B, `bf16` or with 4-bit experts, on one Apple silicon host and on two linked by Thunderbolt, and its parts measured
alone. A row that links elsewhere hasn't a record of its own here. Its copies, escaped experts and shared reads are
under [experts](../../../docs/benchmarks/experts/README.md) and [backends](../../../docs/benchmarks/backends/README.md).

The family's own records are here; the others were measured on it under a [subject](../../../docs/benchmarks/README.md).

| Record | What was measured |
| ---- | ---- |
| [Its mixer and index on Metal](parts-on-metal.md) | Alone, at the checkpoint's sizes with made-up weights: elapsed and GPU time of the mixer of hyper-connections by rows, its forms, and of the index's scan by context, counting against ranking by a threshold |
| [Reading rows of its tables](reading-table-rows.md) | Alone: the time to read the rows a decoding row, a check and a prompt chunk ask for from shards on disk, by window and threads, and the disk bytes charged |
| [Against the authors' code](against-the-authors-code.md) | Distances: each new part alone, made-up models after each first part of the layers, the layer that guesses, and a cut of the real checkpoint to four layers; and the greedy picks |
| [The checkpoint on one host, then two](one-host-and-two.md) | A 33-token prompt, greedy, 512 tokens, eight arms of precision, hosts and preloading: ms a token, prompt seconds, peak memory; a 2,266-token prompt; and the checkpoint's sizes |
| [The route on the device](route-on-the-device.md) | On one host with 4-bit experts preloaded, layers whose route stays on the device against layers landing on the host; every other arm landing; and its layer that guesses |
| [Table rows behind a contract](table-rows.md) | The real checkpoint, `bf16` with 4-bit experts, on one host with tables on disk: the 128 token ids before the change and after |
| [Its picks on the shared pieces](picks-on-shared-pieces.md) | Qwen4's picks on Metal after the move onto the pieces DeepSeek-V4.1 shares, over the time before: decode, batches of four and prompts, by index and places |
| [Its layer that guesses, `bf16` read from disk](../../../docs/status.md#latest-numbers) | One host of each class at its tuning: ms a token with the layer that guesses and without, four runs an arm. Recorded only in status |
| [The n-gram tables' rows](../../../docs/status.md#latest-numbers) | A 48 GB host, the file cache purged: rows asked for, gathers, and what gathers wait for reads, in decode and in a long prompt. Recorded only in status |
| [Where decode's time goes](../../../docs/status.md#latest-numbers) | From every command buffer's GPU times: ms a token inside the engine's command buffers and outside them, launches and buffers a token, with guessing on and off. Recorded only in status |
| [Sampled replies and the layer that guesses](../../../docs/status.md#latest-numbers) | What running the layer that guesses costs a sampled reply, on one host and two (a quick check). Recorded only in status |
| [Conversations of three turns](../../../docs/benchmarks/text/three-turns.md) | Its real checkpoint in conversation, through the chat runner |
| [Sampled picks](../../../docs/benchmarks/text/sampled-picks.md) | Choosing on the device against the host's, sampled |
| [`rheon` against the examples it replaced](../../../docs/benchmarks/text/rheon-against-the-examples.md) | The program against the model-specific programs before it |
| [Agent harnesses](../../../docs/benchmarks/serving/agent-harnesses.md) | Codex CLI, Pi and mini-swe-agent against the server: Qwen4's runs through the program that `rheon serve` replaced |
