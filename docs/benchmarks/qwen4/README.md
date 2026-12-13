# Benchmarks: Qwen4

Qwen4-35B-A3B, `bf16` or with 4-bit experts, on one Apple silicon host and on two linked by Thunderbolt, and its parts measured
alone. Each record is where its plan has it until the plan is closed or cut down. Its copies, escaped experts and shared reads are
under [experts](../experts/README.md) and [backends](../backends/README.md).

| Record | What was measured |
| ---- | ---- |
| [Measured alone](../../plans/28-qwen4.md#measured-alone-step-7) | At the checkpoint's sizes: the mixer of hyper-connections and the index's scan on Metal, and table rows read from shards |
| [The made-up model against the authors' code](../../plans/28-qwen4.md#the-arch-crate-as-designed-step-4) | Each first part of the layers on the CPU: logits' distance from the authors', with experts and dense, and the greedy picks |
| [Its layer that guesses against the authors' code](../../plans/28-qwen4.md#the-layer-that-guesses) | Each pair's logits and pooled keys, their distance from the authors', and the picks |
| [The scan on Metal](../../plans/28-qwen4.md#metal-step-8) | GPU time of the index's scan by context: counting against ranking by a threshold, and as built |
| [The checkpoint on one host, then two](../../plans/28-qwen4.md#the-checkpoint-on-one-host-then-two-step-10) | A 33-token prompt, greedy, 512 tokens, eight arms of precision, hosts and preloading: ms a token, prompt seconds, peak memory; a 2,266-token prompt; and the greedy picks against the authors' code on four layers |
| [The route on the device](../../plans/28-qwen4.md#the-route-on-the-device-step-10-design) | One host, 4-bit experts preloaded: routes finished on the device against landing on the host, and its layer that guesses |
| [Table rows behind a contract](../../plans/36-table-rows.md#where-it-stands) | The real checkpoint, `bf16` with 4-bit experts, on one host with tables on disk: the 128 token ids before the change and after |
| [Its picks on the shared pieces](../../plans/37-deepseek-v41.md#where-it-stands) | Qwen4's picks on Metal after the move onto the pieces DeepSeek-V4.1 shares, over the time before: decode, batches of four and prompts, by index and places (plan 37, step 5) |
| [Its layer that guesses, `bf16` read from disk](../../status.md#latest-numbers) | One host of each class at its tuning: ms a token with the layer that guesses and without, four runs an arm. Recorded only in status |
| [The n-gram tables' rows](../../status.md#latest-numbers) | A 48 GB host, the file cache purged: rows asked for, gathers, and what gathers wait for reads, in decode and in a long prompt. Recorded only in status |
| [Where decode's time goes](../../status.md#latest-numbers) | From every command buffer's GPU times: ms a token inside the engine's command buffers and outside them, launches and buffers a token, with guessing on and off. Recorded only in status |
| [Sampled replies and the layer that guesses](../../status.md#latest-numbers) | What running the layer that guesses costs a sampled reply, on one host and two (a quick check). Recorded only in status |
