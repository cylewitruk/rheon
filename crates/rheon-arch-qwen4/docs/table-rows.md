# Table rows behind a contract: the same tokens

**What was checked.** That Qwen4's n-gram tables, read from disk through core's `TableRows`
([execution](../../../docs/design/execution.md#step-ir)), give the tokens they gave when the model read the disk itself. No time was
measured.

Qwen4-35B-A3B, `bf16` with 4-bit routed experts, on one Apple silicon host with its tables on disk, a 33-token prompt and 128 new
tokens, through the ready-made engine: the same 128 token ids before and after the change. Tables in memory don't fit that host (the
run peaked over 100 GB); made-up models compare them, on the CPU and Metal.
