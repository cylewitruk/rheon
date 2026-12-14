# A second GPU: CUDA

rheon's backend contracts are implemented by the CPU and by Metal, on memory that the host and the GPU share. A GPU with memory of its
own is untested, so nothing yet shows which contracts are portable and which are shaped by shared memory. This plan builds
`rheon-backend-cuda` (listed under Phase 6 in the [design](../roadmap.md)) mainly to test those contracts, and then as a second
place to measure rheon's speed.

## What is right

- **Right:** the model's public code, as for every backend: fixed public-reference fixtures with bounds per operation
  ([Numbers and speed](00-numbers-and-speed.md)). Agreement with the CPU alone doesn't show it, and equal tokens can hide different
  logits or recurrent state, so gates compare logits and state too.
- **Portable, where shown:** the CPU backend is the byte reference. Equality with its bytes is claimed per operation and device, only
  where tests show it. Turning off contraction to fused multiply-adds doesn't settle `exp` and other functions, and some CPU paths fuse
  on purpose (the affine embedding uses `mul_add`). A Portable operation, or one with a rounding contract of its own, follows the CPU's
  choice; Native products may contract wherever they pass their accuracy and independence gates.
- **Independent:** a row's arithmetic doesn't depend on how many rows share a call, as on Metal. Tested for repeatability, prompt cuts,
  batching and experts evicted to host memory or disk, against resident output and state bytes.
- **No Replay.** No other engine's CUDA bytes are a goal.

## What it tests

Each contract below either holds on CUDA unchanged or gets a change in core, reviewed with this plan before code depends on it.

| Contract | On Metal | On CUDA | Likely outcome |
| ---- | ---- | ---- | ---- |
| `BufferWriter::write_with` fills bytes "where they are, if the backend can" | Shared memory: in place | Device memory: fill a pinned host buffer, then copy | Holds, with a synchronous copy as the baseline. A copy on a copy stream is an option, measured: `Slot::assign` makes the lease's completion before any read starts, and leases already hold it, so an upload must resolve that same signal once, after every copy of the fill has settled, keeping the `Fill`, the staging bytes and the slot until then |
| `ReadBack::read_with` | In place | A copy to the host | Holds; what it costs is counted (below) |
| Transfers on the token path | Free or cheap on shared memory | Each a copy over PCIe and often a synchronization | To count and cut: `Parted` lands logits on the host; the expert pass reads hidden rows for prediction and for packing a peer's request; `sched-single` reads a whole output before taking its last row; uploaded token ids are read back by the embedding's check. Pick tokens on the device, reuse a checked token snapshot, and move only the rows or picks needed |
| `keep_ready` (a residency hint) | Residency sets | Nothing (device memory is resident) | Holds as a no-op |
| `row_align`, `alloc_after`, `freeze`, `move_rows` ([rows in place](../design/backends.md#what-every-backend-provides)) | Views of one buffer, appended behind each other | First the same, views of one allocation; reserved address ranges with memory mapped in as they grow only if growth needs it | Should hold. A row's alignment stays apart from the driver's mapping granularity |
| Completions and waits | Host waits by a worker per queue; GPU-side events later | Submission gated on success first, as on Metal | Holds. A device-side wait only orders work: a ready flag can release a kernel after a failed transfer. Device waits come later, with a failure word, producers that progress on their own, and a device error that resolves every waiter |
| Expert slots that the GPU reads without a copy ([Expert streaming](../design/experts.md#expert-streaming)) | Disk reads land in GPU-visible memory | Host RAM is a separate place, between the device and the disk | Changes: see [Memory](#memory) |
| Memory budgets | The ready configuration divides a host's slot budget by the record size; `Placement` holds ranks, not budgets | A device budget and a host budget per host | Changes: budgets per memory, a shared memory counted once |
| Clock management (`awake`) | Keeps the GPU's clocks up | Unmeasured | Stays inside each backend |

Anything else that turns out to assume shared memory or Metal is recorded here as it is found.

## The crate

- **Bindings.** `cudarc`, on the driver API, with the driver and NVRTC loaded when the backend starts. Its CUDA binding version and
  dynamic-loading features are pinned, so the crate builds and passes clippy on any host, macOS included, without a CUDA toolkit, and
  the workspace's CI checks it on every change. `Backend::new()` fails when there is no driver or device. A job without a device shows
  GPU tests as skipped; a GPU job fails on any error starting the device or compiling a kernel.
- **Kernels.** CUDA C in `kernels/*.cu`, compiled by NVRTC for the device when the backend starts, and cached by source, compiler
  options, target architecture and compiler version. No fast math; contraction and rounding follow the CPU's choice where an operation
  is Portable or has a rounding contract (see [What is right](#what-is-right)). Fixtures record the NVRTC and driver versions and the GPU's compute capability. Ahead-of-time PTX
  is a later, measured option.
- **Buffers.** Device memory, zeroed when allocated (`alloc_unset` doesn't zero). The host never addresses it. Host reads and writes go
  through pinned staging buffers. `in_use` (also for buffers that recorded commands hold) and the access rules are Metal's (piece 1 of
  the [Metal backend](../design/backends.md)): a host write waits for no other user, and a host read for no writer.
- **Queues and batches.** A queue is a stream and a worker thread. A batch records commands (kernel, arguments, grid, which buffers it
  writes) and encodes nothing until it runs. The worker splits a batch at its waits and skips waiting on what has already succeeded,
  as on Metal; `atomically` takes back nested recordings. Completions come from `rheon_core::host`. A command that can reject values
  (an embedding of an unknown token) runs its check on the host before what follows, as on Metal.
- **Shared with Metal.** What a GPU queue does apart from encoding moves out of `rheon-backend-metal` into `rheon-queue`, and both
  backends use it: the worker that splits batches at their waits and checks, in-order resolution of batches, who may use which bytes
  of a memory, grants of those uses to a queue, and the cache of freed memories. Metal's encoding, buffers and kernels stay, and its
  outputs don't change.
- **Formats.** `Dense` in `f32` and `bf16`, then `quant-mlx`'s `Affine`, which the checkpoints already in use are stored in. Other
  formats come with their `quant-*` crates.
- **Notices.** Ported kernels keep their notices, checked per file, as on Metal.

## Memory

On a GPU with memory of its own there are three places for an expert: device memory, host memory and the disk.

- **A host cache first.** A cache of records in host memory behind the store's `Reader` gives hits from host memory while
  `ExpertStore<B>` still hands out device leases. It needs no change in core and no `dyn`. A tier type of its own
  (`Then<Resident, Then<Host, Ssd<…>>>`) only if measurement asks for it. Whether a hint should also bring an expert from the disk into
  host memory is a policy choice, measured.
- **Budgets.** Each host's memories and their sizes: device and host, or one shared memory counted once. The host cache and pinned
  staging are separate amounts. Placement and pool sizes read them; nothing assumes one or the other.
- **Reads from disk.** Today `rheon-experts-ssd` reads through the system's cache off macOS (`skip_cache` does nothing there). Linux's
  `O_DIRECT` needs the file offset, the length and the destination aligned to the file's requirements, and a shard's offsets, a
  slice's length and a short tail can each break that: read the aligned range around them, or fall back to buffered reads ([plan
  32](32-aligned-reads.md) builds this). Tests: a
  sliced expert and a short tail. Reads straight from storage to the GPU (GPUDirect Storage) are measured against staged reads on the
  same host, with the bytes physically read.
- **Copies.** Copies to the device can run on a stream of their own, beside the compute stream; a trace shows whether they overlap.

## Order

| | What | Done when |
| ---- | ---- | ---- |
| 1 | Device, buffers, queues, batches, completions; one expert filled from disk through pinned staging; a failure across two queues | The CPU backend's completion and lease tests, with a copy as the command; Metal's queue tests (a failed part against a wait that isn't resolved, a wait on what has succeeded, buffers that recorded commands hold, nested rollback); fills are synchronous at first: a slot read by a part held on the stream stays pinned with no other lease left; a failed and an abandoned fill fail their readers, which write nothing, and the same expert then loads with other bytes; parts whose commands fail to enqueue, panic, or have no event are waited for before their memory goes |
| 2 | The rest of `base`: dense products, embedding, addition, RMS norm, `Elementwise` | Within each operation's bounds; byte equality with the CPU where claimed |
| 3 | `Linear<Affine>` and `Embedding<Affine>` | Within the bounds, for both directions and both kinds of weights |
| 4 | `ffn` and `moe`, the router included | The same; split and fused routes agree bitwise |
| 5 | `attn` (shared key heads first: Llama, Qwen3.5; then latent) and `ssm` (gated delta, KDA) | Outputs and states within the bounds, for decoded and checked rows and prompt chunks |
| 6 | `kv-contiguous` with rows in place | Bytes don't change; the bytes moved per token, on average, don't grow with a conversation, counting growth, a branch and a check that keeps part of its rows |
| 7 | `residual`, then small made-up Llama, Qwen3.5 and GLM-5 | Logits and states against the public code's fixtures, within the bounds; host transfers per token counted |
| 8 | Experts from host memory and disk | Output and state bytes equal resident ones, with experts forced out of the device and out of host memory. Reads of the disk are counted: a device miss served from host memory reads nothing from disk, and the same request after the expert has left host memory reads it. If fills become uploads on a copy stream: with one upload held open and every lease dropped, the load stays pending and the slot can't be reused; an upload whose last copy fails, one cancelled with a copy in flight, and the same expert retried each resolve once, with the retry's bytes |
| 9 | A real model on one GPU | A named checkpoint and matched inputs: logits against the public code where it fits, warm decoding, time to the first token when cold, peak host and device memory, host transfers and synchronizations per token, time from a route to its demand reads |

Any change that [What it tests](#what-it-tests) asks of core is reviewed before it lands.

## Where it runs

- **CI.** GitHub's hosted GPU runners are Linux or Windows with one Tesla T4 (16 GB, compute capability 7.5), billed per minute (see
  GitHub's current pricing), and only offered to organizations on the Team or Enterprise Cloud plans. A T4 has no `bf16` tensor cores:
  kernels load and round `bf16` and compute in `f32`, which is enough for correctness but says nothing about speed. Otherwise, a
  self-hosted runner on a rented GPU, which in a public repository must only run trusted pushes, never pull requests from forks.
- **Speed.** A rented GPU of a stated public class, the same one for every run of a comparison, with its driver and versions recorded.
- **Development.** Anywhere: everything but the GPU tests builds and runs without a device.

## Device evidence

**Open.** At `8b0462a`, the CUDA backend has 141 source annotations saying `needs a CUDA device` and
one saying `needs two CUDA devices` (`memory_of_another_device_is_refused`). Recount from the test binaries
at the revision under test. Run the ignored tests explicitly on suitable hardware with
`cargo nextest run -p rheon-backend-cuda --all-features --run-ignored only`; on one GPU add
`-E 'not test(memory_of_another_device_is_refused)'`, as that test opens a second device.
Record the GPU class, driver, toolkit and compiler versions, features, revision, passes, skips and failures.
CPU substitutions and successful compilation leave the device result open.

After correctness and the real model in step 9, profile representative prompt, decode and checked-row shapes
from the run, including dense and routed products and attention. Record register use and spills, achieved
occupancy, memory transactions, divergence and tile choices. Check tensor-core instructions and asynchronous
copies where applicable. Distinguish unavailable counters and unused instructions from measured bottlenecks.
For each suspected limit, vary one choice, recheck [numerics](00-numbers-and-speed.md#real-checkpoints-over-long-contexts)
and time the uninstrumented workload. Report the effect on both the kernel and whole tokens.

## The comparison

The first goal is the contracts; speed comes after piece 9. Then: the same model and token ids on the same GPU, greedy, three
alternating runs each, as in [plan 24](24-qwen35.md#the-comparison). Opponents are engines that run that model on CUDA at their best
settings. A model that fits on the device is compared in `bf16` from the same safetensors files; a quantized comparison needs a format
that both engines read. The case that matters most for rheon is a model larger than device memory, with experts in host memory and on
disk, against what the other engines offer for that (their own offloading, if any).

## Not in this plan

Several GPUs on one host and a transport between them, tensor parallelism, FP8 and NVFP4, Windows, other vendors' GPUs.

## Open questions

- Which opponent and quantized format for the comparison, given that the checkpoints in use are MLX's affine format.
- Whether fills become uploads on a copy stream, and whether host memory becomes a tier type of its own: decided by measurement in
  pieces 1 and 8.
- A GitHub organization with hosted GPU runners, or a self-hosted runner.
