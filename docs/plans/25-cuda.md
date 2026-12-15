# A second GPU: CUDA

Metal and the CPU share their memory with the host. `rheon-backend-cuda` is there to show which of rheon's backend contracts hold on a
GPU with memory of its own, and then as a second place to measure rheon's speed.

**Built,** and never run on a GPU: the crate, every op family that GLM-5, Llama, Qwen3.5 and DeepSeek-V4.1 ask for, and their
made-up models ([backends](../design/backends.md#cuda-backend), [families](../design/families.md#what-families-need)). It shares
what a GPU queue does with Metal ([`rheon-queue`](../design/backends.md#gpu-queues-rheon-queue)), and a cache of expert records in
host memory (`Hosted`) sits behind the store's reader. Its tests have run only with the CPU in the device's place, which checks
the tests, not the kernels.

What follows is open, in order.

| | What | Done when |
| ---- | ---- | ---- |
| 1 | [The device tests](#device-evidence) run on a GPU | They pass there, or what fails is fixed and recorded |
| 2 | [What memory of its own changes](#what-memory-of-its-own-changes) | Each contract there held or changed, with its counts |
| 3 | [A real model on one GPU](#a-real-model) | A named checkpoint and matched inputs, below |
| 4 | [Profiles](#device-evidence) of that model | Each suspected limit varied alone |
| 5 | [The comparison](#the-comparison) | |

## What is right

- **Right:** the model's public code, as for every backend: fixed public-reference fixtures with bounds per operation
  ([Numbers](../design/numbers.md)). Agreement with the CPU alone doesn't show it, and equal tokens can hide different logits or
  recurrent state, so gates compare logits and state too.
- **Portable, where shown:** equality with the CPU's bytes is claimed per operation and device, only where tests show it. The
  kernels are compiled without contraction to fused multiply-adds, which doesn't settle `exp` and other functions, and some CPU
  paths fuse on purpose (the affine embedding uses `mul_add`): a Portable operation, or one with a rounding contract of its own,
  follows the CPU's choice. Native products may contract wherever they pass their accuracy and independence gates.
- **Independent:** a row's arithmetic doesn't depend on how many rows share a call, as on Metal. Tested for repeatability, prompt cuts,
  batching and experts evicted to host memory or disk, against resident output and state bytes.
- **No Replay.** No other engine's CUDA bytes are a goal.

## Device evidence

The device tests are ignored without a device: the crate's say `needs a CUDA device`, and one `needs two CUDA devices`
(`memory_of_another_device_is_refused`). Recount them from the test binaries at the revision under test. Run them explicitly on
suitable hardware with `cargo nextest run -p rheon-backend-cuda --all-features --run-ignored only`; on one GPU add
`-E 'not test(memory_of_another_device_is_refused)'`, as that test opens a second device. The tests of a family's model on CUDA
are in the families' crates: run them too, with
`cargo nextest run -p rheon-arch-glm5 -p rheon-arch-deepseek4 -p rheon-arch-llama -p rheon-arch-qwen35 --all-features --run-ignored only -E 'binary(devices) & test(/^cuda::/)'`.
Record the GPU class, driver, toolkit and compiler versions, compute capability, features, revision, passes, skips and failures.
CPU substitutions and successful compilation leave the device result open.

GLM-5's pooled keys moved onto CUDA's `PoolGated`, keeping their arithmetic: the bytes of the code before (`7467d47`) and after
(`2b21384`) are still to be compared on one device.

They cover what each piece promised before it was run: queues, batches, completions and leases, with a failure across two queues
and a load that fails or is abandoned; dense and affine products, embeddings and norms; experts and routers, split and fused;
attention and recurrent layers; rows in place, with the bytes a token moves counted; whole made-up models, Llama's and Qwen3.5's
logits against the public code's fixtures and GLM-5's against rheon's CPU; and experts from host memory and disk, with the
disk's reads counted. No test compares GLM-5's logits, or any model's states, with the public code's yet, and none holds a split
route against a fused one, bit for bit: each is compared with the CPU's, within bounds.

After correctness and a real model, profile representative prompt, decode and checked-row shapes
from the run, including dense and routed products and attention. Record register use and spills, achieved
occupancy, memory transactions, divergence and tile choices. Check tensor-core instructions and asynchronous
copies where applicable. Distinguish unavailable counters and unused instructions from measured bottlenecks.
For each suspected limit, vary one choice, recheck [numerics](00-numbers-and-speed.md#real-checkpoints-over-long-contexts)
and time the uninstrumented workload. Report the effect on both the kernel and whole tokens.

### Where it runs

- **CI.** GitHub's hosted GPU runners are Linux or Windows with one Tesla T4 (16 GB, compute capability 7.5), billed per minute (see
  GitHub's current pricing), and only offered to organizations on the Team or Enterprise Cloud plans. A T4 has no `bf16` tensor cores:
  kernels load and round `bf16` and compute in `f32`, which is enough for correctness but says nothing about speed. Otherwise, a
  self-hosted runner on a rented GPU, which in a public repository must only run trusted pushes, never pull requests from forks.
- **Speed.** A rented GPU of a stated public class, the same one for every run of a comparison, with its driver and versions recorded.
- **Development.** Anywhere: everything but the GPU tests builds and runs without a device.

## What memory of its own changes

Each contract that Metal meets in shared memory holds here on paper, by the tests above. What a device still has to show, or may
change, reviewed before core depends on it:

| Contract | On CUDA now | Open |
| ---- | ---- | ---- |
| `BufferWriter::write_with` | Fills a pinned host buffer, then copies, synchronously | The baseline. A copy on a stream of its own is an option, measured; a trace shows whether it overlaps the compute stream. `Slot::assign` makes the lease's completion before any read starts, and leases already hold it, so an upload must resolve that same signal once, after every copy of the fill has settled, keeping the `Fill`, the staging bytes and the slot until then |
| `ReadBack::read_with`, and transfers on the token path | Each a copy over PCIe, and often a synchronization. `traffic` counts them | To count per token, then cut. `Parted` lands logits on the host; the expert pass reads hidden rows for prediction and for packing a peer's request; uploaded token ids are read back by the embedding's check. Pick tokens on the device, reuse a checked token snapshot, and move only the rows or picks needed |
| Routes that stay on the device | None: no `MoeRouted`, no `PackedRoutes` | Kernels for both |
| Rows in place | Views of one allocation | Reserved address ranges with memory mapped in as they grow, only if growth needs it. A row's alignment stays apart from the driver's mapping granularity |
| Waits | On the host, as on Metal | Device waits come later, with a failure word, producers that progress on their own, and a device error that resolves every waiter |
| Memory budgets | The builder divides a host's slot budget by the record size; `Placement` holds ranks, not budgets | A device budget and a host budget per host, the host cache and pinned staging as separate amounts, a shared memory counted once. Placement and pool sizes read them; nothing assumes one or the other |
| Clock management (`awake`) | None | Unmeasured. It stays inside each backend |

Anything else that turns out to assume shared memory or Metal is recorded here as it is found.

**Experts in three places:** device memory, host memory and the disk.

- **The host cache through the builder.** Only tests put `Hosted` behind a store; the builder's reader has no setting for it.
- **A tier type of its own** (`Then<Resident, Then<Host, Ssd<…>>>`) only if measurement asks for it. Whether a hint should also
  bring an expert from the disk into host memory is a policy choice, measured.
- **Reads past the system's cache on Linux** are built ([aligned reads](../design/experts.md#expert-streaming)) and off until a
  Linux host measures them ([#127](https://github.com/cylewitruk/rheon/issues/127)). Reads straight from storage to the GPU (GPUDirect Storage) are measured against staged reads on the
  same host, with the bytes physically read.

**If fills become uploads on a copy stream,** tests: with one upload held open and every lease dropped, the load stays pending and
the slot can't be reused; an upload whose last copy fails, one cancelled with a copy in flight, and the same expert retried each
resolve once, with the retry's bytes.

**Kernels.**

- NVRTC compiles every source when a backend opens, and nothing keeps the result. A cache by source, compiler options, target
  architecture and compiler version; ahead-of-time PTX is a later, measured option.
- Qwen4 doesn't compile on CUDA: it lacks the gated streams, the index by mean keys, the gate per stream, the short convolution
  and routes on the device.
- DeepSeek-V4.1's model asks for an arithmetic that CUDA's attention refuses, so it compiles and would fail when run
  ([#122](https://github.com/cylewitruk/rheon/issues/122)).

## A real model

A named checkpoint on one GPU, matched inputs: logits against the public code where it fits, warm decoding, time to the first
token when cold, peak host and device memory, host transfers and synchronizations per token, and the time from a route to its
demand reads. The builder prepares CUDA's backend; the program doesn't offer it until its backends are listed once
([crates](../design/crates.md#crate-layout)).

## The comparison

The first goal is the contracts; speed comes after a real model has run. Then: the same model and token ids on the same GPU,
greedy, three alternating runs each, by the [measuring skill](../../.agents/skills/bench-protocol/SKILL.md). Opponents are engines that run
that model on CUDA at their best settings. A model that fits on the device is compared in `bf16` from the same safetensors files;
a quantized comparison needs a format that both engines read. The case that matters most for rheon is a model larger than device
memory, with experts in host memory and on disk, against what the other engines offer for that (their own offloading, if any).

## Not in this plan

Several GPUs on one host and a transport between them, tensor parallelism, NVFP4 (FP8 and FP4 in blocks are built, for
DeepSeek-V4.1), Windows, other vendors' GPUs.

## Open questions

- Which opponent and quantized format for the comparison, given that the checkpoints in use are MLX's affine format.
- Whether fills become uploads on a copy stream, and whether host memory becomes a tier type of its own: decided by measurement.
- A GitHub organization with hosted GPU runners, or a self-hosted runner.
