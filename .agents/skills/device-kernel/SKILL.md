---
name: device-kernel
description: Add or change a GPU kernel in a rheon backend (Metal, CUDA) for an op whose contract and CPU implementation exist - numerics under the arithmetic profile, launch and indexing rules, registering the source, feature gating, device tests and measuring alternative forms. Use when implementing an op on a GPU backend, porting a kernel between backends, optimizing a kernel, or debugging a device result that differs from the CPU.
---

# A device kernel

An op's contract is its trait in a `layers-*` crate. A device kernel implements that contract under the selected arithmetic profile.
The CPU backend is the byte reference for the Portable profile and an accuracy reference for the others: a kernel matches it byte for
byte where the contract says so, and within stated bounds elsewhere ([the design's numbers](../../../docs/design.md#numbers)). Read
[`AGENTS.md`](../../../AGENTS.md) first.

## 1. Before writing

- **The contract and the CPU implementation exist.** If the op has no trait or no CPU implementation yet, add those first
  ([new-capability](../new-capability/SKILL.md)), with fixtures against the authors' code
  ([reference-fixtures](../reference-fixtures/SKILL.md)).
- **Look for a kernel that already does most of it** in this backend or another (a norm with a function constant, an existing
  reduction), and extend it rather than add a near copy.
- **Decide what it promises,** per output: exact (gathers, integer work, selections made on identical scores with the same tie rule,
  anything the profile fixes), or within a stated bound (computed scores, weights, activations); and, on the device itself, which
  invariances hold byte for byte.
- **Measure forms before choosing** on the production shapes, decode's small launches included (one launch against several, fused
  against apart), with an independent checker ([bench-protocol](../bench-protocol/SKILL.md)); keep the winner, or one per shape
  where measurements cross.

## 2. Where it goes

| Backend | Kernel source | Registered in | Compiled |
| ---- | ---- | ---- | ---- |
| Metal | `crates/rheon-backend-metal/kernels/*.metal` | The kernel family's source in `src/kernels.rs` (`Family`) | At run time, safe math and precise functions |
| CUDA | `crates/rheon-backend-cuda/kernels/*.cu` | The `SOURCES` list in `src/kernels.rs` | At run time with NVRTC: no fast math, no fused multiply-add contraction, no flush to zero, precise division and square root |

The Rust side lives in the op family's module in `src/`. Each backend gates op families by cargo features (`base`, `attn`, `ffn`,
`moe`, `residual`, `ssm`, …); a new op belongs to its family's feature. Platform details stay in the backend; nothing in core or
`layers-*` names a device.

## 3. Numerics

- **Round where the profile rounds,** in its order; sums in the order it fixes. Don't let the compiler contract multiply-adds the
  profile doesn't fuse.
- **Functions:** a device's `exp`, `log` or `tanh` isn't the host's libm. Where bytes must match the CPU, use one implementation on
  both sides (a portable function the CPU and the kernel share), or prove the device function equal over the inputs that occur;
  otherwise state the bound.
- **Selections:** exact on identical scores with the same tie rule (for example, the lower index wins), with the order explicit, not
  a side effect of thread scheduling. Check the scores and weights that feed a selection against their own bounds.
- **NaN:** `max` and `min` may drop NaN; write comparisons so NaN behaves as the contract specifies. NaN payloads differ between GPUs:
  compare NaN as NaN, and define canonical output bits where bytes matter.
- **Subnormals:** preserve the behavior the contract specifies; a GPU may flush them, so test values in that range.
- **Overflow:** check intermediate arithmetic before narrowing or indexing; offsets that can pass 2³¹ or 2³² need 64 bits.

## 4. Launches

- **Independent of batch composition:** a row's result depends on its own inputs and sizes, never on how many rows share the launch
  or where it sits in the buffer.
- **Occupancy:** grid and threadgroup sizes for the production shapes; measure the small decode launches as they really are.
- **Memory:** threadgroup or shared memory sized from the shapes, with barriers wherever threads read what others wrote.
- **Synchronization:** avoid any the work doesn't need (host reads drop GPU clocks and serialize work), but keep the host landings the
  design requires, such as a route read on the host for demand reads or an exchange between hosts.
- **Buffers in flight:** a buffer an in-flight launch reads isn't written or freed until its completion; launches that share state
  are ordered, and bindings aren't shared between encodings in flight.

## 5. Tests

- **At the backend's callable entry points, against the CPU:** uneven sizes (not multiples of the threadgroup), dtypes, offsets and
  alignments that aren't multiples of the vector width, at and past every edge (budgets, blocks, windows), and the edge cases above
  (NaN, ±∞, ±0, ties, subnormals, empty inputs). Call the public entry points, not internal helpers, so their validation is tested
  too.
- **At the layer that owns the state, on the device, byte for byte:** a prompt whole and in pieces, sequences in one launch and apart,
  launches apart; and where the kernel touches sequence state, forks, rejected checks and a step that fails to publish.
- **Marked as device tests:** `#![cfg(target_os = "macos")]` for Metal, `#[ignore = "needs a CUDA device"]` for CUDA. Without the
  device, run each once with the CPU backend in its place to check the test itself, and say where each passed. A device test passes
  only where it ran; qualification needs the hardware it ships on.
- **Never beside timing runs:** device tests, and especially tests that break code on purpose, don't share a GPU with a benchmark.

## 6. Done

- Clippy with each backend feature alone and none; the backend builds on hosts without the device.
- Measured against the forms it replaced, the losers removed.
- Reviewed against [the review checklist](../port-model/references/review-checklist.md): numerics, overflow, gating, concurrency,
  wasted work.
