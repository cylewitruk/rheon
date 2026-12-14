# One checkpoint across ranks and copies

**Recorded, not scheduled:** a protection for after a first release.

**The bar until then.** Two copies of a file with the same length and the same first and last kilobyte are taken to be the
same file. Today's check is already near that: for each shard that both sides name, it compares the length and a hash of the
header. What follows goes past that bar, and is recorded only.

Two ranks with disjoint experts need a way to show that they loaded parts of the same checkpoint.
So do two disks that can supply different pieces of one expert. This is the weights part of
[model identity](../design/training.md#model-identity).

## What is checked today

At `8b0462a`, the [handshake](../design/cluster.md#expert-parallelism) compares configuration and shared settings.
For [composed sources](../design/experts.md#contiguous-copies), `contiguous::agree` checks the length and header hash
of each shard named by both origins, and its file hash if both have one. Disjoint origins pass. Even with checksums,
opening a copy and verifying its payload are separate operations. Keep
`a_payload_changed_in_place_passes_open_and_fails_verify` as the control; it runs with checksums off, so the same change
with them on is its other half.

## From a whole checkpoint to a subset

1. Make a versioned manifest once from the complete source. Define a canonical encoding with test vectors for
   ordering, lengths and byte order. Hash a sorted inventory of logical tensor names, types, shapes and content
   digests, including shared weights and any separate expert source. Resolve stacks into their logical
   tensors before hashing. Where a separate expert folder replaces a checkpoint's own experts, hash what is
   in effect after that choice, and reject duplicates it leaves. Paths, shard boundaries and which rank
   holds a tensor cannot change the root digest.
2. Carry the full inventory through migration, subsets and copies of copies. Recompute its root and bind each
   local record to its entries. Keep local layout, codec and encoded checksums separate. Verify lossless
   conversions against the original tensor bits, including the scale and bias pairs of paletted weights.
   A conversion that changes weights gets a new identity. A subset alone cannot
   establish the root by hashing the files it happens to have.
3. Exchange the root alongside the existing agreement before accepting peer descriptions. Check each local
   source against it and check coverage once placement is known. Report the first conflict with its rank,
   source and tensor where known. Keep settings, masks and arithmetic checks separate.

## When the bytes count as verified

Nothing here verifies on the load or serve path by default: verified loading is asked for, until a comparison on
sustained decode and demand tails says otherwise. Compare structural checks alone, full verification at build, and
checking each record before first publication. Check other weights
before first use in either case. Count startup reads, time to first token, memory and first misses. Keep
mapped files immutable for the mapping's lifetime. For mutable sources use owned reads and verify each fill
before publication. Count the cost of staging or hashing before device uploads.

A digest copied from a manifest alone proves no local read. A record assembled from several sources can
verify that record, but cannot certify any one source's full copy. Track verification by source and record
for [failover](43-mirror-failover.md). Test a bad mirror whose corrupt range was supplied by a good source.
Agreement proves consistency across ranks. To check a specific checkpoint, compare with an independently
supplied expected root.

Specify the compatibility path for older folders and optional checksums before changing defaults. Keep structural
checks available and label their result. Show how to generate missing evidence from the original checkpoint.

## Checks

- Accept one revision split across uneven emulated ranks, re-sharded mirrors, stacked tensors, plain and losslessly
  encoded layouts, and remigration. Check a dense model, a routed model with a separate expert folder and a model
  with shared tensors. Compare the loaded values and qualified outputs with the single source.
- Mix revisions with identical settings, both with overlapping shards and with none in common. Change a payload
  without changing its size or header, substitute a record under the right root, omit a tensor and change a
  non-expert weight. Each must fail the corresponding verified check before affected weights are used.
- Exercise missing, partial and old manifests, and a change between open and verification. Record what each
  mode detects, when it detects it and which assumptions remain.
