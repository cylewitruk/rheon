# Survey a family

1. Pin the authors' public implementation. Read each in-scope model type and separately implemented options
   such as a draft layer. List other released types. Verify the fixture environment imports the files you read.
2. Pin each checkpoint revision. Read `config.json` before sizing the plan. Use the authors' defaults for
   missing keys. The safetensors index maps names to shards. Inspect representative shard headers for dtype,
   shape and offsets. Check integer buffers, fused experts, name differences, packing and split tables.
   Headers can be fetched separately from tensor data.
3. Probe the loader for each layout and override. For gaps, plan a small fixture in the checkpoint's own form
   and exercise the production loader first. Compare compressed weights on the same unpacked values.
4. Compute bytes per precision. Check what fits in the runtime `Topology` on one host, split or read from disk.
5. Identify other engines and versions that run the model for speed and sanity comparisons. Use the authors'
   code for correctness.

## Recommend a scope

Group the work by pieces already covered, settings of existing pieces and new capabilities. Identify the home
of each shared change and check it against three unlike families. When generalizing, plan a byte comparison on
the original family. Include the sizes, what fits and the proposed order.

Checkpoint-enabled model parts belong in scope. List optional execution capabilities separately, including what
they buy and how to verify them. Offer them as builder options off by default. Ask before moving from a survey to
a plan unless already authorized.

## Sequence an approved plan

Use the tracker for shared decisions and each step's issue for its design and proof. Order dependencies so each
step stands alone. Skip irrelevant stages.

1. Prove new CPU pieces and a small complete model per variant against the authors' code.
2. Exercise optional execution paths on and off, for earlier families too. Compare bytes where work only moves
   between devices with the same kernels, else each operation within its limit.
3. Measure device alternatives, then compare each backend with the CPU, and other cuts and batches on device, within the limits.
4. Verify disk-backed paths preserve bytes. Measure whether computation hides reads.
5. Run the real checkpoint on each agreed topology and compare greedy picks with the authors' code where it fits.
