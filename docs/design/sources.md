# Sources

## Reference prototype

A Python + MLX prototype, no longer developed, is where capabilities were first tried. rheon uses it only for comparisons:
which capabilities are worth building, Replay outputs ([Numbers](numbers.md)) and performance baselines. It is never a
reference for correctness, and rheon reimplements each idea rather than porting its structure.

Measurements there that still motivate capabilities rheon hasn't built. They were taken on two Apple silicon hosts with
unequal memory over Thunderbolt RDMA, with a mixture-of-experts model whose routed experts (≈159.5 GiB) exceed both hosts'
memory. They rank work; rheon keeps a capability only if its effect is measured in rheon.

| Capability | Evidence from the prototype |
| ---- | ---- |
| Expert masks applied at load and routing | Keeping 144 of 288 experts per layer: 9.79 tok/s decode against 6.04 unmasked (eight sequences) |
| Lockstep batched decode | Eight sequences at 6.04 tok/s, against 312 ms a token for one; each sequence equal to its solo run |
| Attention data-parallel by sequence, one merged expert call per layer | −5.4% to −18% span at 8 to 16 sequences; unmerged calls were slower |
| Chunk-overlapped prefill: the next chunk's attention runs while the current chunk's experts are computed elsewhere | −12.7% prefill on a long prompt, exact |
| Durable checkpoints, resume and forks | Restore then continue equals uninterrupted decode bitwise; forks reuse a shared prefix's prefill |
| Cheaper expert calls | A decode expert call took ~2 ms per layer on each host for ~0.15 ms of weight traffic, in host bookkeeping, the host–GPU handshake and small kernels; in-place pool bookkeeping alone gave −2.5% decode |
| Two-batch pipelining | Slower so far: 3.77 against 4.46 tok/s batched, four sequences |

## Prior art and vendored code

When vendoring, keep the original copyright notices and license, and record where the code came from: version, commit and
directory.

| Source | License | Use |
| ---- | ---- | ---- |
| MLX 0.32.4 Metal kernel headers | MIT | Vendored, unmodified, in `crates/rheon-backend-metal/vendor/mlx`, with its `LICENSE`, its source commit in `README.md`, and `SHA256SUMS` checked by a test. Its license ships in every compiled shader. Patches for undefined behavior are applied when the headers load (`PATCHES` in `src/kernels.rs`) and change no answer |
| `jaccl-rs` 0.4.0-rc.1, and `librdma-rs` 0.2.0 beneath it | MIT OR Apache-2.0 | Dependencies of `rheon-transport-jaccl`: channels over Thunderbolt RDMA and the verbs bindings |
| `ironbark-experts`, `ironbark-engine` | MIT OR Apache-2.0 | Ideas only: strided expert records, whole-record uncached reads, slot states, atomic pins, in-flight dedup |
| `turbospark-streaming` | MIT | Ideas only: chunked reads over parked threads, per-process I/O accounting, locked slots, LFU with decay |
| `metrale-*` | MIT OR Apache-2.0 | Ideas only: crate split, expert LRU with priorities and epoch pins, speculative policies, Python golden generators |
| `mlx-native` | Unchecked | Ideas only: command scheduling. Check its license before taking code |
| libp2p | MIT | Ideas only: builder and transport composition |
| DFloat11 ([arXiv:2504.11651](https://arxiv.org/abs/2504.11651)) | Paper | Ideas only: lossless entropy coding of `bf16` exponents, decoded on the GPU |
| ZipNN ([arXiv:2411.05239](https://arxiv.org/abs/2411.05239)), NeuZip ([arXiv:2410.20650](https://arxiv.org/abs/2410.20650)) | Papers | Ideas only: floating-point exponents as a separate, low-entropy stream |
| PFOR, "Super-Scalar RAM-CPU Cache Compression" (Zukowski, Héman, Nes, Boncz; ICDE 2006) | Paper | Ideas only: patched frame of reference, a few bits a value with exceptions stored apart |
| QMoE ([arXiv:2310.16795](https://arxiv.org/abs/2310.16795)) | Paper | Ideas only: a compressed expert format decoded inside the GPU's kernels |
| LLM in a flash ([arXiv:2312.11514](https://arxiv.org/abs/2312.11514)) | Paper | Ideas only: weights streamed from flash, laid out so that each read is larger and contiguous |
| Mixtral offloading ([arXiv:2312.17238](https://arxiv.org/abs/2312.17238)) | Paper | Ideas only: a cache of experts with loads guessed ahead, for a model larger than the device |
