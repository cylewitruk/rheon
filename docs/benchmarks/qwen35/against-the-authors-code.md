# A made-up Qwen3.5 against the authors' code

**What was measured.** How far a made-up Qwen3.5 with experts is from its authors' code (transformers 5.26's `qwen3_5_moe`), on the
CPU, in *Native*, `bf16`. No host and no revision were noted; it came with [#20](https://github.com/cylewitruk/rheon/pull/20), and
`rheon-arch-qwen35/tests/model.rs` holds it, over fixtures that `tests/fixtures/generate.py` makes.

The model is 64 wide: three layers of gated delta attention (2 key heads, 4 value heads) and one of attention (4 query heads, 2
key heads, 32 wide, 8 channels turning), 8 experts with 2 a row, stacked as MLX's converter stores them. The authors' delta rule
is their token-by-token one, as rheon's. The first `n` layers run with the last norm and the head; a logit's distance is relative
to the larger of its value and one.

| Layers | 1 | 2 | 3 | 4 |
| ---- | ---- | ---- | ---- | ---- |
| Largest distance | 0, bit for bit | 0.0039 | 0.0039 | 0.0078 |

The greedy picks are the same. A prompt in pieces of 5, 6 and then one at a time, and a branch, give the same bytes as the whole.

## As MLX's converter writes it

The same model in 4 bits in groups of 32, the routers' and shared experts' gates in 8 bits in groups of 64, norms as `bf16` `1 +
w`, read with its quantization block, against the authors' code with the same weights dequantized: the same greedy picks after
each layer, every row within 1/64 a layer but row 3 from the third layer on (within 1/8). There the authors' router ties its last
pick with the next expert exactly, the only tie in the fixture, and rheon, whose products use the stored weights unrounded, may
take the other.
