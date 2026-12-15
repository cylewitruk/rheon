# qwen4

`qwen4-quantize`, the one program that quantizes: it writes a Qwen4 checkpoint's routed experts, the layer that guesses' too, in
MLX's affine format, as a folder of their own. It stays until `rheon migrate` quantizes; until then, use it to run Qwen4 with
4-bit experts.

## Where it fits

A workspace member that isn't published. It reads a checkpoint as its authors store it (`gate_up_proj` and `down_proj` stacked over
the experts) through `rheon-arch-qwen4`'s names and stacks, quantizes each expert's gate, up and down with the facade's `quant-mlx`
feature, and writes one file a feed, stacked as MLX names them (`{feed}.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}`).
Qwen4's family reads routed experts from a folder of their own, which `rheon` takes with `--experts DIR`
([the program](../../crates/rheon-cli/README.md)). [Composition](../../docs/design/composition.md#builder) owns how a family reads
its tensors.

## How it is used

```text
cargo run --release -p qwen4 --bin qwen4-quantize -- --model DIR --out DIR [--bits 4] [--group 64]
```

The output folder is written beside its place and then moved there; a folder that exists isn't replaced. It prints each feed and
the file it went to.

## State

Built. Tested on the CPU, in CI, by its unit tests on a made-up Qwen4 of four layers and one that guesses: each expert's gate and up
are quantized from the fused tensor's halves, and a missing tensor or a stack of another count of experts fails. On the real
checkpoint it wrote the 4-bit experts (groups of 64, `bf16` scales and biases, 18.6 GB) that Qwen4's
[records](../../crates/rheon-arch-qwen4/benchmarks/one-host-and-two.md) run. Quantizing in `rheon migrate`, for every family, is
[remaining work](../../docs/roadmap.md#remaining-work-by-area).

## To know

- It quantizes only the routed experts; the rest of the model stays as the checkpoint has it.
- Bits and group size are MLX's affine parameters (`AffineParams::new` refuses what it doesn't take).
