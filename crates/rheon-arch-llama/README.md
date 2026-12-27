# rheon-arch-llama

Llama for rheon, as in its authors' public code: a dense decoder of attention over all earlier rows and a gated feed-forward
layer. Its settings as a checkpoint's `config.json` has them, its spec of them (`spec`: the model described in code, under the
names its checkpoints give its tensors), which `rheon-decoder` builds into a `Decoder`, and its family and model for the builder. The
smallest family: use it to run a Llama from a folder by raw text or ids, or as the model that training is checked on.

## Where it fits

- **For the builder** (`family`, on Unix): `Llama`, dense, of any size. It implements the facade's
  [`rheon::family`](../rheon/src/builder/family.rs) `Family` and `Model`, `Specced` in place of a loader, and `HasTokenizer`; it has
  no chat format and no preset. Its loading is the builder's for a dense spec: its spec of the folder's config, which it then runs
  with, the model the same spec composed in code (`Engine::composed`) gives, but ending at its config's end tokens, where the family's
  takes the folder's.
- **Depends on** [`rheon`](../rheon) for its adapter, `rheon-core`, `rheon-layers`, `rheon-mixers` and `rheon-decoder`; on no
  backend. **Used by** [`rheon-cli`](../rheon-cli) (`--family llama`). Its tests drive [`rheon-train`](../rheon-train), and run
  its made-up models on Metal and CUDA (`tests/devices.rs`).

[Composition](../../docs/design/composition.md#builder) owns the builder and [Training](../../docs/design/training.md) the
trainer; the rest is in [the crate's documentation](src/lib.rs).

| Reads | How |
| ---- | ---- |
| Releases | A `config.json` tagged `llama`. Settings are read as the authors' code reads them; rows that don't read every row before them (a sliding window, chunks) and layers that share keys are refused |
| Formats | Any the builder has: unquantized, MLX's `Affine` and escaped copies are tested, and `rheon` offers unquantized and affine. Tensors under `model.` and `lm_head`; a tied head reads the embedding; a folder of experts is refused |
| Chat format | None: a tokenizer only, so raw text (`with_tokenizer`, `rheon run --raw`) or ids |

## How it is used

From `tests/builder.rs`:

```rust,ignore
use rheon::{Dense, Engine, cluster::Host, cpu::Cpu, family::Tensors, safetensors::Checkpoint};
use rheon_arch_llama::family::Llama;

let tensors = Checkpoint::read(&dir)?;
let cores = Host::local("desk").device("cores").driven_by(Cpu).host_memory();
let mut built = Engine::for_model::<Llama>()
    .with_tensors(Tensors::new(&dir, tensors).stored_as::<Dense>())
    .on(&cores)
    .build()?;
```

From a folder: `rheon run --model DIR --prompt prompt.txt --raw`, or `--input-tokens ids.tok` ([`rheon-cli`](../rheon-cli)).

## State

- **Made-up Llamas:** on the CPU, every stage against the authors' code, plain and with biases, in `f32` and `bf16`; through the
  builder, the bytes of the engine made by hand, and its spec composed in code the same tokens, a quantized folder what its plain values say, and an escaped one the plain one's
  bytes. On Metal (Apple silicon) and CUDA, whole runs against the authors' code, and rows however a prompt is cut and beside
  others (`tests/devices.rs`); the builder's and `rheon`'s path on them is built and compiled (`tests/backends.rs`). CUDA's tests wait
  for a GPU, as CUDA's kernels have run on none. The engine's suites run over a made-up Llama on the CPU (`tests/engine.rs`): the
  scheduler's, which scores every row of a chunk, and a backward of each trained stage.
- **Training:** LoRA on a made-up Llama on the CPU, its gradients against the authors' code differentiated by `torch` and against
  numerical ones, and an Adam update against `torch.optim.Adam`'s (`tests/train.rs`). The [device test](tests/train/device.rs)
  checks a chunked LoRA update and exact resume on Metal and [software Vulkan](../rheon-backend-vulkan/README.md#check-inference-and-training).
  CUDA and Vulkan await hardware qualification.
- **No real checkpoint has run.**

## Capture logits

For a dense checkpoint, set `LLAMA_CHECKPOINT` to its absolute folder path. Give each step's token ids as a JSON array. A single
id runs decode, several run a prompt chunk. Use the same steps for both captures, from the workspace root:

```bash
export LLAMA_STEPS='[[1,7,3],[2],[8]]'
for backend in cpu cuda; do
    LLAMA_CAPTURE="$PWD/$backend.safetensors" cargo nextest run --release -p rheon-arch-llama --test suite \
        --run-ignored only -E "test(=devices::capture::$backend)"
done
```

Each new file holds `steps.N.tokens` (`u32`) and `steps.N.logits` (`f32`, one vocabulary per input id). The test
reads the checkpoint into host memory and builds the spec directly. It records outputs for comparison with the authors'
code. A successful capture alone says nothing about numerical agreement.

## Measured

It has no records of its own. Its LoRA update and stacked terms are measured under training:
[a LoRA update](../../docs/benchmarks/training/a-llama-update.md) and
[stacked terms](../../docs/benchmarks/training/stacked-terms.md).

## To know

- **On Unix other than macOS,** `rheon run` runs a dense family alone on the CPU, so Llama runs there; on macOS, on Metal.
- **No preset:** each part's defaults are its settings, so a run needs none.
- **`tests/stacked_measure.rs` and `tests/stacked_heap.rs` are measurements,** ignored by default; each says how to run it.
