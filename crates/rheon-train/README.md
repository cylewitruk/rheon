# rheon-train

Training updates: what an update learns from (`Objective`), how it steps each trained record (`Optimizer`), and the `Trainer` that
runs a model's forwards and backwards for them, with runs saved to a folder and gone on from. Use it to train LoRA terms on a model
whose family implements a backward.

## Where it fits

A `Trainer` holds a backend and a queue, a model and its config, the keys that train (`rheon_core::ParamKey`), an objective and an
optimizer. Its model must implement `rheon_core::capability::Trains` (`rheon-decoder`'s `Decoder` does, for the blocks it has a
backward of), and its backend the op families `AddGradient`, `CopyRows` and, for `Adam`, `AdamStep` (`rheon-layers`' `base`
module). A `Run` is a folder of one run of one base model, whose versions become current all at once.

`Trainer::chunks` runs each sequence in chunks of at most so many rows; by default it is one chunk.

It depends on `rheon-core`, `rheon-layers` and `rheon-weights-safetensors`, and is depended on directly: the facade has no feature
for it. [Training](../../docs/design/training.md#the-trainer) owns the subject: the trainer, saved runs and model identity.

## How it is used

As `rheon-arch-llama`'s tests train LoRA on a made-up Llama on the CPU:

```rust,ignore
use std::sync::Arc;

use rheon_backend_cpu::Backend;
use rheon_core::Backend as _;
use rheon_layers::base::Version;
use rheon_train::{Adam, CheckpointError, CrossEntropy, Run, Trainer};

let backend = Arc::new(Backend::new());
let queue = backend.new_queue()?;
let mut trainer = Trainer::new((backend, queue), (model, config), keys, (CrossEntropy, Adam::default()));
let loss = trainer.update(&examples)?; // None: nothing to learn, nothing changed

let version = Version { name: "plain_f32".into(), revision: "fixture".into() };
let mut run = Run::create(&path, "lora", &version)?;
trainer.save(&mut run, "where the data was")?;
drop(run); // A run has one writer: it is opened again only once let go of.
// Later, a trainer of the same base, keys and optimizer:
let place = trainer.go_on(&Run::open(&path, &version)?)?;
Ok::<_, CheckpointError>(place)
```

The rest is in [the crate's documentation](src/lib.rs).

## State

Built: cross-entropy over masked rows, Adam as `torch.optim.Adam` steps (its single-tensor path, no weight decay), sequences whole
or in chunks, steps in segments of a part's work, partials added in data order, updates that
publish all or nothing, and runs that save and go on.

On the CPU, tests cover a run's folder (what a failed or stopped save leaves, what reading refuses),
the order of sums and what a backward lends; `rheon-arch-llama`'s train LoRA on its made-up Llama. Its gradients are within 10⁻⁵ of
the authors' code differentiated by `torch`, one Adam update within 10⁻⁶ of `torch.optim.Adam`'s, and a run that stops and goes on
is bitwise one that never stopped ([measured](../../docs/benchmarks/training/a-llama-update.md); all records in
[training](../../docs/benchmarks/training/README.md)). The [device fixture](../rheon-arch-llama/tests/train/device.rs)
checks a chunked update and resume on Metal, [CUDA and Intel Arc](../../docs/status.md#gpu-correctness)
and [software Vulkan](../rheon-backend-vulkan/README.md#check-inference-and-training).

Open, in [backward passes](https://github.com/cylewitruk/rheon/issues/322): [experts](https://github.com/cylewitruk/rheon/issues/324)
first; [layers run again and spilled values](https://github.com/cylewitruk/rheon/issues/323); recurrent states between chunks, with
[the first such layer](https://github.com/cylewitruk/rheon/issues/327); and the checks that what is built left, each in its step. No real
checkpoint has been trained.

## To know

- Only the keys given train; base weights are never written. Each update gives the model a new identity within the process.
- An update with no row that counts is skipped and changes nothing; a failure leaves the model, the optimizer's state and the count
  as they were.
- `Trainer::go_on` checks the run's version whole first, and refuses another base, optimizer, settings, keys or terms.
- A `Run` is open to one writer, and older versions stay: removing them is the caller's.
