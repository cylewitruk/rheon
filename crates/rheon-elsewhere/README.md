# rheon-elsewhere

Parts of a model on another device of its host, and what crosses to it and back. Use it to run a model's attention beside the GPU that
runs the rest, or to have a piece of one's own do some of its work on another device.

## Where it fits

Above [`rheon-decoder`](../rheon-decoder/README.md), whose specs hold what it describes, and [`rheon-devices`](../rheon-devices/README.md),
which has the devices open. The facade re-exports it as `rheon::elsewhere`.
[Cluster](../../docs/design/cluster.md#a-part-of-the-model-on-another-device) owns the subject.

| Type | What it is |
| ---- | ---- |
| `Elsewhere<D, M>` | A `TokenMixer` that has mixer `M` run on the device that `D` drives, with its weights and states there |
| `OnDevice`, made by `.on(&device)` | Its description: the device, and the mixer's own description |
| `Crossing<B, C>` | The way from one device to another and back: what a piece that sends something else is written over |
| `StateElsewhere<C, S>` | A state that another device keeps |
| `Carry` | How bytes cross: `ThroughHost`, or one's own |

## How it is used

```rust
use rheon_backend_cpu::Backend;
use rheon_core::Result;
use rheon_decoder::spec::{Composed, Describe, Named, Spec};
use rheon_devices::Opens;
use rheon_elsewhere::{Beside, Elsewhere};
use rheon_mixers::{Attention, Either, Or};
use rheon_topology::{Device, InMemory};

type Description = <Attention as Describe>::Description;

/// Attention on `cores` in every layer after the first.
fn spec<D: Opens<Backend = Backend>>(
    attention: &Description,
    cores: &Device<D, InMemory>,
) -> Spec<Composed<Either<Attention, Elsewhere<D, Attention>>>> {
    let mut layers = 0..;
    Spec::new(64).layers(12, |layer| {
        let mixer = match layers.next() {
            Some(0) => Or::First(attention.clone()),
            _ => Or::Second(attention.clone().on(cores)),
        };
        layer.token_mixer(mixer, "self_attn").after("input_layernorm");
    })
}
```

Built with `rheon::Engine::composed(spec).on(&gpu)`, the engine opens `cores` too.

## State

- **Built:** any `TokenMixer` whole on another device; a crossing that other pieces may use, whose batch goes on beside it.
- **Tested** with the CPU as both devices, against the same model on one: in all layers and in some, attention and gated delta attention, with
  n-grams, a layer that guesses, checks that keep a part, and one device within another (`rheon`'s `tests/composed/elsewhere.rs`); failures there, as
  a step is recorded and as it runs; the crossing alone (`tests/crossing.rs`). On Metal with the CPU beside it, and the other way round, the
  rows are those of the device that runs the part. On CUDA it only compiles.
- **Measured:** [rows from a GPU to its host's cores and back](../../docs/benchmarks/backends/crossings.md).
- **Open:** [the other parts of a layer](https://github.com/cylewitruk/rheon/issues/556);
  [memory that both devices work in](https://github.com/cylewitruk/rheon/issues/7), which needn't be copied.

## To know

- Whether it pays is the user's to find: each step's rows cross twice, through the host's memory.
- A mixer there takes no terms and has no backward.
