# Pruning and training

Built of this ([plan 35](../plans/35-backward.md#where-it-stands)): backward plans derived from forward ones; on the CPU, the
backward operations and parts that LoRA on a Llama needs (products, norms, feed-forward layers, rotations, attention's reads, plain
residuals, the head's statistics); LoRA terms beside products on the CPU and Metal, and on CUDA with the CPU in the device's place;
and a trainer (`rheon-train`) for LoRA on a made-up Llama on the CPU. The rest isn't built, the backward of routed experts, recurrent
layers and other residuals, pruned models and direct training among it: these are the constraints the rest of the design must leave
room for.

## Pruned models

- **Layers may have different numbers of experts.** A mask hides experts; a pruned checkpoint leaves them out. `Glm5::load`
  refuses a layer whose expert count isn't the config's (`check_experts` in `rheon-arch-glm5`); that check must give way to a
  count per layer.
- **An expert has an id and an index.** The id is the one it had before pruning; the index is where the checkpoint keeps it.
  Routes, leases, placement and combine order (`CombineOrder::ExpertId`) use ids. The catalog maps ids to indices, and the
  router maps its rows to ids before it chooses, since ties go to the lower id. Without a map, the two are the same.
- **Product limits** use the number of experts the reference stacked, which a mask may keep. A compact checkpoint records it
  per layer, and GLM-5's `Choices` must read it there instead of from the config.
- **Choosing what to prune** reads scores and output sizes from a calibration run through an observer that changes no output.

## What can be trained

| Mode | What changes |
| ---- | ---- |
| Adapters, one layer at a time | Adapters; each layer learns to match a target alone |
| Adapters, the whole model | Adapters; gradients walk back through all layers |
| Direct | Base weights, in either way |

- **Adapters** stay apart from base weights, in memory and on disk. A product takes an optional one beside its matrix, as it
  takes its `WeightArithmetic`; the family's contract says where its term is added and rounded. Without adapters, outputs equal
  the plain engine's bit for bit.
- **Backward passes are optional,** like exact forms: a backend without them still runs the model, and an update that runs
  backwards on it doesn't compile (`Trains<B>`); an update from forwards only needs none. Each family has its own backward,
  written by hand; each planned stage declares its backward, and the backward plan is derived from those declarations ([plan
  35](../plans/35-backward.md#the-backward-plan) has the rules: its seeds, its sums' order, passes' fragments). Input gradients of
  `Y = X·Wᵀ` are `dX = dY·W` with the forward pass's effective weights (`LinearBack`, in `f32`). Parameter gradients (`dW =
  dYᵀ·X`, summed over every use, also inside fused expert calls) are `LinearGrad`'s.
- **Trainable parameters live in parameter stores,** leased for reading and for adding gradients, never in the base checkpoint's
  files. An expert's adapter lives with the expert, on the rank that owns it, so no parameter gradient is summed across hosts;
  activation gradients are, on the routing rank, in the order one rank sums them. An update is current only once every owner has
  stepped its records.
- **A layer can run alone.** A plan must cover one layer or a range, not only the whole model from the embedding. A layer run
  alone is given, and owns until it ends, its residual streams, position, starting cache or recurrent state, and the chunk's
  weight choices and, for a replay, its picks. Values kept in `Bindings` aren't enough: they can be replaced and hold no state.
- **Replayed picks aren't constants.** Their weights depend on the router's input, so the gradient of pick `i`'s weight,
  `dot(dY, output_i)`, flows on through the router even when the router isn't trained. The experts' backward makes it, beside each
  pick's input gradient.
- **Expert leases are taken again for the backward pass;** its picks are known, so its reads can be planned. A step can keep
  values and commit nothing to its sequence.
- **Across ranks,** the owning peer gets the rows, their unweighted output gradients and the picks' weights, and returns each
  pick's input gradient and weight gradient ([plan 35](../plans/35-backward.md#experts-from-disk-on-several-hosts)). Today's expert
  exchange (`Block::Exchange`) carries rows forward only.

## Model identity

State and caches depend on the model that made them. Today that is checked by `Arc::ptr_eq` on the model's config or states
(for example GLM-5's `State::belongs_to`), so only within one process, and an `ExpertKey` is a layer and an expert number.

- Each version of a model needs an identity that lasts, covering its architecture, config and choices, weights, expert map,
  mask, adapters, hooks that change answers (in order) and product limits.
- Saved state of another identity is refused, and expert stores keep identities apart. Copies such as repacked records name
  the identity they were made from, and are rebuilt when it doesn't match.
- A version never changes; a training update makes a new one. A forward pass, its recomputation and its backward pass hold one
  version. A trainer's working file isn't a version: what it changes in place is private to an update until the update publishes it.

## Writing base weights

- Base weights are read-only unless the user asks for direct training. Direct training saves a new checkpoint, into a
  directory the save creates; it fails if the directory exists, so it can't land on the source.
- Replacing the original is a separate, explicit builder call (`.enable_base_weight_modification()`). No default, config file
  or environment variable turns it on, and only the types it returns have a method that replaces a checkpoint.
- **A checkpoint becomes current all at once.** One manifest names its weight files, config and expert map, by name, size and
  checksum. All files are written under new names and synced, then their directory; the new manifest is then renamed over the old
  one on the same filesystem, and the directory synced again. Until the rename the old version is current, after it the new one.
- **A reader takes one version,** when it opens the manifest. Old files stay until no reader can still be opening them; mapped
  files stay valid, as files are replaced and never edited.
- **An unfinished save is never loadable.** Today's reader (`rheon-weights-safetensors`'s `Checkpoint`) takes every
  `*.safetensors` in a directory without an index, so a new version's files go where that search doesn't look. A first save is
  written into a staging folder beside its destination, synced, and renamed into place, then the parent directory is synced, as
  contiguous copies already are (their staging, lock and rename move down to `rheon-weights-safetensors` for it); a reader never
  looks in a staging folder, so a crash leaves no checkpoint or a whole one.

## Checks

- Gradients against numerical ones, in `f32` on the CPU, including the gradient that flows through the router. An adapter
  `B·A` with `B` zero leaves outputs unchanged and gives `B` a nonzero gradient.
- A pruned checkpoint, renumbered or not, equals the full one under the same mask, including a tie whose order renumbering
  would change.
- A layer run alone from saved inputs equals its part of the full run, also after its experts were evicted.
- A first save that stops early leaves no checkpoint or a whole one; a replacement that stops early leaves the old or the new
  one, also where the source had no index; a reader that opened the old manifest before a replacement gets the old one.
- Without `.enable_base_weight_modification()`, replacing a checkpoint doesn't compile, and saving to the source under another
  name fails and changes nothing.
