# rheon-backend-vulkan

A Linux backend for forward inference and expert serving. The routing rank combines expert outputs. Select a GPU
with its driver, `Vulkan::ordinal`, whose `with_min_picks_per_tile` and `with_i915_wait` turn on optional grouped products and the
i915 scheduling hint. Both are off by default.

See [Vulkan expert serving](../../docs/design/backends.md#vulkan-expert-serving) for build tools, device
requirements, arithmetic and memory lifetime. The full device suite below requires an i915 Linux GPU with DMA-BUF export.

```sh
cargo nextest run -p rheon-backend-vulkan --run-ignored all -E 'not test(=time_calls)'
```

## Open for inference

`Backend::inference(index)` checks every forward pipeline before loading weights.
In the builder, select `Vulkan::ordinal(index).inference()` for the same check.
