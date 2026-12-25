# rheon-backend-vulkan

A Linux backend for computing individual expert outputs. The routing rank combines them. Select a GPU
with `Backend::on` and use `Prepare` to configure optional grouped products or the i915 scheduling hint.
Both are off by default.

See [Vulkan expert serving](../../docs/design/backends.md#vulkan-expert-serving) for build tools, device
requirements, arithmetic and memory lifetime. The full device suite below requires an i915 Linux GPU with DMA-BUF export.

```sh
cargo nextest run -p rheon-backend-vulkan --run-ignored all -E 'not test(=time_calls)'
```
