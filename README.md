# rheon
A fast, modular LLM inference engine in Rust. Compose only what you need: backends, models, weight formats, storage, parallelism and scheduling. Both for models that fit in memory and those which don't, on one machine or distributed.

## Status

Early development: not ready to use. Apple silicon is the first target. Five model families run whole on small made-up models: all five on the CPU backend, four on Metal and four on CUDA, whose kernels haven't run on a GPU yet. Two real checkpoints run on Metal, GLM-5.3-Flash and Qwen4-35B-A3B, on one host or two, with experts read from disk on demand. A third, DeepSeek-V4.1-Flash-1017, decodes by token ids on one host, not yet through the `rheon` program.

| Read | For |
| ---- | ---- |
| [Status](docs/status.md) | What runs, the latest numbers, what is in progress and what waits |
| [Roadmap](docs/roadmap.md) | What comes next |
| [Benchmarks](docs/benchmarks/README.md) | What was measured, by subject |
| [Numbers and speed](docs/plans/00-numbers-and-speed.md) | What rheon promises, and how it is checked |
| [Design](docs/design/overview.md) | How it is built |
| [Model families](docs/design/families.md) | What different models need, and what is there |

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
