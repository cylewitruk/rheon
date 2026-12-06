# rheon
A fast, modular LLM inference engine in Rust. Compose only what you need: backends, models, weight formats, storage, parallelism and scheduling. Both for models that fit in memory and those which don't, on one machine or distributed.

## Status

Early development: not ready to use. Apple silicon is the first target. What exists so far is a CPU backend that runs two model families whole, most layers of one of them on Metal, and loading experts on demand, tested with small made-up models. No real model has been run yet.

| Read | For |
| ---- | ---- |
| [Status](docs/status.md) | What is done, in progress, waiting and dropped |
| [Roadmap](docs/roadmap.md) | What comes next |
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
