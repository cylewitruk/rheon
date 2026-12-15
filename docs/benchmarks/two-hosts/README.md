# Benchmarks: two hosts

The engine split over two Apple silicon hosts linked by Thunderbolt, measured on GLM-5.3-Flash in 4 bits: one exchange alone, the split
with copies and without, and the trial program it replaced. What else was measured on GLM-5.3-Flash is
[indexed with its family](../../../crates/rheon-arch-glm5/benchmarks/README.md).

| Record | What was measured |
| ---- | ---- |
| [The trial's baseline, and each step against it](from-the-trial.md) | The trial program on two hosts and on one, then the engine at each step against it: ms a token, guesses right, rounds |
| [One exchange](an-exchange.md) | An 8 KiB request and a 36 KiB reply between the hosts, copied and from registered memory; then the lean exchange decoding |
| [The engine split over two hosts](split-over-two-hosts.md) | The split, copied, against the trial's control; then without copies against copied |
