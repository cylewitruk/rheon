# Recorded bytes

Picks, and their log probabilities, of the ready-made engines on made-up folders (`tests/ready.rs`), which every way of putting those
engines together must keep. They were recorded, with `RHEON_RECORD=1`, from revision `2b21384` on an Apple silicon host's GPU, with
the pinned toolchain (Rust 1.100.1), before the engines moved onto the builder.

They hold only on the kind of GPU they were recorded on, named in `gpu.txt`; elsewhere they are left unchecked.

Beside them, the made-up model's logits on Metal and the CPU, in each kind and profile (`glm5_*_{metal,cpu}`), which
`tests/devices.rs` holds its runs to. They were recorded from revision `7467d47` the same way, on the GPU and the CPU, before the
indexes moved onto the shared pieces. The CPU's bytes hold anywhere.

From revision `0b6ad64`, before the model moved onto the shared decoder, the same way: with its layer that guesses on, the made-up
model's logits and guesses over a prompt in two chunks, checks that keep part and all of their rows, and decoded tokens
(`glm5_guesses_*_{metal,cpu}`); and the ready-made engine's picks over a prompt read in steps of 20 tokens, in each profile: a greedy run, each
pick followed by the guess it checked, the device picking and the host deciding; then one with log probabilities, which checks no
guesses (`glm5_guessing_*_metal`).

From revision `7d37b36`, before the decoder chose arithmetic by a step's shape, the same way: four-bit weights in a replay with
`bf16` activations and product limits, the logits over chunks of 16, 17 and 21 rows, a check and decoded tokens, which keep a
decode step's weights, round the routed experts' and round some products' while storing others' (`glm5_limits_*`); and, with the
layer that guesses on, over a 21-row chunk and a check, which reads the join's rounded product (`glm5_limits_guesses_*`).

From revision `cbca65f`, with the captures' instrumentation added and before the CPU's *Native* sum of a block's heads started from
`+0`, the same way: what the whole latent-attention op computes on its way, on the GPU and the CPU, in each profile
(`latent_captures_*`, `tests/captures.rs`), before GLM-5's sparse attention moves into shared ops. Each part's inputs and outputs, at
the rows, heads and widths where the parts' arithmetic changes, and over GLM-5's own schedule of a replay. That sum started from `-0`
then; the test takes each recorded score of `-0` as `+0`.

From revision `6a3bb61`, with GLM-5's latent attention moved onto its shared parts, the same way: what each step of those layers and
of the steps about GLM-5's own `topk` writes by parts, on the GPU and the CPU, in each profile (`latent_parts_*`, `tests/latent.rs`):
its output and each sequence's latents, index keys, gates and pooled keys. Where they share a name with `latent_captures_*`, the
bytes are the same; the others are the whole op's too, as `tests/captures.rs` checked then.
