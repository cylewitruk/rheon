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

From revision `6a3bb61`, with GLM-5's latent attention moved onto its shared parts, the same way: what each step of those layers and
of the steps about GLM-5's own `topk` writes by parts, on the GPU and the CPU, in each profile (`latent_parts_*`, `tests/latent`):
its output and each sequence's latents, index keys, gates and pooled keys. They are also the bytes of the whole latent-attention op
that each backend had then, as tests since removed checked.
