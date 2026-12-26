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

From revision `f261fc4`, before the model's hyper-connections and feeds were loaded by their descriptions, the same way: the made-up
model's logits, as in `glm5_*_{metal,cpu}`, in a third kind, 4-bit but for its dense layer's up, stored as it is, so that that
layer's gate and up are laid out apart and its shared experts' alike (`glm5_*_Mixed_*`).

From revision `7cdb46f`, before the hand loader went, the same way, with its hand loader: what the made-up model keeps over
`tests/oracle.rs`'s steps, each step's logits and guesses, every state each part writes and the row that waits, named after the kind.
On the GPU, routed in parts (`Parted<Sigmoid, Best, OfScores>`), in each kind and profile, guessing or not (`glm5_parted_metal`), as
there the route in parts doesn't give the fused route's bytes. With a single pick, four-bit in `bf16`, by either route where it runs
(`glm5_one_pick_{metal,cpu}`). On the CPU, with a layer that guesses of a dense layer and one without shared experts, dense in `f32`
and four-bit in `bf16` (`glm5_other_drafts_cpu`).
