# Recorded bytes

Bytes that the tests calling `recorded::check` hold their runs to. They were recorded, with `RHEON_RECORD=1`, from revision
`7467d47` on an Apple silicon host's GPU and CPU, with the pinned toolchain (Rust 1.100.1). GLM-5's latent outputs and Qwen4's
picks are the code's before their indexes moved onto the shared pieces; a change that moves a byte fails. The logits of the
families' made-up models are with their crates.

The GPU's bytes (`*_metal.bin`) hold only on the kind of GPU they were recorded on, named in `gpu.txt`: another kind's `exp` and the
like round otherwise. Elsewhere they are left unchecked, and the same tests hold the GPU near the CPU; the CPU's bytes hold anywhere.
