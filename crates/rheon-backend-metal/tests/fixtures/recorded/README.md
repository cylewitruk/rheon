# Recorded bytes

Bytes that the tests calling `recorded::check` hold their runs to. They were recorded, with `RHEON_RECORD=1`, from revision
`7467d47` on an Apple silicon host's CPU, with the pinned toolchain (Rust 1.100.1). Qwen4's picks are the code's before its index
moved onto the shared pieces; a change that moves a byte fails. The CPU's bytes hold anywhere, and the tests hold the GPU's to them.
The logits of the families' made-up models are with their crates.

`gpu.txt` names the kind of GPU of the host they were recorded on, which `tests/fp.rs` asks about.
