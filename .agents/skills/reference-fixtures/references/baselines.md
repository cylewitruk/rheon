# Preserve existing bytes

Keep a regression baseline separate from fixtures establishing correctness against the authors' code.

1. On the original implementation, choose a made-up model and fixed steps including partial acceptance and a fork.
   Capture each step's scores and retained state by name with [`rheon_testing::baselines`](../../../../crates/rheon-testing/src/baselines.rs).
   Enable `rheon-testing`'s `baselines` feature for `baselines::writers`. Keep separate captures per backend and
   profile as in [GLM-5](../../../../crates/rheon-arch-glm5/tests/baselines.rs).
2. Scope `RHEON_RECORD` to the intended capture test on that original path. [`Recorded`](../../../../crates/rheon-testing/src/recorded.rs)
   writes instead of checking whenever the variable exists. If the new implementation overwrote the files,
   recover trusted originals or recapture them from the old implementation.
3. Unset the variable. Repeat the original run and verify identical bytes before using the capture. Check the
   replacement against the same files. For safetensors compare named tensors with `check_tensors` or
   `check_gpu_tensors` so header order is irrelevant.
4. On a different GPU kind report the skipped recorded-byte assertion. Run accuracy, repeatability and
   fixed-arithmetic split versus whole comparisons on that GPU. The helper handles only the recorded comparison.
