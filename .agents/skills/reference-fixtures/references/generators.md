# Generate reference fixtures

- Reuse the generator that produced the fixture. For a new set, follow a comparable script in the crate's
  `tests/fixtures/`. Use one script per set. Document outputs and why each size was chosen. Pin reference libraries such as
  `torch` and `transformers` in a PEP 723 header for `uv run`.
- Import and run the authors' modules. Never copy or reimplement their model in the generator.
  Use `HF_HUB_OFFLINE=1`, one thread, deterministic algorithms and seeded generators.
- Commit small synthetic outputs (safetensors and JSON) with the reference version. Keep captured tensors from real
  checkpoints outside the repository.
- Read local fixtures with [`rheon_testing::fixtures!`](../../../../crates/rheon-testing/src/fixtures.rs). For another crate's
  fixtures use its `testing` feature and accessor, as in [the CPU backend](../../../../crates/rheon-backend-cpu/src/testing.rs).

## Made-up models

Shrink the real configuration and run it end to end through the authors' code.

- Keep every kind of layer and every option the checkpoint uses, in the same pattern (three delta layers, then attention, say), for
  each model type in scope.
- Preserve indexing ratios for query, key and value heads, streams and experts per row.
- Use uneven shards and a prompt longer than any budget or window to expose stride and boundary bugs.
- Write weights as the real checkpoint names and stores them (norm conventions, stacked or one-by-one experts, shards), so the loader
  is tested too. Write the settings as a `config.json` would have them, omitting keys the checkpoint omits.
- Pick seeds with no tie at a selection's edge when the authors' pick among equal scores is implementation-defined (`topk`), and say
  so in the script.
- Record logits after each stage (`logits.{n}` after n layers). For unusual norms or inputs, check intermediate
  values and the weight convention (`w` or `1 + w`).

## Common mistakes

- Casting the whole model (`model.to(bfloat16)`) also rounds buffers the authors keep in `f32`, such as rotation tables. Cast as the
  authors' own loading does.
- Check whether `hidden_states` holds a layer's input or a state before the last norm or mix.
- Record whether the fixture runs a recurrence in chunks or token by token.
- If a fixture tool cannot preserve I64 tensors, test the checkpoint's original representation separately.
