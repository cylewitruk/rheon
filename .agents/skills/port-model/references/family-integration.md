# Family integration

- **Place the family.** Keep its model and builder adapter (`family` module) in its `rheon-arch-*` crate, and its preset and the
  settings section for its options in `rheon-cli`.
  It depends on `rheon`, stays generic over formats and names no backend. Register the model, supported formats and
  preset in the program's list. Keep family selection out of `rheon` features and platform code in backends.
- **Resolve the running configuration.** Implement [`Family`](../../../../crates/rheon/src/builder/family.rs). Apply
  options once in `Family::running`. Share `Config::validate` between parser and `Family::validate`. Check tensor names
  (`names`), expert matrices (`experts`) and which tensors are experts', tables or unused (`reads`).
- **Build the spec.** Where pieces have descriptions, implement `rheon::family::Specced` and reuse the spec's loading
  contract. See [Qwen3.5](../../../../crates/rheon-arch-qwen35/src/spec.rs) for routed experts built with
  `spec::build_with`, a catalog and a store. Keep family-specific pieces in the family crate.
  Share the spec function across variants where possible, as
  [Qwen4](../../../../crates/rheon-arch-qwen4/src/spec.rs) does with `Follows`.
- **Allow replacement through the preset.** For a spec-based family, default the model's choices to its preset.
  Accept `C: Alike<P>` and use `Spec::chosen`, as in [Qwen3.5](../../../../crates/rheon-arch-qwen35/src/family.rs).
  Check tensor names, shapes and behavior separately. `Alike` checks compatible descriptions and expert kind.
  For different descriptions use [`Engine::composed` or a separate family](../../../../docs/design/composition.md#builder).
- **Check what each rank needs.** A spec that needs the folder's tokenizer requests it via `Specced::TOKENIZER`.
  Ranks compare the serving spec (`Specced::served`) and shared settings (`Specced::shared`). For a hand-loaded
  model with routed experts, implement `Told` for rank agreement. If migration needs experts the model never runs,
  use [`Spec::declare_records`](../../../../crates/rheon-decoder/src/spec/mod.rs) so the decoder loads no router or
  stream entry for them. Give records distinct keys. Optional records may be absent as a whole. Validate the running spec in full.
- **Qualify the port.** Exercise the production loader for each format in scope. Report which combinations of
  backend, format, arithmetic and hardware the tests cover. Keep made-up model results separate from real checkpoints.
