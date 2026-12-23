# rheon-settings

Settings in layers, read strictly: files, the environment, `path=value` changes and settings built into a program, merged into one
document of which each part reads its own section. Use it to configure an engine, or any program, so that a typo or a value of the
wrong type is an error, never a silent default.

## Where it fits

`Layers` collects the layers; a later one wins, tables are merged and other values replaced. They are read whole into one struct
(`Layers::read`), or merged into `Settings` (`Layers::settings`), from which each part reads the `Section` it owns by its name.
`Sections` lets a part read several sections, or none.

It knows nothing of rheon's engine and depends on no other rheon crate. The facade re-exports it as `rheon::settings`, and the
builder's `with_settings` step takes a `Settings`: each part reads its own section there (the builder's are in
`rheon::builder::sections`, a backend's in `rheon_core::prepare`; GLM-5's and Qwen4's model sections are in their crates' `family` modules). `rheon-cli` layers presets,
files and the command line's changes; `rheon-bench` reads its cases with it. [Composition](../../docs/design/composition.md#builder)
owns how the builder uses it.

## How it is used

As the crate's own tests read a section, here `Room`, a struct that derives `Deserialize` and `Serialize`:

```rust,ignore
use rheon_settings::{Layers, Section};

impl Section for Room {
    const NAME: &'static str = "store";
}

let mut settings = Layers::new()
    .toml("[store]\ngib = 3\n[other]\na = 1")
    .change("store.typo=1")?
    .settings()?;
let room: Room = settings.section()?;
assert_eq!(settings.unread(), ["other", "store.typo"]);
```

`Layers::file` adds a JSON or TOML file by its extension, `Layers::table` settings read already, and `Layers::environment` the variables under a prefix (`__` between a
path's steps). The rest is in [the crate's documentation](src/lib.rs).

## State

Built and used by the builder, the program and the benchmark driver. Tested on the CPU, in CI, by the crate's own unit tests: the
order of layers, changes into lists, the environment, nothing converted, what nobody read, sections with their defaults, and parts
that share a section. Nothing is measured.

## To know

- No value is converted: `2.7` isn't a count, and `store.gib=2.5` for an integer is an error naming the whole path. A number JSON
  can't hold is an error too. A date in TOML is text.
- What no part read is listed (`Read::unread`, `Settings::unread`), not refused; the caller decides what to do with it.
- A section that isn't given is read as an empty table, so it takes its defaults, or names the setting that has none.
- Parts may share a section: what none of them reads is unread, and `as_read` gives every section read so far, defaults included.
