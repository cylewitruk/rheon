//! The sections of the settings, each with its defaults and read by the part it belongs to: how an engine reads and picks, n-gram tables, how
//! ranks are held to each other, and how long hosts wait for each other; and those that a build reads, together.

use std::path::Path;

use rheon_core::{Result, budget::bytes};
use rheon_experts_ssd::Reading;
use rheon_settings::{Section, Settings};
use serde::{Deserialize, Serialize};

use super::{
    BuildError, BuildResult,
    family::{DiskTables, Model, OptionsOf},
};
use crate::migrate;

/// What the build of dense model `M` reads of the settings.
pub struct DenseSettings<M: Model> {
    /// The family's options.
    pub options: OptionsOf<M>,
    /// The engine.
    pub engine: EngineSettings,
    /// The tables, for a model whose type may have them ([`Model::TABLES`]).
    pub tables: Option<TableSettings>,
}

impl<M: Model> DenseSettings<M> {
    /// Reads them, refusing settings that are gone, naming what replaced them.
    pub fn read(settings: &mut Settings) -> BuildResult<Self> {
        migrate::check_replaced(settings)?;
        let options = M::options(settings)?;
        let ComposedSettings { engine, tables } = ComposedSettings::sections(settings, M::TABLES)?;
        Ok(Self {
            options,
            engine,
            tables,
        })
    }
}

/// What the build of a model without experts reads of the settings beside a family's options: all that a model composed in code reads.
pub struct ComposedSettings {
    /// The engine.
    pub engine: EngineSettings,
    /// The tables, for a model whose type may have them.
    pub tables: Option<TableSettings>,
}

impl ComposedSettings {
    /// Reads them, the tables' if `tables`, refusing settings that are gone, naming what replaced them.
    pub fn read(settings: &mut Settings, tables: bool) -> BuildResult<Self> {
        migrate::check_replaced(settings)?;
        Self::sections(settings, tables)
    }

    /// Reads their sections alone.
    fn sections(settings: &mut Settings, tables: bool) -> BuildResult<Self> {
        Ok(Self {
            engine: settings.section()?,
            tables: read_tables(settings, tables)?,
        })
    }
}

/// What the build of a model composed in code, with routed experts, reads of the settings. A family's model reads its options beside them
/// ([`RoutedSettings`]).
pub struct ComposedRoutedSettings {
    /// The engine.
    pub engine: EngineSettings,
    /// The builder's own.
    pub build: BuildSettings,
    /// The tables, for a model whose type may have them.
    pub tables: Option<TableSettings>,
}

impl ComposedRoutedSettings {
    /// Reads them, the tables' if `tables`, refusing settings that are gone, naming what replaced them.
    pub fn read(settings: &mut Settings, tables: bool) -> BuildResult<Self> {
        migrate::check_replaced(settings)?;
        Self::sections(settings, tables)
    }

    /// Reads their sections alone.
    fn sections(settings: &mut Settings, tables: bool) -> BuildResult<Self> {
        Ok(Self {
            engine: settings.section()?,
            build: settings.section()?,
            tables: read_tables(settings, tables)?,
        })
    }
}

/// What the build of model `M`, with routed experts, reads of the settings.
pub struct RoutedSettings<M: Model> {
    /// The family's options.
    pub options: OptionsOf<M>,
    /// The engine.
    pub engine: EngineSettings,
    /// The builder's own.
    pub build: BuildSettings,
    /// The tables, for a model whose type may have them ([`Model::TABLES`]).
    pub tables: Option<TableSettings>,
}

impl<M: Model> RoutedSettings<M> {
    /// Reads them, refusing settings that are gone, naming what replaced them.
    pub fn read(settings: &mut Settings) -> BuildResult<Self> {
        migrate::check_replaced(settings)?;
        let options = M::options(settings)?;
        let ComposedRoutedSettings {
            engine,
            build,
            tables,
        } = ComposedRoutedSettings::sections(settings, M::TABLES)?;
        Ok(Self {
            options,
            engine,
            build,
            tables,
        })
    }
}

/// The `tables` section, if `tables`; else none, and the section stays unread.
fn read_tables(settings: &mut Settings, tables: bool) -> BuildResult<Option<TableSettings>> {
    (tables.then(|| settings.section()))
        .transpose()
        .map_err(BuildError::Settings)
}

/// How the engine reads and picks.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct EngineSettings {
    /// Tokens a step of a prompt reads at most.
    pub chunk: usize,
    /// Whether the device picks each row's best token.
    pub picks_on_device: bool,
    /// Whether the device chooses sampled and penalized picks, where it can.
    pub choose_on_device: bool,
}

impl Default for EngineSettings {
    fn default() -> Self {
        Self {
            chunk: 512,
            picks_on_device: false,
            choose_on_device: false,
        }
    }
}

impl Section for EngineSettings {
    const NAME: &'static str = "engine";
}

/// What the builder holds a build to of its own.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct BuildSettings {
    /// How ranks are held to each other before they run together; every rank's must be the same.
    pub validation: Validation,
}

impl Section for BuildSettings {
    const NAME: &'static str = "build";
}

/// How ranks are held to each other before they run together. What keeps tensors safe (each held to its shape and format where it is
/// read, and experts described by another rank to the catalog) is checked at every level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Validation {
    /// They agree on the model each runs, what it shares, the experts' arithmetic and how they are quantized.
    #[default]
    Strict,
    /// They compare nothing of the model: whoever runs them answers for it.
    Trust,
}

/// The tables that parts of a model read, such as n-grams': read by the builder for a model whose type may have them.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct TableSettings {
    /// Whether their rows are read from the files of the model's folder, rather than the tables read into memory. Unsaid, they are
    /// where there is a folder, and aren't where there is none; said, `true` is refused where there is none.
    pub on_disk: Option<bool>,
    /// KiB read around each row, aligned to its file.
    pub window_kb: usize,
    /// Threads that read.
    pub threads: usize,
    /// MiB of rows kept in memory.
    pub cache_mib: usize,
}

impl Default for TableSettings {
    fn default() -> Self {
        Self {
            on_disk: None,
            window_kb: 4,
            threads: 16,
            cache_mib: 512,
        }
    }
}

impl Section for TableSettings {
    const NAME: &'static str = "tables";
}

impl TableSettings {
    /// How rows are read from disk.
    pub fn reading(&self) -> Result<Reading> {
        Ok(Reading {
            window: bytes(self.window_kb, 1024)?,
            threads: self.threads,
            budget: bytes(self.cache_mib, 1 << 20)?,
        })
    }

    /// What opens the tables of a model whose tensors are in the folder `dir`, if they have one: their rows read from its files as
    /// these settings say, unless `on_disk` is `false`, or unsaid where there is no folder; then none, read into memory. Fails where
    /// `on_disk` is `true` and there is no folder.
    pub fn opener(&self, dir: Option<&Path>) -> BuildResult<DiskTables> {
        match (self.on_disk, dir) {
            (Some(false), _) | (None, None) => Ok(DiskTables::in_memory()),
            (Some(true) | None, Some(dir)) => Ok(DiskTables::reading(dir, self.reading()?)),
            (Some(true), None) => Err(BuildError::TablesWithoutFolder),
        }
    }
}

/// What opens the tables of a model whose tensors are in the folder `dir`, if they have one, as `tables` say ([`TableSettings::opener`]):
/// none, read into memory, without them, as for a model whose type has no tables.
pub fn opener(tables: Option<&TableSettings>, dir: Option<&Path>) -> BuildResult<DiskTables> {
    tables.map_or_else(|| Ok(DiskTables::in_memory()), |tables| tables.opener(dir))
}

/// How long hosts are waited for as an engine starts over several.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct ClusterSettings {
    /// Seconds within which every host has to have joined the one that leads.
    pub join_s: u64,
    /// Seconds within which this host's networks have to be connected, once it knows them.
    pub connect_s: u64,
}

impl Default for ClusterSettings {
    fn default() -> Self {
        Self {
            join_s: 300,
            connect_s: 300,
        }
    }
}

impl Section for ClusterSettings {
    const NAME: &'static str = "cluster";
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, path::Path};

    use super::BuildError;
    use rheon_settings::Layers;

    use super::{TableSettings, opener};

    /// Tables of a model whose tensors have a folder are read from its files unless the settings say otherwise; of one without, into
    /// memory, and said to be on disk, refused.
    #[test]
    fn tables_are_on_disk_where_there_is_a_folder_unless_said_otherwise() {
        let dir = Some(Path::new("model"));
        let said = |on_disk| TableSettings {
            on_disk,
            ..TableSettings::default()
        };
        let on_disk = |tables: TableSettings, dir| tables.opener(dir).unwrap().on_disk();

        // Unsaid, of no section or a partial one: where there are files.
        let mut partial = Layers::new()
            .change("tables.threads=2")
            .unwrap()
            .settings()
            .unwrap();
        let partial: TableSettings = partial.section().unwrap();
        assert_eq!((partial.on_disk, partial.threads), (None, 2));
        for unsaid in [said(None), partial] {
            assert!(on_disk(unsaid.clone(), dir));
            assert!(!on_disk(unsaid, None));
        }

        // `true`, refused without files; `false`, into memory.
        assert!(on_disk(said(Some(true)), dir));
        let refused = said(Some(true)).opener(None).map(drop);
        assert_matches!(refused, Err(BuildError::TablesWithoutFolder));
        assert!(!on_disk(said(Some(false)), dir));

        // A model whose type has no tables reads none of the settings, and opens none.
        assert!(!opener(None, dir).unwrap().on_disk());
    }
}
