//! What is chosen about how an engine runs, by the builder's own steps: how much of a prompt a step reads, where tokens are picked, where the
//! model's tables are, and how ranks are held to each other.

use std::path::Path;

use rheon_core::{Result, budget::bytes};
use rheon_experts_ssd::Reading;
use serde::{Deserialize, Serialize};

use super::{BuildError, BuildResult, family::DiskTables};

/// How an engine runs, whatever its model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineChoices {
    /// Tokens a step of a prompt reads at most ([`with_prompt_chunk`](super::Builder::with_prompt_chunk)).
    pub prompt_chunk: usize,
    /// Whether the device picks each row's best token ([`with_picks_on_device`](super::Builder::with_picks_on_device)).
    pub picks_on_device: bool,
    /// Whether the device chooses sampled and penalized picks, where it can
    /// ([`with_choices_on_device`](super::Builder::with_choices_on_device)).
    pub choices_on_device: bool,
    /// Where the model's tables are ([`with_tables`](super::Builder::with_tables)). Unsaid, their rows are read from disk where there is a
    /// folder, and they are in memory where there is none.
    pub tables: Option<Tables>,
    /// How ranks are held to each other ([`without_model_agreement`](super::Builder::without_model_agreement)).
    pub validation: Validation,
}

impl Default for EngineChoices {
    fn default() -> Self {
        Self {
            prompt_chunk: 512,
            picks_on_device: false,
            choices_on_device: false,
            tables: None,
            validation: Validation::Strict,
        }
    }
}

/// How ranks are held to each other before they run together. What keeps tensors safe (each held to its shape and format where it is
/// read, and experts described by another rank to the catalog) is checked at every level. Ranks tell each other theirs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Validation {
    /// They agree on the model each runs, what it shares, the experts' arithmetic and how they are quantized.
    #[default]
    Strict,
    /// They compare nothing of the model: whoever runs them answers for it.
    Trust,
}

/// Where the tables that parts of a model read, such as n-grams', are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tables {
    /// In the files of the model's folder, which it has to have.
    OnDisk(OnDisk),
    /// In memory, read whole.
    InMemory,
}

impl Tables {
    /// Their rows read from the files of the model's folder, as they are asked for.
    pub const fn on_disk() -> OnDisk {
        OnDisk {
            window_kib: 4,
            threads: 16,
            cache_mib: 512,
        }
    }

    /// Read whole into memory.
    pub const fn in_memory() -> Self {
        Self::InMemory
    }
}

/// How tables' rows are read from disk ([`Tables::on_disk`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnDisk {
    window_kib: usize,
    threads: usize,
    cache_mib: usize,
}

impl OnDisk {
    /// Reads `size` KiB around each row, aligned to its file; 4 unless told otherwise.
    #[must_use]
    pub const fn with_window_kib(mut self, size: usize) -> Self {
        self.window_kib = size;
        self
    }

    /// Reads with so many threads; 16 unless told otherwise.
    #[must_use]
    pub const fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    /// Keeps `size` MiB of rows in memory; 512 unless told otherwise.
    #[must_use]
    pub const fn with_cache_mib(mut self, size: usize) -> Self {
        self.cache_mib = size;
        self
    }

    /// KiB read around each row.
    pub const fn window_kib(&self) -> usize {
        self.window_kib
    }

    /// Threads that read.
    pub const fn threads(&self) -> usize {
        self.threads
    }

    /// MiB of rows kept in memory.
    pub const fn cache_mib(&self) -> usize {
        self.cache_mib
    }

    fn reading(&self) -> Result<Reading> {
        Ok(Reading {
            window: bytes(self.window_kib, 1 << 10)?,
            threads: self.threads,
            budget: bytes(self.cache_mib, 1 << 20)?,
        })
    }
}

impl From<OnDisk> for Tables {
    fn from(tables: OnDisk) -> Self {
        Self::OnDisk(tables)
    }
}

/// What opens the tables of a model whose tensors are in the folder `dir`, if they have one, as `tables` say. A model whose type has none,
/// by `has`, opens none.
pub fn opener(tables: Option<Tables>, has: bool, dir: Option<&Path>) -> BuildResult<DiskTables> {
    let on_disk = match (tables, dir) {
        (Some(Tables::OnDisk(_)), None) => return Err(BuildError::TablesWithoutFolder),
        (Some(Tables::OnDisk(on_disk)), Some(dir)) => Some((on_disk, dir)),
        (None, Some(dir)) if has => Some((Tables::on_disk(), dir)),
        (None | Some(Tables::InMemory), _) => None,
    };
    Ok(match on_disk {
        Some((on_disk, dir)) => DiskTables::reading(dir, on_disk.reading()?),
        None => DiskTables::in_memory(),
    })
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, path::Path};

    use super::{BuildError, Tables, opener};

    /// Tables of a model whose tensors have a folder are read from its files unless it is told otherwise; of one without, into memory,
    /// and said to be on disk, refused.
    #[test]
    fn tables_are_on_disk_where_there_is_a_folder_unless_said_otherwise() {
        let dir = Some(Path::new("model"));
        let on_disk = |tables: Option<Tables>, dir| opener(tables, true, dir).unwrap().on_disk();

        assert!(on_disk(None, dir));
        assert!(!on_disk(None, None));

        let said = Tables::on_disk().with_threads(2).into();
        assert!(on_disk(Some(said), dir));
        let refused = opener(Some(said), true, None).map(drop);
        assert_matches!(refused, Err(BuildError::TablesWithoutFolder));
        assert!(!on_disk(Some(Tables::in_memory()), dir));

        // A model whose type has none opens none.
        assert!(!opener(None, false, dir).unwrap().on_disk());
    }
}
