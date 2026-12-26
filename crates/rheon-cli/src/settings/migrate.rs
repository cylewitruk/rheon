//! `[migrate]`, which says what a migration of a model's folder takes and how it writes it.

use std::path::PathBuf;

use rheon::migrate::MigrateSettings;
use rheon_settings::Section;
use serde::{Deserialize, Serialize};

/// `[migrate]`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Tuning {
    /// The experts migrated, each `[layer, expert]`; none names every one the folder holds.
    pub experts: Option<Vec<[u16; 2]>>,
    /// Instead, the experts another folder holds, such as a rank's current one.
    pub experts_of: Option<PathBuf>,
    /// Experts left out.
    pub exclude: Vec<[u16; 2]>,
    /// Whether the model's other weights and files go too.
    pub weights: bool,
    /// Whether the manifest holds checksums of every file and record.
    pub checksums: bool,
    /// Shards written at once; none for the machine's available parallelism.
    pub threads: Option<usize>,
    /// GiB of records a shard holds, unless one record is larger.
    pub shard_gib: u64,
    /// The encoding the copy's records are stored in, by the name the experts' format gives it; none keeps every matrix as the folder has
    /// it.
    pub encoding: Option<String>,
}

/// The migration's.
impl Default for Tuning {
    fn default() -> Self {
        let MigrateSettings {
            experts,
            experts_of,
            exclude,
            weights,
            checksums,
            threads,
            shard_gib,
            encoding,
        } = MigrateSettings::default();
        Self {
            experts,
            experts_of,
            exclude,
            weights,
            checksums,
            threads,
            shard_gib,
            encoding,
        }
    }
}

impl Section for Tuning {
    const NAME: &'static str = "migrate";
}

impl From<Tuning> for MigrateSettings {
    fn from(tuning: Tuning) -> Self {
        let Tuning {
            experts,
            experts_of,
            exclude,
            weights,
            checksums,
            threads,
            shard_gib,
            encoding,
        } = tuning;
        Self {
            experts,
            experts_of,
            exclude,
            weights,
            checksums,
            threads,
            shard_gib,
            encoding,
        }
    }
}
