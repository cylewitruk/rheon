//! The migration of a model's folder to a contiguous copy ([plan 32](../../../docs/plans/32-aligned-reads.md#migrating)), with any
//! backend: its settings, and the copy's verify. On Unix, as the copies are.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use rheon_core::{Error, ExpertCatalog, ExpertKey, Experts, Result};
use rheon_experts::Stacks;
use rheon_experts_ssd::contiguous::{self, Manifest, Progress, Writing};
use serde::{Deserialize, Serialize};

/// A migration of the model's folder ([plan 32](../../../docs/plans/32-aligned-reads.md#migrating)).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MigrateSettings {
    /// The experts migrated, each `[layer, expert]`; none names every one the folder holds.
    #[serde(default)]
    pub experts: Option<Vec<[u16; 2]>>,
    /// Instead, the experts another folder holds, such as a rank's current one.
    #[serde(default)]
    pub experts_of: Option<PathBuf>,
    /// Experts left out.
    #[serde(default)]
    pub exclude: Vec<[u16; 2]>,
    /// Whether the model's other weights and files go too.
    pub weights: bool,
    /// Whether the manifest holds checksums of every file and record.
    pub checksums: bool,
    /// Shards written at once; none for the machine's available parallelism.
    #[serde(default)]
    pub threads: Option<usize>,
    /// GiB of records a shard holds, unless one record is larger.
    pub shard_gib: u64,
    /// The encoding the copy's records are stored in, by the name the experts' format gives it, such as `paletted` for affine
    /// matrices whose scales and biases are a palette ([plan 34](../../../docs/plans/34-paletted-scales.md#copies)); none keeps
    /// every matrix as the folder has it.
    #[serde(default)]
    pub encoding: Option<String>,
}

/// Fails if `unread`, the paths of settings that nobody read, holds one that a migration no longer reads, naming what replaced it.
pub fn check_replaced(unread: &[String]) -> Result<()> {
    if unread.iter().any(|path| path == "migrate.palette") {
        return Err(Error::InvalidConfig(
            "migrate.palette is gone: migrate.encoding names the copy's encoding, such as \"paletted\", or \"plain\" to keep the \
             source's"
                .into(),
        ));
    }
    Ok(())
}

impl MigrateSettings {
    /// How to write the migration of the experts of `catalog`, whose tensors `stacks` names may be slices of stacked ones, telling
    /// `progress` where it is.
    pub fn writing<X: Experts>(
        &self,
        catalog: &Arc<ExpertCatalog<X>>,
        stacks: &Stacks,
        progress: Option<fn(Progress)>,
    ) -> Result<Writing> {
        let key = |&[layer, expert]: &[u16; 2]| ExpertKey { layer, expert };
        let experts = match (&self.experts, &self.experts_of) {
            (Some(_), Some(_)) => {
                return Err(Error::InvalidConfig(
                    "migrate.experts and migrate.experts_of name experts both".into(),
                ));
            }
            (Some(listed), None) => Some(listed.iter().map(key).collect()),
            (None, Some(dir)) => Some(contiguous::experts_of(catalog, dir, stacks)?),
            (None, None) => None,
        };
        let defaults = Writing::default();
        Ok(Writing {
            experts,
            exclude: self.exclude.iter().map(key).collect(),
            weights: self.weights,
            checksums: self.checksums,
            threads: self.threads.unwrap_or(defaults.threads),
            shard_bytes: self.shard_gib << 30,
            progress,
            encoding: self.encoding.clone(),
        })
    }

    /// Reads everything of the copy at `dest` of `catalog`'s experts in `dir` against its manifest, each matrix kept or in the
    /// encoding its format names that the copy holds it in; with `weights`, as a whole model folder.
    pub fn verify<X: Experts>(
        &self,
        dest: &Path,
        catalog: &Arc<ExpertCatalog<X>>,
        dir: &Path,
        stacks: &Stacks,
    ) -> Result<Manifest> {
        if self.weights {
            contiguous::verify_model(dest, catalog, dir, stacks)
        } else {
            contiguous::verify(dest, catalog, dir, stacks)
        }
    }
}

/// Experts of a catalog in folders, for tests of the ready-made engines.
#[cfg(test)]
pub mod fixture {
    use std::{collections::BTreeMap, fs, path::PathBuf, process, sync::Arc};

    use rheon_core::{
        Activations, DType, Dense, Expert, ExpertCatalog, Set, TensorDesc, TensorSource, TensorView,
    };
    use rheon_weights_safetensors::write;

    /// One matrix of a row of two bytes.
    pub struct Pair;

    impl Expert for Pair {
        type Params = ();

        fn shapes((): &()) -> Vec<[usize; 2]> {
            vec![[1, 2]]
        }

        fn activations((): &()) -> Activations {
            Activations {
                dtype: DType::U8,
                width: 2,
            }
        }
    }

    /// Experts of one such matrix each.
    pub type Pairs = Set<Pair, Dense, ()>;

    /// Expert `expert`'s tensor: its name and bytes.
    pub fn tensor(expert: u8) -> (String, [u8; 2]) {
        (format!("e{expert}.weight"), [expert, expert + 1])
    }

    /// A folder of experts, removed when dropped.
    pub struct Folder(pub PathBuf);

    impl Folder {
        /// Experts 0 and 1, with an `extra` tensor if given.
        ///
        /// # Panics
        ///
        /// If the folder can't be written.
        pub fn new(name: &str, extra: bool) -> Self {
            let dir = std::env::temp_dir().join(format!("rheon-sources-{name}-{}", process::id()));
            drop(fs::remove_dir_all(&dir));
            fs::create_dir_all(&dir).unwrap();
            let tensors = [tensor(0), tensor(1), ("x.weight".into(), [9, 9])];
            let views = (tensors.iter().take(if extra { 3 } else { 2 })).map(|(name, bytes)| {
                (
                    name.as_str(),
                    TensorView::new(TensorDesc::new(DType::U8, [1, 2]), bytes).unwrap(),
                )
            });
            fs::write(
                dir.join("a.safetensors"),
                write(views, &BTreeMap::new()).unwrap(),
            )
            .unwrap();
            Self(dir)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            drop(fs::remove_dir_all(&self.0));
        }
    }

    /// Experts 0 and 1's tensors, in memory.
    pub struct Tensors;

    impl TensorSource for Tensors {
        fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
            const BYTES: [[u8; 2]; 2] = [[0, 1], [1, 2]];
            let expert = ["e0.weight", "e1.weight"].iter().position(|n| *n == name)?;
            TensorView::new(TensorDesc::new(DType::U8, [1, 2]), &BYTES[expert]).ok()
        }
    }

    /// The catalog of experts 0 and 1.
    ///
    /// # Panics
    ///
    /// Never: its tensors are made to fit.
    pub fn catalog() -> Arc<ExpertCatalog<Pairs>> {
        let mut catalog = ExpertCatalog::default();
        let names = vec![vec!["e0".to_owned()], vec!["e1".to_owned()]];
        catalog.add(&Dense, &Tensors, 0, (), &names).unwrap();
        Arc::new(catalog)
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::{Error, ExpertKey};
    use rheon_experts::Stacks;

    use super::{
        MigrateSettings, check_replaced,
        fixture::{Folder, catalog},
    };

    /// A migration of every expert, without weights or checksums, in shards of 4 GiB.
    fn settings() -> MigrateSettings {
        MigrateSettings {
            experts: None,
            experts_of: None,
            exclude: Vec::new(),
            weights: false,
            checksums: false,
            threads: None,
            shard_gib: 4,
            encoding: None,
        }
    }

    #[test]
    fn a_migrations_experts_are_listed_or_those_another_folder_holds_but_not_both() {
        let catalog = catalog();
        let experts = Folder::new("migrate-of", false);
        let key = |expert| ExpertKey { layer: 0, expert };
        let listed = MigrateSettings {
            experts: Some(vec![[0, 1]]),
            exclude: vec![[0, 0]],
            ..settings()
        };
        let writing = listed.writing(&catalog, &Stacks::default(), None).unwrap();
        assert_eq!(
            (writing.experts, writing.exclude),
            (Some(vec![key(1)]), vec![key(0)])
        );
        assert_eq!(writing.shard_bytes, 4 << 30);
        let of = MigrateSettings {
            experts_of: Some(experts.0.clone()),
            ..settings()
        };
        let writing = of.writing(&catalog, &Stacks::default(), None).unwrap();
        assert_eq!(writing.experts, Some(vec![key(0), key(1)]));
        let both = MigrateSettings {
            experts: Some(vec![[0, 1]]),
            ..of
        };
        let got = both.writing(&catalog, &Stacks::default(), None);
        assert_matches!(got, Err(Error::InvalidConfig(m)) if m.contains("both"));
    }

    #[test]
    fn a_migration_names_its_encoding() {
        let catalog = catalog();
        let named = MigrateSettings {
            encoding: Some("paletted".into()),
            ..settings()
        };
        let writing = named.writing(&catalog, &Stacks::default(), None).unwrap();
        assert_eq!(writing.encoding.as_deref(), Some("paletted"));
        let kept = settings().writing(&catalog, &Stacks::default(), None);
        assert_eq!(kept.unwrap().encoding, None);
    }

    /// `migrate.palette` is refused, naming `migrate.encoding`; other unread settings are the caller's to report.
    #[test]
    fn a_replaced_setting_is_refused_naming_its_replacement() {
        let got = check_replaced(&["migrate.palette".into()]);
        assert_matches!(got, Err(Error::InvalidConfig(m)) if m.contains("migrate.encoding"));
        check_replaced(&["store.unknown".into()]).unwrap();
        check_replaced(&[]).unwrap();
    }
}
