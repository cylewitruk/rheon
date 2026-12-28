//! A run's folder: its saved versions, each owner's files in a folder of its own, and the manifest that says which is current.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions, TryLockError},
    io,
    path::{Path, PathBuf},
};

use rheon_core::{TensorFile, pass::ParameterOwner};
use rheon_layers::base::{Adapted, Version};
use rheon_weights_safetensors::{
    Error as FileError, FileSum, Safetensors, Stage, Staging, nonce, parent_and_name, plain_name,
    replace, save_new, sha256, write_synced,
};
use serde::{Deserialize, Serialize};

/// The outcome of a run operation.
type Result<T> = std::result::Result<T, RunError>;

/// A run could not be opened, read or advanced.
#[derive(Debug, thiserror::Error)]
pub enum RunError {
    /// A checkpoint could not be staged, published or decoded.
    #[error("{0}")]
    Checkpoint(#[from] FileError),
    /// The manifest could not be encoded.
    #[error("encoding manifest: {0}")]
    Encode(#[source] serde_json::Error),
    /// A file or directory operation failed.
    #[error("{path:?}: {source}")]
    File {
        /// Source path.
        path: PathBuf,
        /// Original failure.
        #[source]
        source: io::Error,
    },
    /// Another writer owns the run.
    #[error("{path:?} is open for another writer")]
    Locked {
        /// Source path.
        path: PathBuf,
    },
    /// The manifest could not be decoded.
    #[error("invalid manifest {path:?}: {source}")]
    Manifest {
        /// Source path.
        path: PathBuf,
        /// Original failure.
        #[source]
        source: serde_json::Error,
    },
    /// The manifest format is unsupported.
    #[error("{path:?}: format {actual}, expected {expected}")]
    Format {
        /// Source path.
        path: PathBuf,
        /// Observed value.
        actual: u32,
        /// Required value.
        expected: u32,
    },
    /// The folder does not belong to this owner and generation.
    #[error("invalid manifest folder {folder:?} for {owner:?}")]
    Folder {
        /// Owner name.
        owner: String,
        /// Folder in the manifest.
        folder: String,
    },
    /// The file name or digest entry is invalid.
    #[error("invalid manifest entry {name:?} for {owner:?}")]
    Entry {
        /// Owner name.
        owner: String,
        /// Name in the input.
        name: String,
    },
    /// The base model differs.
    #[error("run is based on {actual}, expected {expected}")]
    Base {
        /// Observed value.
        actual: Version,
        /// Required value.
        expected: Version,
    },
    /// No larger generation is representable.
    #[error("no generation past the last")]
    Exhausted,
    /// The owner name is invalid.
    #[error("invalid owner name {owner:?}")]
    Owner {
        /// Owner name.
        owner: String,
    },
    /// A receipt belongs to another attempt, generation or run.
    #[error("{owner}'s folder of another run, save or version than {generation}")]
    Receipt {
        /// Owner name.
        owner: String,
        /// Proposed generation.
        generation: u64,
    },
    /// Two receipts name the same owner.
    #[error("duplicate receipt for {owner}")]
    Duplicate {
        /// Owner name.
        owner: String,
    },
    /// The generation does not advance the run.
    #[error("version {generation}, not past the current {current}")]
    Stale {
        /// Proposed generation.
        generation: u64,
        /// Current generation.
        current: u64,
    },
    /// No state is saved for this owner.
    #[error("no version of {owner} saved")]
    MissingOwner {
        /// Owner name.
        owner: String,
    },
    /// The owner did not save this file.
    #[error("no {name} in {owner}'s version")]
    MissingFile {
        /// Owner name.
        owner: String,
        /// Name in the input.
        name: String,
    },
    /// Length or digest verification failed.
    #[error("{path:?} does not match the manifest")]
    Integrity {
        /// Source path.
        path: PathBuf,
    },
    /// The outcome of a commit could not be established.
    #[error("{path:?}: manifest unknown after a failed commit, reopen the run")]
    Uncertain {
        /// Source path.
        path: PathBuf,
    },
    /// The requested file name is reserved, invalid or already taken.
    #[error("invalid or duplicate file name {name:?}")]
    Name {
        /// Name in the input.
        name: String,
    },
}

/// The manifest's file name.
pub const MANIFEST: &str = "manifest.json";
/// The manifest's format.
const FORMAT: u32 = 1;
/// The writer's lock, held while the run is open.
const LOCK: &str = ".lock";
/// The file in a staging folder that proves it its writer's.
const STAGED: &str = ".rheon-staged";
/// The file in an owner's folder that proves it the run's and that owner's.
const PROOF: &str = ".rheon-run";

/// What a run's manifest says: the current version.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// Its format.
    pub format: u32,
    /// The run's own random id.
    pub id: String,
    /// The run's name.
    pub name: String,
    /// Its base model's name.
    pub base: String,
    /// Its base model's revision.
    pub revision: String,
    /// The current version's generation: zero before any is saved.
    pub generation: u64,
    /// Its count of updates.
    pub count: u32,
    /// Each owner's folder of it and that folder's files, by owner.
    pub owners: BTreeMap<String, Owned>,
}

/// An owner's folder of a version, and its files.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Owned {
    /// The folder's name, in the run's.
    pub folder: String,
    /// Its files.
    pub files: Vec<FileSum>,
}

impl Manifest {
    /// The base model's version.
    pub fn base(&self) -> Version {
        Version {
            name: self.base.clone(),
            revision: self.revision.clone(),
        }
    }
}

/// A run's folder, open for writing: one writer at a time.
#[derive(Debug)]
pub struct Run {
    dir: PathBuf,
    manifest: Manifest,
    /// The save attempt's random id, new with each [`next_generation`](Run::next_generation) and each opening.
    attempt: u64,
    /// Whether a commit failed with the manifest on disk unknown: then nothing more is saved until the run is opened again.
    uncertain: bool,
    _lock: File,
}

/// Attach the affected path without copying it on success.
fn at(path: &Path) -> impl FnOnce(io::Error) -> RunError + '_ {
    |source| RunError::File {
        path: path.to_owned(),
        source,
    }
}

impl Run {
    /// Makes a run's folder at `dir`, which must not exist, for a run named `name` of base model `base`, whole or not at all: its
    /// manifest of generation zero names no owner. Then opens it.
    pub fn create(dir: &Path, name: &str, base: &Version) -> Result<Self> {
        let (parent, folder) = parent_and_name(dir)?;
        let manifest = Manifest {
            format: FORMAT,
            id: format!("{:016x}", nonce()?),
            name: name.to_owned(),
            base: base.name.clone(),
            revision: base.revision.clone(),
            generation: 0,
            count: 0,
            owners: BTreeMap::new(),
        };
        let lock = parent.join(format!(".{folder}.lock"));
        let prefix = format!(".{folder}.staging.");
        let stage = Stage {
            lock: &lock,
            prefix: &prefix,
            owner: STAGED,
        };
        let staging = Staging::begin(&stage, dir, &[], || {})?;
        write_synced(&staging.path().join(MANIFEST), &json(&manifest)?)?;
        File::open(staging.path())
            .and_then(|dir| dir.sync_all())
            .map_err(at(staging.path()))?;
        staging.publish()?.finish()?;
        // Published: its proof is no longer needed.
        let marker = dir.join(STAGED);
        fs::remove_file(&marker).map_err(at(&marker))?;
        Self::open(dir, base)
    }

    /// Opens the run at `dir` for writing, refusing one of another base model than `base`, or one another writer has open. Removes
    /// each owner's folders of generations past the manifest's, which never became current.
    pub fn open(dir: &Path, base: &Version) -> Result<Self> {
        let path = dir.join(LOCK);
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .map_err(at(&path))?;
        lock.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => RunError::Locked {
                path: dir.to_owned(),
            },
            TryLockError::Error(source) => RunError::File { path, source },
        })?;

        let manifest = read_manifest(dir)?;
        if manifest.base() != *base {
            return Err(RunError::Base {
                actual: manifest.base(),
                expected: base.clone(),
            });
        }
        let run = Self {
            dir: dir.to_path_buf(),
            manifest,
            attempt: nonce()?,
            uncertain: false,
            _lock: lock,
        };
        run.reconcile()?;
        Ok(run)
    }

    /// The current version.
    pub const fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// The base and adapter identity of one checkpoint generation.
    pub fn adapted(&self, generation: u64) -> Adapted {
        Adapted {
            base: self.manifest.base(),
            terms: Version {
                name: self.manifest.name.clone(),
                revision: generation.to_string(),
            },
        }
    }

    /// The run's folder.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Begins a save attempt: removes the folders of saves that never became current, and gives a generation past the manifest's
    /// and every owner's folder's. Folders staged in an attempt before are no longer committed.
    pub fn next_generation(&mut self) -> Result<u64> {
        self.certain()?;
        self.attempt = nonce()?;
        self.reconcile()?;
        let mut last = self.manifest.generation;
        for entry in fs::read_dir(&self.dir).map_err(at(&self.dir))? {
            if let Some((generation, _)) =
                folder_of(&entry.map_err(at(&self.dir))?.file_name().to_string_lossy())
            {
                last = last.max(generation);
            }
        }
        last.checked_add(1).ok_or(RunError::Exhausted)
    }

    /// Stages `owner`'s folder of version `generation`.
    pub fn stage(&self, generation: u64, owner: &str) -> Result<Owning> {
        self.certain()?;
        if !plain_name(owner) {
            return Err(RunError::Owner {
                owner: owner.into(),
            });
        }
        let folder = folder_name(generation, owner);
        let lock = self.dir.join(format!(".{owner}.lock"));
        let prefix = format!(".{owner}.staging.");
        let stage = Stage {
            lock: &lock,
            prefix: &prefix,
            owner: STAGED,
        };
        let staging = Staging::begin(&stage, &self.dir.join(&folder), &[], || {})?;
        let proof = format!("{}\n{owner}\n", self.manifest.id);
        write_synced(&staging.path().join(PROOF), proof.as_bytes())?;
        Ok(Owning {
            staging,
            receipt: Receipt {
                id: self.manifest.id.clone(),
                attempt: self.attempt,
                generation,
                version: None,
                owner: owner.to_owned(),
                owned: Owned {
                    folder,
                    files: Vec::new(),
                },
            },
        })
    }

    /// Stages one owner's part of the trainer's selected parameter version.
    pub fn stage_parameters(
        &self,
        generation: u64,
        owner: &ParameterOwner,
        count: u32,
    ) -> Result<Owning> {
        let mut owning = self.stage(generation, &owner.name)?;
        owning.receipt.version = Some((owner.instance, owner.version, count));
        Ok(owning)
    }

    /// Makes version `generation`, of `count` updates, current: replaces the manifest with one naming every owner's folder that
    /// `receipts` gives, each published for this run and version, one an owner. If that fails, and the manifest on disk still
    /// names the version before, removes their folders.
    pub fn commit(&mut self, generation: u64, count: u32, receipts: Vec<Receipt>) -> Result<()> {
        self.certain()?;
        let mut owners = BTreeMap::new();
        for receipt in receipts {
            let ours = receipt.id == self.manifest.id && receipt.attempt == self.attempt;
            if !ours || receipt.generation != generation {
                return Err(RunError::Receipt {
                    owner: receipt.owner,
                    generation,
                });
            }
            if owners
                .insert(receipt.owner.clone(), receipt.owned)
                .is_some()
            {
                return Err(RunError::Duplicate {
                    owner: receipt.owner,
                });
            }
        }
        if generation <= self.manifest.generation {
            return Err(RunError::Stale {
                generation,
                current: self.manifest.generation,
            });
        }
        let manifest = Manifest {
            generation,
            count,
            owners,
            ..self.manifest.clone()
        };
        if let Err(error) = replace(&self.dir.join(MANIFEST), &json(&manifest)?) {
            match read_manifest(&self.dir) {
                Ok(current) if current == manifest => self.manifest = manifest,
                Ok(current) if current == self.manifest => {
                    for owned in manifest.owners.values() {
                        drop(fs::remove_dir_all(self.dir.join(&owned.folder)));
                    }
                }
                _ => self.uncertain = true,
            }
            return Err(error.into());
        }
        self.manifest = manifest;
        Ok(())
    }

    /// `owner`'s file `name` of the current version, read once and checked against its length and sha256.
    pub fn read(&self, owner: &str, name: &str) -> Result<TensorFile> {
        self.certain()?;
        let folder = (self.manifest.owners.get(owner)).ok_or_else(|| RunError::MissingOwner {
            owner: owner.into(),
        })?;
        let sum = (folder.files.iter().find(|f| f.name == name)).ok_or_else(|| {
            RunError::MissingFile {
                owner: owner.into(),
                name: name.into(),
            }
        })?;
        let path = self.dir.join(&folder.folder).join(name);
        let bytes = fs::read(&path).map_err(at(&path))?;
        if bytes.len() as u64 != sum.len || sum.sha256.as_deref() != Some(&sha256(&bytes)) {
            return Err(RunError::Integrity { path });
        }
        Safetensors::parse(bytes)
            .and_then(|reader| reader.to_file())
            .map_err(|source| {
                FileError::File {
                    path,
                    source: Box::new(source),
                }
                .into()
            })
    }

    /// Fails if a commit left the manifest on disk unknown: then the run is read and written only once opened again.
    fn certain(&self) -> Result<()> {
        if self.uncertain {
            return Err(RunError::Uncertain {
                path: self.dir.clone(),
            });
        }
        Ok(())
    }

    /// Removes each owner's folders of generations past the manifest's that prove themselves the run's and that owner's.
    fn reconcile(&self) -> Result<()> {
        for entry in fs::read_dir(&self.dir).map_err(at(&self.dir))? {
            let entry = entry.map_err(at(&self.dir))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some((generation, owner)) = folder_of(&name) else {
                continue;
            };
            let proof = format!("{}\n{owner}\n", self.manifest.id);
            let path = entry.path();
            if generation > self.manifest.generation
                && fs::read_to_string(path.join(PROOF)).is_ok_and(|p| p == proof)
            {
                fs::remove_dir_all(&path).map_err(at(&path))?;
            }
        }
        Ok(())
    }
}

/// An owner's folder of a version, being written.
#[derive(Debug)]
pub struct Owning {
    staging: Staging,
    receipt: Receipt,
}

/// An owner's folder of a version, published, for the run's [commit](Run::commit) to name.
#[derive(Debug)]
pub struct Receipt {
    id: String,
    attempt: u64,
    generation: u64,
    version: Option<(u64, u64, u32)>,
    owner: String,
    owned: Owned,
}

impl Receipt {
    /// The owner named by this receipt.
    pub fn owner(&self) -> &str {
        &self.owner
    }

    /// The live instance, selected parameter version and count of a training owner.
    pub const fn parameter_version(&self) -> Option<(u64, u64, u32)> {
        self.version
    }
}

impl Owning {
    /// Writes `file` as `name` in the folder, synced. Fails unless `name` is a plain file name, new to the folder and not one the
    /// run keeps for its own.
    pub fn write(&mut self, name: &str, file: &TensorFile) -> Result<()> {
        let files = &mut self.receipt.owned.files;
        if !plain_name(name)
            || [PROOF, STAGED].contains(&name)
            || files.iter().any(|f| f.name == name)
        {
            return Err(RunError::Name { name: name.into() });
        }
        // Never over another, also one the file system takes for the same name.
        let (len, sha256) = save_new(&self.staging.path().join(name), file)?;
        files.push(FileSum {
            name: name.to_owned(),
            len,
            sha256: Some(sha256),
        });
        Ok(())
    }

    /// Publishes the folder, synced.
    pub fn publish(self) -> Result<Receipt> {
        File::open(self.staging.path())
            .and_then(|dir| dir.sync_all())
            .map_err(at(self.staging.path()))?;
        self.staging.publish()?.finish()?;
        Ok(self.receipt)
    }
}

/// The name of `owner`'s folder of version `generation`.
fn folder_name(generation: u64, owner: &str) -> String {
    format!("g{generation:010}.{owner}")
}

/// The generation and owner of an owner's folder named `name`.
fn folder_of(name: &str) -> Option<(u64, &str)> {
    let (digits, owner) = name.strip_prefix('g')?.split_once('.')?;
    let generation = digits.parse().ok()?;
    (folder_name(generation, owner) == name && plain_name(owner)).then_some((generation, owner))
}

/// The manifest in `dir`, refusing one that can't be read, of another format, or naming a folder or file that isn't its own.
fn read_manifest(dir: &Path) -> Result<Manifest> {
    #[derive(Deserialize)]
    struct Format {
        format: u32,
    }
    let path = dir.join(MANIFEST);
    let bytes = fs::read(&path).map_err(at(&path))?;
    let decode = |source| RunError::Manifest {
        path: path.clone(),
        source,
    };
    let Format { format } = serde_json::from_slice(&bytes).map_err(decode)?;
    if format != FORMAT {
        return Err(RunError::Format {
            path,
            actual: format,
            expected: FORMAT,
        });
    }

    let manifest: Manifest = serde_json::from_slice(&bytes).map_err(decode)?;
    for (owner, owned) in &manifest.owners {
        if owned.folder != folder_name(manifest.generation, owner) || !plain_name(owner) {
            return Err(RunError::Folder {
                owner: owner.clone(),
                folder: owned.folder.clone(),
            });
        }
        let mut names = BTreeSet::new();
        for file in &owned.files {
            let plain = plain_name(&file.name) && ![PROOF, STAGED].contains(&file.name.as_str());
            if !plain || !names.insert(&file.name) || file.sha256.is_none() {
                return Err(RunError::Entry {
                    owner: owner.clone(),
                    name: file.name.clone(),
                });
            }
        }
    }
    Ok(manifest)
}

fn json(manifest: &Manifest) -> Result<Vec<u8>> {
    serde_json::to_vec_pretty(manifest).map_err(RunError::Encode)
}
