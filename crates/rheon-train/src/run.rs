//! A run's folder: its saved versions, each owner's files in a folder of its own, and the manifest that says which is current.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    path::{Path, PathBuf},
};

use rheon_core::{Error, Result, TensorFile};
use rheon_layers::base::Version;
use rheon_weights_safetensors::{
    FileSum, Safetensors, Stage, Staging, nonce, parent_and_name, plain_name, replace, save_new,
    sha256, write_synced,
};
use serde::{Deserialize, Serialize};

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

impl Run {
    /// Makes a run's folder at `dir`, which must not exist, for a run named `name` of base model `base`, whole or not at all: its
    /// manifest of generation zero names no owner. Then opens it.
    pub fn create(dir: &Path, name: &str, base: &Version) -> Result<Self> {
        let (parent, folder) = parent_and_name(dir).map_err(Error::backend)?;
        let manifest = Manifest {
            format: FORMAT,
            id: format!("{:016x}", nonce().map_err(Error::backend)?),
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
        let staging = Staging::begin(&stage, dir, &[], || {}).map_err(Error::backend)?;
        write_synced(&staging.path().join(MANIFEST), &json(&manifest)?).map_err(Error::backend)?;
        File::open(staging.path())?.sync_all()?;
        staging
            .publish()
            .map_err(Error::backend)?
            .finish()
            .map_err(Error::backend)?;
        // Published: its proof is no longer needed.
        fs::remove_file(dir.join(STAGED))?;
        Self::open(dir, base)
    }

    /// Opens the run at `dir` for writing, refusing one of another base model than `base`, or one another writer has open. Removes
    /// each owner's folders of generations past the manifest's, which never became current.
    pub fn open(dir: &Path, base: &Version) -> Result<Self> {
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join(LOCK))?;
        lock.try_lock().map_err(|_| {
            Error::InvalidConfig(format!("{} is open for another writer", dir.display()))
        })?;
        let manifest = read_manifest(dir)?;
        if manifest.base() != *base {
            return Err(Error::InvalidConfig(format!(
                "a run of {}, not {base}",
                manifest.base()
            )));
        }
        let run = Self {
            dir: dir.to_path_buf(),
            manifest,
            attempt: nonce().map_err(Error::backend)?,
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

    /// The run's folder.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Begins a save attempt: removes the folders of saves that never became current, and gives a generation past the manifest's
    /// and every owner's folder's. Folders staged in an attempt before are no longer committed.
    pub fn next_generation(&mut self) -> Result<u64> {
        self.certain()?;
        self.attempt = nonce().map_err(Error::backend)?;
        self.reconcile()?;
        let mut last = self.manifest.generation;
        for entry in fs::read_dir(&self.dir)? {
            if let Some((generation, _)) = folder_of(&entry?.file_name().to_string_lossy()) {
                last = last.max(generation);
            }
        }
        last.checked_add(1)
            .ok_or_else(|| Error::InvalidConfig("no generation past the last".into()))
    }

    /// Stages `owner`'s folder of version `generation`.
    pub fn stage(&self, generation: u64, owner: &str) -> Result<Owning> {
        self.certain()?;
        if !plain_name(owner) {
            return Err(Error::InvalidConfig(format!("an owner named {owner:?}")));
        }
        let folder = folder_name(generation, owner);
        let lock = self.dir.join(format!(".{owner}.lock"));
        let prefix = format!(".{owner}.staging.");
        let stage = Stage {
            lock: &lock,
            prefix: &prefix,
            owner: STAGED,
        };
        let staging =
            Staging::begin(&stage, &self.dir.join(&folder), &[], || {}).map_err(Error::backend)?;
        let proof = format!("{}\n{owner}\n", self.manifest.id);
        write_synced(&staging.path().join(PROOF), proof.as_bytes()).map_err(Error::backend)?;
        Ok(Owning {
            staging,
            receipt: Receipt {
                id: self.manifest.id.clone(),
                attempt: self.attempt,
                generation,
                owner: owner.to_owned(),
                owned: Owned {
                    folder,
                    files: Vec::new(),
                },
            },
        })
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
                return Err(Error::InvalidConfig(format!(
                    "{}'s folder of another run, save or version than {generation}",
                    receipt.owner
                )));
            }
            if owners
                .insert(receipt.owner.clone(), receipt.owned)
                .is_some()
            {
                return Err(Error::InvalidConfig(format!(
                    "two folders of {}",
                    receipt.owner
                )));
            }
        }
        if generation <= self.manifest.generation {
            return Err(Error::InvalidConfig(format!(
                "version {generation}, not past the current {}",
                self.manifest.generation
            )));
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
            return Err(Error::backend(error));
        }
        self.manifest = manifest;
        Ok(())
    }

    /// `owner`'s file `name` of the current version, read once and checked against its length and sha256.
    pub fn read(&self, owner: &str, name: &str) -> Result<TensorFile> {
        self.certain()?;
        let folder = (self.manifest.owners.get(owner))
            .ok_or_else(|| Error::InvalidConfig(format!("no version of {owner} saved")))?;
        let sum = (folder.files.iter().find(|f| f.name == name))
            .ok_or_else(|| Error::InvalidConfig(format!("no {name} in {owner}'s version")))?;
        let path = self.dir.join(&folder.folder).join(name);
        let bytes = fs::read(&path)?;
        if bytes.len() as u64 != sum.len || sum.sha256.as_deref() != Some(&sha256(&bytes)) {
            return Err(Error::InvalidConfig(format!(
                "{} isn't the file the manifest names",
                path.display()
            )));
        }
        Safetensors::parse(bytes)
            .map_err(Error::backend)?
            .to_file()
            .map_err(Error::backend)
    }

    /// Fails if a commit left the manifest on disk unknown: then the run is read and written only once opened again.
    fn certain(&self) -> Result<()> {
        if self.uncertain {
            return Err(Error::InvalidConfig(format!(
                "{}'s manifest is unknown after a failed commit: open the run again",
                self.dir.display()
            )));
        }
        Ok(())
    }

    /// Removes each owner's folders of generations past the manifest's that prove themselves the run's and that owner's.
    fn reconcile(&self) -> Result<()> {
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some((generation, owner)) = folder_of(&name) else {
                continue;
            };
            let proof = format!("{}\n{owner}\n", self.manifest.id);
            let path = entry.path();
            if generation > self.manifest.generation
                && fs::read_to_string(path.join(PROOF)).is_ok_and(|p| p == proof)
            {
                fs::remove_dir_all(path)?;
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
    owner: String,
    owned: Owned,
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
            return Err(Error::InvalidConfig(format!(
                "a file named {name:?} in an owner's folder"
            )));
        }
        // Never over another, also one the file system takes for the same name.
        let (len, sha256) =
            save_new(&self.staging.path().join(name), file).map_err(Error::backend)?;
        files.push(FileSum {
            name: name.to_owned(),
            len,
            sha256: Some(sha256),
        });
        Ok(())
    }

    /// Publishes the folder, synced.
    pub fn publish(self) -> Result<Receipt> {
        File::open(self.staging.path())?.sync_all()?;
        self.staging
            .publish()
            .map_err(Error::backend)?
            .finish()
            .map_err(Error::backend)?;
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
    let bytes = fs::read(&path)?;
    let refused = |why: String| Error::InvalidConfig(format!("{}: {why}", path.display()));
    let Format { format } = serde_json::from_slice(&bytes).map_err(|e| refused(e.to_string()))?;
    if format != FORMAT {
        return Err(refused(format!("format {format}, not {FORMAT}")));
    }
    let manifest: Manifest = serde_json::from_slice(&bytes).map_err(|e| refused(e.to_string()))?;
    for (owner, owned) in &manifest.owners {
        if owned.folder != folder_name(manifest.generation, owner) || !plain_name(owner) {
            return Err(refused(format!("{owner}'s folder {}", owned.folder)));
        }
        let mut names = BTreeSet::new();
        for file in &owned.files {
            let plain = plain_name(&file.name) && ![PROOF, STAGED].contains(&file.name.as_str());
            if !plain || !names.insert(&file.name) || file.sha256.is_none() {
                return Err(refused(format!("{owner}'s file {:?}", file.name)));
            }
        }
    }
    Ok(manifest)
}

fn json(manifest: &Manifest) -> Result<Vec<u8>> {
    serde_json::to_vec_pretty(manifest).map_err(|e| Error::Backend(e.to_string()))
}
