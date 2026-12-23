//! A migration's model: every tensor of the source that isn't an expert's, written as it is into shards of its own, and the
//! source's other files, copied.

use std::{
    borrow::Cow,
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, HashSet},
    fs::{self, File},
    io::{self, BufWriter},
    os::unix::fs::FileExt as _,
    path::{Path, PathBuf},
};

use rheon_core::{Error, ExpertCatalog, Experts, Files, FromFiles, QuantFormat as _, Result};
use rheon_experts::Ways;
use rheon_weights_safetensors::{FileSum, Laid, Places, Streaming};
use serde_json::Value;

use super::{
    CHUNK, Hashing, INDEX, MANIFEST, Model, OWNER, PADDING, Sum, Writing, checksum_of,
    expert_names, hash_file, header_sum, manifest, origin_of_files, refused,
};
use crate::matrices_of;

/// One of a folder's tensors as laid out in its shard, and that shard, of [`Places::files`].
struct Other {
    laid: Laid,
    file: usize,
}

/// The tensor named `name` in `places`, of a [`DType`](rheon_core::DType) or of a type the format sizes.
fn other(places: &Places, name: &str) -> Option<Other> {
    match (places.get(name), places.raw(name)) {
        (Some(place), _) => Some(Other {
            laid: Laid::new(name, place.desc, place.range),
            file: place.file,
        }),
        (None, Some(raw)) => Some(Other {
            laid: Laid {
                name: name.to_owned(),
                dtype: raw.dtype.to_owned(),
                shape: raw.shape.to_vec(),
                range: raw.range,
            },
            file: raw.file,
        }),
        (None, None) => None,
    }
}

/// The shards of the folder in `dir` that an earlier migration laid experts out in, whose padding isn't the model's: none for a
/// folder without a manifest.
fn padded(dir: &Path) -> Result<BTreeSet<String>> {
    match fs::symlink_metadata(dir.join(MANIFEST)) {
        Ok(_) => Ok(manifest(dir)?
            .shards
            .into_iter()
            .map(|shard| shard.name)
            .collect()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(BTreeSet::new()),
        Err(error) => Err(error.into()),
    }
}

/// The tensors of the folder in `dir`, whose headers are `places`, that aren't experts', in name order: all but those of `catalog`'s
/// experts in any of `ways`, also one that the folder isn't read in, and the padding of an earlier migration's expert shards. A tensor
/// named like padding anywhere else is refused.
fn others<X: Experts>(
    (catalog, ways): (&ExpertCatalog<X>, &Ways),
    dir: &Path,
    places: &Places,
) -> Result<Vec<Other>> {
    let mut experts = HashSet::new();
    for way in ways.every() {
        for name in matrices_of(catalog).into_iter().flatten() {
            experts.extend([way.housed(name), way.stored(name)].map(Cow::into_owned));
        }
    }
    let of_expert = |name: &str| {
        // A stack may be a tensor of no part's name.
        experts.contains(name)
            || X::Quant::matrix_of(name).is_some_and(|name| experts.contains(name))
    };
    let padded = padded(dir)?;
    let mut others = Vec::new();
    for (name, file) in places.tensors() {
        if of_expert(name) {
            continue;
        }
        if name.starts_with(PADDING) {
            if padded.contains(&places.files()[file]) {
                continue;
            }
            return Err(refused(
                dir,
                &format!("its tensor {name} is named like this tool's padding"),
            ));
        }
        others.extend(other(places, name));
    }
    others.sort_by(|a, b| a.laid.name.cmp(&b.laid.name));
    Ok(others)
}

/// The source shards' metadata, as one: refused if two shards give one key different values.
fn metadata(dir: &Path, places: &Places) -> Result<BTreeMap<String, String>> {
    let mut all = BTreeMap::new();
    for file in 0..places.files().len() {
        for (key, value) in places.metadata(file).into_iter().flatten() {
            if all
                .insert(key.clone(), value.clone())
                .is_some_and(|was| was != *value)
            {
                return Err(refused(
                    dir,
                    &format!("its shards' metadata give {key} different values"),
                ));
            }
        }
    }
    Ok(all)
}

/// The metadata of the source in `source`'s shards, as one.
pub fn metadata_of(source: &Path) -> Result<BTreeMap<String, String>> {
    metadata(source, &Places::read(source).map_err(Error::backend)?)
}

/// The format that the files of the source in `source`, whose shards' metadata is `metadata`, say its matrices are stored in, as a copy's
/// will, which has them too.
pub fn format_of<Q: FromFiles>(source: &Path, metadata: &BTreeMap<String, String>) -> Result<Q> {
    let path = source.join("config.json");
    let config = match fs::read(&path) {
        Ok(text) => serde_json::from_slice(&text)
            .map_err(|error| refused(source, &format!("its config.json: {error}")))?,
        Err(error) if error.kind() == io::ErrorKind::NotFound => Value::Null,
        Err(error) => return Err(error.into()),
    };
    let files = Files {
        config,
        metadata: vec![metadata],
    };
    Q::from_files(&files, None)
}

/// The model of the source in `source` written into `staging` as `writing` says, but for `experts`, its catalog and every way it may
/// keep them in: its other tensors in name order, a new shard once `shard_bytes` would be passed, `metadata` in each header, each read back against its checksum with checksums; its other files
/// copied. The model, and each other tensor's shard.
pub fn write<X: Experts>(
    experts: (&ExpertCatalog<X>, &Ways),
    source: &Path,
    staging: &Path,
    metadata: &BTreeMap<String, String>,
    writing: &Writing,
) -> Result<(Model, BTreeMap<String, String>)> {
    let (places, files) = Places::open(source).map_err(Error::backend)?;
    let mut input = origin_of_files(places.files(), &files)?;
    if writing.checksums {
        for (sum, file) in input.iter_mut().zip(&files) {
            sum.sha256 = Some(checksum_of(file, &source.join(&sum.name))?);
        }
    }
    let others = others(experts, source, &places)?;
    let mut shards: Vec<Vec<&Other>> = Vec::new();
    let mut bytes = 0;
    for other in &others {
        let len = other.laid.range.end - other.laid.range.start;
        if shards.is_empty() || (bytes > 0 && bytes + len > writing.shard_bytes) {
            shards.push(Vec::new());
            bytes = 0;
        }
        shards.last_mut().expect("one at least").push(other);
        bytes += len;
    }
    let count = shards.len();
    let (mut weights, mut index) = (Vec::with_capacity(count), BTreeMap::new());
    let mut chunk = vec![0; CHUNK];
    for (n, shard) in shards.iter().enumerate() {
        let name = format!("weights-{:05}-of-{count:05}.safetensors", n + 1);
        let path = staging.join(&name);
        let mut end = 0;
        let laid: Vec<Laid> = (shard.iter())
            .map(|other| {
                let start = end;
                end += other.laid.range.end - other.laid.range.start;
                Laid {
                    range: start..end,
                    ..other.laid.clone()
                }
            })
            .collect();
        let out = Hashing::new(BufWriter::new(File::create(&path)?), writing.checksums);
        let mut file = Streaming::new(out, &laid, metadata, 8).map_err(Error::backend)?;
        for other in shard {
            let range = &other.laid.range;
            let mut at = range.start;
            while at < range.end {
                let len = usize::try_from(range.end - at).map_or(CHUNK, |left| left.min(CHUNK));
                files[other.file].read_exact_at(&mut chunk[..len], at)?;
                file.write(&chunk[..len]).map_err(Error::backend)?;
                at += len as u64;
            }
            index.insert(other.laid.name.clone(), name.clone());
        }
        let (writer, sha256) = file.finish().map_err(Error::backend)?.finish();
        writer
            .into_inner()
            .map_err(io::IntoInnerError::into_error)?
            .sync_all()?;
        if let Some(sha256) = &sha256
            && hash_file(&path, &[])?.1 != *sha256
        {
            return Err(refused(
                staging,
                &format!("{name} reads back unlike what was written"),
            ));
        }
        weights.push(Sum {
            name: name.clone(),
            len: fs::metadata(&path)?.len(),
            header: header_sum(&path)?,
            sha256,
        });
    }
    let files = copy(source, staging, writing.checksums)?;
    let model = Model {
        input,
        weights,
        files,
    };
    Ok((model, index))
}

/// Checks that `source` is the folder `model` was migrated from, as its copy in `dir` records: the same shards, by names, lengths,
/// header hashes, and checksums where recorded.
pub fn input(dir: &Path, source: &Path, model: &Model) -> Result<()> {
    let (places, files) = Places::open(source).map_err(Error::backend)?;
    let mut theirs = origin_of_files(places.files(), &files)?;
    for (sum, file) in theirs.iter_mut().zip(&files) {
        let summed = (model.input.iter()).any(|it| it.name == sum.name && it.sha256.is_some());
        if summed {
            sum.sha256 = Some(checksum_of(file, &source.join(&sum.name))?);
        }
    }
    let mut recorded = model.input.clone();
    recorded.sort_by(|a, b| a.name.cmp(&b.name));
    theirs.sort_by(|a, b| a.name.cmp(&b.name));
    if theirs != recorded {
        return Err(refused(
            dir,
            "its source isn't the folder it was migrated from",
        ));
    }
    Ok(())
}

/// Checks the copy in `dir`, whose headers are `places`: its model's shards hold no expert's tensor and no padding.
pub fn check<X: Experts>(
    dir: &Path,
    catalog: &ExpertCatalog<X>,
    places: &Places,
    model: &Model,
) -> Result<()> {
    let experts = expert_names(catalog, catalog.keys())?;
    let shards: BTreeSet<&str> = model.weights.iter().map(|sum| sum.name.as_str()).collect();
    let misplaced = (places.tensors()).find(|(name, file)| {
        shards.contains(places.files()[*file].as_str())
            && (experts.contains(*name) || name.starts_with(PADDING))
    });
    if let Some((name, _)) = misplaced {
        return Err(refused(
            dir,
            &format!("its other weights' shards hold {name}"),
        ));
    }
    Ok(())
}

/// Whether the entry `name` of a folder, at its top if `top`, is one a migration doesn't copy: a shard file, or at the top, an index,
/// a manifest, or this tool's own lock, staging or owner names.
fn skipped(name: &str, top: bool) -> bool {
    let extension = |ext: &str| Path::new(name).extension().is_some_and(|it| it == ext);
    extension("safetensors")
        || (top
            && ([INDEX, MANIFEST, OWNER].contains(&name)
                || (name.starts_with('.') && (extension("lock") || name.contains(".staging.")))))
}

/// The other files of the folder in `dir`, by their paths within it (with `/` between parts), in order: every regular file under
/// it, links to files followed, links to folders skipped, but for those [`skipped`], which aren't entered either.
fn files(dir: &Path) -> Result<Vec<(String, PathBuf)>> {
    let mut found = Vec::new();
    let mut folders = vec![(String::new(), dir.to_path_buf())];
    while let Some((prefix, folder)) = folders.pop() {
        for entry in fs::read_dir(&folder)? {
            let entry = entry?;
            let name = entry.file_name().into_string().map_err(|name| {
                refused(
                    dir,
                    &format!("{} isn't a name a manifest can hold", name.display()),
                )
            })?;
            if skipped(&name, prefix.is_empty()) {
                continue;
            }
            let (path, relative) = (entry.path(), format!("{prefix}{name}"));
            let kind = fs::metadata(&path)?;
            if kind.is_dir() {
                if !entry.file_type()?.is_symlink() {
                    folders.push((format!("{relative}/"), path));
                }
            } else if kind.is_file() {
                found.push((relative, path));
            }
        }
    }
    found.sort();
    Ok(found)
}

/// The source's other files copied into `staging`, every folder made synced, deepest first: each file's identity, with its
/// checksum if `checksums`.
fn copy(source: &Path, staging: &Path, checksums: bool) -> Result<Vec<FileSum>> {
    let mut sums = Vec::new();
    let mut made = BTreeSet::new();
    for (relative, path) in files(source)? {
        let to = staging.join(&relative);
        if let Some(parent) = to.parent() {
            fs::create_dir_all(parent)?;
            let ancestors = parent.ancestors().take_while(|folder| *folder != staging);
            made.extend(ancestors.map(Path::to_path_buf));
        }
        let len = fs::copy(&path, &to)?;
        File::open(&to)?.sync_all()?;
        let sha256 =
            (checksums.then(|| hash_file(&to, &[])).transpose()?).map(|(_, sha256, _)| sha256);
        sums.push(FileSum {
            name: relative,
            len,
            sha256,
        });
    }
    let mut made: Vec<PathBuf> = made.into_iter().collect();
    made.sort_by_key(|folder| Reverse(folder.components().count()));
    for folder in made {
        File::open(folder)?.sync_all()?;
    }
    Ok(sums)
}

/// Whether `ours` at `a` and `theirs` at `b` hold the same `len` bytes, compared a chunk at a time through `scratch`.
fn same(
    (ours, a): (&File, u64),
    (theirs, b): (&File, u64),
    len: u64,
    scratch: &mut (Vec<u8>, Vec<u8>),
) -> Result<bool> {
    let mut at = 0;
    while at < len {
        let n = usize::try_from(len - at).map_or(CHUNK, |left| left.min(CHUNK));
        ours.read_exact_at(&mut scratch.0[..n], a + at)?;
        theirs.read_exact_at(&mut scratch.1[..n], b + at)?;
        if scratch.0[..n] != scratch.1[..n] {
            return Ok(false);
        }
        at += n as u64;
    }
    Ok(true)
}

/// Checks the model of the copy in `dir` against the source in `source`: the same other tensors, of the same types, shapes and
/// bytes, and the same other files, of their recorded lengths, byte for byte; and their checksums, where `model` holds them.
pub fn verify<X: Experts>(
    dir: &Path,
    experts: (&ExpertCatalog<X>, &Ways),
    source: &Path,
    model: &Model,
) -> Result<()> {
    let changed = |what: &str| refused(dir, &format!("{what} has changed"));
    let (theirs, their_files) = Places::open(source).map_err(Error::backend)?;
    let (ours, our_files) = Places::open(dir).map_err(Error::backend)?;
    let shards: BTreeSet<&str> = model.weights.iter().map(|sum| sum.name.as_str()).collect();
    let names: BTreeSet<&str> = (ours.tensors())
        .filter(|(_, file)| shards.contains(ours.files()[*file].as_str()))
        .map(|(name, _)| name)
        .collect();
    let others = others(experts, source, &theirs)?;
    if !names
        .iter()
        .copied()
        .eq(others.iter().map(|other| other.laid.name.as_str()))
    {
        return Err(changed("its other weights' list"));
    }
    let mut scratch = (vec![0; CHUNK], vec![0; CHUNK]);
    for their in &others {
        let name = &their.laid.name;
        let Some(here) = other(&ours, name) else {
            return Err(changed(name));
        };
        let (mine, yours) = (&here.laid.range, &their.laid.range);
        let len = mine.end - mine.start;
        let alike = (&here.laid.dtype, &here.laid.shape) == (&their.laid.dtype, &their.laid.shape)
            && len == yours.end - yours.start;
        let (ours, theirs) = (
            (&our_files[here.file], mine.start),
            (&their_files[their.file], yours.start),
        );
        if !alike || !same(ours, theirs, len, &mut scratch)? {
            return Err(changed(name));
        }
    }
    for shard in &model.weights {
        if let Some(summed) = &shard.sha256
            && hash_file(&dir.join(&shard.name), &[])?.1 != *summed
        {
            return Err(changed(&shard.name));
        }
    }
    let (theirs, ours) = (files(source)?, files(dir)?);
    let listed = model.files.iter().map(|file| file.name.as_str());
    if !theirs
        .iter()
        .map(|(name, _)| name.as_str())
        .eq(listed.clone())
        || !ours.iter().map(|(name, _)| name.as_str()).eq(listed)
    {
        return Err(changed("its files' list"));
    }
    for (((_, mine), (_, their)), summed) in ours.iter().zip(&theirs).zip(&model.files) {
        let (mine, their) = (File::open(mine)?, File::open(their)?);
        let len = mine.metadata()?.len();
        if len != summed.len
            || their.metadata()?.len() != len
            || !same((&mine, 0), (&their, 0), len, &mut scratch)?
        {
            return Err(changed(&summed.name));
        }
        if let Some(sha256) = &summed.sha256
            && checksum_of(&mine, &dir.join(&summed.name))? != *sha256
        {
            return Err(changed(&summed.name));
        }
    }
    Ok(())
}
