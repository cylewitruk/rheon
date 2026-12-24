//! The kind `table-rows`: rows of tables read from shards on disk, past the system's cache.
//!
//! The tables are one matrix, split into shards of equal rows. They are made up (`made_up`): the matrix's rows padded to a multiple of
//! `divisible`, each shard a safetensors file of one tensor, `rows`, each row's bytes a function of its place and the seed, kept in
//! `folder` apart from the inputs and made once for their settings. Or they are a checkpoint's (`checkpoint`): tensors named
//! `tensor` with the shard's number for `{}`, in the safetensors files of `dir`, with the tables' sizes and first rows in its tensors
//! `sizes` and `offsets` (`i64`). Inputs: `trace.safetensors`, each sample's places, `places` (`[samples, token rows, tables]`, `u32`),
//! a draw per table within its rows. Its output is the rows' bytes, `rows`.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufWriter, Read as _, Write as _},
    os::unix::fs::FileExt as _,
    path::{Path, PathBuf},
};

use crate::{CaseError, Error, Result, RunError, TableError};
use rheon_bench::{protocol::Verdict, stats::Draws};
use rheon_core::DType;
use serde::Deserialize;
use sha2::{Digest as _, Sha256};

use crate::parts::{Named, open, save};

/// The name of this kind.
pub const KIND: &str = "table-rows";

/// What a case says.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// Where the tables are.
    pub tables: Source,
    /// Rows of tokens per sample: each reads a row of each table.
    pub token_rows: usize,
    /// Decides the places.
    pub seed: u64,
}

/// Where the tables are.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "snake_case", tag = "source")]
pub enum Source {
    /// In made-up shards.
    MadeUp(Shards),
    /// In a checkpoint's.
    Checkpoint(Stored),
}

/// A checkpoint's tables.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stored {
    /// Its folder.
    pub dir: PathBuf,
    /// The shards' tensors, with the shard's number for `{}`.
    pub tensor: String,
    /// Shards.
    pub count: usize,
    /// The tensors of the tables' sizes and first rows.
    pub sizes: String,
    pub offsets: String,
}

/// Where tables' rows are, whatever made them.
#[derive(Clone, Debug)]
pub struct Layout {
    /// The files.
    pub files: Vec<PathBuf>,
    /// Each shard's file, and where its rows start there.
    pub shards: Vec<(usize, u64)>,
    /// Rows of a shard.
    pub shard_rows: usize,
    /// Bytes of a row.
    pub row_bytes: usize,
    /// Each table's first row in the matrix, and its rows.
    pub tables: Vec<(usize, usize)>,
}

impl Layout {
    /// The file and the place of matrix row `row`.
    pub fn place(&self, row: usize) -> (usize, u64) {
        let (file, start) = self.shards[row / self.shard_rows];
        (
            file,
            start + ((row % self.shard_rows) * self.row_bytes) as u64,
        )
    }
}

/// The longest header that a safetensors file may have.
const HEADER: u64 = 100 << 20;

/// A safetensors file's tensors, with their bytes within the file, each checked to be as long as its type and shape say and within the
/// file.
fn tensors(path: &Path) -> Result<BTreeMap<String, Entry>> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    let mut len = [0; 8];
    file.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    if len > HEADER.min(size - 8) {
        return Err(Error::Table(TableError::Header(path.to_owned(), len)));
    }
    let mut header =
        vec![0; usize::try_from(len).map_err(|_| Error::Table(TableError::Size(len)))?];
    file.read_exact(&mut header)?;
    let start = 8 + len;
    let parsed: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header)?;
    let mut out = BTreeMap::new();
    for (name, entry) in parsed {
        if name == "__metadata__" {
            continue;
        }
        let mut entry: Entry = serde_json::from_value(entry)?;
        let [a, b] = entry.data_offsets;
        let bytes = entry
            .shape
            .iter()
            .try_fold(entry.size()?, |all, d| all.checked_mul(*d));
        let fits = start.checked_add(b).is_some_and(|end| end <= size);
        if !fits || a > b || bytes.and_then(|n| u64::try_from(n).ok()) != Some(b - a) {
            return Err(Error::Table(TableError::Range {
                path: path.to_owned(),
                name,
                shape: entry.shape.into(),
                dtype: entry.dtype.into(),
                offsets: [a, b],
            }));
        }
        entry.data_offsets = [start + a, start + b];
        out.insert(name, entry);
    }
    Ok(out)
}

/// A tensor of a safetensors file: its type, shape and bytes.
#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

impl Entry {
    /// Bytes of a value.
    fn size(&self) -> Result<usize> {
        match self.dtype.as_str() {
            "BF16" | "F16" | "I16" | "U16" => Ok(2),
            "F32" | "I32" | "U32" => Ok(4),
            "F64" | "I64" | "U64" => Ok(8),
            "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Ok(1),
            other => Err(Error::Table(TableError::Type(other.into()))),
        }
    }
}

impl Stored {
    /// Where the checkpoint's tables are. Its shards are of one type and shape, and its tables within them.
    pub fn layout(&self) -> Result<Layout> {
        let mut files = Vec::new();
        let mut found = BTreeMap::new();
        let mut names: Vec<_> = fs::read_dir(&self.dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        names.sort();
        for path in names
            .into_iter()
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        {
            for (name, place) in tensors(&path)? {
                found.insert(name, (files.len(), place));
            }
            files.push(path);
        }
        let get = |name: &str| {
            found
                .get(name)
                .ok_or_else(|| Error::Table(TableError::Missing(self.dir.clone(), name.into())))
        };
        let mut shards = Vec::new();
        let mut kind = None;
        for shard in 0..self.count {
            let (file, entry) = get(&self.tensor.replace("{}", &shard.to_string()))?;
            let this = (entry.dtype.as_str(), entry.shape.as_slice());
            if *kind.get_or_insert(this) != this {
                return Err(Error::Table(TableError::Shard(
                    shard,
                    entry.dtype.clone(),
                    entry.shape.clone(),
                )));
            }
            shards.push((*file, entry.data_offsets[0]));
        }
        let first = &get(&self.tensor.replace("{}", "0"))?.1;
        let [shard_rows, width] = first
            .shape
            .as_slice()
            .try_into()
            .map_err(|_| Error::Table(TableError::Dimensions))?;
        if width == 0 {
            return Err(Error::Table(TableError::Width));
        }
        let longs = |name: &str| -> Result<Vec<usize>> {
            let (file, entry) = get(name)?;
            if entry.dtype != "I64" || entry.shape.len() != 1 {
                return Err(Error::Table(TableError::Row(
                    name.into(),
                    entry.shape.clone(),
                    entry.dtype.clone(),
                )));
            }
            let [a, b] = entry.data_offsets;
            let mut bytes =
                vec![0; usize::try_from(b - a).map_err(|_| Error::Table(TableError::Size(b - a)))?];
            File::open(&files[*file])?.read_exact_at(&mut bytes, a)?;
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|w| {
                    usize::try_from(i64::from_le_bytes(*w))
                        .map_err(|_| Error::Table(TableError::Index(name.into())))
                })
                .collect()
        };
        let (offsets, sizes) = (longs(&self.offsets)?, longs(&self.sizes)?);
        if offsets.len() != sizes.len() || sizes.contains(&0) {
            return Err(Error::Table(TableError::Lengths(offsets, sizes)));
        }
        let tables: Vec<(usize, usize)> = offsets.into_iter().zip(sizes).collect();
        let rows = shard_rows * self.count;
        if let Some(bad) = tables
            .iter()
            .find(|(at, n)| at.checked_add(*n).is_none_or(|end| end > rows))
        {
            return Err(Error::Table(TableError::Bounds(*bad, rows)));
        }
        Ok(Layout {
            files,
            shards,
            shard_rows,
            row_bytes: width * first.size()?,
            tables,
        })
    }
}

impl Source {
    /// Where its tables are, made if they are made up and not there yet.
    pub fn layout(&self) -> Result<Layout> {
        match self {
            Self::MadeUp(shards) => {
                let folder = shards.make()?;
                Ok(Layout {
                    files: (0..shards.count).map(|f| shards.file(&folder, f)).collect(),
                    shards: (0..shards.count)
                        .map(|f| (f, shards.header(shards.held(f)).len() as u64))
                        .collect(),
                    shard_rows: shards.per_file(),
                    row_bytes: shards.row_bytes,
                    tables: (0..shards.tables)
                        .map(|t| (t * shards.table_rows, shards.table_rows))
                        .collect(),
                })
            }
            Self::Checkpoint(stored) => stored.layout(),
        }
    }

    /// The bytes of matrix row `row`, from its formula, or read as any file is.
    pub fn row(&self, layout: &Layout, row: usize) -> Result<Vec<u8>> {
        match self {
            Self::MadeUp(shards) => Ok(shards.row(row)),
            Self::Checkpoint(_) => {
                let (file, at) = layout.place(row);
                let mut bytes = vec![0; layout.row_bytes];
                File::open(&layout.files[file])?.read_exact_at(&mut bytes, at)?;
                Ok(bytes)
            }
        }
    }
}

/// The layout of the shards, and where they are kept.
#[derive(Clone, Debug, Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Shards {
    /// Tables.
    pub tables: usize,
    /// Rows of each table.
    pub table_rows: usize,
    /// Bytes of a row.
    pub row_bytes: usize,
    /// Files.
    pub count: usize,
    /// The matrix's rows are a multiple of this.
    pub divisible: usize,
    /// Decides the rows' bytes.
    pub seed: u64,
    /// Where shards are kept, each layout in a folder of its own.
    pub folder: PathBuf,
}

impl Shards {
    /// Rows of the matrix, padded.
    pub const fn rows(&self) -> usize {
        (self.tables * self.table_rows).next_multiple_of(self.divisible)
    }

    /// Rows of each file.
    pub const fn per_file(&self) -> usize {
        self.rows().div_ceil(self.count)
    }

    /// The folder of this layout.
    pub fn place(&self) -> Result<PathBuf> {
        let decides = serde_json::to_vec(&(
            self.tables,
            self.table_rows,
            self.row_bytes,
            self.count,
            self.divisible,
            self.seed,
        ))?;
        let name: String = Sha256::digest(decides)
            .iter()
            .take(8)
            .map(|b| format!("{b:02x}"))
            .collect();
        Ok(self.folder.join(name))
    }

    /// File `file`'s path.
    pub fn file(&self, folder: &Path, file: usize) -> PathBuf {
        folder.join(format!("shard-{file:04}.safetensors"))
    }

    /// The bytes of row `row` of the matrix.
    pub fn row(&self, row: usize) -> Vec<u8> {
        let mut draws = Draws::new(self.seed ^ (row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut out = Vec::with_capacity(self.row_bytes);
        while out.len() < self.row_bytes {
            out.extend(draws.next().to_le_bytes());
        }
        out.truncate(self.row_bytes);
        out
    }

    /// The header of file `file`, which holds `rows` rows: a safetensors header of one tensor, `rows`, of bytes.
    pub fn header(&self, rows: usize) -> Vec<u8> {
        let json = format!(
            "{{\"rows\":{{\"dtype\":\"U8\",\"shape\":[{rows},{}],\"data_offsets\":[0,{}]}}}}",
            self.row_bytes,
            rows * self.row_bytes
        );
        let mut json = json.into_bytes();
        json.resize(json.len().next_multiple_of(8), b' ');
        let mut header = (json.len() as u64).to_le_bytes().to_vec();
        header.extend(json);
        header
    }

    /// Rows of file `file`.
    pub fn held(&self, file: usize) -> usize {
        self.per_file()
            .min(self.rows().saturating_sub(file * self.per_file()))
    }

    /// Makes the files, unless they are there, past the system's cache.
    pub fn make(&self) -> Result<PathBuf> {
        let folder = self.place()?;
        if folder.exists() {
            return Ok(folder);
        }
        // Made apart, by this process alone, and put in place whole; if another was faster, its are used.
        let making = folder.with_extension(format!("{}.making", std::process::id()));
        if making.exists() {
            fs::remove_dir_all(&making)?;
        }
        fs::create_dir_all(&making)?;
        for file in 0..self.count {
            let opened = File::create(self.file(&making, file))?;
            skip_cache(&opened)?;
            let mut out = BufWriter::with_capacity(1 << 22, opened);
            let held = self.held(file);
            out.write_all(&self.header(held))?;
            for row in file * self.per_file()..file * self.per_file() + held {
                out.write_all(&self.row(row))?;
            }
            out.flush()?;
        }
        if let Err(error) = fs::rename(&making, &folder) {
            fs::remove_dir_all(&making)?;
            if !folder.exists() {
                return Err(error.into());
            }
        }
        Ok(folder)
    }
}

/// Reads `file` past the system's cache from now on, without reading ahead.
pub fn skip_cache(file: &File) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd as _;
        for flag in [libc::F_NOCACHE, libc::F_RDAHEAD] {
            let value = i32::from(flag == libc::F_NOCACHE);
            // SAFETY: the descriptor is the file's own and open, and the call takes no memory.
            if unsafe { libc::fcntl(file.as_raw_fd(), flag, value) } == -1 {
                return Err(std::io::Error::last_os_error().into());
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = file;
    Ok(())
}

/// Drops the system's cached pages of `file`, of `len` bytes, so that reads go to the disk.
pub fn evict(file: &File, len: u64) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd as _;
        let len = usize::try_from(len).map_err(|_| Error::Table(TableError::Size(len)))?;
        if len == 0 {
            return Ok(());
        }
        // SAFETY: a read-only shared map of the whole file, which nothing reads, unmapped before this returns.
        unsafe {
            let map = libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            );
            if map == libc::MAP_FAILED {
                return Err(std::io::Error::last_os_error().into());
            }
            let done = libc::msync(map, len, libc::MS_INVALIDATE);
            libc::munmap(map, len);
            if done != 0 {
                return Err(std::io::Error::last_os_error().into());
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (file, len);
    Ok(())
}

/// Makes the inputs of `case` in `folder`, and the shards, if they are made up and not there.
pub fn generate(case: &Case, samples: usize, folder: &Path) -> Result<()> {
    let layout = case.tables.layout()?;
    let mut draws = Draws::new(case.seed);
    let mut places = Vec::new();
    for _ in 0..samples * case.token_rows {
        for (first, rows) in &layout.tables {
            let place = first + draws.below(*rows);
            places.extend(
                u32::try_from(place)
                    .map_err(|_| Error::Case(CaseError::Place(place)))?
                    .to_le_bytes(),
            );
        }
    }
    let shape = [samples, case.token_rows, layout.tables.len()];
    save(
        &folder.join("trace.safetensors"),
        &[Named::new("places", DType::U32, &shape, places)],
    )
}

/// Every sample's places, as the trace in `folder` has them.
pub fn places(folder: &Path) -> Result<Vec<usize>> {
    let file = open(&folder.join("trace.safetensors"))?;
    let view = file
        .get("places")
        .ok_or_else(|| Error::Case(CaseError::Tensor("places".into())))?;
    Ok(view
        .bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w) as usize)
        .collect())
}

/// Checks the kept outputs: every row's bytes, as its place says.
pub fn check(
    case: &Case,
    folder: &Path,
    outputs: &[rheon_bench::protocol::Output],
) -> Result<Verdict> {
    let layout = case.tables.layout()?;
    let all = places(folder)?;
    let each = case.token_rows * layout.tables.len();
    for output in outputs {
        let file = open(&output.file)?;
        let view = file
            .get("rows")
            .ok_or_else(|| Error::Case(CaseError::Tensor("rows".into())))?;
        let mine = all
            .get(output.id * each..(output.id + 1) * each)
            .ok_or(Error::Run(RunError::Sample(output.id)))?;
        let mut want = Vec::new();
        for place in mine {
            want.extend(case.tables.row(&layout, *place)?);
        }
        if view.bytes() != want {
            return Ok(Verdict {
                right: false,
                distance: None,
                notes: format!("sample {} read other bytes", output.id),
            });
        }
    }
    Ok(Verdict {
        right: true,
        distance: Some(0.0),
        notes: "every byte".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tensor: its name, type, shape and bytes.
    type Tensor = (&'static str, &'static str, Vec<usize>, Vec<u8>);

    /// Writes a safetensors file of `tensors`.
    fn write(path: &Path, tensors: &[Tensor]) {
        let (mut header, mut data) = (serde_json::Map::new(), Vec::<u8>::new());
        for (name, dtype, shape, bytes) in tensors {
            let at = data.len();
            data.extend(bytes);
            header.insert(
                (*name).to_owned(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [at, data.len()]}),
            );
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        out.extend(data);
        fs::write(path, out).unwrap();
    }

    fn longs(values: &[i64]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn stored(dir: &Path) -> Stored {
        Stored {
            dir: dir.to_owned(),
            tensor: "t.{}".into(),
            count: 2,
            sizes: "sizes".into(),
            offsets: "offsets".into(),
        }
    }

    #[test]
    fn rows_are_found_at_their_types_stride() {
        let dir = tempfile::tempdir().unwrap();
        // Two shards of 3 rows of 2 `f32`s, in two files; row `r`'s values are `r` and `r + 0.5`.
        let rows = |from: u32| -> Vec<u8> {
            (from..from + 3)
                .flat_map(|r| [r as f32, r as f32 + 0.5])
                .flat_map(f32::to_le_bytes)
                .collect()
        };
        write(
            &dir.path().join("a.safetensors"),
            &[
                ("t.0", "F32", vec![3, 2], rows(0)),
                ("offsets", "I64", vec![2], longs(&[0, 2])),
            ],
        );
        write(
            &dir.path().join("b.safetensors"),
            &[
                ("sizes", "I64", vec![2], longs(&[2, 4])),
                ("t.1", "F32", vec![3, 2], rows(3)),
            ],
        );
        let source = Source::Checkpoint(stored(dir.path()));
        let layout = source.layout().unwrap();
        assert_eq!(
            (layout.row_bytes, layout.tables.clone()),
            (8, vec![(0, 2), (2, 4)])
        );
        for r in 0..6_u32 {
            let want: Vec<u8> = [r as f32, r as f32 + 0.5]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            assert_eq!(source.row(&layout, r as usize).unwrap(), want, "row {r}");
        }
    }

    #[test]
    fn wrong_shards_tables_and_headers_are_refused() {
        let cases: [(&str, Vec<Tensor>); 7] = [
            (
                "rows of no values",
                vec![
                    ("t.0", "BF16", vec![3, 0], vec![]),
                    ("t.1", "BF16", vec![3, 0], vec![]),
                ],
            ),
            (
                "fewer sizes than offsets",
                vec![
                    ("offsets", "I64", vec![2], longs(&[0, 1])),
                    ("sizes", "I64", vec![1], longs(&[1])),
                ],
            ),
            (
                "a table of no rows",
                vec![("sizes", "I64", vec![1], longs(&[0]))],
            ),
            (
                "a short tensor",
                vec![("t.0", "BF16", vec![3, 2], vec![0; 8])],
            ),
            (
                "shards of two types",
                vec![
                    ("t.0", "BF16", vec![3, 2], vec![0; 12]),
                    ("t.1", "F32", vec![3, 2], vec![0; 24]),
                ],
            ),
            (
                "a table past the rows",
                vec![
                    ("t.0", "BF16", vec![3, 2], vec![0; 12]),
                    ("t.1", "BF16", vec![3, 2], vec![0; 12]),
                    ("sizes", "I64", vec![1], longs(&[7])),
                ],
            ),
            (
                "sizes of another type",
                vec![
                    ("t.0", "BF16", vec![3, 2], vec![0; 12]),
                    ("t.1", "BF16", vec![3, 2], vec![0; 12]),
                    ("sizes", "I32", vec![2], vec![0; 8]),
                ],
            ),
        ];
        for (what, tensors) in cases {
            let dir = tempfile::tempdir().unwrap();
            let mut tensors = tensors;
            if !tensors.iter().any(|t| t.0 == "offsets") {
                tensors.push(("offsets", "I64", vec![1], longs(&[0])));
            }
            if !tensors.iter().any(|t| t.0 == "sizes") {
                tensors.push(("sizes", "I64", vec![1], longs(&[1])));
            }
            for shard in ["t.0", "t.1"] {
                if !tensors.iter().any(|t| t.0 == shard) {
                    tensors.push((shard, "BF16", vec![3, 2], vec![0; 12]));
                }
            }
            write(&dir.path().join("a.safetensors"), &tensors);
            assert!(stored(dir.path()).layout().is_err(), "{what}");
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.safetensors");
        fs::write(&path, [u64::MAX.to_le_bytes().as_slice(), b"{}"].concat()).unwrap();
        assert!(tensors(&path).is_err(), "a header longer than the file");
    }
}
