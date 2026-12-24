//! Rows of a table stored in shards: one matrix, its rows split over 2-D tensors of a checkpoint's files, read by many threads past
//! the system's cache, a window around each row, and the popular ones kept in memory.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt,
    fs::File,
    ops::Range,
    os::unix::fs::FileExt as _,
    panic::{self, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, PoisonError,
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use rheon_core::{DType, Error, GatherRows, Result, TableRows, TensorDesc};
use rheon_weights_safetensors::Places;

use crate::{FileRead, Located, located, skip_cache};

/// The table shards or reader settings are invalid.
#[derive(Debug, thiserror::Error)]
pub enum TableError {
    /// A named shard is absent.
    #[error("no {name} in {path:?}")]
    Missing {
        /// Name in the input.
        name: String,
        /// Source path.
        path: PathBuf,
    },
    /// The shard is not a matrix.
    #[error("{name} is {desc:?}, not rows")]
    Dimensions {
        /// Name in the input.
        name: String,
        /// Tensor descriptor.
        desc: TensorDesc,
    },
    /// Type or width differs from earlier shards.
    #[error("{name} is {desc:?}, unlike the shards before")]
    Incompatible {
        /// Name in the input.
        name: String,
        /// Tensor descriptor.
        desc: TensorDesc,
        /// Stored scalar name.
        raw: Option<String>,
    },
    /// The cumulative row count overflows.
    #[error("rows past 2^64 at {name}")]
    Rows {
        /// Name in the input.
        name: String,
    },
    /// The table has no shards.
    #[error("a table of no shards")]
    Empty,
    /// Rows must have a representable, non-zero byte count.
    #[error("rows of {width} values of {dtype:?}")]
    Width {
        /// Row width.
        width: usize,
        /// Element type.
        dtype: DType,
    },
    /// The window cannot fit the scratch space.
    #[error("windows of {bytes} bytes")]
    Scratch {
        /// Byte count.
        bytes: usize,
    },
}

/// A row gather failed.
#[derive(Debug, thiserror::Error)]
pub enum GatherError {
    /// A reader panicked while gathering rows.
    #[error("a reader of table rows failed")]
    Panicked,
    /// The row is outside the table.
    #[error("row {row} of {rows}")]
    Row {
        /// Row index.
        row: u64,
        /// Number of rows.
        rows: u64,
    },
    /// The gathered byte count overflows.
    #[error("{rows} rows")]
    Size {
        /// Number of rows.
        rows: usize,
    },
    /// The output length differs from the requested size.
    #[error("{bytes} bytes for {rows} rows of {row_bytes}")]
    Output {
        /// Byte count.
        bytes: usize,
        /// Number of rows.
        rows: usize,
        /// Row bytes.
        row_bytes: usize,
    },
    /// No reader or cache provided the requested row.
    #[error("row {id}, neither read nor held")]
    Missing {
        /// Identifier.
        id: u64,
    },
    /// The physical range cannot be addressed.
    #[error("window {range:?} exceeds usize")]
    Range {
        /// Requested range.
        range: Range<u64>,
    },
    /// The read exceeds the scratch buffer.
    #[error("a window of {len} bytes")]
    Window {
        /// Requested length.
        len: usize,
    },
    /// Reading a row from its shard failed.
    #[error("row {row}: {source}")]
    Read {
        /// Row index.
        row: u64,
        /// Original failure.
        source: FileRead,
    },
}

/// The most bytes that a reader keeps for its windows.
const MOST_SCRATCH: usize = 1 << 30;

/// How a [`DiskRows`] reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    /// Bytes read around each row, aligned to its file; a row alone if no more than its bytes.
    pub window: usize,
    /// Threads that read.
    pub threads: usize,
    /// Bytes of rows kept in memory, the least recently used dropped first.
    pub budget: usize,
}

/// One table's rows, from its shards. Its cache is its own, so one store is one table of one checkpoint. Clones share it.
#[derive(Clone)]
pub struct DiskRows(Arc<Inner>);

struct Inner {
    shared: Arc<Shared>,
    workers: Vec<mpsc::Sender<Arc<Job>>>,
    cache: Mutex<Cache>,
    /// Rows asked for that were in memory, and that weren't.
    hits: AtomicU64,
    misses: AtomicU64,
    /// Gathers, and the time their finishing waited for reads.
    gathers: AtomicU64,
    waited_ns: AtomicU64,
}

/// What a [`DiskRows`] has done so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowReads {
    /// Gathers.
    pub gathers: u64,
    /// Rows asked for that were in memory, and that weren't, each counted once a gather.
    pub hits: u64,
    /// See `hits`.
    pub misses: u64,
    /// Bytes read from the files.
    pub bytes: u64,
    /// Time that finishing gathers waited for their reads.
    pub waited: Duration,
}

/// What the readers share: the files, where each shard's rows are, and how much to read.
struct Shared {
    files: Box<[Shard]>,
    /// Each shard's file, where its rows start there, and the matrix's row after its last.
    shards: Box<[(usize, u64, u64)]>,
    dtype: DType,
    width: usize,
    row_bytes: usize,
    window: u64,
    /// Bytes read.
    read: AtomicU64,
}

/// A file, and its length.
struct Shard {
    /// Shard path for read diagnostics.
    path: PathBuf,
    file: File,
    len: u64,
}

impl fmt::Debug for DiskRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DiskRows")
            .field("rows", &self.rows())
            .field("row_bytes", &self.0.shared.row_bytes)
            .finish_non_exhaustive()
    }
}

impl DiskRows {
    /// The table whose rows are the tensors `shards` of the checkpoint in `dir`, in that order: 2-D, of one type and width, of rows of
    /// some bytes, their rows as many as each has. A tensor of a type without a [`DType`] is its bytes ([`of_bytes`](rheon_core::TensorDesc::of_bytes)),
    /// and its shards all of that type.
    pub fn open(dir: &Path, shards: &[String], reading: Reading) -> Result<Self> {
        let (places, files) = Places::open(dir).map_err(Error::backend)?;
        let mut kind = None;
        let mut table = Vec::with_capacity(shards.len());
        let mut end = 0_u64;
        for name in shards {
            let Located {
                file,
                desc,
                range,
                raw,
            } = located(&places, name).ok_or_else(|| {
                Error::request(TableError::Missing {
                    name: name.clone(),
                    path: dir.into(),
                })
            })?;
            let &[rows, width] = desc.shape.as_slice() else {
                return Err(Error::mismatch(TableError::Dimensions {
                    name: name.clone(),
                    desc: desc.into_owned(),
                }));
            };
            let this = (desc.dtype, width, raw);
            if *kind.get_or_insert(this) != this {
                return Err(Error::mismatch(TableError::Incompatible {
                    name: name.clone(),
                    desc: desc.into_owned(),
                    raw: raw.map(str::to_owned),
                }));
            }
            let rows = u64::try_from(rows).ok();
            end = rows
                .and_then(|rows| end.checked_add(rows))
                .ok_or_else(|| Error::mismatch(TableError::Rows { name: name.clone() }))?;
            table.push((file, range.start, end));
        }
        let (dtype, width, _) = kind.ok_or_else(|| Error::request(TableError::Empty))?;
        let row_bytes = width
            .checked_mul(dtype.size_bytes())
            .filter(|&n| n > 0)
            .ok_or_else(|| Error::mismatch(TableError::Width { width, dtype }))?;
        // A reader's scratch holds a window, or a row, and the part of another that it may reach.
        let scratch = (reading.window.max(row_bytes).checked_mul(2))
            .filter(|&n| n <= MOST_SCRATCH)
            .ok_or_else(|| {
                Error::request(TableError::Scratch {
                    bytes: reading.window,
                })
            })?;
        let files = files
            .into_iter()
            .zip(places.files())
            .map(|(file, name)| {
                skip_cache(&file)?;
                let len = file.metadata()?.len();
                let path = dir.join(name);
                Ok(Shard { path, file, len })
            })
            .collect::<Result<_>>()?;
        let shared = Arc::new(Shared {
            files,
            shards: table.into(),
            dtype,
            width,
            row_bytes,
            window: reading.window as u64,
            read: AtomicU64::new(0),
        });
        let workers = (0..reading.threads.max(1))
            .map(|_| {
                let (tx, rx) = mpsc::channel::<Arc<Job>>();
                let shared = Arc::clone(&shared);
                thread::spawn(move || {
                    let mut buffer = vec![0; scratch];
                    for job in rx {
                        // Whatever happens, the job hears that this reader is done with it, and the reader goes on to the next.
                        let done = Done(&job);
                        let worked = panic::catch_unwind(AssertUnwindSafe(|| {
                            job.work(&shared, &mut buffer);
                        }));
                        if worked.is_err() {
                            let mut failed =
                                job.failed.lock().unwrap_or_else(PoisonError::into_inner);
                            failed.get_or_insert_with(|| Error::backend(GatherError::Panicked));
                        }
                        drop(done);
                    }
                });
                tx
            })
            .collect();
        Ok(Self(Arc::new(Inner {
            shared,
            workers,
            cache: Mutex::new(Cache::new(reading.budget)),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            gathers: AtomicU64::new(0),
            waited_ns: AtomicU64::new(0),
        })))
    }

    /// Bytes of a row.
    pub fn row_bytes(&self) -> usize {
        self.0.shared.row_bytes
    }

    /// Bytes read from the files so far.
    pub fn bytes_read(&self) -> u64 {
        self.0.shared.read.load(Ordering::Relaxed)
    }

    /// Rows asked for so far that were in memory, and that weren't, each counted once a gather.
    pub fn hits(&self) -> [u64; 2] {
        [&self.0.hits, &self.0.misses].map(|n| n.load(Ordering::Relaxed))
    }

    /// What it has done so far.
    pub fn reads(&self) -> RowReads {
        let [hits, misses] = self.hits();
        RowReads {
            gathers: self.0.gathers.load(Ordering::Relaxed),
            hits,
            misses,
            bytes: self.bytes_read(),
            waited: Duration::from_nanos(self.0.waited_ns.load(Ordering::Relaxed)),
        }
    }
}

/// Rows in memory aren't read, nor a row twice.
impl TableRows for DiskRows {
    type Gather = Gather;

    fn rows(&self) -> u64 {
        self.0.shared.shards.last().map_or(0, |&(_, _, end)| end)
    }

    fn values(&self) -> (DType, usize) {
        (self.0.shared.dtype, self.0.shared.width)
    }

    fn gather(&self, ids: &[u64]) -> Result<Gather> {
        if let Some(&past) = ids.iter().find(|&&id| id >= self.rows()) {
            return Err(Error::mismatch(GatherError::Row {
                row: past,
                rows: self.rows(),
            }));
        }
        let bytes = ids
            .len()
            .checked_mul(self.row_bytes())
            .ok_or_else(|| Error::mismatch(GatherError::Size { rows: ids.len() }))?;
        // Rows in memory are copied now: others may drop them before this gather finishes.
        let mut cache = self.0.cache.lock().unwrap_or_else(PoisonError::into_inner);
        let mut held = HashMap::new();
        let (mut asked, mut seen) = (Vec::new(), HashSet::new());
        for &id in ids {
            if !seen.insert(id) {
                continue;
            }
            match cache.take(id) {
                Some(bytes) => {
                    held.insert(id, bytes);
                }
                None => asked.push(id),
            }
        }
        drop(cache);
        self.0.gathers.fetch_add(1, Ordering::Relaxed);
        self.0.hits.fetch_add(held.len() as u64, Ordering::Relaxed);
        self.0
            .misses
            .fetch_add(asked.len() as u64, Ordering::Relaxed);
        // Read by place; kept in memory in the order asked.
        let mut sorted = asked;
        sorted.sort_unstable();
        let job = Arc::new(Job {
            out: Mutex::new(vec![0; sorted.len() * self.row_bytes()]),
            asked: sorted,
            next: AtomicUsize::new(0),
            left: Mutex::new(self.0.workers.len()),
            done: Condvar::new(),
            failed: Mutex::new(None),
        });
        if !job.asked.is_empty() {
            for worker in &self.0.workers {
                worker
                    .send(Arc::clone(&job))
                    .map_err(|_| Error::WorkerLost)?;
            }
        }
        Ok(Gather {
            rows: self.clone(),
            ids: ids.to_vec(),
            bytes,
            held,
            job,
        })
    }
}

/// Rows of a [`DiskRows`] that are being read.
pub struct Gather {
    rows: DiskRows,
    ids: Vec<u64>,
    /// Bytes of all the rows.
    bytes: usize,
    /// The rows that were.
    held: HashMap<u64, Box<[u8]>>,
    job: Arc<Job>,
}

impl GatherRows for Gather {
    fn finish(self, out: &mut [u8]) -> Result<()> {
        let row = self.rows.row_bytes();
        if !self.job.asked.is_empty() {
            let began = Instant::now();
            let mut left = self.job.left.lock().unwrap_or_else(PoisonError::into_inner);
            while *left > 0 {
                left = self
                    .job
                    .done
                    .wait(left)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            let waited = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.rows.0.waited_ns.fetch_add(waited, Ordering::Relaxed);
        }
        if out.len() != self.bytes {
            return Err(Error::mismatch(GatherError::Output {
                bytes: out.len(),
                rows: self.ids.len(),
                row_bytes: row,
            }));
        }
        if let Some(failed) = self
            .job
            .failed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            return Err(failed);
        }
        let read = self.job.out.lock().unwrap_or_else(PoisonError::into_inner);
        let own = |id: &u64| {
            let at = self.job.asked.binary_search(id).ok()?;
            Some(&read[at * row..(at + 1) * row])
        };
        let mut cache = self
            .rows
            .0
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let rows = (self.ids.iter())
            .map(|id| {
                own(id)
                    .or_else(|| self.held.get(id).map(|bytes| &bytes[..]))
                    .ok_or_else(|| Error::contract(GatherError::Missing { id: *id }))
            })
            .collect::<Result<Vec<_>>>()?;
        // The rows in the order asked, each last where it last was, kept again if others dropped them meanwhile.
        for (id, bytes) in self.ids.iter().zip(&rows) {
            cache.put(*id, bytes);
        }
        drop(cache);
        for (slot, bytes) in out.chunks_exact_mut(row).zip(rows) {
            slot.copy_from_slice(bytes);
        }
        Ok(())
    }
}

/// A gather's reads, which the readers take one at a time.
struct Job {
    asked: Vec<u64>,
    next: AtomicUsize,
    out: Mutex<Vec<u8>>,
    /// Readers that haven't finished.
    left: Mutex<usize>,
    done: Condvar,
    failed: Mutex<Option<Error>>,
}

impl Job {
    /// Reads what is asked until none is left, or a read fails, with `buffer` for its windows.
    fn work(&self, shared: &Shared, buffer: &mut [u8]) {
        let row = shared.row_bytes;
        loop {
            let at = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(&id) = self.asked.get(at) else {
                break;
            };
            match shared.read(id, buffer) {
                Ok(bytes) => {
                    let mut out = self.out.lock().unwrap_or_else(PoisonError::into_inner);
                    out[at * row..(at + 1) * row].copy_from_slice(bytes);
                }
                Err(e) => {
                    let mut failed = self.failed.lock().unwrap_or_else(PoisonError::into_inner);
                    failed.get_or_insert(e);
                    break;
                }
            }
        }
    }
}

/// Tells a job, when dropped, that a reader is done with it.
struct Done<'a>(&'a Job);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        let mut left = self.0.left.lock().unwrap_or_else(PoisonError::into_inner);
        *left -= 1;
        self.0.done.notify_all();
    }
}

impl Shared {
    /// Reads row `id`, and the window around it, into `buffer`, which has room for both; returns the row's bytes.
    fn read<'b>(&self, id: u64, buffer: &'b mut [u8]) -> Result<&'b [u8]> {
        let shard = self.shards.partition_point(|&(_, _, end)| end <= id);
        let (file, start, _) = self.shards[shard];
        let first = if shard == 0 {
            0
        } else {
            self.shards[shard - 1].2
        };
        let row = self.row_bytes as u64;
        let at = start + (id - first) * row;
        let (from, to) = if self.window <= row {
            (at, at + row)
        } else {
            let window = self.window;
            (at / window * window, (at + row).div_ceil(window) * window)
        };
        let to = to.min(self.files[file].len).max(at + row);
        let len = usize::try_from(to - from)
            .map_err(|_| Error::contract(GatherError::Range { range: from..to }))?;
        let window = buffer
            .get_mut(..len)
            .ok_or_else(|| Error::contract(GatherError::Window { len }))?;
        let shard = &self.files[file];
        shard.file.read_exact_at(window, from).map_err(|source| {
            Error::backend(GatherError::Read {
                row: id,
                source: FileRead {
                    path: shard.path.clone(),
                    offset: from,
                    bytes: len,
                    source,
                },
            })
        })?;
        self.read.fetch_add(len as u64, Ordering::Relaxed);
        let offset = usize::try_from(at - from).unwrap_or(0);
        Ok(&buffer[offset..offset + self.row_bytes])
    }
}

/// Rows kept in memory, the least recently used dropped first, under a budget of bytes.
struct Cache {
    budget: usize,
    held: usize,
    /// Each row's bytes, and when it was last used.
    rows: HashMap<u64, (Box<[u8]>, u64)>,
    by_use: BTreeMap<u64, u64>,
    clock: u64,
}

impl Cache {
    fn new(budget: usize) -> Self {
        Self {
            budget,
            held: 0,
            rows: HashMap::new(),
            by_use: BTreeMap::new(),
            clock: 0,
        }
    }

    /// A copy of row `id`, if it's held, which is then the most recently used.
    fn take(&mut self, id: u64) -> Option<Box<[u8]>> {
        self.touch(id);
        self.rows.get(&id).map(|(bytes, _)| bytes.clone())
    }

    /// Makes row `id`, if it's held, the most recently used.
    fn touch(&mut self, id: u64) {
        let Some((_, used)) = self.rows.get_mut(&id) else {
            return;
        };
        self.clock += 1;
        self.by_use.remove(used);
        *used = self.clock;
        self.by_use.insert(self.clock, id);
    }

    /// Keeps row `id`, the most recently used, if the budget has room for it once the least recently used are dropped.
    fn put(&mut self, id: u64, bytes: &[u8]) {
        if self.rows.contains_key(&id) {
            self.touch(id);
            return;
        }
        if bytes.len() > self.budget {
            return;
        }
        while self.held + bytes.len() > self.budget {
            let Some((_, oldest)) = self.by_use.pop_first() else {
                break;
            };
            if let Some((dropped, _)) = self.rows.remove(&oldest) {
                self.held -= dropped.len();
            }
        }
        self.clock += 1;
        self.held += bytes.len();
        self.rows.insert(id, (bytes.into(), self.clock));
        self.by_use.insert(self.clock, id);
    }
}
