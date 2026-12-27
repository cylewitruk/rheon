//! Reading keys and values: by a range of places for each row, or by the places that its rows of picks name, of one source or more.

pub mod latent;

use std::{ptr, sync::Arc};

use rheon_core::{CacheRows, DType, DeviceBuffer as _, Error, Result};
use rheon_gpu_backward::attention;
use rheon_layers::{
    attn::{
        Attend, AttendParams, AttendPicked, Combining, KeyedRows, PickOrder, PickedReads,
        PickedSource, ScoreStep, Sources, Weighting, check_attend, check_attend_picked,
        range_picks,
    },
    base::load,
};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Launch, Scalar, view},
    dispatch::{Arguments, Grid, ValidationError},
    elementwise,
    kernels::{Family, Kernel},
    memory::{Allocation, View},
};

/// A Metal attention read cannot use the requested launch.
#[derive(Debug, thiserror::Error)]
pub enum AttentionError {
    /// A size or index exceeds a kernel word.
    #[error("attention size {value} exceeds 32 bits")]
    Word {
        /// Supplied value.
        value: usize,
    },
    /// A key position does not fit the kernel.
    #[error("attention position {value} exceeds 64 bits")]
    Place {
        /// Supplied value.
        value: usize,
    },
    /// Tree reads cannot combine blocks of picks.
    #[error("weights in blocks of picks, as a tree")]
    Tree,
    /// Block size is fixed by the kernel.
    #[error("blocks of {slots} slots instead of 64")]
    Slots {
        /// Slots per block.
        slots: usize,
    },
    /// Value channels must divide evenly.
    #[error("value channels of {value} split {splits} ways")]
    Split {
        /// Supplied value.
        value: usize,
        /// Number of value partitions.
        splits: usize,
    },
    /// The grouped head or channel count violates tiling requirements.
    #[error("heads read together other than 8 of a key head, channels in 8s, on Metal")]
    Heads,
    /// The device cannot use the required tiles.
    #[error("heads read together on a GPU whose 8 × 8 multiply-adds aren't as tiles take them")]
    Tiles,
    /// The read exceeds threadgroup memory.
    #[error("attention needs {required} threadgroup bytes, device has {available}")]
    Memory {
        /// Required threadgroup memory in bytes.
        required: usize,
        /// Available threadgroup memory in bytes.
        available: usize,
    },
    /// A kernel takes at most four steps.
    #[error("{actual} score steps exceed the limit of four")]
    Steps {
        /// Supplied count.
        actual: usize,
    },
    /// The number of splits must fit the parameter table.
    #[error("{splits} splits exceed 32 bits")]
    Splits {
        /// Number of value partitions.
        splits: usize,
    },
    /// Each row can read one range.
    #[error("Metal cannot read {actual} disjoint ranges in a row")]
    Ranges {
        /// Supplied count.
        actual: usize,
    },
    /// A latent read needs its own form.
    #[error("a latent read in another form")]
    Latent,
    /// A picked read takes at most four sources.
    #[error("{actual} attention sources exceed four")]
    Sources {
        /// Supplied count.
        actual: usize,
    },
    /// A gathered read needs staging space.
    #[error("picks gathered without room for them")]
    Gather,
}

/// Places of a leaf, and leaves of a run, as `attend.metal` has them.
const LEAF: usize = 32;
const RUN: usize = 32;

/// Threads of a threadgroup of `attend`.
const THREADS: usize = 256;

/// The function constants that say a call reads by picks, has a sink, and has steps.
const PICKS: usize = 350;
const SINKS: usize = 351;
const STEPS: usize = 352;

/// The function constant that says a call's picks may be in blocks.
const ORDERED: usize = 358;
const NORMALIZED: usize = 359;

/// The function constant that says a read by blocks is read `Wide`.
const WIDE: usize = 354;

/// Where the word goes that a bad pick raises.
const WRONG: usize = 8;

/// Where a read by blocks finds how it goes, and where its scores are, read once.
const BLOCK_READ: usize = 25;
const SCORED: usize = 26;

/// The function constants that say a pass of a read with scores made once makes them, or reads them.
const SCORING: usize = 355;
const WEIGHING: usize = 356;

/// Positions of a block of a read by blocks.
const BLOCK: usize = 64;

/// Steps that a call may have.
const MOST_STEPS: usize = 4;

/// Sources that a call may read by picks.
const MOST_SOURCES: usize = 4;

/// Where the sources' table goes, and the buffers of sources past the first: picks, keys and values each.
const TABLE: usize = 15;
const MORE: usize = 16;

/// What a row reads: the first read's index among its sequence's keys, how many (with picks, which the kernels count, their most), and
/// `k`, which its values are
/// scaled by `2^−k` with.
fn read(begin: usize, count: usize) -> Result<[u32; 3]> {
    let word = |v: usize| {
        u32::try_from(v).map_err(|_| Error::capability(AttentionError::Word { value: v }))
    };
    let count = word(count)?;
    // Of a `u64`, whose powers of two hold every count's.
    let k = u64::from(count.max(1)).next_power_of_two().trailing_zeros();
    Ok([word(begin)?, count, k])
}

/// A source's picks as a read by blocks takes them: rows of `width`, the first the step's row `origin`, in `order`.
#[derive(Clone)]
struct Picks {
    view: View,
    origin: usize,
    width: usize,
    order: PickOrder,
}

impl Picks {
    /// Those of `rows` rows from the step's row `at`.
    fn rows(&self, at: usize, rows: usize) -> View {
        let first = (at - self.origin) * self.width;
        self.view.clone().part(DType::U32, first, rows * self.width)
    }
}

/// Bytes of a source's entry of the table that the kernels check picks by.
const SOURCE: usize = 24;

/// Adds a source's entry to `table`, as `attend.metal`'s `AttendSource`: the place of its first key, the keys it holds, its picks of a
/// row, and their order.
fn source(
    table: &mut Vec<u8>,
    first: usize,
    held: usize,
    (width, order): (usize, PickOrder),
) -> Result<()> {
    let word = |v: usize| {
        u32::try_from(v).map_err(|_| Error::capability(AttentionError::Word { value: v }))
    };
    let block = match order {
        PickOrder::Ascending => 0,
        PickOrder::Blocks { block } => block,
    };
    let first = u64::try_from(first)
        .map_err(|_| Error::capability(AttentionError::Place { value: first }))?;
    table.extend(first.to_ne_bytes());
    for v in [held, width, block, 0] {
        table.extend(word(v)?.to_ne_bytes());
    }
    Ok(())
}

/// Records `attend.metal`'s `check_picks`, a check of `rows` rows of picks of a source, at places from `start`, each once, a block named
/// twice found by a bitset of block ids, against each row's length if given: `counts` gets each row's count, or a word that says it's wrong. A wrong row fails the
/// batch.
///
/// # Safety
///
/// `picks` must hold the rows, and `lengths` and `counts` a word each.
unsafe fn check_picks(
    backend: &Backend,
    batch: &mut Batch,
    (picks, table): (View, Vec<u8>),
    [start, rows]: [usize; 2],
    lengths: Option<View>,
    counts: View,
) -> Result<()> {
    let launch = Launch {
        kernel: Kernel::new(Family::Attend, "check_picks", &["uint".into()]),
        grid: Grid::Groups([rows, 1, 1]),
        group: [CHECKING, 1, 1],
    };
    let start = u64::try_from(start)
        .map_err(|_| Error::capability(AttentionError::Place { value: start }))?;
    let lengthed = u32::from(lengths.is_some());
    // Without lengths, the kernel reads none: the counts stand in for them.
    let lengths = lengths.unwrap_or_else(|| counts.clone());
    let arguments = Arguments::default()
        .buffer(0, picks, Use::Read)
        .buffer(1, counts, Use::Write)
        .bytes(2, table)
        .constant(3, start.to_ne_bytes())
        .buffer(4, lengths, Use::Read)
        .constant(5, lengthed.to_ne_bytes())
        .flag(backend, 6, ValidationError::AttentionPicks)?;
    // SAFETY: as for this function.
    unsafe { base::launch(backend, batch, &launch, arguments) }
}

/// Threads of a threadgroup of [`check_picks`].
const CHECKING: usize = 256;

/// Runs of a row that reads `count` places.
const fn runs(count: usize) -> usize {
    count.div_ceil(LEAF).div_ceil(RUN)
}

/// How a read by picks goes on Metal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadForm {
    /// Leaves of 32 reads, a threadgroup a head and run of 1,024 of them, merged as a tree: `Wide` alone.
    Tree,
    /// Blocks of 64 positions in order, a threadgroup a head, its value channels split `splits` ways.
    ByHead {
        /// Threadgroups that share a head's value channels.
        splits: usize,
    },
    /// Blocks of 64 positions in order, a threadgroup for 8 heads of one key head, scores and weighted values as products of 8 × 8
    /// matrices, its value channels split `splits` ways.
    Heads {
        /// Threadgroups that share the heads' value channels.
        splits: usize,
    },
    /// As [`Heads`](Self::Heads), its scores made once: a pass writes every head's weights of each position, which a pass for each
    /// split of the value channels reads.
    ScoresOnce {
        /// Threadgroups that share the heads' value channels.
        splits: usize,
    },
}

/// Heads of a threadgroup of [`ReadForm::Heads`], and its threads.
const TOGETHER: usize = 8;
const TOGETHER_THREADS: usize = 128;

impl ReadForm {
    /// The form a sequence of `rows` rows takes, of a call of `all` rows, on `backend`'s GPU, unless asked for another. `Wide` of one
    /// source, the tree. `Blocks`, and `Wide` of more, by the call's shape and the GPU first: 8 heads together where they [fit](fits),
    /// else by head (`Blocks`) or the tree. Within heads together, which all give a row the same bytes, a sequence of 8 rows or more
    /// with its scores once, split 2 ways; others split 4 ways for a call of one row, 2 ways for 2 or 3, else whole; each the most
    /// splits up to those the value's channels take.
    ///
    /// # Errors
    ///
    /// If the GPU can't be asked whether it takes tiles.
    pub fn chosen(
        backend: &Backend,
        params: &AttendParams,
        combining: &Combining<'_, Backend>,
        sources: usize,
        rows: [usize; 2],
    ) -> Result<Self> {
        Ok(Self::chosen_on(
            Gpu::of(backend)?,
            params,
            combining,
            sources,
            rows,
        ))
    }

    fn chosen_on(
        gpu: Gpu,
        params: &AttendParams,
        combining: &Combining<'_, Backend>,
        sources: usize,
        [rows, all]: [usize; 2],
    ) -> Self {
        let weighting = combining.weighting;
        let wide = weighting == Weighting::Wide;
        if wide && sources == 1 {
            return Self::Tree;
        }
        if fits(Self::Heads { splits: 1 }, params, weighting, gpu).is_err() {
            return if wide {
                Self::Tree
            } else {
                Self::ByHead { splits: 1 }
            };
        }
        let most = |want: usize| {
            (1..=want)
                .rev()
                .find(|&splits| fits(Self::Heads { splits }, params, weighting, gpu).is_ok())
                .unwrap_or(1)
        };
        match (rows, all) {
            (8.., _) => Self::ScoresOnce { splits: most(2) },
            (_, 0 | 1) => Self::Heads { splits: most(4) },
            (_, 2 | 3) => Self::Heads { splits: most(2) },
            _ => Self::Heads { splits: 1 },
        }
    }
}

/// What a read's form depends on of its GPU: whether its 8 × 8 multiply-adds are as tiles take them, and its threadgroup memory.
#[derive(Clone, Copy, Debug)]
struct Gpu {
    tiles: bool,
    memory: usize,
}

impl Gpu {
    fn of(backend: &Backend) -> Result<Self> {
        Ok(Self {
            tiles: base::tiles(backend)?,
            memory: backend.threadgroup_memory(),
        })
    }
}

/// Bytes of threadgroup memory of `attend_blocks` and of `attend_heads`, as `attend.metal` declares it, for keys of `key` channels.
const fn threadgroup_bytes(form: ReadForm, key: usize) -> usize {
    match form {
        ReadForm::Heads { .. } | ReadForm::ScoresOnce { .. } => {
            4 * TOGETHER * key
                + 2 * 4 * TOGETHER * BLOCK
                + 8 * BLOCK
                + 4 * TOGETHER
                + TOGETHER
                + 8 * TOGETHER
                + 4 * (1 + MOST_SOURCES)
        }
        _ => 4 * key + 2 * 4 * BLOCK + 8 * BLOCK + 4 + 4 + 8 + 4 * (1 + MOST_SOURCES),
    }
}

/// Fails unless a read of `params` weighed by `weighting` can take `form` on `gpu`.
fn fits(form: ReadForm, params: &AttendParams, weighting: Weighting, gpu: Gpu) -> Result<()> {
    match (form, weighting) {
        (ReadForm::Tree, Weighting::Blocks { .. }) => Err(Error::capability(AttentionError::Tree)),
        (_, Weighting::Blocks { slots, .. }) if slots != BLOCK => {
            Err(Error::capability(AttentionError::Slots { slots }))
        }
        (
            ReadForm::ByHead { splits }
            | ReadForm::Heads { splits }
            | ReadForm::ScoresOnce { splits },
            _,
        ) if splits == 0 || !params.value.is_multiple_of(splits) => {
            Err(Error::mismatch(AttentionError::Split {
                value: params.value,
                splits,
            }))
        }
        (ReadForm::Heads { splits } | ReadForm::ScoresOnce { splits }, _)
            if !(params.heads / params.key_heads).is_multiple_of(TOGETHER)
                || !params.key.is_multiple_of(8)
                || !(params.value / splits).is_multiple_of(8) =>
        {
            Err(Error::capability(AttentionError::Heads))
        }
        (ReadForm::Heads { .. } | ReadForm::ScoresOnce { .. }, _) if !gpu.tiles => {
            Err(Error::capability(AttentionError::Tiles))
        }
        (ReadForm::Tree, _) => Ok(()),
        _ if threadgroup_bytes(form, params.key) > gpu.memory => {
            Err(Error::capability(AttentionError::Memory {
                required: threadgroup_bytes(form, params.key),
                available: gpu.memory,
            }))
        }
        _ => Ok(()),
    }
}

/// Records one sequence's reads.
struct Reading<'a> {
    backend: &'a Backend,
    params: &'a AttendParams,
    combining: &'a Combining<'a, Backend>,
    scalar: Scalar,
    form: ReadForm,
    /// Per-head maxima and sums requested by a training forward.
    norms: Option<&'a Buffer>,
    /// Whether picks of a source may be in blocks.
    ordered: bool,
}

impl Reading<'_> {
    /// The steps as `attend.metal` takes them, and each one's buffer, if it has one, in its slot.
    fn steps(&self) -> Result<(Vec<u8>, Vec<Option<View>>)> {
        let steps = &self.combining.steps;
        if steps.len() > MOST_STEPS {
            return Err(Error::capability(AttentionError::Steps {
                actual: steps.len(),
            }));
        }
        let mut bytes = Vec::new();
        let mut buffers = Vec::new();
        for step in steps {
            let (kind, op, [a, b], buffer) = match step {
                ScoreStep::Each(op) => {
                    let (code, settings) = elementwise::unary(DType::F32, *op);
                    (0_u32, i32::from(code), settings, None)
                }
                ScoreStep::Offset(buffer) => (1, 0, [0.0; 2], Some(*buffer)),
                ScoreStep::Distance(buffer) => (2, 0, [0.0; 2], Some(*buffer)),
            };
            bytes.extend(kind.to_ne_bytes());
            bytes.extend(op.to_ne_bytes());
            bytes.extend(a.to_ne_bytes());
            bytes.extend(b.to_ne_bytes());
            buffers.push(buffer.map(view));
        }
        Ok((bytes, buffers))
    }

    /// What both launches of a sequence's rows read and write: each row's reads, the call's sizes, the answers and the runs' parts.
    /// Also each source's keys and values, as one view each, and the runs that a row has at most.
    ///
    /// # Safety
    ///
    /// The call must have been checked, and the reads be the rows'.
    unsafe fn prepare(
        &self,
        batch: &mut Batch,
        sources: &[&KeyedRows<'_, Backend>],
        out: &Buffer,
        at: usize,
        (reads, widths): (&[[u32; 3]], &[(usize, PickOrder)]),
    ) -> Result<Prepared> {
        let p = self.params;
        let (dtype, w) = (p.dtype, p.widths()?);
        let s = sources[0];
        let mut cached = Vec::with_capacity(sources.len());
        for source in sources {
            // SAFETY: the keys and values are checked.
            let keys = unsafe { self.joined(batch, &source.keys, w.keys) }?;
            let values = if same_rows(&source.keys, &source.values) && w.keys == w.values {
                keys.clone()
            } else {
                // SAFETY: as above.
                unsafe { self.joined(batch, &source.values, w.values) }?
            };
            cached.push((keys, values));
        }
        let most = reads
            .iter()
            .map(|r| runs(r[1] as usize))
            .max()
            .unwrap_or(0)
            .max(1);
        let answers = view(out).part(dtype, at * w.read, s.rows * w.read);
        let partial = if most > 1 && self.form == ReadForm::Tree {
            let floats = s.rows * p.heads * most * (2 + p.value.div_ceil(32) * 32);
            View::from(Arc::new(Allocation::new(self.backend, floats * 4)?))
        } else {
            // Not written: every row has one run.
            answers.clone()
        };
        let held = |source: &KeyedRows<'_, Backend>| source.keys.iter().map(|part| part.rows).sum();
        let word = |v: usize| {
            u32::try_from(v).map_err(|_| Error::capability(AttentionError::Word { value: v }))
        };
        let place = |v: usize| {
            u64::try_from(v).map_err(|_| Error::capability(AttentionError::Place { value: v }))
        };
        let mut sizes = Vec::new();
        sizes.extend(place(s.start)?.to_ne_bytes());
        sizes.extend(place(s.first)?.to_ne_bytes());
        let steps = self.combining.steps.len();
        let width = widths.iter().map(|&(width, _)| width).sum();
        for v in [p.heads, p.key_heads, most, held(s), width, steps] {
            sizes.extend(word(v)?.to_ne_bytes());
        }
        sizes.extend(p.scale.to_ne_bytes());
        sizes.extend(word(widths.len())?.to_ne_bytes());
        let mut sources_table = Vec::with_capacity(MOST_SOURCES * SOURCE);
        for at in 0..MOST_SOURCES {
            let (first, held, width) = match (sources.get(at), widths.get(at)) {
                (Some(source), Some(&width)) => (source.first, held(source), width),
                _ => (0, 0, (0, PickOrder::Ascending)),
            };
            source(&mut sources_table, first, held, width)?;
        }
        let table = reads
            .iter()
            .flatten()
            .flat_map(|w| w.to_ne_bytes())
            .collect();
        Ok(Prepared {
            cached,
            answers,
            partial,
            sizes,
            table,
            sources: sources_table,
            most,
        })
    }

    /// The rows of `parts`, `width` wide, as one view.
    ///
    /// # Safety
    ///
    /// The parts must hold their rows.
    unsafe fn joined(
        &self,
        batch: &mut Batch,
        parts: &[CacheRows<'_, Backend>],
        width: usize,
    ) -> Result<View> {
        // SAFETY: as for this function.
        unsafe { base::together(self.backend, batch, self.params.dtype, width, parts) }
    }

    /// Launches the blocks' read of `rows` rows with `arguments`, its value channels split `splits` ways.
    ///
    /// # Safety
    ///
    /// As for [`sequence`](Self::sequence), whose arguments these are.
    unsafe fn blocks(
        &self,
        batch: &mut Batch,
        arguments: Arguments,
        template: &[String],
        rows: usize,
        splits: usize,
        room: usize,
    ) -> Result<()> {
        let rounded = match self.combining.weighting {
            Weighting::Blocks {
                rounded: DType::F16,
                ..
            } => 1_u32,
            Weighting::Blocks {
                rounded: DType::BF16,
                ..
            } => 2,
            _ => 0,
        };
        let splits_word = u32::try_from(splits)
            .map_err(|_| Error::mismatch(AttentionError::Splits { splits }))?;
        let read = [rounded, splits_word]
            .iter()
            .flat_map(|w| w.to_ne_bytes())
            .collect();
        let arguments = arguments.bytes(BLOCK_READ, read);
        let constants = [
            (SINKS, self.combining.sink.is_some()),
            (STEPS, !self.combining.steps.is_empty()),
            (WIDE, self.combining.weighting == Weighting::Wide),
            (ORDERED, self.ordered),
        ];
        let heads = self.params.heads;
        let launch = |name, grid, group, more: &[(usize, bool)]| Launch {
            kernel: Kernel::new(Family::Attend, name, template)
                .with_constants(&[&constants[..], more].concat()),
            grid: Grid::Groups(grid),
            group: [group, 1, 1],
        };
        let together = [splits, heads / TOGETHER, rows];
        let launches = match self.form {
            ReadForm::Heads { .. } => vec![(
                launch("attend_heads", together, TOGETHER_THREADS, &[]),
                arguments,
            )],
            ReadForm::ScoresOnce { .. } => {
                let blocks = room.div_ceil(BLOCK);
                let floats = rows * heads * (room + blocks + 2);
                let scored = View::from(Arc::new(Allocation::new(self.backend, floats * 4)?));
                let scoring = [(SCORING, true), (WEIGHING, false)];
                let weighing = [(SCORING, false), (WEIGHING, true)];
                vec![
                    (
                        launch(
                            "attend_heads",
                            [1, heads / TOGETHER, rows],
                            TOGETHER_THREADS,
                            &scoring,
                        ),
                        arguments.clone().buffer(SCORED, scored.clone(), Use::Write),
                    ),
                    (
                        launch("attend_heads", together, TOGETHER_THREADS, &weighing),
                        arguments.buffer(SCORED, scored, Use::Read),
                    ),
                ]
            }
            _ => vec![(
                launch("attend_blocks", [splits, heads, rows], THREADS, &[]),
                arguments,
            )],
        };
        for (launch, arguments) in launches {
            // SAFETY: as for this function: each view holds what the kernel reads of it, and it writes the rows' answers alone, or the
            // scores' scratch, which the next launch reads.
            unsafe { base::launch(self.backend, batch, &launch, arguments) }?;
        }
        Ok(())
    }

    /// The arguments that both launches share.
    fn shared(&self, prepared: &Prepared) -> Result<Arguments> {
        let mut arguments = Arguments::default()
            .table(self.backend, 3, prepared.table.clone())?
            .buffer(4, prepared.answers.clone(), Use::Write)
            .buffer(5, prepared.partial.clone(), Use::Write)
            .bytes(6, prepared.sizes.clone());
        if let Some(sink) = self.combining.sink {
            arguments = arguments.buffer(9, view(sink), Use::Read);
        }
        Ok(arguments)
    }

    /// Records the rows of a sequence, as each source has it, from row `at` of the call: what each reads, and each source's picks, if it
    /// reads by them.
    ///
    /// # Safety
    ///
    /// The call must have been checked, and the reads and picks be the rows'.
    unsafe fn sequence(
        &self,
        batch: &mut Batch,
        sources: &[&KeyedRows<'_, Backend>],
        [queries, out]: [&Buffer; 2],
        at: usize,
        reads: &[[u32; 3]],
        picks: Option<&[Picks]>,
    ) -> Result<()> {
        let (p, rows) = (self.params, sources[0].rows);
        if rows == 0 {
            return Ok(());
        }
        let (dtype, w) = (p.dtype, p.widths()?);
        let widths: Vec<(usize, PickOrder)> = picks.map_or_else(Vec::new, |picks| {
            picks
                .iter()
                .map(|picks| (picks.width, picks.order))
                .collect()
        });
        // SAFETY: as for this function.
        let prepared = unsafe { self.prepare(batch, sources, out, at, (reads, &widths)) }?;
        let rows_of = |buffer, width| view(buffer).part(dtype, at * width, rows * width);
        let (keys, values) = prepared.cached[0].clone();
        let mut arguments = self
            .shared(&prepared)?
            .buffer(0, rows_of(queries, w.queries), Use::Read)
            .buffer(1, keys, Use::Read)
            .buffer(2, values, Use::Read);
        let own: Option<Vec<View>> =
            picks.map(|picks| picks.iter().map(|picks| picks.rows(at, rows)).collect());
        if let Some(own) = &own {
            arguments = picked(arguments, &prepared, own, true).flag(
                self.backend,
                WRONG,
                ValidationError::AttentionKey,
            )?;
        }
        if !self.combining.steps.is_empty() {
            let (steps, buffers) = self.steps()?;
            arguments = arguments.bytes(10, steps);
            for index in 0..MOST_STEPS {
                let bound = buffers
                    .get(index)
                    .cloned()
                    .flatten()
                    .unwrap_or_else(|| view(queries));
                arguments = arguments.buffer(11 + index, bound, Use::Read);
            }
        }
        let template = [
            self.scalar.to_string(),
            p.key.to_string(),
            p.value.to_string(),
        ];
        let sunk = self.combining.sink.is_some();
        if let ReadForm::ByHead { splits }
        | ReadForm::Heads { splits }
        | ReadForm::ScoresOnce { splits } = self.form
        {
            let room = widths.iter().map(|&(width, _)| width).sum();
            // SAFETY: as for this function.
            return unsafe { self.blocks(batch, arguments, &template, rows, splits, room) };
        }
        let saved = self
            .norms
            .map(|n| view(n).part(DType::F32, at * p.heads * 2, rows * p.heads * 2));
        if let Some(norms) = &saved {
            arguments = arguments.buffer(25, norms.clone(), Use::Write);
        }
        let constants = [
            (NORMALIZED, saved.is_some()),
            (PICKS, picks.is_some()),
            (SINKS, sunk),
            (STEPS, !self.combining.steps.is_empty()),
            (ORDERED, self.ordered),
        ];
        let launch = Launch {
            kernel: Kernel::new(Family::Attend, "attend", &template).with_constants(&constants),
            grid: Grid::Groups([prepared.most, p.heads, rows]),
            group: [THREADS, 1, 1],
        };
        // SAFETY: as for this function: each view holds what the kernel reads of it, and it writes the rows' answers and parts alone.
        unsafe { base::launch(self.backend, batch, &launch, arguments) }?;
        if prepared.most == 1 {
            return Ok(());
        }
        let merge = [template[0].clone(), template[2].clone()];
        let launch = Launch {
            kernel: Kernel::new(Family::Attend, "attend_merge", &merge).with_constants(&[
                (PICKS, own.is_some()),
                (SINKS, sunk),
                (NORMALIZED, saved.is_some()),
            ]),
            grid: Grid::Groups([p.heads, rows, 1]),
            group: [32, 1, 1],
        };
        let mut arguments = self.shared(&prepared)?;
        if let Some(norms) = saved {
            arguments = arguments.buffer(25, norms, Use::Write);
        }
        if let Some(own) = &own {
            arguments = picked(arguments, &prepared, own, false);
        }
        // SAFETY: as above; the parts hold each row's runs.
        unsafe { base::launch(self.backend, batch, &launch, arguments) }
    }
}

/// `arguments` with each source's picks of the rows, `own`, and the sources' table, and, if `keyed`, the keys and values of sources past
/// the first; sources past the call's take the first's.
fn picked(arguments: Arguments, prepared: &Prepared, own: &[View], keyed: bool) -> Arguments {
    let mut arguments = arguments
        .buffer(7, own[0].clone(), Use::Read)
        .bytes(TABLE, prepared.sources.clone());
    for index in 0..MOST_SOURCES - 1 {
        let picks = own.get(index + 1).unwrap_or(&own[0]).clone();
        arguments = arguments.buffer(MORE + 3 * index, picks, Use::Read);
        if keyed {
            let (keys, values) = prepared
                .cached
                .get(index + 1)
                .unwrap_or(&prepared.cached[0])
                .clone();
            arguments = arguments
                .buffer(MORE + 3 * index + 1, keys, Use::Read)
                .buffer(MORE + 3 * index + 2, values, Use::Read);
        }
    }
    arguments
}

/// Whether two lists of rows are the same rows of the same buffers.
fn same_rows(a: &[CacheRows<'_, Backend>], b: &[CacheRows<'_, Backend>]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| ptr::eq(a.buffer, b.buffer) && (a.start, a.rows) == (b.start, b.rows))
}

/// What both launches of a sequence's rows use.
struct Prepared {
    /// Each source's keys and values.
    cached: Vec<(View, View)>,
    answers: View,
    partial: View,
    sizes: Vec<u8>,
    table: Vec<u8>,
    /// The sources' table, as `AttendSource`s.
    sources: Vec<u8>,
    most: usize,
}

impl<S: Sources> Attend<S> for Backend {
    fn attend(
        &self,
        batch: &mut Batch,
        params: &AttendParams,
        sources: &S::Params,
        combining: &Combining<'_, Self>,
        queries: &Buffer,
        sequences: &[KeyedRows<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        normalized::<S>(
            self, batch, params, sources, combining, queries, sequences, out, None,
        )
    }
}

/// Run the same forward with optional per-head normalizations.
#[expect(
    clippy::too_many_arguments,
    reason = "attention operands and optional saved norms"
)]
pub fn normalized<S: Sources>(
    backend: &Backend,
    batch: &mut Batch,
    params: &AttendParams,
    sources: &S::Params,
    combining: &Combining<'_, Backend>,
    queries: &Buffer,
    sequences: &[KeyedRows<'_, Backend>],
    out: &mut Buffer,
    norms: Option<&Buffer>,
) -> Result<()> {
    let scalar = Scalar::new(params.dtype)?;
    let all = check_attend::<S, Backend>(params, sources, combining, queries, sequences, out)?;
    if let Some(saved) = &norms {
        attention::norms::<Backend>(params, all.len()).check_bytes(saved.byte_len())?;
    }
    let mut reads = Vec::with_capacity(all.len());
    for ranges in all {
        reads.push(match &ranges[..] {
            [] => read(0, 0)?,
            [range] => read(range.start, range.len())?,
            _ => {
                return Err(Error::capability(AttentionError::Ranges {
                    actual: ranges.len(),
                }));
            }
        });
    }
    let reading = Reading {
        backend,
        params,
        combining,
        scalar,
        form: ReadForm::Tree,
        ordered: false,
        norms,
    };
    let mut at = 0;
    for s in sequences {
        // SAFETY: the call is checked, and the reads are the rows'.
        unsafe {
            reading.sequence(
                batch,
                &[s],
                [queries, out],
                at,
                &reads[at..at + s.rows],
                None,
            )
        }?;
        at += s.rows;
    }
    Ok(())
}

impl AttendPicked for Backend {
    fn attend_picked(
        &self,
        batch: &mut Batch,
        params: &AttendParams,
        combining: &Combining<'_, Self>,
        queries: &CacheRows<'_, Self>,
        sources: &[PickedSource<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        attend_picked_in(self, batch, None, params, combining, queries, sources, out)
    }
}

/// [`AttendPicked::attend_picked`] in a given form, or each sequence's [chosen](ReadForm::chosen) one. A read weighed
/// [`Weighting::Once`] or [`Weighting::Staged`] has one form, and fails in another.
///
/// # Errors
///
/// As [`AttendPicked::attend_picked`], and if the read can't take `form`: `Blocks` as a tree, blocks other than of 64 slots, value
/// channels that don't split `splits` ways, or heads together where they can't be, or on a GPU that doesn't take tiles.
#[expect(
    clippy::too_many_arguments,
    reason = "the operands of a read, and its form"
)]
pub fn attend_picked_in(
    backend: &Backend,
    batch: &mut Batch,
    form: Option<ReadForm>,
    params: &AttendParams,
    combining: &Combining<'_, Backend>,
    queries: &CacheRows<'_, Backend>,
    sources: &[PickedSource<'_, Backend>],
    out: &mut Buffer,
) -> Result<()> {
    let scalar = Scalar::new(params.dtype)?;
    let rows = check_attend_picked(params, combining, queries, sources, out)?;
    if let weighting @ (Weighting::Once { .. } | Weighting::Staged) = combining.weighting {
        if form.is_some() {
            return Err(Error::capability(AttentionError::Latent));
        }
        return latent::read(backend, batch, params, weighting, queries, &sources[0], out);
    }
    let gpu = Gpu::of(backend)?;
    let forms: Vec<ReadForm> = (sources[0].sequences.iter())
        .map(|s| {
            let chosen =
                || ReadForm::chosen_on(gpu, params, combining, sources.len(), [s.rows, rows]);
            form.unwrap_or_else(chosen)
        })
        .collect();
    for &form in &forms {
        fits(form, params, combining.weighting, gpu)?;
    }
    if sources.len() > MOST_SOURCES {
        return Err(Error::capability(AttentionError::Sources {
            actual: sources.len(),
        }));
    }
    let width: usize = sources.iter().map(|source| source.reads.width()).sum();
    let reads = vec![read(0, width)?; rows];
    // Ranges are read as ascending picks that the host writes, rows of the call's.
    let picks = (sources.iter())
        .map(|source| match source.reads {
            PickedReads::Listed {
                picks: (picks, width),
                order,
                ..
            } => Ok(Picks {
                view: view(picks),
                origin: 0,
                width,
                order,
            }),
            PickedReads::Ranges { rows, width } => Ok(Picks {
                view: view(&load::u32s(backend, &range_picks(rows, width)?)?),
                origin: queries.start,
                width,
                order: PickOrder::Ascending,
            }),
        })
        .collect::<Result<Vec<_>>>()?;
    let ordered = picks
        .iter()
        .any(|picks| picks.order != PickOrder::Ascending);
    let mut at = queries.start;
    for ((index, s), form) in sources[0].sequences.iter().enumerate().zip(forms) {
        let reading = Reading {
            backend,
            params,
            combining,
            scalar,
            form,
            ordered,
            norms: None,
        };
        let own: Vec<&KeyedRows<'_, Backend>> = sources
            .iter()
            .map(|source| &source.sequences[index])
            .collect();
        let reads = &reads[at - queries.start..at - queries.start + s.rows];
        // Picks in blocks are checked once a row, before the read's own checks.
        let ordered = own.iter().zip(&picks);
        for (keyed, picked) in
            ordered.filter(|(_, p)| s.rows > 0 && p.order != PickOrder::Ascending)
        {
            let mut table = Vec::with_capacity(SOURCE);
            let held = keyed.keys.iter().map(|part| part.rows).sum();
            source(&mut table, keyed.first, held, (picked.width, picked.order))?;
            let rows_of = picked.rows(at, s.rows);
            let counts = View::from(Arc::new(Allocation::new(backend, s.rows * 4)?));
            // SAFETY: the call is checked: the picks hold the rows', and the counts a word each.
            unsafe {
                check_picks(
                    backend,
                    batch,
                    (rows_of, table),
                    [s.start, s.rows],
                    None,
                    counts,
                )
            }?;
        }
        let buffers = [queries.buffer, &*out];
        // SAFETY: the call is checked; each row reads at most each source's width of places, which the kernel checks before it loads
        // by them.
        unsafe { reading.sequence(batch, &own, buffers, at, reads, Some(&picks)) }?;
        at += s.rows;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use rheon_core::{Backend as _, Completion as _, DType, Error, Queue as _, Result, TensorDesc};
    use rheon_layers::{
        attn::{PickOrder, UNPICKED},
        base::load,
    };

    use super::{Backend, SOURCE, ValidationError, check_picks, source};
    use crate::base::view;
    use rheon_testing::cause;
    use std::assert_matches;

    /// Places of a block, and the block ids that `check_picks`' bitset holds, as `attend.metal`'s `SEEN` words have them.
    const BLOCK: usize = 4;
    const SEEN_IDS: usize = 2048 * 32;

    /// A row's count of picks as `check_picks` finds it, or `None` if it finds them wrong: its blocks of `ids`, then its unfinished
    /// block's 2 places, each `offset` blocks later, with `padding` of `UNPICKED`.
    fn checked(backend: &Backend, ids: &[usize], offset: usize, padding: usize) -> Option<usize> {
        let first = |id: usize| (offset + id) * BLOCK;
        let unfinished = first(ids.iter().max().map_or(0, |&id| id + 1));
        let place = unfinished + 1;
        let blocks = ids.iter().flat_map(|&id| first(id)..first(id) + BLOCK);
        let mut picks: Vec<u32> = (blocks.chain(unfinished..=place))
            .map(|pick| u32::try_from(pick).unwrap())
            .collect();
        let count = picks.len();
        picks.extend(std::iter::repeat_n(UNPICKED, padding));

        let run = || -> Result<usize> {
            let order = PickOrder::Blocks { block: BLOCK };
            let mut table = Vec::with_capacity(SOURCE);
            source(&mut table, 0, place + 1, (picks.len(), order))?;
            let picked = view(&load::u32s(backend, &picks)?);
            let counts = backend.alloc(&TensorDesc::new(DType::U32, [1]))?;
            let queue = backend.new_queue()?;
            let mut batch = queue.batch();
            // SAFETY: the picks hold the row's, and the counts a word.
            unsafe {
                check_picks(
                    backend,
                    &mut batch,
                    (picked, table),
                    [place, 1],
                    None,
                    view(&counts),
                )
            }?;
            queue.commit(batch).wait_host()?;
            let word = counts.to_bytes();
            Ok(u32::from_le_bytes(word[..4].try_into().unwrap()) as usize)
        };
        match run() {
            Ok(found) => {
                assert_eq!(found, count, "{ids:?} from block {offset}");
                Some(found)
            }
            Err(Error::Upstream(wrong)) => {
                assert_matches!(&*wrong, Error::Mismatch(_));
                assert_matches!(
                    cause::<ValidationError>(&*wrong),
                    ValidationError::AttentionPicks
                );
                None
            }
            Err(other) => panic!("{ids:?} from block {offset}: {other}"),
        }
    }

    /// The bitset of block ids finds a block named twice as comparing blocks pairwise does, which ids past the bitset still are:
    /// the same rows of blocks, at ids within it and past it, with and without `UNPICKED` after them, and rows of both.
    #[test]
    fn a_block_named_twice_is_found_by_its_id_as_pairwise() {
        let backend = Backend::new().unwrap();
        let distinct: Vec<usize> = (0..600).map(|i| (i * 7) % 600).collect();
        let mut far_apart = distinct.clone();
        far_apart[599] = far_apart[0];
        let rows: [(&str, Vec<usize>, bool); 7] = [
            ("no blocks", vec![], true),
            ("distinct", vec![5, 0, 3, 1], true),
            ("one named twice", vec![5, 0, 5, 1], false),
            ("first and last alike", vec![2, 7, 1, 2], false),
            ("next to each other", vec![3, 3], false),
            ("many, distinct", distinct, true),
            ("many, the first and last alike", far_apart, false),
        ];
        let past = SEEN_IDS;
        for (what, ids, good) in &rows {
            for padding in [0, 5] {
                let within = checked(&backend, ids, 0, padding);
                let pairwise = checked(&backend, ids, past, padding);
                assert_eq!(within.is_some(), *good, "{what}, {padding} unpicked");
                assert_eq!(within, pairwise, "{what}, {padding} unpicked");
            }
        }

        // Ids on both sides of the bitset's end, one named twice on either side or neither.
        let edge = past - 2;
        let mixed: [(&[usize], bool); 4] = [
            (&[0, 1, 2, 3], true),
            (&[0, 3, 1, 3], false),
            (&[0, 2, 1, 2], false),
            (&[1, 0, 1, 3], false),
        ];
        for (ids, good) in mixed {
            assert_eq!(
                checked(&backend, ids, edge, 3).is_some(),
                good,
                "{ids:?} from {edge}"
            );
        }
    }
}
