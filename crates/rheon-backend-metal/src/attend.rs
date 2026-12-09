//! Reading keys and values: by a range of places for each row, or by the places that its row of picks names.

use std::sync::Arc;

use rheon_core::{CacheRows, DType, Error, Result, TensorDesc, backend::DeviceBuffer as _};
use rheon_layers_attn::{
    Attend, AttendParams, AttendPicked, Combining, KeyedRows, PickedSource, ScoreStep, Sources,
    Weighting, check_attend, check_attend_picked,
};

use crate::{
    Backend, Batch, Buffer,
    access::Use,
    base::{self, Launch, Scalar, view},
    dispatch::{Arguments, Grid},
    elementwise,
    kernels::{Family, Kernel},
    memory::{Allocation, View},
};

/// Places of a leaf, and leaves of a run, as `attend.metal` has them.
const LEAF: usize = 32;
const RUN: usize = 32;

/// Threads of a threadgroup of `attend`.
const THREADS: usize = 256;

/// The function constants that say a call reads by picks, has a sink, and has steps.
const PICKS: usize = 350;
const SINKS: usize = 351;
const STEPS: usize = 352;

/// Where the word goes that a bad pick raises.
const WRONG: usize = 8;

/// Steps that a call may have.
const MOST_STEPS: usize = 4;

/// What a row reads: the first read's index among its sequence's keys, how many (with picks, which the kernels count, their most), and
/// `k`, which its values are
/// scaled by `2^−k` with.
fn read(begin: usize, count: usize) -> Result<[u32; 3]> {
    let k = count.max(1).next_power_of_two().trailing_zeros();
    let word = |v: usize| {
        u32::try_from(v).map_err(|_| Error::Unsupported("reads past 2^32 places, on Metal"))
    };
    Ok([word(begin)?, word(count)?, k])
}

/// Runs of a row that reads `count` places.
const fn runs(count: usize) -> usize {
    count.div_ceil(LEAF).div_ceil(RUN)
}

/// Records one sequence's reads.
struct Reading<'a> {
    backend: &'a Backend,
    params: &'a AttendParams,
    combining: &'a Combining<'a, Backend>,
    scalar: Scalar,
}

impl Reading<'_> {
    /// The steps as `attend.metal` takes them, and each one's buffer, if it has one, in its slot.
    fn steps(&self) -> Result<(Vec<u8>, Vec<Option<View>>)> {
        let steps = &self.combining.steps;
        if steps.len() > MOST_STEPS {
            return Err(Error::Unsupported("more than 4 steps of scores, on Metal"));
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

    /// What both launches of a sequence's rows read and write: each row's reads, the call's sizes, the answers and the runs' parts. Also
    /// the keys and values, as one view each, and the runs that a row has at most.
    ///
    /// # Safety
    ///
    /// The call must have been checked, and the reads be the rows'.
    unsafe fn prepare(
        &self,
        batch: &mut Batch,
        s: &KeyedRows<'_, Backend>,
        out: &Buffer,
        at: usize,
        (reads, width): (&[[u32; 3]], usize),
    ) -> Result<Prepared> {
        let p = self.params;
        let (dtype, w) = (p.dtype, p.widths()?);
        let parts = |cached: &[CacheRows<'_, Backend>], width: usize| -> Vec<(View, usize)> {
            let part = |part: &CacheRows<'_, Backend>| {
                (view(part.buffer).skip(dtype, part.start * width), part.rows)
            };
            cached.iter().map(part).collect()
        };
        let (keys, values) = (parts(&s.keys, w.keys), parts(&s.values, w.values));
        // SAFETY: the keys and values are checked.
        let together = |batch: &mut Batch, parts: &[(View, usize)], width| unsafe {
            base::together(self.backend, batch, dtype, width, parts)
        };
        let (keys, values) = (
            together(batch, &keys, w.keys)?,
            together(batch, &values, w.values)?,
        );
        let most = reads
            .iter()
            .map(|r| runs(r[1] as usize))
            .max()
            .unwrap_or(0)
            .max(1);
        let answers = view(out).part(dtype, at * w.read, s.rows * w.read);
        let partial = if most > 1 {
            let floats = s.rows * p.heads * most * (2 + p.value.div_ceil(32) * 32);
            View::from(Arc::new(Allocation::new(self.backend, floats * 4)?))
        } else {
            // Not written: every row has one run.
            answers.clone()
        };
        let held: usize = s.keys.iter().map(|part| part.rows).sum();
        let word = |v: usize| {
            u32::try_from(v).map_err(|_| Error::Unsupported("sizes past 2^32, on Metal"))
        };
        let place = |v: usize| u64::try_from(v).map_err(|_| Error::Unsupported("places past 2^64"));
        let mut sizes = Vec::new();
        sizes.extend(place(s.start)?.to_ne_bytes());
        sizes.extend(place(s.first)?.to_ne_bytes());
        let steps = self.combining.steps.len();
        for v in [p.heads, p.key_heads, most, held, width, steps] {
            sizes.extend(word(v)?.to_ne_bytes());
        }
        sizes.extend(p.scale.to_ne_bytes());
        // `AttendSizes` is padded to its 8-byte words.
        sizes.extend([0; 4]);
        let table = reads
            .iter()
            .flatten()
            .flat_map(|w| w.to_ne_bytes())
            .collect();
        Ok(Prepared {
            keys,
            values,
            answers,
            partial,
            sizes,
            table,
            most,
        })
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

    /// Records the rows of `s`, from row `at` of the call: what each reads, and its picks, if it reads by them.
    ///
    /// # Safety
    ///
    /// The call must have been checked, and the reads and picks be the rows'.
    unsafe fn sequence(
        &self,
        batch: &mut Batch,
        s: &KeyedRows<'_, Backend>,
        [queries, out]: [&Buffer; 2],
        at: usize,
        reads: &[[u32; 3]],
        picks: Option<(&Buffer, usize)>,
    ) -> Result<()> {
        let (p, rows) = (self.params, s.rows);
        if rows == 0 {
            return Ok(());
        }
        let (dtype, w) = (p.dtype, p.widths()?);
        let width = picks.map_or(0, |(_, width)| width);
        // SAFETY: as for this function.
        let prepared = unsafe { self.prepare(batch, s, out, at, (reads, width)) }?;
        let rows_of = |buffer, width| view(buffer).part(dtype, at * width, rows * width);
        let mut arguments = self
            .shared(&prepared)?
            .buffer(0, rows_of(queries, w.queries), Use::Read)
            .buffer(1, prepared.keys.clone(), Use::Read)
            .buffer(2, prepared.values.clone(), Use::Read);
        let own =
            picks.map(|(picks, width)| view(picks).part(DType::U32, at * width, rows * width));
        if let Some(own) = &own {
            arguments = arguments.buffer(7, own.clone(), Use::Read).flag(
                self.backend,
                WRONG,
                "a pick that its row can't read",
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
        let constants = [
            (PICKS, picks.is_some()),
            (SINKS, sunk),
            (STEPS, !self.combining.steps.is_empty()),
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
            kernel: Kernel::new(Family::Attend, "attend_merge", &merge)
                .with_constants(&[(PICKS, own.is_some()), (SINKS, sunk)]),
            grid: Grid::Groups([p.heads, rows, 1]),
            group: [32, 1, 1],
        };
        let mut arguments = self.shared(&prepared)?;
        if let Some(own) = own {
            arguments = arguments.buffer(7, own, Use::Read);
        }
        // SAFETY: as above; the parts hold each row's runs.
        unsafe { base::launch(self.backend, batch, &launch, arguments) }
    }
}

/// What both launches of a sequence's rows use.
struct Prepared {
    keys: View,
    values: View,
    answers: View,
    partial: View,
    sizes: Vec<u8>,
    table: Vec<u8>,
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
        let scalar = Scalar::new(params.dtype)?;
        let all = check_attend::<S, Self>(params, sources, combining, queries, sequences, out)?;
        let mut reads = Vec::with_capacity(all.len());
        for ranges in all {
            reads.push(match &ranges[..] {
                [] => read(0, 0)?,
                [range] => read(range.start, range.len())?,
                _ => {
                    return Err(Error::Unsupported(
                        "rows that read more than one range of keys, on Metal",
                    ));
                }
            });
        }
        let reading = Reading {
            backend: self,
            params,
            combining,
            scalar,
        };
        let mut at = 0;
        for s in sequences {
            // SAFETY: the call is checked, and the reads are the rows'.
            unsafe {
                reading.sequence(batch, s, [queries, out], at, &reads[at..at + s.rows], None)
            }?;
            at += s.rows;
        }
        Ok(())
    }
}

impl AttendPicked for Backend {
    fn attend_picked(
        &self,
        batch: &mut Batch,
        params: &AttendParams,
        combining: &Combining<'_, Self>,
        queries: &Buffer,
        sources: &[PickedSource<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        let scalar = Scalar::new(params.dtype)?;
        let rows = check_attend_picked(params, combining, queries, sources, out)?;
        if combining.weighting != Weighting::Wide {
            return Err(Error::Unsupported("weights in blocks of picks"));
        }
        let [
            PickedSource {
                sequences,
                picks: (picks, width),
            },
        ] = sources
        else {
            return Err(Error::Unsupported(
                "a read of more than one source by picks",
            ));
        };
        let (sequences, width) = (*sequences, *width);
        TensorDesc::new(DType::U32, [rows, width]).check_bytes(picks.byte_len())?;
        let reads = vec![read(0, width)?; rows];
        let reading = Reading {
            backend: self,
            params,
            combining,
            scalar,
        };
        let mut at = 0;
        for s in sequences {
            // SAFETY: the call is checked; each row reads at most `width` places, which the kernel checks before it loads by them.
            unsafe {
                reading.sequence(
                    batch,
                    s,
                    [queries, out],
                    at,
                    &reads[at..at + s.rows],
                    Some((picks, width)),
                )
            }?;
            at += s.rows;
        }
        Ok(())
    }
}
