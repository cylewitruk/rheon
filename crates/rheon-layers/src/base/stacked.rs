//! Terms on one input run together: a group's low-rank `A`s in one product, and what each keeps for its backward.

use std::{
    collections::{BTreeMap, BTreeSet},
    marker::PhantomData,
};

use rheon_core::{
    Backend, Batch as _, DType, DeviceBuffer as _, Error, QuantFormat, ReadBack, Result,
    TensorDesc, TensorView,
};

use crate::base::{
    AddAt, AddTerm, ExactTerm, ExactTermBack, GroupTerm, Linear, LowRank, LowRankRecord,
    LowRankStacked, Term, TermAsked, TermBack, TermFile, TermGrads, TermRows, TermSlot, TermUse,
    Written,
};

/// Terms, names and saved values for a grouped product.
#[derive(Debug, thiserror::Error)]
pub enum GroupError {
    /// The term count differs from the output count.
    #[error("{actual} terms for {expected} outputs")]
    Terms {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The grouped operation cannot add terms before rounding.
    #[error("a grouped term added inside its product's rounding")]
    BeforeRounding,
    /// The same saved value was recorded twice.
    #[error("{name} kept twice")]
    Duplicate {
        /// Name in the input.
        name: String,
    },
    /// The saved value count differs from the group size.
    #[error("{actual} kept for a group of {expected}")]
    Kept {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
}

/// A term kind whose terms on one input run together, and whose product, added after the base's rounding, is the base and then
/// [`Term::add`].
pub trait StacksTerms<B: Backend>: Term<B> {
    /// Encodes `terms`, added after their products' rounding, unbiased and not reading their base output, into `outs`, which
    /// hold their base outputs, together: the terms of rows `x` added. Gives what each kept for its backward, where asked.
    fn add_group(
        backend: &B,
        batch: &mut B::Batch,
        x: &B::Buffer,
        terms: &[GroupTerm<'_, Self::Record>],
        outs: &mut [&mut B::Buffer],
    ) -> Result<Vec<Option<B::Buffer>>>;

    /// Encodes the term of `record` added to `out`, its product's base output, from `kept`, what [`add_group`](Self::add_group)
    /// kept of it: [`Term::add`]'s bytes.
    fn add_kept(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        record: &Self::Record,
        kept: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>;
}

/// One `A` product of a group's low-rank terms, and each term's `B`, then added.
impl<B: LowRankStacked + AddTerm> StacksTerms<B> for LowRank {
    fn add_group(
        backend: &B,
        batch: &mut B::Batch,
        x: &B::Buffer,
        terms: &[GroupTerm<'_, LowRankRecord<B>>],
        outs: &mut [&mut B::Buffer],
    ) -> Result<Vec<Option<B::Buffer>>> {
        if terms.len() != outs.len() {
            return Err(Error::mismatch(GroupError::Terms {
                actual: terms.len(),
                expected: outs.len(),
            }));
        }
        let mut hs = Vec::with_capacity(terms.len());
        for (term, out) in terms.iter().zip(outs.iter()) {
            grouped(term.usage)?;
            let rows = term.usage.rows::<B>(x, out)?;
            Self::fits(term.record, [term.usage.outputs, term.usage.inputs])?;
            hs.push(backend.alloc_unset(&TensorDesc::new(DType::F32, [rows, term.record.rank]))?);
        }
        let Some(first) = terms.first() else {
            return Ok(Vec::new());
        };
        batch.atomically(|batch| {
            let factors: Vec<(&B::Buffer, usize)> =
                terms.iter().map(|t| (&t.record.a, t.record.rank)).collect();
            let mut made: Vec<&mut B::Buffer> = hs.iter_mut().collect();
            backend.low_rank_down(batch, first.usage.dtype, x, &factors, &mut made)?;
            for ((term, out), h) in terms.iter().zip(outs.iter_mut()).zip(&hs) {
                Self::add_kept(backend, batch, term.usage, term.record, h, out)?;
            }
            Ok(())
        })?;
        Ok((terms.iter().zip(hs))
            .map(|(term, h)| term.keep.then_some(h))
            .collect())
    }

    /// `(h · Bᵀ) · scale`, then added.
    fn add_kept(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        record: &LowRankRecord<B>,
        kept: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        grouped(usage)?;
        Self::fits(record, [usage.outputs, usage.inputs])?;
        let rows = TensorDesc::count_rows(usage.dtype, usage.outputs, out.byte_len())?;
        TensorDesc::new(DType::F32, [rows, record.rank]).check_bytes(kept.byte_len())?;
        let mut term = backend.alloc_unset(&TensorDesc::new(DType::F32, [rows, usage.outputs]))?;
        batch.atomically(|batch| {
            backend.low_rank_up(
                batch,
                kept,
                &record.b,
                (record.rank, record.scale),
                &mut term,
            )?;
            backend.add_term(batch, usage.dtype, &term, out)
        })
    }
}

/// Fails unless a term of `usage` may run in a group: added after its product's rounding.
fn grouped(usage: TermUse) -> Result<()> {
    if usage.at == AddAt::Rounded {
        Ok(())
    } else {
        Err(Error::capability(GroupError::BeforeRounding))
    }
}

/// Term kind `T`, whose terms on one input run together ([`StacksTerms`]): `T` in every other way, its records, files and backward
/// included.
pub struct Stacked<T>(PhantomData<fn() -> T>);

impl<B: Backend, T: StacksTerms<B>> Term<B> for Stacked<T> {
    type Record = T::Record;

    const READS_BASE: bool = T::READS_BASE;

    fn fits(record: &T::Record, shape: [usize; 2]) -> Result<()> {
        T::fits(record, shape)
    }

    fn scratch(record: &T::Record, usage: TermUse, rows: usize) -> Result<usize> {
        T::scratch(record, usage, rows)
    }

    fn add(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        record: &T::Record,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        T::add(backend, batch, usage, record, x, out)
    }

    fn product<Q: QuantFormat>(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        matrix: &<B as Linear<Q>>::Matrix,
        record: &T::Record,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()>
    where
        B: Linear<Q>,
    {
        T::product::<Q>(backend, batch, usage, matrix, record, x, out)
    }

    /// Its bases, then its terms together.
    fn group(
        backend: &B,
        batch: &mut B::Batch,
        x: &B::Buffer,
        terms: &[GroupTerm<'_, T::Record>],
        outs: &mut [&mut B::Buffer],
        bases: impl FnOnce(&mut B::Batch, &mut [&mut B::Buffer]) -> Result<()>,
    ) -> Result<Option<Vec<Option<B::Buffer>>>> {
        batch
            .atomically(|batch| {
                bases(batch, outs)?;
                T::add_group(backend, batch, x, terms, outs)
            })
            .map(Some)
    }
}

impl<B: Backend, T: StacksTerms<B> + ExactTerm<B>> ExactTerm<B> for Stacked<T> {}

impl<B: Backend, T: StacksTerms<B> + TermFile<B>> TermFile<B> for Stacked<T> {
    const KIND: &'static str = T::KIND;
    const FIELDS: &'static [&'static str] = T::FIELDS;

    fn configuration(record: &T::Record) -> BTreeMap<&'static str, String> {
        T::configuration(record)
    }

    fn write(backend: &B, record: &T::Record) -> Result<Written>
    where
        B: ReadBack,
    {
        T::write(backend, record)
    }

    fn read(
        backend: &B,
        fields: &BTreeMap<&str, TensorView<'_>>,
        metadata: &BTreeMap<&str, &str>,
    ) -> Result<T::Record> {
        T::read(backend, fields, metadata)
    }
}

impl<B: Backend, T: StacksTerms<B> + TermBack<B>> TermBack<B> for Stacked<T> {
    type Grads = T::Grads;
    type Gradient = T::Gradient;

    fn grads(backend: &B, record: &T::Record) -> Result<T::Grads> {
        T::grads(backend, record)
    }

    fn scratch_back(
        record: &T::Record,
        usage: TermUse,
        rows: usize,
        asked: TermAsked,
    ) -> Result<usize> {
        T::scratch_back(record, usage, rows, asked)
    }

    /// From what its forward kept, if given, as [`StacksTerms::add_kept`] adds it; else as `T` does.
    fn again<Q: QuantFormat>(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        matrix: &<B as Linear<Q>>::Matrix,
        record: &T::Record,
        (x, kept): (&B::Buffer, Option<&B::Buffer>),
        out: &mut B::Buffer,
    ) -> Result<Option<B::Buffer>>
    where
        B: Linear<Q>,
    {
        match kept {
            Some(kept) if usage.at == AddAt::Rounded && !T::READS_BASE => {
                usage.check::<B, Q>(backend, matrix)?;
                batch.atomically(|batch| {
                    backend.matmul(batch, usage.dtype, usage.arithmetic, matrix, x, out)?;
                    T::add_kept(backend, batch, usage, record, kept, out)
                })?;
                Ok(None)
            }
            _ => T::again::<Q>(backend, batch, usage, matrix, record, (x, kept), out),
        }
    }

    fn back(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        record: &T::Record,
        rows: TermRows<'_, B>,
        asked: TermGrads<'_, B, T::Grads>,
    ) -> Result<()> {
        T::back(backend, batch, usage, record, rows, asked)
    }

    fn finish(backend: &B, batch: &mut B::Batch, grads: T::Grads) -> Result<T::Gradient> {
        T::finish(backend, batch, grads)
    }

    fn params(record: &T::Record) -> Vec<&B::Buffer> {
        T::params(record)
    }

    fn gradients(gradient: T::Gradient) -> Vec<B::Buffer> {
        T::gradients(gradient)
    }

    fn rebuilt(record: &T::Record, params: Vec<B::Buffer>) -> Result<T::Record> {
        T::rebuilt(record, params)
    }

    fn fits_as(record: &T::Record, old: &T::Record) -> Result<()> {
        T::fits_as(record, old)
    }
}

impl<B: Backend, T: StacksTerms<B> + ExactTermBack<B>> ExactTermBack<B> for Stacked<T> {}

/// What a part's terms keep for their backward, by their slots' names in the part: which are wanted, and what was kept, which the
/// part's backward reads.
#[derive(Debug)]
pub struct Keep<B: Backend> {
    scope: Vec<String>,
    wanted: BTreeSet<String>,
    kept: BTreeMap<String, B::Buffer>,
}

impl<B: Backend> Keep<B> {
    /// Keeping what `wanted` names.
    pub fn wanting(wanted: impl IntoIterator<Item = String>) -> Self {
        Self {
            scope: Vec::new(),
            wanted: wanted.into_iter().collect(),
            kept: BTreeMap::new(),
        }
    }

    /// What was kept, by name, for a backward to read.
    pub fn kept(kept: BTreeMap<String, B::Buffer>) -> Self {
        Self {
            scope: Vec::new(),
            wanted: BTreeSet::new(),
            kept,
        }
    }

    /// `name` in the current scope.
    fn full(&self, name: &str) -> String {
        (self.scope.iter().map(String::as_str))
            .chain([name])
            .collect::<Vec<_>>()
            .join(".")
    }

    /// Whether `name` is wanted.
    pub fn wants(&self, name: &str) -> bool {
        self.wanted.contains(&self.full(name))
    }

    /// Keeps `buffer` as `name`. Fails if something is kept there.
    pub fn put(&mut self, name: &str, buffer: B::Buffer) -> Result<()> {
        self.keep_all([(name.to_owned(), buffer)])
    }

    /// Keeps each of `kept` by its name, all or, if one is kept already or twice, none.
    pub fn keep_all(&mut self, kept: impl IntoIterator<Item = (String, B::Buffer)>) -> Result<()> {
        let kept: Vec<(String, B::Buffer)> = (kept.into_iter())
            .map(|(name, buffer)| (self.full(&name), buffer))
            .collect();
        let mut names = BTreeSet::new();
        for (name, _) in &kept {
            if self.kept.contains_key(name) || !names.insert(name) {
                return Err(Error::contract(GroupError::Duplicate {
                    name: name.clone(),
                }));
            }
        }
        self.kept.extend(kept);
        Ok(())
    }

    /// What is kept as `name`.
    pub fn get(&self, name: &str) -> Option<&B::Buffer> {
        self.kept.get(&self.full(name))
    }

    /// Runs `f` with names under `segment`, as a part's slots under it are named.
    pub fn within<R>(&mut self, segment: &str, f: impl FnOnce(&mut Self) -> R) -> R {
        self.scope.push(segment.to_owned());
        let r = f(self);
        self.scope.pop();
        r
    }

    /// An empty keep wanting what this does, in its scope: to stage what a part keeps until all of it is encoded, then
    /// [merge](Self::merge) it.
    #[must_use]
    pub fn staged(&self) -> Self {
        Self {
            scope: self.scope.clone(),
            wanted: self.wanted.clone(),
            kept: BTreeMap::new(),
        }
    }

    /// Keeps what `staged` kept, all or, if one is kept already, none.
    pub fn merge(&mut self, staged: Self) -> Result<()> {
        if let Some(name) = staged
            .kept
            .keys()
            .find(|name| self.kept.contains_key(*name))
        {
            return Err(Error::contract(GroupError::Duplicate {
                name: name.clone(),
            }));
        }
        self.kept.extend(staged.kept);
        Ok(())
    }

    /// What was kept, by name.
    pub fn into_kept(self) -> BTreeMap<String, B::Buffer> {
        self.kept
    }
}

/// A product of a group on one input, as [`encode_group`] runs it.
#[derive(Debug)]
pub struct Member<'a, B: Backend, R> {
    /// Its slot's name in the part.
    pub name: String,
    /// What its term is given; its widths and arithmetic are the product's.
    pub usage: TermUse,
    /// Its term, if it has one.
    pub slot: TermSlot<&'a R>,
    /// Whether its product has a bias.
    pub biased: bool,
    /// Its output.
    pub out: &'a mut B::Buffer,
}

/// Encodes a group of products of rows `x`, `members`: the terms added after their rounding, of unbiased products and not reading
/// their base output, through [`Term::group`], their bases by `base`, then every other by `alone`, each as its part runs it alone; or,
/// if the term kind declines, all of them by `alone`, in their order. Gives what the group's terms kept where `keep` wants it, by
/// name, for the part to [keep](Keep::keep_all) once all of it is encoded. Either all of it is encoded, or, if it fails, none.
pub fn encode_group<B: Backend, T: Term<B>>(
    backend: &B,
    batch: &mut B::Batch,
    x: &B::Buffer,
    members: &mut [Member<'_, B, T::Record>],
    keep: Option<&Keep<B>>,
    mut alone: impl FnMut(&mut B::Batch, usize, &mut B::Buffer) -> Result<()>,
    mut base: impl FnMut(&mut B::Batch, usize, &mut B::Buffer) -> Result<()>,
) -> Result<Vec<(String, B::Buffer)>> {
    let joins = |m: &Member<'_, B, T::Record>| {
        !m.biased && !T::READS_BASE && matches!(m.slot, Some((_, AddAt::Rounded)))
    };
    let joined: Vec<usize> = (0..members.len()).filter(|&i| joins(&members[i])).collect();
    let terms: Vec<GroupTerm<'_, T::Record>> = (joined.iter())
        .filter_map(|&i| {
            let m = &members[i];
            let (record, _) = m.slot?;
            Some(GroupTerm {
                usage: m.usage,
                record,
                keep: keep.is_some_and(|k| k.wants(&m.name)),
            })
        })
        .collect();
    let names: Vec<String> = joined.iter().map(|&i| members[i].name.clone()).collect();
    batch.atomically(|batch| {
        let mut outs: Vec<&mut B::Buffer> = (members.iter_mut().enumerate())
            .filter(|(i, _)| joined.contains(i))
            .map(|(_, m)| &mut *m.out)
            .collect();
        let bases = |batch: &mut B::Batch, outs: &mut [&mut B::Buffer]| {
            for (&i, out) in joined.iter().zip(outs.iter_mut()) {
                base(batch, i, out)?;
            }
            Ok(())
        };
        let grouped = if outs.is_empty() {
            None
        } else {
            T::group(backend, batch, x, &terms, &mut outs, bases)?
        };
        drop(outs);
        let Some(kept) = grouped else {
            // Declined, having encoded nothing: each alone, in order.
            for (i, member) in members.iter_mut().enumerate() {
                alone(batch, i, &mut *member.out)?;
            }
            return Ok(Vec::new());
        };
        for (i, member) in members.iter_mut().enumerate() {
            if !joined.contains(&i) {
                alone(batch, i, &mut *member.out)?;
            }
        }
        if kept.len() != names.len() {
            return Err(Error::contract(GroupError::Kept {
                actual: kept.len(),
                expected: names.len(),
            }));
        }
        Ok((names.into_iter().zip(kept))
            .filter_map(|(name, kept)| Some((name, kept?)))
            .collect())
    })
}
