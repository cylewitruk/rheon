//! Term files: a model's terms as tensors and metadata, each record under its product's address.

use std::{
    collections::{BTreeMap, BTreeSet},
    convert::Infallible,
    fmt,
    num::ParseIntError,
};

use rheon_core::{
    Backend, DType, DeviceBuffer as _, Error, ProductKey, ReadBack, Result, TensorDesc, TensorFile,
    TensorView,
};

use crate::base::{AddAt, AddTerm, LowRank, LowRankProduct, LowRankRecord, NoTerm, Term, TermSlot};

/// Product addresses, metadata and tensors of a term file.
#[derive(Debug, thiserror::Error)]
pub enum TermFileError {
    /// A model without terms cannot hold one.
    #[error("a term record in a file for a model without terms")]
    NoRecord,
    /// The product address uses a reserved prefix.
    #[error("a product at {key}, of the prefix term files keep for their own")]
    Reserved {
        /// Requested key.
        key: ProductKey,
    },
    /// Two fields use the same name.
    #[error("two of {name} in a term file")]
    Duplicate {
        /// Name in the input.
        name: String,
    },
    /// The file holds another term kind.
    #[error("a term file of {kind}, expected {expected}")]
    Kind {
        /// Term kind recorded in the file.
        kind: String,
        /// Required value.
        expected: &'static str,
    },
    /// The file targets another base version.
    #[error("terms for {actual}, not {base}")]
    Base {
        /// Observed value.
        actual: Version,
        /// Expected base version.
        base: Version,
    },
    /// The file contains unrecognized metadata.
    #[error("a term file's {name}, which rheon doesn't write")]
    UnknownMetadata {
        /// Name in the input.
        name: String,
    },
    /// The record has a different set of fields.
    #[error("fields of {key} are {actual:?}, expected {expected:?}")]
    Fields {
        /// Requested key.
        key: ProductKey,
        /// Observed value.
        actual: Vec<String>,
        /// Required value.
        expected: &'static [&'static str],
    },
    /// The term omits its addition point.
    #[error("the record of {key} without where it is added")]
    MissingPosition {
        /// Requested key.
        key: ProductKey,
    },
    /// A required metadata key is missing.
    #[error("a file without {key}")]
    MissingMetadata {
        /// Requested key.
        key: String,
    },
    /// A name has no product prefix.
    #[error("a term file's {name}, of no product")]
    NoProduct {
        /// Name in the input.
        name: String,
    },
    /// The addition point is unknown.
    #[error("a term added at {other}")]
    Position {
        /// Unrecognized position value.
        other: String,
    },
    /// The model has no such product.
    #[error("a term for {key}, which no product of the model is")]
    UnknownProduct {
        /// Requested key.
        key: ProductKey,
    },
    /// The product has two term slots.
    #[error("two slots at {key}")]
    DuplicateSlot {
        /// Requested key.
        key: ProductKey,
    },
    /// A required factor is missing.
    #[error("no field {name}")]
    MissingField {
        /// Name in the input.
        name: String,
    },
    /// The factor must be a floating-point matrix.
    #[error("low-rank factor {name} has {desc:?}")]
    Factor {
        /// Name in the input.
        name: String,
        /// Tensor descriptor.
        desc: TensorDesc,
    },
    /// The factors disagree on rank.
    #[error("factors of ranks {rank} and {b_rank}, told {told:?}")]
    Rank {
        /// Factor rank.
        rank: usize,
        /// Second factor rank.
        b_rank: usize,
        /// Declared rank.
        told: Option<usize>,
    },
    /// A factor's rank or scale does not encode an integer.
    #[error("invalid low-rank {key} {value:?}: {source}")]
    Number {
        /// Metadata field.
        key: &'static str,
        /// Encoded number.
        value: String,
        /// Invalid digits or overflow.
        source: ParseIntError,
    },
    /// The factor metadata contains extra keys.
    #[error("unexpected low-rank metadata {names:?}")]
    Metadata {
        /// Names.
        names: Vec<String>,
    },
}

/// A term whose records are written to files and read from them: each record's fields as tensors, and metadata of its own.
pub trait TermFile<B: Backend>: Term<B> {
    /// Its name in a file.
    const KIND: &'static str;
    /// The names of a record's fields, each a tensor.
    const FIELDS: &'static [&'static str];

    /// The record's shape and arithmetic settings, without reading its parameter buffers.
    fn configuration(_: &Self::Record) -> BTreeMap<&'static str, String> {
        BTreeMap::new()
    }

    /// The fields of `record`, by name, read back from the device, and what it adds to the record's metadata.
    fn write(backend: &B, record: &Self::Record) -> Result<Written>
    where
        B: ReadBack;

    /// The record of `fields`, by name, each one of [`FIELDS`](Self::FIELDS), and `metadata`, its own, uploaded. Fails unless they
    /// describe one.
    fn read(
        backend: &B,
        fields: &BTreeMap<&str, TensorView<'_>>,
        metadata: &BTreeMap<&str, &str>,
    ) -> Result<Self::Record>;
}

/// A model whose terms are written to a term file, and read from one in place of its own.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't write or read its terms' file on backend `{B}`",
    label = "saving and going on need `SavesTerms` for this model, its term kind and this backend"
)]
pub trait SavesTerms<B: Backend> {
    /// The file of its terms, every one, for model `adapted` ([`encode`]).
    fn write_terms(&self, adapted: &Adapted) -> Result<TensorFile>;

    /// Takes the terms of `file` in place of its own, all or none, and with them an identity of its own; gives the model the file
    /// names. Fails, changing nothing, unless they are for base model `base`, one for each of its own terms, frozen ones included,
    /// each added where its own is and fitting as it.
    fn read_terms(&mut self, file: &TensorFile, base: &Version) -> Result<Adapted>;
}

/// A record as a file holds it: its fields, by name, and its metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Written {
    /// Each field's descriptor and bytes.
    pub fields: BTreeMap<&'static str, (TensorDesc, Vec<u8>)>,
    /// Its metadata, by name.
    pub metadata: BTreeMap<&'static str, String>,
}

/// A name and a revision, which never change for one version: of a base model, or of a set of terms.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Version {
    /// Its name.
    pub name: String,
    /// Its revision.
    pub revision: String,
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.name, self.revision)
    }
}

/// What a model with terms is: its base model's version, and its terms'. Two term sets on one base are two models.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Adapted {
    /// The base model's.
    pub base: Version,
    /// The terms'.
    pub terms: Version,
}

/// A diagnostic name, `base@revision+terms@revision`; models are told apart by the versions themselves.
impl fmt::Display for Adapted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}+{}", self.base, self.terms)
    }
}

/// The first segment of term files' own metadata, which no product's address has.
const RESERVED: &str = "rheon";
const KIND: &str = "rheon.term";
const BASE: [&str; 2] = ["rheon.base.name", "rheon.base.revision"];
const TERMS: [&str; 2] = ["rheon.terms.name", "rheon.terms.revision"];
const AT: &str = "at";

/// Records of terms, each with where it is added, by its product's address.
pub type TermRecords<R> = BTreeMap<ProductKey, (R, AddAt)>;

/// The file of `records`, each under its product's address, of terms `T` for model `adapted`.
pub fn encode<'r, B: ReadBack, T: TermFile<B>>(
    backend: &B,
    adapted: &Adapted,
    records: impl IntoIterator<Item = (ProductKey, (&'r T::Record, AddAt))>,
) -> Result<TensorFile>
where
    T::Record: 'r,
{
    let mut file = TensorFile::default();
    let meta = &mut file.metadata;
    meta.insert(KIND.into(), T::KIND.into());
    name_adapted(meta, adapted);
    for (key, (record, at)) in records {
        if key.segments()[0] == RESERVED {
            return Err(Error::request(TermFileError::Reserved { key: key.clone() }));
        }
        let written = T::write(backend, record)?;
        let own =
            |name: &str| ProductKey::new(key.segments().iter().map(String::as_str).chain([name]));
        let metadata = [(AT, at_name(at).to_owned())]
            .into_iter()
            .chain(written.metadata);
        for (name, value) in metadata {
            let name = own(name)?.to_string();
            if file.metadata.insert(name.clone(), value).is_some() {
                return Err(Error::request(TermFileError::Duplicate { name }));
            }
        }
        for (name, (desc, bytes)) in written.fields {
            file.insert(own(name)?.to_string(), desc, bytes)?;
        }
    }
    Ok(file)
}

/// The records of `file`, of terms `T`, each by its product's address, and the model they make, uploaded to `backend`. Fails unless
/// they are terms `T` for base model `base`, each record whole, every tensor one of a record's.
pub fn decode<B: Backend, T: TermFile<B>>(
    backend: &B,
    file: &TensorFile,
    base: &Version,
) -> Result<(Adapted, TermRecords<T::Record>)> {
    let kind = meta(file, KIND)?;
    if kind != T::KIND {
        return Err(Error::request(TermFileError::Kind {
            kind: kind.clone(),
            expected: T::KIND,
        }));
    }
    let adapted = adapted_of(file)?;
    if adapted.base != *base {
        return Err(Error::request(TermFileError::Base {
            actual: adapted.base,
            base: base.clone(),
        }));
    }
    // Each record's fields and metadata, by its product's address.
    let mut fields: BTreeMap<ProductKey, BTreeMap<&str, TensorView<'_>>> = BTreeMap::new();
    for (name, (desc, bytes)) in &file.tensors {
        let (key, field) = split(name)?;
        let view = TensorView::new(desc.clone(), bytes)?;
        fields.entry(key).or_default().insert(field, view);
    }
    let mut own: BTreeMap<ProductKey, BTreeMap<&str, &str>> = BTreeMap::new();
    let globals = [KIND, BASE[0], BASE[1], TERMS[0], TERMS[1]];
    for (name, value) in &file.metadata {
        if globals.contains(&name.as_str()) {
            continue;
        }
        if name.split('.').next() == Some(RESERVED) {
            return Err(Error::request(TermFileError::UnknownMetadata {
                name: name.to_owned(),
            }));
        }
        let (key, field) = split(name)?;
        own.entry(key.clone()).or_default().insert(field, value);
        fields.entry(key).or_default();
    }
    let mut records = BTreeMap::new();
    for (key, fields) in fields {
        if fields.len() != T::FIELDS.len() || !T::FIELDS.iter().all(|f| fields.contains_key(f)) {
            return Err(Error::request(TermFileError::Fields {
                key: key.clone(),
                actual: fields.keys().copied().map(str::to_owned).collect(),
                expected: T::FIELDS,
            }));
        }
        let mut metadata = own.remove(&key).unwrap_or_default();
        let at = metadata
            .remove(AT)
            .ok_or_else(|| Error::request(TermFileError::MissingPosition { key: key.clone() }))?;
        let at = at_of(at)?;
        let record = T::read(backend, &fields, &metadata)?;
        records.insert(key, (record, at));
    }
    Ok((adapted, records))
}

/// Names model `adapted` in a file's `metadata`, as [`adapted_of`] reads it.
pub fn name_adapted(metadata: &mut BTreeMap<String, String>, adapted: &Adapted) {
    for (keys, version) in [(BASE, &adapted.base), (TERMS, &adapted.terms)] {
        metadata.insert(keys[0].into(), version.name.clone());
        metadata.insert(keys[1].into(), version.revision.clone());
    }
}

/// The model a file's metadata names, as a term file's terms make it.
pub fn adapted_of(file: &TensorFile) -> Result<Adapted> {
    let version = |keys: [&str; 2]| {
        Ok::<_, Error>(Version {
            name: meta(file, keys[0])?.clone(),
            revision: meta(file, keys[1])?.clone(),
        })
    };
    Ok(Adapted {
        base: version(BASE)?,
        terms: version(TERMS)?,
    })
}

/// A file's metadata `key`.
fn meta<'f>(file: &'f TensorFile, key: &str) -> Result<&'f String> {
    (file.metadata.get(key))
        .ok_or_else(|| Error::request(TermFileError::MissingMetadata { key: key.into() }))
}

/// A tensor's or metadata's name, as its record's address and its own field.
fn split(name: &str) -> Result<(ProductKey, &str)> {
    let (key, field) = name
        .rsplit_once('.')
        .ok_or_else(|| Error::request(TermFileError::NoProduct { name: name.into() }))?;
    Ok((ProductKey::parse(key)?, field))
}

const fn at_name(at: AddAt) -> &'static str {
    match at {
        AddAt::Rounded => "rounded",
        AddAt::Inside => "inside",
    }
}

fn at_of(name: &str) -> Result<AddAt> {
    match name {
        "rounded" => Ok(AddAt::Rounded),
        "inside" => Ok(AddAt::Inside),
        other => Err(Error::request(TermFileError::Position {
            other: other.into(),
        })),
    }
}

/// A visit of term slots by their place in what is visited, for writing or reading them. A layer's visit of terms of its own kind
/// fails only when this fails, and visits the same addresses in the same order whatever its terms hold and whatever this puts in its
/// slots: for one layer and its effects, a slot's place in the visit is its own, and two visits are matched by it.
pub trait SlotVisit<R> {
    /// Visits the slot at `path`.
    fn slot(&mut self, path: &[&str], slot: &mut TermSlot<R>) -> Result<()>;
}

impl<R, F: FnMut(&[&str], &mut TermSlot<R>) -> Result<()>> SlotVisit<R> for F {
    fn slot(&mut self, path: &[&str], slot: &mut TermSlot<R>) -> Result<()> {
        self(path, slot)
    }
}

/// A visit that takes each full slot's record, by its address. Fails on an address visited twice.
#[derive(Debug)]
pub struct Gather<R> {
    records: TermRecords<R>,
    seen: BTreeSet<ProductKey>,
}

impl<R> Gather<R> {
    /// None yet.
    pub const fn new() -> Self {
        Self {
            records: BTreeMap::new(),
            seen: BTreeSet::new(),
        }
    }

    /// The records taken.
    pub fn records(self) -> TermRecords<R> {
        self.records
    }
}

impl<R> Default for Gather<R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R> SlotVisit<R> for Gather<R> {
    fn slot(&mut self, path: &[&str], slot: &mut TermSlot<R>) -> Result<()> {
        let key = once(&mut self.seen, path)?;
        if let Some(record) = slot.take() {
            self.records.insert(key, record);
        }
        Ok(())
    }
}

/// A visit that puts each of its records in the slot at its address. Fails on an address visited twice, and, when
/// [finished](Self::finish), on a record that no slot took.
#[derive(Debug)]
pub struct Fill<R> {
    records: TermRecords<R>,
    seen: BTreeSet<ProductKey>,
}

impl<R> Fill<R> {
    /// One of `records`.
    pub const fn new(records: TermRecords<R>) -> Self {
        Self {
            records,
            seen: BTreeSet::new(),
        }
    }

    /// Fails on a record that no slot took.
    pub fn finish(self) -> Result<()> {
        match self.records.keys().next() {
            Some(key) => Err(Error::request(TermFileError::UnknownProduct {
                key: key.clone(),
            })),
            None => Ok(()),
        }
    }
}

impl<R> SlotVisit<R> for Fill<R> {
    fn slot(&mut self, path: &[&str], slot: &mut TermSlot<R>) -> Result<()> {
        let key = once(&mut self.seen, path)?;
        *slot = self.records.remove(&key);
        Ok(())
    }
}

/// The address of `path`, noted in `seen`. Fails if it was there.
fn once(seen: &mut BTreeSet<ProductKey>, path: &[&str]) -> Result<ProductKey> {
    let key = ProductKey::new(path)?;
    if seen.insert(key.clone()) {
        Ok(key)
    } else {
        Err(Error::request(TermFileError::DuplicateSlot { key }))
    }
}

/// `visit`, with `segment` before each path. A path of fewer than eight segments is joined on the stack, so its visit allocates nothing.
pub fn within<'v, R>(segment: &'v str, visit: &'v mut impl SlotVisit<R>) -> impl SlotVisit<R> + 'v {
    move |path: &[&str], slot: &mut TermSlot<R>| {
        if path.len() < ROOM {
            let mut joined = [""; ROOM];
            joined[0] = segment;
            joined[1..=path.len()].copy_from_slice(path);
            visit.slot(&joined[..=path.len()], slot)
        } else {
            let joined: Vec<&str> = [segment].into_iter().chain(path.iter().copied()).collect();
            visit.slot(&joined, slot)
        }
    }
}

/// The segments of a path that [`within`] joins without allocating.
const ROOM: usize = 8;

impl<B: Backend> TermFile<B> for NoTerm {
    const KIND: &'static str = "none";
    const FIELDS: &'static [&'static str] = &[];

    fn write(_: &B, record: &Infallible) -> Result<Written> {
        match *record {}
    }

    fn read(
        _: &B,
        _: &BTreeMap<&str, TensorView<'_>>,
        _: &BTreeMap<&str, &str>,
    ) -> Result<Infallible> {
        Err(Error::mismatch(TermFileError::NoRecord))
    }
}

impl<B: LowRankProduct + AddTerm> TermFile<B> for LowRank {
    const KIND: &'static str = "low_rank";
    const FIELDS: &'static [&'static str] = &["a", "b"];

    fn configuration(record: &LowRankRecord<B>) -> BTreeMap<&'static str, String> {
        BTreeMap::from([
            ("rank", record.rank.to_string()),
            ("scale", format!("{:08x}", record.scale.to_bits())),
        ])
    }

    /// `a` and `b`, `f32`; its rank, and its scale by its bits.
    fn write(backend: &B, record: &LowRankRecord<B>) -> Result<Written>
    where
        B: ReadBack,
    {
        let rank = record.rank;
        let factor = |buffer: &B::Buffer, rows: bool| {
            let width = buffer.byte_len() / DType::F32.size_bytes() / rank.max(1);
            let shape = if rows { [rank, width] } else { [width, rank] };
            Ok::<_, Error>((
                TensorDesc::new(DType::F32, shape),
                backend.read_back(buffer)?,
            ))
        };
        let mut written = Written::default();
        written.fields.insert("a", factor(&record.a, true)?);
        written.fields.insert("b", factor(&record.b, false)?);
        written.metadata = Self::configuration(record);
        Ok(written)
    }

    fn read(
        backend: &B,
        fields: &BTreeMap<&str, TensorView<'_>>,
        metadata: &BTreeMap<&str, &str>,
    ) -> Result<LowRankRecord<B>> {
        let field = |name: &str| {
            let view = fields
                .get(name)
                .ok_or_else(|| Error::request(TermFileError::MissingField { name: name.into() }))?;
            match view.desc().shape[..] {
                [rows, cols] if view.desc().dtype == DType::F32 => Ok((view, [rows, cols])),
                _ => Err(Error::mismatch(TermFileError::Factor {
                    name: name.into(),
                    desc: view.desc().clone(),
                })),
            }
        };
        let ((a, [rank, _]), (b, [_, b_rank])) = (field("a")?, field("b")?);
        let invalid = |key, value: &str, source| {
            Error::request(TermFileError::Number {
                key,
                value: value.into(),
                source,
            })
        };
        let told = metadata
            .get("rank")
            .map(|r| r.parse::<usize>().map_err(|e| invalid("rank", r, e)))
            .transpose()?;
        if rank == 0 || b_rank != rank || told != Some(rank) {
            return Err(Error::mismatch(TermFileError::Rank { rank, b_rank, told }));
        }
        let bits = metadata.get("scale").ok_or_else(|| {
            Error::request(TermFileError::MissingMetadata {
                key: "scale".into(),
            })
        })?;
        let scale = u32::from_str_radix(bits, 16)
            .map(f32::from_bits)
            .map_err(|e| invalid("scale", bits, e))?;
        if metadata.len() != 2 {
            return Err(Error::request(TermFileError::Metadata {
                names: metadata.keys().copied().map(str::to_owned).collect(),
            }));
        }
        Ok(LowRankRecord {
            a: backend.upload(a)?,
            b: backend.upload(b)?,
            rank,
            scale,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::{Error, ProductKey};

    use super::{Fill, Gather, SlotVisit as _, TermRecords};
    use crate::base::AddAt;

    /// Two slots at one address are refused, writing or reading, also where one is empty.
    #[test]
    fn two_slots_at_one_address_are_refused() {
        let mut gather = Gather::<u8>::new();
        gather
            .slot(&["head"], &mut Some((1, AddAt::Rounded)))
            .unwrap();
        assert_matches!(gather.slot(&["head"], &mut None), Err(Error::Request(_)));
        let key = ProductKey::new(["head"]).unwrap();
        let mut fill = Fill::new(TermRecords::from([(key, (1_u8, AddAt::Rounded))]));
        fill.slot(&["head"], &mut None).unwrap();
        assert_matches!(fill.slot(&["head"], &mut None), Err(Error::Request(_)));
    }
}
