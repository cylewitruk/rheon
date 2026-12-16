//! Term files: a model's terms as tensors and metadata, each record under its product's address.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use rheon_core::{
    Backend, DType, DeviceBuffer as _, Error, ProductKey, ReadBack, Result, TensorDesc, TensorFile,
    TensorView,
};

use crate::base::{AddAt, AddTerm, LowRank, LowRankProduct, LowRankRecord, Term, TermSlot};

/// A term whose records are written to files and read from them: each record's fields as tensors, and metadata of its own.
pub trait TermFile<B: Backend>: Term<B> {
    /// Its name in a file.
    const KIND: &'static str;
    /// The names of a record's fields, each a tensor.
    const FIELDS: &'static [&'static str];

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
            return Err(Error::InvalidConfig(format!(
                "a product at {key}, of the prefix term files keep for their own"
            )));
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
                return Err(Error::InvalidConfig(format!(
                    "two of {name} in a term file"
                )));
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
        return Err(Error::InvalidConfig(format!(
            "a term file of {kind}, not {}",
            T::KIND
        )));
    }
    let adapted = adapted_of(file)?;
    if adapted.base != *base {
        return Err(Error::InvalidConfig(format!(
            "terms for {}, not {base}",
            adapted.base
        )));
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
            return Err(Error::InvalidConfig(format!(
                "a term file's {name}, which rheon doesn't write"
            )));
        }
        let (key, field) = split(name)?;
        own.entry(key.clone()).or_default().insert(field, value);
        fields.entry(key).or_default();
    }
    let mut records = BTreeMap::new();
    for (key, fields) in fields {
        if fields.len() != T::FIELDS.len() || !T::FIELDS.iter().all(|f| fields.contains_key(f)) {
            return Err(Error::InvalidConfig(format!(
                "the record of {key} has {:?}, not {:?}",
                fields.keys().collect::<Vec<_>>(),
                T::FIELDS
            )));
        }
        let mut metadata = own.remove(&key).unwrap_or_default();
        let at = metadata.remove(AT).ok_or_else(|| {
            Error::InvalidConfig(format!("the record of {key} without where it is added"))
        })?;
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
    (file.metadata.get(key)).ok_or_else(|| Error::InvalidConfig(format!("a file without {key}")))
}

/// A tensor's or metadata's name, as its record's address and its own field.
fn split(name: &str) -> Result<(ProductKey, &str)> {
    let (key, field) = name
        .rsplit_once('.')
        .ok_or_else(|| Error::InvalidConfig(format!("a term file's {name}, of no product")))?;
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
        other => Err(Error::InvalidConfig(format!("a term added at {other}"))),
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
            Some(key) => Err(Error::InvalidConfig(format!(
                "a term for {key}, which no product of the model is"
            ))),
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
        Err(Error::InvalidConfig(format!("two slots at {key}")))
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

impl<B: LowRankProduct + AddTerm> TermFile<B> for LowRank {
    const KIND: &'static str = "low_rank";
    const FIELDS: &'static [&'static str] = &["a", "b"];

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
        written.metadata.insert("rank", rank.to_string());
        written
            .metadata
            .insert("scale", format!("{:08x}", record.scale.to_bits()));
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
                .ok_or_else(|| Error::InvalidConfig(format!("no field {name}")))?;
            match view.desc().shape[..] {
                [rows, cols] if view.desc().dtype == DType::F32 => Ok((view, [rows, cols])),
                _ => Err(Error::Shape(format!(
                    "a low-rank factor of {:?}",
                    view.desc()
                ))),
            }
        };
        let ((a, [rank, _]), (b, [_, b_rank])) = (field("a")?, field("b")?);
        let told = metadata.get("rank").and_then(|r| r.parse::<usize>().ok());
        if rank == 0 || b_rank != rank || told != Some(rank) {
            return Err(Error::Shape(format!(
                "factors of ranks {rank} and {b_rank}, told {told:?}"
            )));
        }
        let scale = metadata
            .get("scale")
            .and_then(|bits| u32::from_str_radix(bits, 16).ok())
            .map(f32::from_bits)
            .ok_or_else(|| Error::InvalidConfig("a low-rank term without its scale".into()))?;
        if metadata.len() != 2 {
            return Err(Error::InvalidConfig(format!(
                "a low-rank term's metadata {:?}",
                metadata.keys().collect::<Vec<_>>()
            )));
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
        assert_matches!(
            gather.slot(&["head"], &mut None),
            Err(Error::InvalidConfig(_))
        );
        let key = ProductKey::new(["head"]).unwrap();
        let mut fill = Fill::new(TermRecords::from([(key, (1_u8, AddAt::Rounded))]));
        fill.slot(&["head"], &mut None).unwrap();
        assert_matches!(
            fill.slot(&["head"], &mut None),
            Err(Error::InvalidConfig(_))
        );
    }
}
