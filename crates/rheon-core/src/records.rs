//! Expert records: the bytes of one expert, and the catalog of a model's experts.

use std::{
    collections::{BTreeMap, TryReserveError, btree_map, btree_map::Entry},
    fmt,
    marker::PhantomData,
    ops::Range,
    slice,
};

use crate::{
    DType, Encoding, Error, ExpertKey, HostMatrix as _, Layout, QuantFormat, Result, TensorDesc,
    TensorSource, TensorView,
};

/// Packing a record or matching its matrices to an expert catalog failed.
#[derive(Debug, thiserror::Error)]
pub enum RecordError {
    /// The packed size overflows.
    #[error("a record too large for {desc:?}")]
    Overflow {
        /// Tensor descriptor.
        desc: TensorDesc,
    },
    /// The record allocation failed.
    #[error("a record of {bytes} bytes: {source}")]
    Allocation {
        /// Byte count.
        bytes: usize,
        /// Original failure.
        source: TryReserveError,
    },
    /// A tensor is absent from the record.
    #[error("no tensor for {desc:?}")]
    MissingPart {
        /// Tensor descriptor.
        desc: TensorDesc,
    },
    /// More tensors were supplied than the layout declares.
    #[error("more tensors than the record has parts")]
    ExtraPart,
    /// The layer lacks the requested expert.
    #[error("no {key:?} in layer {layer}")]
    Missing {
        /// Requested key.
        key: ExpertKey,
        /// Layer index.
        layer: u16,
    },
    /// Only part of an expert is present.
    #[error(
        "layer {layer}'s expert {expert} has {n} of its {expected} matrices, of which {matrix} is one"
    )]
    Incomplete {
        /// Layer index.
        layer: u16,
        /// Expert index.
        expert: usize,
        /// Available matrices.
        n: usize,
        /// Required value.
        expected: usize,
        /// Matrix name.
        matrix: String,
    },
    /// No experts were declared for this layer.
    #[error("layer {layer} has no experts")]
    Empty {
        /// Layer index.
        layer: u16,
    },
    /// No record catalog exists for this layer.
    #[error("no catalog of experts for layer {layer}")]
    MissingLayer {
        /// Layer index.
        layer: u16,
    },
    /// The layer was added twice.
    #[error("layer {layer} added twice")]
    Duplicate {
        /// Layer index.
        layer: u16,
    },
    /// An expert is missing from the catalog.
    #[error("no tensors of layer {layer}'s expert {expert}, {}", .matrices.join(", "))]
    Gap {
        /// Layer index.
        layer: u16,
        /// Expert index.
        expert: usize,
        /// Matrices.
        matrices: Vec<String>,
    },
    /// The expert index does not fit the key.
    #[error("expert {expert}")]
    ExpertIndex {
        /// Expert index.
        expert: usize,
    },
    /// Encoding changed the logical dimensions.
    #[error("{key:?} encoded as other matrices: {actual:?}, expected {expected:?}")]
    Encoded {
        /// Requested key.
        key: ExpertKey,
        /// Required value.
        expected: Vec<[usize; 2]>,
        /// Observed value.
        actual: Vec<[usize; 2]>,
    },
    /// The record length differs from its layout.
    #[error("a record of {actual} bytes, not {expected}")]
    Bytes {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// Each matrix needs one name.
    #[error("{actual} of {expected} matrices")]
    Matrices {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// The stored matrix has the wrong dimensions.
    #[error("{name} is {actual:?}, not [{rows}, {cols}]")]
    Dimensions {
        /// Name in the input.
        name: String,
        /// Observed value.
        actual: [usize; 2],
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },
    /// Each tensor part needs a name.
    #[error("{actual} names for the {expected} tensors of {name}")]
    Parts {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
        /// Name in the input.
        name: String,
    },
    /// The tensor descriptor disagrees with the part.
    #[error("{name} is {desc:?}, not {expected:?}")]
    Descriptor {
        /// Name in the input.
        name: String,
        /// Tensor descriptor.
        desc: TensorDesc,
        /// Required value.
        expected: TensorDesc,
    },
}

/// Every tensor of a record starts at a multiple of this many bytes.
pub const RECORD_ALIGN: usize = 16;

/// The block that copies of experts start each record on, in bytes. A persisted value of the copy format, not the host's page: a copy
/// keeps its layout wherever it is read. An encoding may pad a record's parts to end on it.
pub const COPY_BLOCK: usize = 16 << 10;

/// One tensor of a record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordPart {
    /// Element type and shape.
    pub desc: TensorDesc,
    /// Where its bytes are.
    pub range: Range<usize>,
}

/// One matrix of a record.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordMatrix<L> {
    /// Outputs.
    pub rows: usize,
    /// Inputs.
    pub cols: usize,
    /// How it is stored.
    pub layout: L,
    /// Its tensors, in the order of [`Layout::parts`].
    pub parts: Vec<RecordPart>,
}

/// Where the tensors of an expert's matrices are in its record. What the matrices mean is up to the expert family.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordLayout<L> {
    matrices: Vec<RecordMatrix<L>>,
    size: usize,
}

impl<L: Layout> RecordLayout<L> {
    /// Lays out `matrices`, each with its rows, columns and layout, in order.
    pub fn new(matrices: impl IntoIterator<Item = (usize, usize, L)>) -> Result<Self> {
        let mut size = 0_usize;
        let mut place = |desc: TensorDesc| {
            let start = size.checked_next_multiple_of(RECORD_ALIGN);
            let end = start
                .zip(desc.checked_byte_len())
                .and_then(|(s, n)| s.checked_add(n));
            let (Some(start), Some(end)) = (start, end) else {
                return Err(Error::mismatch(RecordError::Overflow { desc }));
            };
            size = end;
            Ok(RecordPart {
                desc,
                range: start..end,
            })
        };
        let matrices = matrices
            .into_iter()
            .map(|(rows, cols, layout)| {
                let parts = layout.parts(rows, cols)?;
                let parts = parts.into_iter().map(&mut place).collect::<Result<_>>()?;
                Ok(RecordMatrix {
                    rows,
                    cols,
                    layout,
                    parts,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { matrices, size })
    }

    /// The matrices, in order.
    pub fn matrices(&self) -> &[RecordMatrix<L>] {
        &self.matrices
    }

    /// The tensors of all matrices, in order.
    pub fn parts(&self) -> impl Iterator<Item = &RecordPart> {
        self.matrices.iter().flat_map(|m| &m.parts)
    }

    /// Bytes of a record.
    pub const fn size(&self) -> usize {
        self.size
    }

    /// The names of the [encodings](crate::Encoding) its matrices are stored in, other than their formats' own.
    pub fn encodings(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.matrices.iter().filter_map(|m| m.layout.encoding())
    }

    /// The record with `tensors`, the bytes of its parts in order.
    pub fn pack<'a>(&self, tensors: impl IntoIterator<Item = &'a [u8]>) -> Result<Vec<u8>> {
        let mut record = Vec::new();
        record.try_reserve_exact(self.size).map_err(|e| {
            Error::backend(RecordError::Allocation {
                bytes: self.size,
                source: e,
            })
        })?;
        record.resize(self.size, 0);
        let mut tensors = tensors.into_iter();
        for part in self.parts() {
            let bytes = tensors.next().ok_or_else(|| {
                Error::mismatch(RecordError::MissingPart {
                    desc: part.desc.clone(),
                })
            })?;
            part.desc.check_bytes(bytes.len())?;
            record[part.range.clone()].copy_from_slice(bytes);
        }
        match tensors.next() {
            None => Ok(record),
            Some(_) => Err(Error::mismatch(RecordError::ExtraPart)),
        }
    }
}

/// Rows of activations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Activations {
    /// Element type.
    pub dtype: DType,
    /// Values per row.
    pub width: usize,
}

impl Activations {
    /// Descriptor of `n` rows.
    pub fn rows(&self, n: usize) -> TensorDesc {
        TensorDesc::new(self.dtype, [n, self.width])
    }
}

/// A kind of expert: what its record holds, and what it reads and makes. Kernels for it are elsewhere.
pub trait Expert: 'static {
    /// Sizes and settings of a layer's experts. They are equal if they mean the same, so a NaN setting equals itself.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;

    /// Rows and columns of an expert's matrices, in the order of its record. A vector has one column.
    fn shapes(params: &Self::Params) -> Vec<[usize; 2]>;

    /// The rows it reads and makes.
    fn activations(params: &Self::Params) -> Activations;

    /// Whether its experts apply each pick's weight themselves, so that their outputs are added as they are. By default not.
    fn weighs(params: &Self::Params) -> bool {
        let _ = params;
        false
    }
}

/// Everything that goes with a model's experts wherever they go: into the catalog, to what runs them, and to the hosts that run
/// them for others.
pub trait Experts: 'static {
    /// What an expert is.
    type Kind: Expert;
    /// The format that its matrices are stored in.
    type Quant: QuantFormat;
    /// How experts are run. What that has to be able to do is up to the families that run them.
    type By: 'static;
}

/// Sizes and settings of a layer's experts.
pub type ExpertParams<X> = <<X as Experts>::Kind as Expert>::Params;

/// How a matrix of an expert is stored.
pub type ExpertLayout<X> = <<X as Experts>::Quant as QuantFormat>::Layout;

/// Experts of kind `K`, stored in format `Q` and run by `V`.
pub struct Set<K, Q, V>(PhantomData<(K, Q, V)>);

impl<K: Expert, Q: QuantFormat, V: 'static> Experts for Set<K, Q, V> {
    type Kind = K;
    type Quant = Q;
    type By = V;
}

/// The kind of a model that has no experts.
#[derive(Clone, Copy, Debug)]
pub struct NoExpert;

impl Expert for NoExpert {
    type Params = ();

    fn shapes((): &()) -> Vec<[usize; 2]> {
        Vec::new()
    }

    fn activations((): &()) -> Activations {
        Activations {
            dtype: DType::F32,
            width: 0,
        }
    }
}

/// The records of a layer's experts.
pub trait Records<L> {
    /// Where the matrices of expert `key` are in its record. Fails if it isn't one of these.
    fn of(&self, key: ExpertKey) -> Result<&RecordLayout<L>>;

    /// Every layout there is.
    fn layouts(&self) -> &[RecordLayout<L>];
}

/// The same layout for every expert of every layer.
impl<L> Records<L> for RecordLayout<L> {
    fn of(&self, _: ExpertKey) -> Result<&Self> {
        Ok(self)
    }

    fn layouts(&self) -> &[Self] {
        slice::from_ref(self)
    }
}

/// The experts of one layer, by their numbers. Those of a catalog made of a folder that holds only some have gaps between them
/// ([`ExpertCatalog::add_held`]).
pub struct LayerExperts<X: Experts> {
    layer: u16,
    params: ExpertParams<X>,
    /// Each layout once.
    layouts: Vec<RecordLayout<ExpertLayout<X>>>,
    /// Every expert of the layer, those that are gaps too.
    experts: Vec<Numbered>,
}

/// An expert of a layer, at the place of its number.
#[derive(Clone)]
struct Numbered {
    /// Its matrices' names.
    matrices: Vec<String>,
    /// How it is stored; `None` for a gap.
    stored: Option<Stored>,
}

/// How an expert is stored.
#[derive(Clone)]
struct Stored {
    /// Its layout's place among its layer's.
    layout: usize,
    /// Its tensors' names, in the order of the layout's parts.
    tensors: Vec<String>,
    /// Their [raw types](ExpertCatalog::raw_types).
    raw: RawTypes,
}

impl<X: Experts> fmt::Debug for LayerExperts<X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LayerExperts")
            .field("layer", &self.layer)
            .field("params", &self.params)
            .finish_non_exhaustive()
    }
}

impl<X: Experts> LayerExperts<X> {
    /// Their sizes and settings.
    pub const fn params(&self) -> &ExpertParams<X> {
        &self.params
    }

    /// How many experts the layer has, gaps too: their numbers are those below it.
    pub const fn count(&self) -> usize {
        self.experts.len()
    }

    /// The numbers of those that are no gap, in order.
    pub fn ids(&self) -> impl Iterator<Item = u16> {
        let numbered = (0..=u16::MAX).zip(&self.experts);
        numbered.filter_map(|(id, expert)| expert.stored.as_ref().map(|_| id))
    }

    fn expert(&self, key: ExpertKey) -> Result<(&[String], &Stored)> {
        let layer = self.layer;
        let own = self.experts.get(usize::from(key.expert));
        own.filter(|_| key.layer == layer)
            .and_then(|own| Some((&*own.matrices, own.stored.as_ref()?)))
            .ok_or_else(|| Error::request(RecordError::Missing { key, layer }))
    }
}

/// Each expert's own.
impl<X: Experts> Records<ExpertLayout<X>> for LayerExperts<X> {
    fn of(&self, key: ExpertKey) -> Result<&RecordLayout<ExpertLayout<X>>> {
        Ok(&self.layouts[self.expert(key)?.1.layout])
    }

    fn layouts(&self) -> &[RecordLayout<ExpertLayout<X>>] {
        &self.layouts
    }
}

/// The matrices of a layer's experts, as a checkpoint names them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerNames {
    /// The layer.
    pub layer: u16,
    /// Each expert's matrices' names, in the order of its record.
    pub experts: Vec<Vec<String>>,
    /// The rows and columns of an expert's matrices, in the same order.
    pub shapes: Vec<[usize; 2]>,
    /// Whether a checkpoint may lack the layer, such as one of a layer that guesses further ahead.
    pub optional: bool,
}

/// A model's experts: how each is laid out, and which tensors it is. Built from descriptors alone. Made of a folder that holds some
/// of them only, it has gaps where the others' numbers are.
pub struct ExpertCatalog<X: Experts> {
    layers: BTreeMap<u16, LayerExperts<X>>,
}

impl<X: Experts> fmt::Debug for ExpertCatalog<X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExpertCatalog")
            .field("layers", &self.layers.keys())
            .finish_non_exhaustive()
    }
}

impl<X: Experts> Default for ExpertCatalog<X> {
    fn default() -> Self {
        Self {
            layers: BTreeMap::new(),
        }
    }
}

impl<X: Experts> ExpertCatalog<X> {
    /// Adds layer `layer`, whose experts have matrices called `names[expert]`. Fails if one isn't in `source` with the shape
    /// that the kind and `params` give. Each may be stored in its own way. Reads no values.
    pub fn add(
        &mut self,
        format: &X::Quant,
        source: &impl TensorSource,
        layer: u16,
        params: ExpertParams<X>,
        names: &[Vec<String>],
    ) -> Result<()> {
        self.insert(format, source, (layer, params), names, |_, _| Ok(true))
    }

    /// Adds the layer that `names` describes, with those of its experts that `source` holds: one of whose matrices it holds none is a
    /// gap, and one of which it holds only some fails. A layer that a checkpoint may lack isn't added if `source` holds none of it.
    /// Otherwise as [`add`](Self::add).
    pub fn add_held(
        &mut self,
        format: &X::Quant,
        source: &impl TensorSource,
        params: ExpertParams<X>,
        names: &LayerNames,
    ) -> Result<()> {
        let layer = names.layer;
        let held = |expert: usize, matrices: &[String]| {
            let held = (matrices.iter()).filter(|name| X::Quant::held(source, name).is_some());
            match held.count() {
                0 => Ok(false),
                n if n == matrices.len() => Ok(true),
                n => Err(Error::request(RecordError::Incomplete {
                    layer,
                    expert,
                    n,
                    expected: matrices.len(),
                    matrix: matrices[0].clone(),
                })),
            }
        };
        if names.optional {
            let mut any = false;
            for (expert, matrices) in names.experts.iter().enumerate() {
                any |= held(expert, matrices)?;
            }
            if !any {
                return Ok(());
            }
        }
        self.insert(format, source, (layer, params), &names.experts, held)
    }

    /// The catalog of `layers`, each layer's names and its experts' settings, of the experts that `source` holds, with gaps for the
    /// others, each added as [`add_held`](Self::add_held) adds it.
    pub fn held<'n>(
        format: &X::Quant,
        source: &impl TensorSource,
        layers: impl IntoIterator<Item = (&'n LayerNames, ExpertParams<X>)>,
    ) -> Result<Self> {
        let mut catalog = Self::default();
        for (names, params) in layers {
            catalog.add_held(format, source, params, names)?;
        }
        Ok(catalog)
    }

    /// Adds layer `layer`, with those experts of `names` that `held` says `source` holds.
    fn insert(
        &mut self,
        format: &X::Quant,
        source: &impl TensorSource,
        (layer, params): (u16, ExpertParams<X>),
        names: &[Vec<String>],
        held: impl Fn(usize, &[String]) -> Result<bool>,
    ) -> Result<()> {
        if names.is_empty() {
            return Err(Error::request(RecordError::Empty { layer }));
        }
        let shapes = X::Kind::shapes(&params);
        let mut layouts: Vec<RecordLayout<_>> = Vec::new();
        let mut experts = Vec::with_capacity(names.len());
        for (at, names) in names.iter().enumerate() {
            let stored = if held(at, names)? {
                let (layout, tensors, raw) = expert(format, source, &shapes, names)?;
                let layout = place(&mut layouts, layout);
                Some(Stored {
                    layout,
                    tensors,
                    raw,
                })
            } else {
                None
            };
            experts.push(Numbered {
                matrices: names.clone(),
                stored,
            });
        }
        match self.layers.entry(layer) {
            Entry::Vacant(entry) => {
                entry.insert(LayerExperts {
                    layer,
                    params,
                    layouts,
                    experts,
                });
                Ok(())
            }
            Entry::Occupied(_) => Err(Error::request(RecordError::Duplicate { layer })),
        }
    }

    /// The same, its gaps, and the layers it lacks, filled by what `other` describes of the same model.
    #[must_use]
    pub fn filled_by(mut self, other: Self) -> Self {
        for (layer, theirs) in other.layers {
            let ours = match self.layers.entry(layer) {
                btree_map::Entry::Vacant(entry) => {
                    entry.insert(theirs);
                    continue;
                }
                btree_map::Entry::Occupied(entry) => entry.into_mut(),
            };
            let first = ours.layouts.len();
            let mut filled = false;
            for (own, their) in ours.experts.iter_mut().zip(theirs.experts) {
                if let (None, Some(mut stored)) = (&own.stored, their.stored) {
                    stored.layout += first;
                    own.stored = Some(stored);
                    filled = true;
                }
            }
            if filled {
                ours.layouts.extend(theirs.layouts);
            }
        }
        self
    }

    /// Fails if it has a gap, naming the first.
    pub fn whole(&self) -> Result<()> {
        for (layer, experts) in self.layers() {
            let gap = (experts.experts.iter().enumerate()).find(|(_, own)| own.stored.is_none());
            if let Some((expert, Numbered { matrices, .. })) = gap {
                return Err(Error::request(RecordError::Gap {
                    layer,
                    expert,
                    matrices: matrices.clone(),
                }));
            }
        }
        Ok(())
    }

    /// The experts of layer `layer`.
    pub fn layer(&self, layer: u16) -> Result<&LayerExperts<X>> {
        self.layers
            .get(&layer)
            .ok_or_else(|| Error::request(RecordError::MissingLayer { layer }))
    }

    /// The layers that have experts.
    pub fn layers(&self) -> impl Iterator<Item = (u16, &LayerExperts<X>)> {
        self.layers.iter().map(|(layer, experts)| (*layer, experts))
    }

    /// Its experts, by layer and number, without gaps.
    pub fn keys(&self) -> impl Iterator<Item = ExpertKey> {
        self.layers().flat_map(|(layer, experts)| {
            let ids = experts.ids();
            ids.map(move |expert| ExpertKey { layer, expert })
        })
    }

    /// Where the matrices of expert `key` are in its record.
    pub fn layout(&self, key: ExpertKey) -> Result<&RecordLayout<ExpertLayout<X>>> {
        self.layer(key.layer)?.of(key)
    }

    /// Bytes of the largest record.
    pub fn size(&self) -> usize {
        let layouts = self.layers.values().flat_map(|l| &l.layouts);
        layouts.map(RecordLayout::size).max().unwrap_or(0)
    }

    /// Names of expert `key`'s tensors, in the order of its layout's parts.
    pub fn tensors(&self, key: ExpertKey) -> Result<&[String]> {
        Ok(&self.layer(key.layer)?.expert(key)?.1.tensors)
    }

    /// Names of expert `key`'s matrices, in the order of its record.
    pub fn matrices(&self, key: ExpertKey) -> Result<&[String]> {
        Ok(self.layer(key.layer)?.expert(key)?.0)
    }

    /// The types of expert `key`'s tensors that have no [`DType`](crate::DType), as the source the catalog was made from names them
    /// ([`TensorSource::raw`]), in the order of [`tensors`](Self::tensors); `None` for one of a type, or of a matrix laid out
    /// anew ([`encoded`](Self::encoded)).
    pub fn raw_types(&self, key: ExpertKey) -> Result<&[Option<String>]> {
        Ok(&self.layer(key.layer)?.expert(key)?.1.raw)
    }

    /// How each of expert `key`'s matrices is quantized, in words: its format and numbers, whatever its
    /// [encoding](crate::Encoding).
    pub fn quantized(&self, key: ExpertKey) -> Result<Vec<String>> {
        let said = |matrix: &RecordMatrix<ExpertLayout<X>>| {
            if !matrix.layout.quantized() {
                return "not quantized".into();
            }
            let numbers: Vec<String> = (matrix.layout.numbers().iter())
                .map(|(name, number)| format!("{name} {number}"))
                .collect();
            format!("{} of {}", X::Quant::NAME, numbers.join(", "))
        };
        Ok(self.layout(key)?.matrices().iter().map(said).collect())
    }

    /// The same experts, each matrix and tensor called what `name` makes of its name: as a folder that keeps them elsewhere calls them.
    #[must_use]
    pub fn renamed(&self, name: impl Fn(&str) -> String) -> Self {
        let each = |names: &[String]| names.iter().map(|it| name(it)).collect::<Vec<_>>();
        let expert = |own: &Numbered| Numbered {
            matrices: each(&own.matrices),
            stored: own.stored.as_ref().map(|stored| Stored {
                layout: stored.layout,
                tensors: each(&stored.tensors),
                raw: stored.raw.clone(),
            }),
        };
        let layers = self.layers.iter().map(|(&layer, experts)| {
            let experts = LayerExperts {
                layer,
                params: experts.params.clone(),
                layouts: experts.layouts.clone(),
                experts: experts.experts.iter().map(expert).collect(),
            };
            (layer, experts)
        });
        Self {
            layers: layers.collect(),
        }
    }

    /// The same experts, each laid out as `layout` gives, if it gives one, and its tensors named for it: as a copy stores them in
    /// another [encoding](crate::Encoding). A layout must hold the expert's matrices, of their shapes, in order; the tensors of a matrix
    /// whose layout it leaves as it was keep their [raw types](Self::raw_types).
    pub fn encoded(
        &self,
        mut layout: impl FnMut(ExpertKey) -> Option<RecordLayout<ExpertLayout<X>>>,
    ) -> Result<Self> {
        let mut layers = BTreeMap::new();
        for (&layer, experts) in &self.layers {
            let (mut layouts, mut encoded) = (Vec::new(), Vec::with_capacity(experts.count()));
            for (expert, own) in experts.experts.iter().enumerate() {
                let key = ExpertKey {
                    layer,
                    expert: u16::try_from(expert)
                        .map_err(|_| Error::mismatch(RecordError::ExpertIndex { expert }))?,
                };
                let Some(stored) = &own.stored else {
                    encoded.push(own.clone());
                    continue;
                };
                let old = &experts.layouts[stored.layout];
                let (new, tensors, raw) = match layout(key) {
                    None => (old.clone(), stored.tensors.clone(), stored.raw.clone()),
                    Some(new) => {
                        let shapes = |l: &RecordLayout<_>| {
                            l.matrices()
                                .iter()
                                .map(|m| [m.rows, m.cols])
                                .collect::<Vec<_>>()
                        };
                        if shapes(&new) != shapes(old) {
                            return Err(Error::mismatch(RecordError::Encoded {
                                key,
                                expected: shapes(old),
                                actual: shapes(&new),
                            }));
                        }
                        let (mut tensors, mut raw) = (Vec::new(), Vec::new());
                        let mut theirs = stored.raw.as_slice();
                        let matrices = old.matrices().iter().zip(new.matrices());
                        for (name, (old, new)) in own.matrices.iter().zip(matrices) {
                            let (types, rest) = theirs.split_at(old.parts.len().min(theirs.len()));
                            theirs = rest;
                            tensors.extend(X::Quant::part_names(&new.layout, name));
                            if new.layout == old.layout {
                                raw.extend_from_slice(types);
                            }
                            raw.resize(tensors.len(), None);
                        }
                        (new, tensors, raw)
                    }
                };
                encoded.push(Numbered {
                    matrices: own.matrices.clone(),
                    stored: Some(Stored {
                        layout: place(&mut layouts, new),
                        tensors,
                        raw,
                    }),
                });
            }
            layers.insert(
                layer,
                LayerExperts {
                    layer,
                    params: experts.params.clone(),
                    layouts,
                    experts: encoded,
                },
            );
        }
        Ok(Self { layers })
    }
}

/// The place of `layout` among `layouts`, added if new.
fn place<L: PartialEq>(layouts: &mut Vec<RecordLayout<L>>, layout: RecordLayout<L>) -> usize {
    layouts
        .iter()
        .position(|known| *known == layout)
        .unwrap_or_else(|| {
            layouts.push(layout);
            layouts.len() - 1
        })
}

/// An expert's record stored anew: its layout and bytes.
pub type EncodedRecord<L> = (RecordLayout<L>, Vec<u8>);

/// Expert record `record`, laid out as `layout`, in `encoding`: its layout and bytes, gaps zeroed; `None` if it keeps every matrix as
/// it is.
pub fn encode_record<Q: QuantFormat>(
    layout: &RecordLayout<Q::Layout>,
    record: &[u8],
    encoding: &impl Encoding<Q>,
) -> Result<Option<EncodedRecord<Q::Layout>>> {
    if record.len() != layout.size() {
        return Err(Error::mismatch(RecordError::Bytes {
            actual: record.len(),
            expected: layout.size(),
        }));
    }
    let (mut matrices, mut parts, mut changed) = (Vec::new(), Vec::new(), false);
    for matrix in layout.matrices() {
        let views = (matrix.parts.iter())
            .map(|part| TensorView::new(part.desc.clone(), &record[part.range.clone()]))
            .collect::<Result<Vec<_>>>()?;
        if let Some((encoded, bytes)) =
            encoding.encode(&matrix.layout, [matrix.rows, matrix.cols], &views)?
        {
            changed = true;
            matrices.push((matrix.rows, matrix.cols, encoded));
            parts.extend(bytes);
        } else {
            matrices.push((matrix.rows, matrix.cols, matrix.layout.clone()));
            parts.extend(views.iter().map(|view| view.bytes().to_vec()));
        }
    }
    if !changed {
        return Ok(None);
    }
    let encoded = RecordLayout::new(matrices)?;
    let bytes = encoded.pack(parts.iter().map(Vec::as_slice))?;
    Ok(Some((encoded, bytes)))
}

/// Each tensor's type, if it has no [`DType`](crate::DType).
type RawTypes = Vec<Option<String>>;

/// The layout of an expert whose matrices of `shapes` are called `names`, the names of its tensors, and their raw types.
fn expert<Q: QuantFormat>(
    format: &Q,
    source: &impl TensorSource,
    shapes: &[[usize; 2]],
    names: &[String],
) -> Result<(RecordLayout<Q::Layout>, Vec<String>, RawTypes)> {
    if names.len() != shapes.len() {
        return Err(Error::request(RecordError::Matrices {
            actual: names.len(),
            expected: shapes.len(),
        }));
    }
    let matrices = names.iter().zip(shapes).map(|(name, &[rows, cols])| {
        let stored = format.matrix(source, name, Some(cols))?;
        if stored.shape() != [rows, cols] {
            return Err(Error::mismatch(RecordError::Dimensions {
                name: name.clone(),
                actual: stored.shape(),
                rows,
                cols,
            }));
        }
        Ok((rows, cols, stored.layout()))
    });
    let layout = RecordLayout::new(matrices.collect::<Result<Vec<_>>>()?)?;
    let (mut tensors, mut raw) = (Vec::new(), Vec::new());
    for (name, matrix) in names.iter().zip(layout.matrices()) {
        let parts = Q::part_names(&matrix.layout, name);
        if parts.len() != matrix.parts.len() {
            return Err(Error::request(RecordError::Parts {
                actual: parts.len(),
                expected: matrix.parts.len(),
                name: name.clone(),
            }));
        }
        for (part, name) in matrix.parts.iter().zip(&parts) {
            let desc = source.require_any(name)?.desc().clone();
            if desc != part.desc {
                return Err(Error::mismatch(RecordError::Descriptor {
                    name: name.clone(),
                    desc,
                    expected: part.desc.clone(),
                }));
            }
            let typed = source.tensor(name).is_some();
            raw.push(
                (!typed)
                    .then(|| source.raw(name).map(|(dtype, _, _)| dtype.to_owned()))
                    .flatten(),
            );
        }
        tensors.extend(parts);
    }
    Ok((layout, tensors, raw))
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, collections::HashMap, error::Error as _};

    use super::*;
    use crate::{Dense, DenseLayout, TensorView};

    /// Matrices of any shapes.
    struct Shapes;

    impl Expert for Shapes {
        type Params = Vec<[usize; 2]>;

        fn shapes(params: &Self::Params) -> Vec<[usize; 2]> {
            params.clone()
        }

        fn activations(_: &Self::Params) -> Activations {
            Activations {
                dtype: DType::U8,
                width: 3,
            }
        }
    }

    type Plain = Set<Shapes, Dense, ()>;

    fn layout() -> RecordLayout<DenseLayout> {
        let byte = DenseLayout::Plain(DType::U8);
        RecordLayout::new([
            (1, 3, byte),
            (2, 2, byte),
            (1, 1, DenseLayout::Plain(DType::F32)),
        ])
        .unwrap()
    }

    #[test]
    fn parts_are_aligned_and_in_order() {
        let ranges: Vec<_> = layout().parts().map(|p| p.range.clone()).collect();
        assert_eq!(ranges, [0..3, 16..20, 32..36]);
        assert_eq!(layout().size(), 36);
    }

    #[test]
    fn a_record_needs_every_part_exactly() {
        let record = layout().pack([&[1, 2, 3][..], &[4; 4], &[5; 4]]).unwrap();
        assert_eq!(record[..4], [1, 2, 3, 0]);
        assert_eq!(record[16..20], [4; 4]);
        assert_eq!(record[32..], [5; 4]);
        for tensors in [
            &[&[1_u8, 2, 3][..], &[4; 4]][..],
            &[&[1, 2, 3], &[4; 4], &[5; 3]],
            &[&[1, 2, 3], &[4; 4], &[5; 4], &[6]],
        ] {
            let got = layout().pack(tensors.iter().copied());
            assert_matches!(got, Err(Error::Mismatch(_)), "{tensors:?}");
        }
    }

    #[test]
    fn an_empty_part_still_needs_a_tensor() {
        let byte = DenseLayout::Plain(DType::U8);
        let layout = RecordLayout::new([(1, 2, byte), (0, 3, byte)]).unwrap();
        layout.pack([&[1, 2][..], &[]]).unwrap();
        assert_matches!(layout.pack([&[1, 2][..]]), Err(Error::Mismatch(_)));
    }

    #[test]
    fn a_record_too_large_to_hold_is_refused() {
        let layout = RecordLayout::new([(usize::MAX, 1, DenseLayout::Plain(DType::U8))]).unwrap();
        assert_matches!(layout.pack([&[][..]]), Err(Error::Operation(_)));
    }

    #[test]
    fn records_that_overflow_are_refused() {
        let huge = RecordLayout::new([
            (usize::MAX, 1, DenseLayout::Plain(DType::U8)),
            (1, 1, DenseLayout::Plain(DType::U8)),
        ]);
        assert_matches!(huge, Err(Error::Mismatch(_)));
    }

    struct Source(HashMap<String, (TensorDesc, Vec<u8>)>);

    impl TensorSource for Source {
        fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
            let (desc, bytes) = self.0.get(name)?;
            TensorView::new(desc.clone(), bytes).ok()
        }
    }

    /// Two experts of two matrices, `[2, 3]` and `[3, 2]`.
    fn source() -> Source {
        let names = ["0.a", "0.b", "1.a", "1.b"];
        let tensor = |(i, name): (usize, &str)| {
            let shape = if i % 2 == 0 { [2, 3] } else { [3, 2] };
            let desc = TensorDesc::new(DType::U8, shape);
            (
                format!("{name}.weight"),
                (desc, vec![u8::try_from(i).unwrap(); 6]),
            )
        };
        Source(names.into_iter().enumerate().map(tensor).collect())
    }

    fn names() -> Vec<Vec<String>> {
        (0..2)
            .map(|e| vec![format!("{e}.a"), format!("{e}.b")])
            .collect()
    }

    fn catalog(source: &Source) -> Result<ExpertCatalog<Plain>> {
        let mut catalog = ExpertCatalog::default();
        catalog.add(&Dense, source, 4, vec![[2, 3], [3, 2]], &names())?;
        Ok(catalog)
    }

    #[test]
    fn a_catalog_knows_each_experts_tensors() {
        let catalog = catalog(&source()).unwrap();
        let layer = catalog.layer(4).unwrap();
        assert_eq!((layer.count(), catalog.size()), (2, 22));
        assert_eq!(*layer.params(), [[2, 3], [3, 2]]);
        assert_eq!(layer.layouts().len(), 1);
        let key = ExpertKey {
            layer: 4,
            expert: 1,
        };
        assert_eq!(catalog.tensors(key).unwrap(), ["1.a.weight", "1.b.weight"]);
        for key in [
            ExpertKey {
                layer: 4,
                expert: 2,
            },
            ExpertKey {
                layer: 3,
                expert: 0,
            },
        ] {
            assert_matches!(catalog.tensors(key), Err(Error::Request(_)));
        }
    }

    /// A layer of three experts of two matrices, which a checkpoint may lack if `optional`.
    fn three(optional: bool) -> LayerNames {
        let matrices = |e| vec![format!("{e}.a"), format!("{e}.b")];
        LayerNames {
            layer: 4,
            experts: (0..3).map(matrices).collect(),
            shapes: vec![[2, 3], [3, 2]],
            optional,
        }
    }

    #[test]
    fn experts_that_a_source_lacks_are_gaps_and_the_others_keep_their_numbers() {
        // Expert 1 isn't there.
        let matrix = |name: &str, shape: [usize; 2]| {
            let desc = TensorDesc::new(DType::F32, shape);
            let bytes = vec![0; desc.byte_len()];
            (format!("{name}.weight"), (desc, bytes))
        };
        let mut source = Source(HashMap::from([
            matrix("0.a", [2, 3]),
            matrix("0.b", [3, 2]),
            matrix("2.a", [2, 3]),
            matrix("2.b", [3, 2]),
        ]));
        let key = |expert| ExpertKey { layer: 4, expert };
        let held = |source: &Source, optional| {
            let mut catalog = ExpertCatalog::<Plain>::default();
            let params = vec![[2, 3], [3, 2]];
            catalog.add_held(&Dense, source, params, &three(optional))?;
            Ok::<_, Error>(catalog)
        };
        for optional in [false, true] {
            let catalog = held(&source, optional).unwrap();
            let layer = catalog.layer(4).unwrap();
            assert_eq!((layer.count(), layer.layouts().len()), (3, 1));
            assert_eq!(catalog.keys().collect::<Vec<_>>(), [key(0), key(2)]);
            assert_eq!(
                catalog.tensors(key(2)).unwrap(),
                ["2.a.weight", "2.b.weight"]
            );
            assert_eq!(catalog.quantized(key(2)).unwrap(), ["not quantized"; 2]);
            assert_matches!(catalog.layout(key(1)), Err(Error::Request(_)));
            assert_matches!(catalog.matrices(key(1)), Err(Error::Request(_)));
            let error = catalog.whole().unwrap_err();
            let Error::Request(reason) = &error else {
                panic!("expected a missing matrix: {error:?}")
            };
            let record = reason.source().and_then(|e| e.downcast_ref());
            assert_matches!(
                record,
                Some(RecordError::Gap { layer: 4, expert: 1, matrices })
                    if matrices == &["1.a","1.b"]
            );
            // Encoded, the gap is one still.
            let encoded = catalog.encoded(|_| None).unwrap();
            assert_eq!(encoded.keys().collect::<Vec<_>>(), [key(0), key(2)]);
            // Strictly, it is refused.
            let mut strict = ExpertCatalog::<Plain>::default();
            let params = vec![[2, 3], [3, 2]];
            let got = strict.add(&Dense, &source, 4, params, &three(optional).experts);
            assert_matches!(got, Err(Error::Request(_)));
        }
        // One of whose matrices some are there is refused, also where the layer may be missing.
        source.0.remove("2.b.weight");
        for optional in [false, true] {
            let error = held(&source, optional).unwrap_err();
            let Error::Request(reason) = &error else {
                panic!("expected a missing matrix: {error:?}")
            };
            let record = reason.source().and_then(|e| e.downcast_ref());
            assert_matches!(
                record,
                Some(RecordError::Incomplete {
                    expert: 2,
                    n: 1,
                    expected: 2,
                    ..
                })
            );
        }
        // A layer of which nothing is there is all gaps, or none if it may be missing.
        let none = Source(HashMap::new());
        let gaps = held(&none, false).unwrap();
        assert_eq!((gaps.keys().count(), gaps.layers().count()), (0, 1));
        assert!(gaps.whole().is_err());
        let missing = held(&none, true).unwrap();
        assert_eq!(missing.layers().count(), 0);
        missing.whole().unwrap();
    }

    #[test]
    fn experts_of_other_shapes_are_refused() {
        for shape in [[2, 3], [6, 1]] {
            let mut source = source();
            let desc = TensorDesc::new(DType::U8, shape);
            let bytes = vec![0; desc.byte_len()];
            source.0.insert("1.b.weight".into(), (desc, bytes));
            assert_matches!(catalog(&source), Err(Error::Mismatch(_)), "{shape:?}");
        }
        let mut missing = source();
        missing.0.remove("1.a.weight");
        assert_matches!(catalog(&missing), Err(Error::Request(_)));
    }

    #[test]
    fn each_expert_has_its_own_layout() {
        let mut source = source();
        let desc = TensorDesc::new(DType::F16, [3, 2]);
        let bytes = vec![0; desc.byte_len()];
        source.0.insert("1.b.weight".into(), (desc, bytes));
        let catalog = catalog(&source).unwrap();
        let layer = catalog.layer(4).unwrap();
        assert_eq!(layer.layouts().len(), 2);
        let key = |layer, expert| ExpertKey { layer, expert };
        let sizes = [0, 1].map(|e| layer.of(key(4, e)).unwrap().size());
        assert_eq!((sizes, catalog.size()), ([22, 28], 28));
        assert_eq!(
            catalog.layout(key(4, 1)).unwrap(),
            layer.of(key(4, 1)).unwrap()
        );
        for other in [key(4, 2), key(3, 1)] {
            assert_matches!(layer.of(other), Err(Error::Request(_)));
        }
    }

    #[test]
    fn a_layer_is_added_once() {
        let mut catalog = catalog(&source()).unwrap();
        // Other experts for the same layer, valid in themselves.
        let swapped: Vec<Vec<String>> = names().into_iter().rev().collect();
        let again = catalog.add(&Dense, &source(), 4, vec![[2, 3], [3, 2]], &swapped);
        assert_matches!(again, Err(Error::Request(_)));
        for expert in 0..2 {
            let key = ExpertKey { layer: 4, expert };
            let want = ["a", "b"].map(|m| format!("{expert}.{m}.weight"));
            assert_eq!(catalog.tensors(key).unwrap(), want);
        }
        assert_matches!(
            catalog.add(&Dense, &source(), 5, Vec::new(), &[]),
            Err(Error::Request(_))
        );
    }
}
