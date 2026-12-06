//! Expert records: the bytes of one expert, and the catalog of a model's experts.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    fmt,
    marker::PhantomData,
    ops::Range,
    slice,
};

use crate::{
    DType, Error, ExpertKey, HostMatrix as _, Layout, QuantFormat, Result, TensorDesc, TensorSource,
};

/// Every tensor of a record starts at a multiple of this many bytes.
pub const RECORD_ALIGN: usize = 16;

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
                return Err(Error::Shape(format!("a record too large for {desc:?}")));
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

    /// The record with `tensors`, the bytes of its parts in order.
    pub fn pack<'a>(&self, tensors: impl IntoIterator<Item = &'a [u8]>) -> Result<Vec<u8>> {
        let mut record = Vec::new();
        record
            .try_reserve_exact(self.size)
            .map_err(|e| Error::Shape(format!("a record of {} bytes: {e}", self.size)))?;
        record.resize(self.size, 0);
        let mut tensors = tensors.into_iter();
        for part in self.parts() {
            let bytes = tensors
                .next()
                .ok_or_else(|| Error::Shape(format!("no tensor for {:?}", part.desc)))?;
            part.desc.check_bytes(bytes.len())?;
            record[part.range.clone()].copy_from_slice(bytes);
        }
        match tensors.next() {
            None => Ok(record),
            Some(_) => Err(Error::Shape(
                "more tensors than the record has parts".into(),
            )),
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

/// The experts of one layer.
pub struct LayerExperts<X: Experts> {
    layer: u16,
    params: ExpertParams<X>,
    /// Each layout once.
    layouts: Vec<RecordLayout<ExpertLayout<X>>>,
    /// Each expert's layout, and the names of its tensors, in the order of the layout's parts.
    experts: Vec<(usize, Vec<String>)>,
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

    /// How many there are.
    pub const fn count(&self) -> usize {
        self.experts.len()
    }

    fn expert(&self, key: ExpertKey) -> Result<&(usize, Vec<String>)> {
        let layer = self.layer;
        let own = self.experts.get(usize::from(key.expert));
        own.filter(|_| key.layer == layer)
            .ok_or_else(|| Error::InvalidConfig(format!("no {key:?} in layer {layer}")))
    }
}

/// Each expert's own.
impl<X: Experts> Records<ExpertLayout<X>> for LayerExperts<X> {
    fn of(&self, key: ExpertKey) -> Result<&RecordLayout<ExpertLayout<X>>> {
        Ok(&self.layouts[self.expert(key)?.0])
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
    /// Whether a checkpoint may lack the layer, such as one of a layer that guesses further ahead.
    pub optional: bool,
}

/// A model's experts: how each is laid out, and which tensors it is. Built from descriptors alone.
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
        if names.is_empty() {
            return Err(Error::InvalidConfig(format!(
                "layer {layer} has no experts"
            )));
        }
        let shapes = X::Kind::shapes(&params);
        let mut layouts: Vec<RecordLayout<_>> = Vec::new();
        let mut experts = Vec::with_capacity(names.len());
        for names in names {
            let (layout, tensors) = expert(format, source, &shapes, names)?;
            let at = layouts.iter().position(|known| *known == layout);
            let at = at.unwrap_or_else(|| {
                layouts.push(layout);
                layouts.len() - 1
            });
            experts.push((at, tensors));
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
            Entry::Occupied(_) => Err(Error::InvalidConfig(format!("layer {layer} added twice"))),
        }
    }

    /// The experts of layer `layer`.
    pub fn layer(&self, layer: u16) -> Result<&LayerExperts<X>> {
        self.layers
            .get(&layer)
            .ok_or_else(|| Error::InvalidConfig(format!("layer {layer} has no experts")))
    }

    /// The layers that have experts.
    pub fn layers(&self) -> impl Iterator<Item = (u16, &LayerExperts<X>)> {
        self.layers.iter().map(|(layer, experts)| (*layer, experts))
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
        Ok(&self.layer(key.layer)?.expert(key)?.1)
    }
}

/// The layout of an expert whose matrices of `shapes` are called `names`, and the names of its tensors.
fn expert<Q: QuantFormat>(
    format: &Q,
    source: &impl TensorSource,
    shapes: &[[usize; 2]],
    names: &[String],
) -> Result<(RecordLayout<Q::Layout>, Vec<String>)> {
    if names.len() != shapes.len() {
        return Err(Error::InvalidConfig(format!(
            "{} of {} matrices",
            names.len(),
            shapes.len()
        )));
    }
    let matrices = names.iter().zip(shapes).map(|(name, &[rows, cols])| {
        let stored = format.matrix(source, name)?;
        if stored.shape() != [rows, cols] {
            return Err(Error::Shape(format!(
                "{name} is {:?}, not [{rows}, {cols}]",
                stored.shape()
            )));
        }
        Ok((rows, cols, stored.layout()))
    });
    let layout = RecordLayout::new(matrices.collect::<Result<Vec<_>>>()?)?;
    let mut tensors = Vec::new();
    for (name, matrix) in names.iter().zip(layout.matrices()) {
        let parts = Q::part_names(&matrix.layout, name);
        if parts.len() != matrix.parts.len() {
            return Err(Error::InvalidConfig(format!(
                "{} names for the {} tensors of {name}",
                parts.len(),
                matrix.parts.len()
            )));
        }
        for (part, name) in matrix.parts.iter().zip(&parts) {
            let desc = source.require(name)?.desc().clone();
            if desc != part.desc {
                return Err(Error::Shape(format!(
                    "{name} is {desc:?}, not {:?}",
                    part.desc
                )));
            }
        }
        tensors.extend(parts);
    }
    Ok((layout, tensors))
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, collections::HashMap};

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
        let byte = DenseLayout(DType::U8);
        RecordLayout::new([(1, 3, byte), (2, 2, byte), (1, 1, DenseLayout(DType::F32))]).unwrap()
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
            assert_matches!(got, Err(Error::Shape(_)), "{tensors:?}");
        }
    }

    #[test]
    fn an_empty_part_still_needs_a_tensor() {
        let byte = DenseLayout(DType::U8);
        let layout = RecordLayout::new([(1, 2, byte), (0, 3, byte)]).unwrap();
        layout.pack([&[1, 2][..], &[]]).unwrap();
        assert_matches!(layout.pack([&[1, 2][..]]), Err(Error::Shape(_)));
    }

    #[test]
    fn a_record_too_large_to_hold_is_refused() {
        let layout = RecordLayout::new([(usize::MAX, 1, DenseLayout(DType::U8))]).unwrap();
        assert_matches!(layout.pack([&[][..]]), Err(Error::Shape(_)));
    }

    #[test]
    fn records_that_overflow_are_refused() {
        let huge = RecordLayout::new([
            (usize::MAX, 1, DenseLayout(DType::U8)),
            (1, 1, DenseLayout(DType::U8)),
        ]);
        assert_matches!(huge, Err(Error::Shape(_)));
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
            assert_matches!(catalog.tensors(key), Err(Error::InvalidConfig(_)));
        }
    }

    #[test]
    fn experts_of_other_shapes_are_refused() {
        for shape in [[2, 3], [6, 1]] {
            let mut source = source();
            let desc = TensorDesc::new(DType::U8, shape);
            let bytes = vec![0; desc.byte_len()];
            source.0.insert("1.b.weight".into(), (desc, bytes));
            assert_matches!(catalog(&source), Err(Error::Shape(_)), "{shape:?}");
        }
        let mut missing = source();
        missing.0.remove("1.a.weight");
        assert_matches!(catalog(&missing), Err(Error::InvalidConfig(_)));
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
            assert_matches!(layer.of(other), Err(Error::InvalidConfig(_)));
        }
    }

    #[test]
    fn a_layer_is_added_once() {
        let mut catalog = catalog(&source()).unwrap();
        // Other experts for the same layer, valid in themselves.
        let swapped: Vec<Vec<String>> = names().into_iter().rev().collect();
        let again = catalog.add(&Dense, &source(), 4, vec![[2, 3], [3, 2]], &swapped);
        assert_matches!(again, Err(Error::InvalidConfig(_)));
        for expert in 0..2 {
            let key = ExpertKey { layer: 4, expert };
            let want = ["a", "b"].map(|m| format!("{expert}.{m}.weight"));
            assert_eq!(catalog.tensors(key).unwrap(), want);
        }
        assert_matches!(
            catalog.add(&Dense, &source(), 5, Vec::new(), &[]),
            Err(Error::InvalidConfig(_))
        );
    }
}
