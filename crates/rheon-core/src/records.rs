//! Expert records: the bytes of one expert, and the catalog of a model's experts.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    fmt,
    ops::Range,
};

use crate::{
    Error, ExpertKey, HostMatrix as _, Layout, QuantFormat, Result, TensorDesc, TensorSource,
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

/// The experts of one layer.
#[derive(Clone, Debug)]
struct LayerExperts<L> {
    layout: RecordLayout<L>,
    /// Tensor names of each expert, in the order of the layout's parts.
    experts: Vec<Vec<String>>,
}

/// A model's experts: how each layer's are laid out, and which tensors they are. Built from descriptors alone.
pub struct ExpertCatalog<Q: QuantFormat> {
    layers: BTreeMap<u16, LayerExperts<Q::Layout>>,
}

impl<Q: QuantFormat> fmt::Debug for ExpertCatalog<Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExpertCatalog")
            .field("layers", &self.layers.keys())
            .finish_non_exhaustive()
    }
}

impl<Q: QuantFormat> Default for ExpertCatalog<Q> {
    fn default() -> Self {
        Self {
            layers: BTreeMap::new(),
        }
    }
}

impl<Q: QuantFormat> ExpertCatalog<Q> {
    /// Adds layer `layer`, whose experts each have matrices of `shapes`, called `names[expert]`. Fails if a matrix isn't
    /// in `source` as its shape and the layout of expert 0 say. Reads no values.
    pub fn add(
        &mut self,
        format: &Q,
        source: &impl TensorSource,
        layer: u16,
        shapes: &[[usize; 2]],
        names: &[Vec<String>],
    ) -> Result<()> {
        let Some(first) = names.first() else {
            return Err(Error::InvalidConfig(format!(
                "layer {layer} has no experts"
            )));
        };
        let matrices = first
            .iter()
            .zip(shapes)
            .map(|(name, &[rows, cols])| Ok((rows, cols, format.matrix(source, name)?.layout())))
            .collect::<Result<Vec<_>>>()?;
        let layout = RecordLayout::new(matrices)?;
        let mut experts = Vec::with_capacity(names.len());
        for names in names {
            if names.len() != shapes.len() {
                return Err(Error::InvalidConfig(format!(
                    "{} of {} matrices",
                    names.len(),
                    shapes.len()
                )));
            }
            let mut tensors = Vec::new();
            for (name, matrix) in names.iter().zip(layout.matrices()) {
                let stored = format.matrix(source, name)?;
                if stored.shape() != [matrix.rows, matrix.cols] || stored.layout() != matrix.layout
                {
                    return Err(Error::Shape(format!(
                        "{name} is {:?} in {:?}, not [{}, {}] in {:?}",
                        stored.shape(),
                        stored.layout(),
                        matrix.rows,
                        matrix.cols,
                        matrix.layout
                    )));
                }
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
            experts.push(tensors);
        }
        match self.layers.entry(layer) {
            Entry::Vacant(entry) => {
                entry.insert(LayerExperts { layout, experts });
                Ok(())
            }
            Entry::Occupied(_) => Err(Error::InvalidConfig(format!("layer {layer} added twice"))),
        }
    }

    /// The layout of layer `layer`'s records.
    pub fn layout(&self, layer: u16) -> Result<&RecordLayout<Q::Layout>> {
        Ok(&self.layer(layer)?.layout)
    }

    /// Experts of layer `layer`.
    pub fn experts(&self, layer: u16) -> Result<usize> {
        Ok(self.layer(layer)?.experts.len())
    }

    /// Bytes of the largest record.
    pub fn size(&self) -> usize {
        self.layers
            .values()
            .map(|l| l.layout.size())
            .max()
            .unwrap_or(0)
    }

    /// Names of expert `key`'s tensors, in the order of its layout's parts.
    pub fn tensors(&self, key: ExpertKey) -> Result<&[String]> {
        self.layer(key.layer)?
            .experts
            .get(usize::from(key.expert))
            .map(Vec::as_slice)
            .ok_or_else(|| Error::InvalidConfig(format!("no expert {key:?}")))
    }

    fn layer(&self, layer: u16) -> Result<&LayerExperts<Q::Layout>> {
        self.layers
            .get(&layer)
            .ok_or_else(|| Error::InvalidConfig(format!("layer {layer} has no experts")))
    }
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, collections::HashMap};

    use super::*;
    use crate::{DType, Dense, DenseLayout, TensorView};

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

    fn catalog(source: &Source) -> Result<ExpertCatalog<Dense>> {
        let mut catalog = ExpertCatalog::default();
        catalog.add(&Dense, source, 4, &[[2, 3], [3, 2]], &names())?;
        Ok(catalog)
    }

    #[test]
    fn a_catalog_knows_each_experts_tensors() {
        let catalog = catalog(&source()).unwrap();
        assert_eq!((catalog.experts(4).unwrap(), catalog.size()), (2, 22));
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
    fn experts_that_differ_are_refused() {
        for (dtype, shape) in [
            (DType::U8, [2, 3]),
            (DType::U8, [6, 1]),
            (DType::F16, [3, 2]),
        ] {
            let mut source = source();
            let desc = TensorDesc::new(dtype, shape);
            let bytes = vec![0; desc.byte_len()];
            source.0.insert("1.b.weight".into(), (desc, bytes));
            assert_matches!(
                catalog(&source),
                Err(Error::Shape(_)),
                "{dtype:?} {shape:?}"
            );
        }
        let mut missing = source();
        missing.0.remove("1.a.weight");
        assert_matches!(catalog(&missing), Err(Error::InvalidConfig(_)));
    }

    #[test]
    fn a_layer_is_added_once() {
        let mut catalog = catalog(&source()).unwrap();
        // Other experts for the same layer, valid in themselves.
        let swapped: Vec<Vec<String>> = names().into_iter().rev().collect();
        let again = catalog.add(&Dense, &source(), 4, &[[2, 3], [3, 2]], &swapped);
        assert_matches!(again, Err(Error::InvalidConfig(_)));
        for expert in 0..2 {
            let key = ExpertKey { layer: 4, expert };
            let want = ["a", "b"].map(|m| format!("{expert}.{m}.weight"));
            assert_eq!(catalog.tensors(key).unwrap(), want);
        }
        assert_matches!(
            catalog.add(&Dense, &source(), 5, &[], &[]),
            Err(Error::InvalidConfig(_))
        );
    }
}
