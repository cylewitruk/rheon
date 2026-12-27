//! How a backend reads a matrix in each product: as it is stored, or decoded to its plain layout first.

use std::{
    ops::Deref,
    sync::atomic::{AtomicU64, Ordering},
};

use rheon_core::{DType, Error, Layout, Result, WeightArithmetic};

/// Decoding a stored matrix.
#[derive(Debug, thiserror::Error)]
pub enum ReadError {
    /// The decoder returned the wrong number of matrices.
    #[error("{actual} matrices decoded of {expected}")]
    Decoded {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
}

/// A product that reads a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Operation {
    /// `x · Wᵀ`, each row alone.
    Forward,
    /// `x · W`.
    Transposed,
    /// Input gradients in f32 with the forward weights.
    LinearBack,
    /// `x · Wᵀ + bias`, rounded once.
    Biased,
    /// `x · Wᵀ` for an expert's picks, which follow each other.
    Gathered,
    /// `x · Wᵀ` for rows that each name their matrix, several matrices in one call.
    Picked,
    /// `x · Wᵀ` for picks of a route that stays on the device, which finds each one's matrix by its expert's id.
    Routed,
    /// Rows that take turns with several matrices.
    Turns,
    /// Rows of the matrix, as embeddings.
    Embedding,
}

/// A product's use of a matrix: the operation, the activations' type and the weights it computes with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Usage {
    /// The product.
    pub operation: Operation,
    /// The activations' type.
    pub dtype: DType,
    /// The weights.
    pub arithmetic: WeightArithmetic,
}

impl Usage {
    /// `operation` on activations of `dtype`, with `arithmetic`.
    pub const fn new(operation: Operation, dtype: DType, arithmetic: WeightArithmetic) -> Self {
        Self {
            operation,
            dtype,
            arithmetic,
        }
    }
}

/// What a backend's kernels read as it is stored: its declaration, which [`reading`] answers from.
pub trait Reads<L: Layout> {
    /// Fails unless a kernel reads a matrix of `layout` in `usage`, as it is stored.
    fn reads(&self, usage: Usage, layout: &L) -> Result<()>;

    /// What its answers depend on, as a number: two readers of a type whose keys are equal give the same answers.
    fn key(&self) -> u32;
}

/// How a backend reads a matrix in a product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reading<L> {
    /// As it is stored.
    Direct,
    /// Decoded to this, its plain layout, first.
    Decode(L),
}

/// How `backend` reads a matrix of `layout` in `usage`: directly if a kernel reads it as stored, else decoded if a kernel reads its
/// [decoded](Layout::decoded) layout. Fails as the backend does for the layout as stored if neither.
pub fn reading<B: Reads<L>, L: Layout>(
    backend: &B,
    usage: Usage,
    layout: &L,
) -> Result<Reading<L>> {
    let direct = match backend.reads(usage, layout) {
        Ok(()) => return Ok(Reading::Direct),
        Err(e) => e,
    };
    match layout.decoded() {
        Some(plain) if backend.reads(usage, &plain).is_ok() => Ok(Reading::Decode(plain)),
        _ => Err(direct),
    }
}

/// A matrix that products read: its layout, the reader that made it, and where that reader's decision for the usage it is first read
/// in is kept. Only that reader checks it, so that no other reader is given its decision:
///
/// ```
/// # use rheon_core::{DType, Layout, Result, TensorDesc, WeightArithmetic};
/// # use rheon_layers::base::{CheckedCell, Operand, Operation, Reads, Usage, checked};
/// # #[derive(Clone, Debug, PartialEq)]
/// # struct Packed;
/// # impl Layout for Packed {
/// #     fn parts(&self, rows: usize, cols: usize) -> Result<Vec<TensorDesc>> {
/// #         Ok(vec![TensorDesc::new(DType::U8, [rows, cols])])
/// #     }
/// #     fn quantized(&self) -> bool {
/// #         true
/// #     }
/// # }
/// # struct Owner;
/// # struct Other;
/// # impl Reads<Packed> for Owner {
/// #     fn reads(&self, _: Usage, _: &Packed) -> Result<()> {
/// #         Ok(())
/// #     }
/// #     fn key(&self) -> u32 {
/// #         0
/// #     }
/// # }
/// # impl Reads<Packed> for Other {
/// #     fn reads(&self, _: Usage, _: &Packed) -> Result<()> {
/// #         Ok(())
/// #     }
/// #     fn key(&self) -> u32 {
/// #         0
/// #     }
/// # }
/// # struct Matrix(CheckedCell);
/// # impl Operand for Matrix {
/// #     type Layout = Packed;
/// #     type Reader = Owner;
/// #     fn layout(&self) -> Packed {
/// #         Packed
/// #     }
/// #     fn kept(&self) -> &CheckedCell {
/// #         &self.0
/// #     }
/// # }
/// # let usage = Usage::new(Operation::Forward, DType::BF16, WeightArithmetic::Stored);
/// let matrix = Matrix(CheckedCell::new());
/// checked(&Owner, usage, &matrix).unwrap();
/// ```
///
/// ```compile_fail,E0271
/// # use rheon_core::{DType, Layout, Result, TensorDesc, WeightArithmetic};
/// # use rheon_layers::base::{CheckedCell, Operand, Operation, Reads, Usage, checked};
/// # #[derive(Clone, Debug, PartialEq)]
/// # struct Packed;
/// # impl Layout for Packed {
/// #     fn parts(&self, rows: usize, cols: usize) -> Result<Vec<TensorDesc>> {
/// #         Ok(vec![TensorDesc::new(DType::U8, [rows, cols])])
/// #     }
/// #     fn quantized(&self) -> bool {
/// #         true
/// #     }
/// # }
/// # struct Owner;
/// # struct Other;
/// # impl Reads<Packed> for Owner {
/// #     fn reads(&self, _: Usage, _: &Packed) -> Result<()> {
/// #         Ok(())
/// #     }
/// #     fn key(&self) -> u32 {
/// #         0
/// #     }
/// # }
/// # impl Reads<Packed> for Other {
/// #     fn reads(&self, _: Usage, _: &Packed) -> Result<()> {
/// #         Ok(())
/// #     }
/// #     fn key(&self) -> u32 {
/// #         0
/// #     }
/// # }
/// # struct Matrix(CheckedCell);
/// # impl Operand for Matrix {
/// #     type Layout = Packed;
/// #     type Reader = Owner;
/// #     fn layout(&self) -> Packed {
/// #         Packed
/// #     }
/// #     fn kept(&self) -> &CheckedCell {
/// #         &self.0
/// #     }
/// # }
/// # let usage = Usage::new(Operation::Forward, DType::BF16, WeightArithmetic::Stored);
/// let matrix = Matrix(CheckedCell::new());
/// checked(&Other, usage, &matrix).unwrap();
/// ```
pub trait Operand {
    /// How it is stored.
    type Layout: Layout;

    /// The reader that made it, the only one that reads it.
    type Reader: Reads<Self::Layout>;

    /// How it is stored.
    fn layout(&self) -> Self::Layout;

    /// Where [`checked`] keeps its decision for the usage it is first read in.
    fn kept(&self) -> &CheckedCell;
}

/// A matrix with what [`reading`] decided for it in a usage, so that a product reads or decodes it without asking again. Only
/// [`checked`] makes one, from the matrix's own layout; [`read`] and [`read_all`] consume it with its matrix.
#[derive(Debug)]
pub struct Checked<'a, M> {
    matrix: &'a M,
    decision: Decision,
}

impl<M> Clone for Checked<'_, M> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<M> Copy for Checked<'_, M> {}

impl<'a, M> Checked<'a, M> {
    /// The matrix.
    pub const fn matrix(&self) -> &'a M {
        self.matrix
    }

    /// The usage it was decided for.
    pub const fn usage(&self) -> Usage {
        self.decision.usage
    }

    /// Whether the matrix is decoded first.
    pub const fn decodes(&self) -> bool {
        self.decision.decodes
    }
}

/// What [`reading`] decided in a usage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Decision {
    usage: Usage,
    decodes: bool,
}

/// `matrix` with how `reader`, its own, reads it in `usage`, as [`reading`] decides for its layout: kept in the matrix for the usage and
/// reader [key](Reads::key) it is first read with, so that reading it again with those is one relaxed load. Fails as [`reading`] does.
pub fn checked<'a, M: Operand>(
    reader: &M::Reader,
    usage: Usage,
    matrix: &'a M,
) -> Result<Checked<'a, M>> {
    let word = word(usage, reader.key());
    if let Some(decision) = matrix.kept().get(usage, word) {
        return Ok(Checked { matrix, decision });
    }
    let decodes = matches!(
        reading(reader, usage, &matrix.layout())?,
        Reading::Decode(_)
    );
    let decision = Decision { usage, decodes };
    matrix.kept().keep(decision, word);
    Ok(Checked { matrix, decision })
}

/// A matrix's decision for the usage and reader key it is first read with, found again with one relaxed load. Others are decided anew
/// each time. Only [`checked`] reads and keeps it, for the matrix that holds it.
#[derive(Debug, Default)]
pub struct CheckedCell {
    /// Unset, or [`KEPT`], whether it decodes, and the [word] of its usage and reader key above them.
    bits: AtomicU64,
}

/// The bit of a [`CheckedCell`] that says it holds one, and the one that says it decodes.
const KEPT: u64 = 1;
const DECODES: u64 = 2;

/// `usage` and a reader's key as one number: the usage's [key] below the reader's.
fn word(usage: Usage, reader: u32) -> u64 {
    u64::from(key(usage)) | u64::from(reader) << 16
}

/// `usage` as a number of 16 bits.
fn key(usage: Usage) -> u32 {
    let operation = match usage.operation {
        Operation::Forward => 0,
        Operation::Transposed => 1,
        Operation::Biased => 2,
        Operation::Gathered => 3,
        Operation::Picked => 4,
        Operation::Routed => 5,
        Operation::Turns => 6,
        Operation::Embedding => 7,
        Operation::LinearBack => 8,
    };
    let dtype = match usage.dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        DType::I32 => 3,
        DType::U32 => 4,
        DType::U8 => 5,
    };
    let arithmetic = match usage.arithmetic {
        WeightArithmetic::Stored => 0,
        WeightArithmetic::Rounded => 1,
        WeightArithmetic::Fused => 2,
    };
    operation | dtype << 4 | arithmetic << 8
}

impl CheckedCell {
    /// Holding none.
    pub const fn new() -> Self {
        Self {
            bits: AtomicU64::new(0),
        }
    }

    /// What it holds for `usage`, whose [word] with the reader's key is `word`, if it holds one for that.
    fn get(&self, usage: Usage, word: u64) -> Option<Decision> {
        let bits = self.bits.load(Ordering::Relaxed);
        (bits & KEPT != 0 && bits >> 2 == word).then_some(Decision {
            usage,
            decodes: bits & DECODES != 0,
        })
    }

    /// Keeps `decision`, for the [word] of its usage and reader key, unless it holds one already.
    fn keep(&self, decision: Decision, word: u64) {
        let decodes = if decision.decodes { DECODES } else { 0 };
        let bits = KEPT | decodes | word << 2;
        // Another kept first stays.
        self.bits
            .compare_exchange(0, bits, Ordering::Relaxed, Ordering::Relaxed)
            .ok();
    }
}

impl Clone for CheckedCell {
    fn clone(&self) -> Self {
        Self {
            bits: AtomicU64::new(self.bits.load(Ordering::Relaxed)),
        }
    }
}

/// A matrix as a product reads it: the stored one, or one decoded from it.
#[derive(Debug)]
pub enum Read<'a, M> {
    /// The matrix as stored.
    Stored(&'a M),
    /// The matrix decoded.
    Decoded(M),
}

impl<M> Deref for Read<'_, M> {
    type Target = M;

    fn deref(&self) -> &M {
        match self {
            Self::Stored(matrix) => matrix,
            Self::Decoded(matrix) => matrix,
        }
    }
}

/// The matrix of `checked` as its decision says its product reads it: itself, or what `decode` gives of it in the plain layout. Asks
/// nothing, and allocates nothing of its own.
pub fn read<'a, M>(
    checked: Checked<'a, M>,
    decode: impl FnOnce(&'a M) -> Result<M>,
) -> Result<Read<'a, M>> {
    Ok(if checked.decodes() {
        Read::Decoded(decode(checked.matrix)?)
    } else {
        Read::Stored(checked.matrix)
    })
}

/// The matrix of each of `matrices`, as its decision says its product reads it, if any is decoded: itself, or what `decode` gives of it in
/// the plain layout; `decode` is given all of those at once, in order, and gives one each. `None`, having asked, allocated and decoded
/// nothing, if none is decoded.
pub fn read_all<'a, M, I>(
    matrices: I,
    decode: impl FnOnce(&[&'a M]) -> Result<Vec<M>>,
) -> Result<Option<Vec<Read<'a, M>>>>
where
    M: 'a,
    I: IntoIterator<Item = Checked<'a, M>>,
    I::IntoIter: Clone,
{
    let matrices = matrices.into_iter();
    if !matrices.clone().any(|checked| checked.decodes()) {
        return Ok(None);
    }
    let stored: Vec<&M> = (matrices.clone())
        .filter(Checked::decodes)
        .map(|checked| checked.matrix)
        .collect();
    let decoded = decode(&stored)?;
    if decoded.len() != stored.len() {
        return Err(Error::mismatch(ReadError::Decoded {
            actual: decoded.len(),
            expected: stored.len(),
        }));
    }
    let mut decoded = decoded.into_iter();
    Ok(Some(
        matrices
            .map(
                |checked| match checked.decodes().then(|| decoded.next()).flatten() {
                    Some(plain) => Read::Decoded(plain),
                    None => Read::Stored(checked.matrix),
                },
            )
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, cell::Cell, error::Error as _};

    use rheon_core::TensorDesc;

    use super::*;

    /// Reads rejected by the fixture backend.
    #[derive(Debug, thiserror::Error)]
    enum Refusal {
        /// Embeddings.
        #[error("embeddings")]
        Embeddings,
        /// Packed.
        #[error("packed matrices")]
        Packed,
    }

    /// A layout of a matrix that is stored plain, or packed and decoded to plain.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Packing {
        Plain,
        Packed,
        /// Packed, and decoded to nothing.
        Opaque,
    }

    impl Layout for Packing {
        fn parts(&self, rows: usize, cols: usize) -> Result<Vec<TensorDesc>> {
            Ok(vec![TensorDesc::new(DType::U8, [rows, cols])])
        }

        fn quantized(&self) -> bool {
            true
        }

        fn decoded(&self) -> Option<Self> {
            (*self == Self::Packed).then_some(Self::Plain)
        }
    }

    /// A backend that reads plain matrices in every product but embeddings, and packed ones only in fused forward products if it reads
    /// them in place at all (the second field); it counts how often it was asked.
    struct Backend(Cell<usize>, bool);

    impl Default for Backend {
        fn default() -> Self {
            Self(Cell::new(0), true)
        }
    }

    impl Reads<Packing> for Backend {
        fn reads(&self, usage: Usage, layout: &Packing) -> Result<()> {
            self.0.set(self.0.get() + 1);
            let fused = self.1 && usage.arithmetic == WeightArithmetic::Fused;
            match (layout, usage.operation) {
                (_, Operation::Embedding) => Err(Error::capability(Refusal::Embeddings)),
                (Packing::Plain, _) => Ok(()),
                (Packing::Packed, Operation::Forward | Operation::Picked | Operation::Routed)
                    if fused =>
                {
                    Ok(())
                }
                _ => Err(Error::capability(Refusal::Packed)),
            }
        }

        fn key(&self) -> u32 {
            u32::from(self.1)
        }
    }

    const OPERATIONS: [Operation; 9] = [
        Operation::Forward,
        Operation::Transposed,
        Operation::LinearBack,
        Operation::Biased,
        Operation::Gathered,
        Operation::Picked,
        Operation::Routed,
        Operation::Turns,
        Operation::Embedding,
    ];

    /// A matrix of one value, stored as `packing`.
    #[derive(Debug)]
    struct Matrix {
        value: u32,
        packing: Packing,
        kept: CheckedCell,
    }

    impl Matrix {
        fn new(value: u32, packing: Packing) -> Self {
            Self {
                value,
                packing,
                kept: CheckedCell::new(),
            }
        }

        /// It decoded: plain, its value plus 100.
        fn decoded(&self) -> Self {
            Self::new(self.value + 100, Packing::Plain)
        }
    }

    impl Operand for Matrix {
        type Layout = Packing;
        type Reader = Backend;

        fn layout(&self) -> Packing {
            self.packing
        }

        fn kept(&self) -> &CheckedCell {
            &self.kept
        }
    }

    /// The values of `matrices` checked in `usage`, then read, as a caller with inputs that weren't checked before reads them: failing,
    /// decoding nothing, if one isn't read.
    fn checked_then_read(
        backend: &Backend,
        usage: Usage,
        matrices: &[Matrix],
        decodes: &Cell<usize>,
    ) -> Result<Option<Vec<u32>>> {
        let checked: Vec<_> = (matrices.iter())
            .map(|matrix| checked(backend, usage, matrix))
            .collect::<Result<_>>()?;
        let read = read_all(checked, |matrices: &[&Matrix]| {
            decodes.set(decodes.get() + matrices.len());
            Ok(matrices.iter().map(|m| m.decoded()).collect())
        })?;
        Ok(read.map(|read| read.iter().map(|read| read.value).collect()))
    }

    /// Each answer for each operation, and a decode only where the backend doesn't read the stored layout.
    #[test]
    fn matrices_are_decoded_only_where_the_backend_does_not_read_them_as_stored() {
        for operation in OPERATIONS {
            for arithmetic in [
                WeightArithmetic::Stored,
                WeightArithmetic::Rounded,
                WeightArithmetic::Fused,
            ] {
                let backend = Backend::default();
                let usage = Usage::new(operation, DType::BF16, arithmetic);
                let in_place = arithmetic == WeightArithmetic::Fused
                    && matches!(
                        operation,
                        Operation::Forward | Operation::Picked | Operation::Routed
                    );
                let decodes = Cell::new(0);
                let name = format!("{operation:?}, {arithmetic:?}");
                // A packed matrix between plain ones, in one call.
                let matrices = [
                    Matrix::new(1, Packing::Plain),
                    Matrix::new(7, Packing::Packed),
                    Matrix::new(3, Packing::Plain),
                ];
                let got = checked_then_read(&backend, usage, &matrices, &decodes);
                if operation == Operation::Embedding {
                    assert_matches!(
                        got, Err(Error::Capability(cause))
                            if matches!(cause.source().and_then(|e| e.downcast_ref()),
                        Some(Refusal::Embeddings)), "{name}"
                    );
                    assert_eq!(decodes.get(), 0, "{name}");
                    continue;
                }
                // Read as stored, all of them: nothing.
                match got.unwrap() {
                    None => assert!(in_place, "{name}"),
                    Some(got) => assert_eq!(got, [1, 107, 3], "{name}"),
                }
                assert_eq!(decodes.get(), usize::from(!in_place), "{name}");
                let want = if in_place {
                    Reading::Direct
                } else {
                    Reading::Decode(Packing::Plain)
                };
                assert_eq!(reading(&backend, usage, &Packing::Packed).unwrap(), want);
                assert_eq!(
                    reading(&backend, usage, &Packing::Plain).unwrap(),
                    Reading::Direct
                );
                // One that the backend doesn't read and that decodes to nothing fails, alone and beside one decoded, decoding nothing.
                let refused = Cell::new(0);
                for opaque in [
                    &[Matrix::new(5, Packing::Opaque)][..],
                    &[
                        Matrix::new(7, Packing::Packed),
                        Matrix::new(5, Packing::Opaque),
                    ],
                ] {
                    let got = checked_then_read(&backend, usage, opaque, &refused);
                    assert_matches!(
                        got, Err(Error::Capability(cause))
                            if matches!(cause.source().and_then(|e| e.downcast_ref()),
                        Some(Refusal::Packed)), "{name}"
                    );
                }
                assert_eq!(refused.get(), 0, "{name}");
            }
        }
    }

    /// Matrices checked once are read again and again without asking the backend, alone and several at once, each as its own layout
    /// says; one checked in another usage is asked anew.
    #[test]
    fn checked_matrices_are_read_without_asking_again() {
        let backend = Backend::default();
        let usage = Usage::new(Operation::Forward, DType::BF16, WeightArithmetic::Stored);
        let [plain, packed, other] = [
            (1, Packing::Plain),
            (7, Packing::Packed),
            (3, Packing::Plain),
        ]
        .map(|(value, packing)| Matrix::new(value, packing));
        let decode = |matrix: &Matrix| Ok(matrix.decoded());
        let decode_all = |m: &[&Matrix]| Ok(m.iter().map(|m| m.decoded()).collect());
        for _ in 0..3 {
            let [p, k, o] = [&plain, &packed, &other].map(|m| checked(&backend, usage, m).unwrap());
            assert_eq!(p.usage(), usage);
            assert!(!p.decodes() && k.decodes() && !o.decodes());
            assert_eq!(k.matrix().value, 7);
            assert_eq!(read(p, decode).unwrap().value, 1);
            assert_eq!(read(k, decode).unwrap().value, 107);
            assert!(read_all([p, o], |_| Ok(Vec::new())).unwrap().is_none());
            let got = read_all([p, k], decode_all).unwrap().unwrap();
            let got: Vec<u32> = got.iter().map(|read| read.value).collect();
            assert_eq!(got, [1, 107]);
        }
        // Each was asked once: the plain ones about their layout, the packed one about its layout and its decoded one.
        let asked = backend.0.get();
        assert_eq!(asked, 4);
        // Another usage is asked each time, and keeps the first one's decision.
        let f32 = Usage::new(Operation::Forward, DType::F32, WeightArithmetic::Stored);
        for _ in 0..2 {
            assert!(checked(&backend, f32, &packed).unwrap().decodes());
        }
        assert_eq!(backend.0.get(), asked + 4);
        assert!(checked(&backend, usage, &packed).unwrap().decodes());
        assert_eq!(backend.0.get(), asked + 4);
    }

    /// Two readers of one type that answer differently each get their own answer for the same matrix, again and again.
    #[test]
    fn readers_that_answer_differently_get_their_own_answers() {
        let [in_place, decoding] = [true, false].map(|reads| Backend(Cell::new(0), reads));
        let usage = Usage::new(Operation::Forward, DType::BF16, WeightArithmetic::Fused);
        let packed = Matrix::new(7, Packing::Packed);
        for _ in 0..3 {
            for (reader, decodes) in [(&in_place, false), (&decoding, true)] {
                assert_eq!(checked(reader, usage, &packed).unwrap().decodes(), decodes);
            }
        }
        // The first is asked once; the second, whose decision isn't kept, each time.
        assert_eq!(in_place.0.get(), 1);
        assert_eq!(decoding.0.get(), 3 * 2);
    }
}
