//! A term made outside `rheon_layers::base` that reads its product's base output, for tests of every crate that takes terms.

use std::collections::BTreeMap;

use rheon_core::{CacheRows, DType, Error, ReadBack, Result, TensorDesc, TensorView};
use rheon_layers::base::{
    Binary, CopyRows, Elementwise, ExactTerm, ExactTermBack, LinearGrad, Running, Term, TermAsked,
    TermBack, TermFile, TermGrads, TermRows, TermUse, Unary, Written, check_base,
};

/// The test term does not match its inputs.
#[derive(Debug, thiserror::Error)]
pub enum GrownError {
    /// Unexpected tensor shape.
    #[error("a grown term of {shape:?}")]
    Shape {
        /// Requested shape.
        shape: Vec<usize>,
    },
    /// The term lacks its base.
    #[error("a grown term without its base")]
    Base,
    /// The term takes no tensors.
    #[error("tensors for a grown term, which has none")]
    Tensors,
    /// Required operand missing.
    #[error("a grown term without its c")]
    Missing,
}

/// A term made outside `rheon_layers::base` that reads its product's base output: `t = c · base`, of `c` its record, added as
/// `T(base + T(c · base))`. A value at a time, so each row alone.
pub struct Grown;

impl<B: Elementwise + CopyRows> Term<B> for Grown {
    type Record = f32;

    const READS_BASE: bool = true;

    fn fits(_: &f32, _: [usize; 2]) -> Result<()> {
        Ok(())
    }

    /// Its grown values and their sum, of the activations' type.
    fn scratch(_: &f32, usage: TermUse, rows: usize) -> Result<usize> {
        let desc = TensorDesc::new(usage.dtype, [rows, usage.outputs]);
        let both = desc.checked_byte_len().and_then(|len| len.checked_mul(2));
        both.ok_or_else(|| {
            Error::mismatch(GrownError::Shape {
                shape: desc.shape.clone(),
            })
        })
    }

    fn add(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        &c: &f32,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<()> {
        let rows = usage.rows::<B>(x, out)?;
        let desc = TensorDesc::new(usage.dtype, [rows * usage.outputs]);
        let (mut grown, mut sum) = (backend.alloc_unset(&desc)?, backend.alloc_unset(&desc)?);
        backend.unary(batch, usage.dtype, Unary::Scale(c), out, &mut grown)?;
        backend.binary(batch, usage.dtype, Binary::Add, out, &grown, &mut sum)?;
        let all = CacheRows {
            buffer: &sum,
            start: 0,
            rows,
        };
        let width = usage.outputs * usage.dtype.size_bytes();
        backend.copy_rows(batch, width, &[all], out)
    }
}

impl<B: Elementwise + CopyRows> ExactTerm<B> for Grown {}

impl<B> ExactTermBack<B> for Grown
where
    B: Elementwise + CopyRows + LinearGrad<Running>,
    <B as LinearGrad<Running>>::Fold: Sync,
{
}

/// `dbase = c · dy`; `dc = Σ dy · base`, over every value in order, as a `[1, 1]` matrix's gradient; a share of `dx` of zero, as
/// it doesn't read `x`: written as zeros, added as nothing.
impl<B> TermBack<B> for Grown
where
    B: Elementwise + CopyRows + LinearGrad<Running>,
    <B as LinearGrad<Running>>::Fold: Sync,
{
    type Grads = <B as LinearGrad<Running>>::Fold;
    type Gradient = B::Buffer;

    fn grads(backend: &B, _: &f32) -> Result<Self::Grads> {
        backend.fold(1, 1)
    }

    /// The zeros its share of `dx` is written from, where it is written.
    fn scratch_back(_: &f32, usage: TermUse, rows: usize, asked: TermAsked) -> Result<usize> {
        Ok(if asked.dx == Some(false) {
            rows * usage.inputs * 4
        } else {
            0
        })
    }

    fn back(
        backend: &B,
        batch: &mut B::Batch,
        usage: TermUse,
        &c: &f32,
        rows: TermRows<'_, B>,
        asked: TermGrads<'_, B, Self::Grads>,
    ) -> Result<()> {
        check_base::<B, Self>(&rows, asked.dbase.is_some())?;
        let base = rows.base.ok_or(Error::contract(GrownError::Base))?;
        let count = rows.count(usage)?;
        if let Some(dx) = asked.dx.filter(|dx| !dx.add) {
            let zeros = backend.alloc(&TensorDesc::new(DType::F32, [count, usage.inputs]))?;
            let all = CacheRows {
                buffer: &zeros,
                start: 0,
                rows: count,
            };
            backend.copy_rows(batch, usage.inputs * 4, &[all], dx.out)?;
        }
        if let Some(dbase) = asked.dbase {
            backend.unary(batch, DType::F32, Unary::Scale(c), rows.dy, dbase)?;
        }
        match asked.params {
            Some(grads) => backend.linear_grad(batch, usage.dtype, base, rows.dy, grads),
            None => Ok(()),
        }
    }

    /// None: its `c` is a host value, so nothing steps it.
    fn params(_: &f32) -> Vec<&B::Buffer> {
        Vec::new()
    }

    fn gradients(_: &B::Buffer) -> Vec<&B::Buffer> {
        Vec::new()
    }

    fn rebuilt(&c: &f32, params: Vec<B::Buffer>) -> Result<f32> {
        if params.is_empty() {
            Ok(c)
        } else {
            Err(Error::mismatch(GrownError::Tensors))
        }
    }

    /// Any growth fits wherever another does.
    fn fits_as(_: &f32, _: &f32) -> Result<()> {
        Ok(())
    }

    fn finish(backend: &B, batch: &mut B::Batch, grads: Self::Grads) -> Result<B::Buffer> {
        backend.finish(batch, grads)
    }
}

/// Of no tensors: its `c` in its record's metadata, by its bits.
impl<B: Elementwise + CopyRows> TermFile<B> for Grown {
    const KIND: &'static str = "grown";
    const FIELDS: &'static [&'static str] = &[];

    fn write(_: &B, &c: &f32) -> Result<Written>
    where
        B: ReadBack,
    {
        let mut written = Written::default();
        written.metadata.insert("c", format!("{:08x}", c.to_bits()));
        Ok(written)
    }

    fn read(
        _: &B,
        _: &BTreeMap<&str, TensorView<'_>>,
        metadata: &BTreeMap<&str, &str>,
    ) -> Result<f32> {
        let c = metadata
            .get("c")
            .and_then(|bits| u32::from_str_radix(bits, 16).ok());
        c.map(f32::from_bits)
            .ok_or_else(|| Error::contract(GrownError::Missing))
    }
}
