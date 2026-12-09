//! A term made outside `rheon-layers-base` that reads its product's base output, for tests of every crate that takes terms.

use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{Backend as _, CacheRows, DType, Error, Result, TensorDesc};
use rheon_layers_base::{
    Binary, CopyRows as _, Elementwise as _, ExactTerm, ExactTermBack, LinearGrad, Running, Term,
    TermAsked, TermBack, TermGrads, TermRows, TermUse, Unary, check_base,
};

/// A term made outside `rheon-layers-base` that reads its product's base output: `t = c · base`, of `c` its record, added as
/// `T(base + T(c · base))`. A value at a time, so each row alone.
pub struct Grown;

impl Term<Backend> for Grown {
    type Record = f32;

    const READS_BASE: bool = true;

    fn fits(_: &f32, _: [usize; 2]) -> Result<()> {
        Ok(())
    }

    /// Its grown values and their sum, of the activations' type.
    fn scratch(_: &f32, usage: TermUse, rows: usize) -> Result<usize> {
        let desc = TensorDesc::new(usage.dtype, [rows, usage.outputs]);
        let both = desc.checked_byte_len().and_then(|len| len.checked_mul(2));
        both.ok_or_else(|| Error::Shape(format!("a grown term of {:?}", desc.shape)))
    }

    fn add(
        backend: &Backend,
        batch: &mut <Backend as rheon_core::Backend>::Batch,
        usage: TermUse,
        &c: &f32,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let rows = usage.rows::<Backend>(x, out)?;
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

impl ExactTerm<Backend> for Grown {}

impl ExactTermBack<Backend> for Grown {}

/// `dbase = c · dy`; `dc = Σ dy · base`, over every value in order, as a `[1, 1]` matrix's gradient; a share of `dx` of zero, as
/// it doesn't read `x`: written as zeros, added as nothing.
impl TermBack<Backend> for Grown {
    type Grads = <Backend as LinearGrad<Running>>::Fold;
    type Gradient = Buffer;

    fn grads(backend: &Backend, _: &f32) -> Result<Self::Grads> {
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
        backend: &Backend,
        batch: &mut <Backend as rheon_core::Backend>::Batch,
        usage: TermUse,
        &c: &f32,
        rows: TermRows<'_, Backend>,
        asked: TermGrads<'_, Backend, Self::Grads>,
    ) -> Result<()> {
        check_base::<Backend, Self>(&rows, asked.dbase.is_some())?;
        let base = rows
            .base
            .ok_or(Error::Unsupported("a grown term without its base"))?;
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
    fn params(_: &f32) -> Vec<&Buffer> {
        Vec::new()
    }

    fn gradients(_: &Buffer) -> Vec<&Buffer> {
        Vec::new()
    }

    fn rebuilt(&c: &f32, params: Vec<Buffer>) -> Result<f32> {
        if params.is_empty() {
            Ok(c)
        } else {
            Err(Error::Shape(
                "tensors for a grown term, which has none".into(),
            ))
        }
    }

    /// Any growth fits wherever another does.
    fn fits_as(_: &f32, _: &f32) -> Result<()> {
        Ok(())
    }

    fn finish(
        backend: &Backend,
        batch: &mut <Backend as rheon_core::Backend>::Batch,
        grads: Self::Grads,
    ) -> Result<Buffer> {
        backend.finish(batch, grads)
    }
}
