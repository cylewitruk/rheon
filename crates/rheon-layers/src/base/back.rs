//! Backward families: the gradients of what the forward families compute.
//!
//! Gradients are `f32`, whatever the forward's activation type; a forward's rounding to it is passed through as if it weren't there.
//! Each family's sums run in the order its rustdoc says.

use rheon_core::{
    Backend, CacheRows, DType, DeviceBuffer as _, QuantFormat, Result, TensorDesc, WeightArithmetic,
};

use crate::base::{Binary, CopyRows, Elementwise, Linear, NormParams, RmsNorm, RmsNormOnce, Unary};

/// Where a backward puts its contribution to a gradient, `f32`: written, as the first contribution is, or added to what is there, as
/// each next one is. An added contribution is made whole in `f32` first and added once, element by element, with no fused
/// multiply-add, so it gives the bytes a separate sum of the two would.
#[derive(Debug)]
pub struct Contribution<'a, B: Backend> {
    /// The gradient.
    pub out: &'a mut B::Buffer,
    /// Whether it is added to what `out` holds.
    pub add: bool,
}

impl<'a, B: Backend> Contribution<'a, B> {
    /// Written into `out`.
    pub const fn written(out: &'a mut B::Buffer) -> Self {
        Self { out, add: false }
    }

    /// Added to what `out` holds.
    pub const fn added(out: &'a mut B::Buffer) -> Self {
        Self { out, add: true }
    }
}

/// Sums of gradients.
pub trait AddGradient: Backend {
    /// Encodes `sum += part` for `f32` gradients of one size, each element added once, in `f32`.
    fn add_gradient(
        &self,
        batch: &mut Self::Batch,
        part: &Self::Buffer,
        sum: &mut Self::Buffer,
    ) -> Result<()>;
}

/// Copies a gradient whose original buffer may still have readers.
pub fn copy_gradient<B: CopyRows>(
    backend: &B,
    batch: &mut B::Batch,
    dy: &B::Buffer,
) -> Result<B::Buffer> {
    let len = dy.byte_len();
    let mut out = backend.alloc_unset(&TensorDesc::new(DType::U8, [len]))?;
    if len > 0 {
        backend.copy_rows(
            batch,
            len,
            &[CacheRows {
                buffer: dy,
                start: 0,
                rows: 1,
            }],
            &mut out,
        )?;
    }
    Ok(out)
}

/// The input gradient of products with matrices in format `Q`.
pub trait LinearBack<Q: QuantFormat>: Linear<Q> {
    /// Encodes `dx = dy · matrix` for each `f32` row of `dy`, with the weights that the forward's product with activations of
    /// `dtype` and `arithmetic` used: as stored, or, if [`Rounded`](WeightArithmetic::Rounded), each rounded to `dtype`. `dy` keeps
    /// what `dtype` can't hold. Each input's sum runs over the matrix's rows in order, in `f32`.
    fn linear_back(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        matrix: &Self::Matrix,
        dy: &Self::Buffer,
        dx: Contribution<'_, Self>,
    ) -> Result<()>;
}

/// A [`LinearBack`] whose rows don't depend on the other rows of the call.
pub trait ExactLinearBack<Q: QuantFormat>: LinearBack<Q> {}

/// How a matrix's gradient groups its sum over rows: a form of [`LinearGrad`].
pub trait GradOrder: Send + Sync + 'static {}

/// One running sum over the rows of a fold, in row order.
#[derive(Clone, Copy, Debug, Default)]
pub struct Running;

impl GradOrder for Running {}

/// The gradient of an `f32` matrix that products use, `dW = Σ dyᵀ · x`, summed over rows in order `O`.
pub trait LinearGrad<O: GradOrder = Running>: Backend {
    /// A matrix's gradient in progress: what its sum needs across calls.
    type Fold: Send;

    /// A fold of the gradient of an `[outputs, inputs]` matrix, with no rows yet. Fails for an empty matrix.
    fn fold(&self, outputs: usize, inputs: usize) -> Result<Self::Fold>;

    /// The sizes of the matrix that `fold` is of, `[outputs, inputs]`.
    fn sizes(&self, fold: &Self::Fold) -> [usize; 2];

    /// Encodes the rows of `x` (of type `dtype`) and of `dy` (`f32`) into `fold`, after the rows it holds.
    fn linear_grad(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        x: &Self::Buffer,
        dy: &Self::Buffer,
        fold: &mut Self::Fold,
    ) -> Result<()>;

    /// Encodes the end of `fold`, and gives its partial, `f32`, laid out as the form says: [`Running`]'s is the sum, `[outputs, inputs]`.
    fn finish(&self, batch: &mut Self::Batch, fold: Self::Fold) -> Result<Self::Buffer>;
}

/// The input gradient of [`RmsNorm`].
pub trait RmsNormBack: RmsNorm {
    /// Encodes, for each row of the forward's `x` and of `dy`, `dx = r · w⊙dy − x · r³ · mean(w⊙dy⊙x)`, `r` the inverse RMS the
    /// forward used. The mean sums in order, in `f32`.
    fn rms_norm_back(
        &self,
        batch: &mut Self::Batch,
        params: &NormParams,
        weight: &Self::Buffer,
        x: &Self::Buffer,
        dy: &Self::Buffer,
        dx: Contribution<'_, Self>,
    ) -> Result<()>;
}

/// The input gradient of [`RmsNormOnce`].
pub trait RmsNormOnceBack: RmsNormOnce {
    /// Encodes [`RmsNormBack::rms_norm_back`]'s gradient, each row of `x` with the row of `weight` the forward gave it, or none.
    fn rms_norm_once_back(
        &self,
        batch: &mut Self::Batch,
        params: &NormParams,
        weight: Option<&Self::Buffer>,
        x: &Self::Buffer,
        dy: &Self::Buffer,
        dx: Contribution<'_, Self>,
    ) -> Result<()>;
}

/// The gradients of [`Elementwise`]'s functions, each value on its own.
pub trait ElementwiseBack: Elementwise {
    /// Encodes `dx = dy · op'(x)` for each value of the forward's `x`, as the reference's autograd: where `op` is flat or bends (a
    /// clamp at or past a limit, or at `NaN` if it has one, a rectifier at zero or below), it is zero; a rectifier passes `NaN`'s.
    fn unary_back(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        op: Unary,
        x: &Self::Buffer,
        dy: &Self::Buffer,
        dx: Contribution<'_, Self>,
    ) -> Result<()>;

    /// Encodes the gradients of the forward's `a` and `b` that are asked for: `dy` for a sum, `dy · b` and `dy · a` for a product.
    fn binary_back(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        op: Binary,
        inputs: [&Self::Buffer; 2],
        dy: &Self::Buffer,
        gradients: [Option<Contribution<'_, Self>>; 2],
    ) -> Result<()>;

    /// Encodes the gradients of [`scale_rows`](Elementwise::scale_rows)'s `x` and `scales` that are asked for, in that order:
    /// `dy · scales[r]`, and per row `Σ dy · x`, in order. `inputs` are the forward's `scales` and `x`.
    fn scale_rows_back(
        &self,
        batch: &mut Self::Batch,
        dtype: DType,
        width: usize,
        inputs: [&Self::Buffer; 2],
        dy: &Self::Buffer,
        gradients: [Option<Contribution<'_, Self>>; 2],
    ) -> Result<()>;
}

/// Where a part's products' shares of its input gradient go, in order: the first written, each next added; made whole first, and
/// then added once, where the part's own contribution is added. With no gradient asked for, there is nowhere.
#[derive(Debug)]
pub struct Shares<'a, B: Backend> {
    dx: Option<Contribution<'a, B>>,
    whole: Option<B::Buffer>,
    given: bool,
    rows: usize,
}

impl<'a, B: Backend> Shares<'a, B> {
    /// Shares of `dx`, if it is asked for, of `rows` rows of `width` values, `f32`. Fails unless `dx` holds them.
    pub fn new(
        backend: &B,
        dx: Option<Contribution<'a, B>>,
        [rows, width]: [usize; 2],
    ) -> Result<Self> {
        let desc = TensorDesc::new(DType::F32, [rows, width]);
        let whole = match &dx {
            Some(dx) => {
                desc.check_bytes(dx.out.byte_len())?;
                dx.add.then(|| backend.alloc_unset(&desc)).transpose()?
            }
            None => None,
        };
        Ok(Self {
            dx,
            whole,
            given: false,
            rows,
        })
    }

    /// Whether a gradient is asked for.
    pub const fn asked(&self) -> bool {
        self.dx.is_some()
    }

    /// Where the next share goes, if a gradient is asked for.
    pub fn share(&mut self) -> Option<Contribution<'_, B>> {
        let Self {
            dx, whole, given, ..
        } = self;
        let out = match whole {
            Some(whole) => whole,
            None => &mut *dx.as_mut()?.out,
        };
        let first = !*given;
        *given = true;
        Some(if first {
            Contribution::written(out)
        } else {
            Contribution::added(out)
        })
    }

    /// Encodes the end: the whole added once, where the part's contribution is added; zeros written, where it is written and no
    /// share came.
    pub fn finish(self, backend: &B, batch: &mut B::Batch) -> Result<()>
    where
        B: AddGradient + CopyRows,
    {
        let Some(dx) = self.dx else {
            return Ok(());
        };
        match self.whole {
            Some(whole) if self.given => backend.add_gradient(batch, &whole, dx.out),
            Some(_) => Ok(()),
            None if self.given || self.rows == 0 => Ok(()),
            None => {
                let width = dx.out.byte_len() / self.rows;
                let zeros = backend.alloc(&TensorDesc::new(DType::U8, [self.rows, width]))?;
                let all = CacheRows {
                    buffer: &zeros,
                    start: 0,
                    rows: self.rows,
                };
                backend.copy_rows(batch, width, &[all], dx.out)
            }
        }
    }
}

/// What an Adam step is given: its rate, its moments' decays, its `eps`, and the step's number, from one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamParams {
    /// The learning rate.
    pub rate: f64,
    /// The decays of the first and second moments.
    pub betas: [f64; 2],
    /// What is added to the second moment's root.
    pub eps: f64,
    /// The step's number, from one.
    pub step: u32,
}

/// Adam's step of `f32` tensors.
pub trait AdamStep: Backend {
    /// Encodes, for each element of a parameter, its gradient and its moments (`inputs`: parameter, gradient, first moment, second
    /// moment), its next moments and parameter, into `next` (first moment, second moment, parameter), as `torch.optim.Adam`'s
    /// single-tensor path computes them on the CPU: `m.lerp_(g, 1 − β₁)`, `v.mul_(β₂).addcmul_(g, g, 1 − β₂)` and
    /// `p.addcdiv_(m, v.sqrt() / √(1 − β₂ᵗ) + eps, −rate / (1 − β₁ᵗ))`, the scalars made in `f64` and rounded to `f32` once. Fails
    /// unless every tensor is the parameter's size.
    fn adam_step(
        &self,
        batch: &mut Self::Batch,
        params: &AdamParams,
        inputs: [&Self::Buffer; 4],
        next: [&mut Self::Buffer; 3],
    ) -> Result<()>;
}
