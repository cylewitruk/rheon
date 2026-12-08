//! Dense feed-forward layers: SwiGLU, `down · (silu(gate · x) × (up · x))`.

#![forbid(unsafe_code)]

use rheon_core::{
    Activations, Backend, Batch as _, DType, DeviceBuffer as _, Error, QuantFormat,
    RecordArithmetic, Result, TensorDesc, WeightArithmetic,
};
use rheon_layers_base::{
    AddAt, AddGradient, Contribution, Linear, LinearBack, SlotVisit, Term, TermSlot, TermUse,
};

/// Sizes and activation of a SwiGLU.
#[derive(Clone, Copy, Debug)]
pub struct SwigluParams {
    /// Element type of activations, `T`.
    pub dtype: DType,
    /// Width of a row of activations.
    pub hidden: usize,
    /// Width between the projections.
    pub intermediate: usize,
    /// Limit on the activation's inputs, rounded to `T`, if any: the gate is capped at it, and the up projection is
    /// kept between its negative and itself. A config that writes "no limit" as zero maps it to `None`.
    pub clamp: Option<f32>,
    /// Whether gate and up are one product of both widths, as a reference may compute them. How a backend groups a product's
    /// terms may depend on it.
    pub stacked: bool,
}

/// Limits are compared by their bits.
impl PartialEq for SwigluParams {
    fn eq(&self, other: &Self) -> bool {
        let sizes = |p: &Self| {
            let clamp = p.clamp.map(f32::to_bits);
            (p.dtype, p.hidden, p.intermediate, clamp, p.stacked)
        };
        sizes(self) == sizes(other)
    }
}

impl Eq for SwigluParams {}

impl SwigluParams {
    /// Descriptor of `n` rows of activations.
    pub fn rows(&self, n: usize) -> TensorDesc {
        self.activations().rows(n)
    }

    /// The rows it reads and makes.
    pub const fn activations(&self) -> Activations {
        Activations {
            dtype: self.dtype,
            width: self.hidden,
        }
    }

    /// Descriptor of `n` rows between the projections.
    pub fn inner(&self, n: usize) -> TensorDesc {
        TensorDesc::new(self.dtype, [n, self.intermediate])
    }

    /// Rows of activations in `buffer`.
    pub fn count<B: Backend>(&self, buffer: &B::Buffer) -> usize {
        let row = self.rows(1).checked_byte_len().unwrap_or(0);
        buffer.byte_len().checked_div(row).unwrap_or(0)
    }
}

/// The projections of a SwiGLU, or something for each of them, such as the weights its product uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwigluWeights<M> {
    /// `[intermediate, hidden]`.
    pub gate: M,
    /// `[intermediate, hidden]`.
    pub up: M,
    /// `[hidden, intermediate]`.
    pub down: M,
}

/// In the order of an expert's record: gate, up, down.
impl From<SwigluWeights<WeightArithmetic>> for RecordArithmetic {
    fn from(choices: SwigluWeights<WeightArithmetic>) -> Self {
        Self::from([choices.gate, choices.up, choices.down])
    }
}

impl From<&RecordArithmetic> for SwigluWeights<WeightArithmetic> {
    fn from(record: &RecordArithmetic) -> Self {
        Self {
            gate: record.at(0),
            up: record.at(1),
            down: record.at(2),
        }
    }
}

/// The activation of a SwiGLU.
pub trait SwigluActivation: Backend {
    /// Encodes `out = T(T(silu(gate)) × up)` elementwise, after the clamp; SiLU is computed in `f32`.
    fn swiglu(
        &self,
        batch: &mut Self::Batch,
        params: &SwigluParams,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>;
}

/// A dense SwiGLU layer, with weights in format `Q`.
pub trait FeedForward<Q: QuantFormat>: Linear<Q> + SwigluActivation {
    /// Encodes the layer on the rows of `x`. The default runs the projections and the activation one by one;
    /// backends override it with a fused kernel with the same roundings.
    fn feed_forward(
        &self,
        batch: &mut Self::Batch,
        params: &SwigluParams,
        weights: &SwigluWeights<Self::Matrix>,
        arithmetic: &SwigluWeights<WeightArithmetic>,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()> {
        let rows = params.count::<Self>(x);
        params.rows(rows).check_bytes(x.byte_len())?;
        params.rows(rows).check_bytes(out.byte_len())?;
        let inner = params.inner(rows);
        let [mut gate, mut up, mut act] = [
            self.alloc(&inner)?,
            self.alloc(&inner)?,
            self.alloc(&inner)?,
        ];
        self.matmul(
            batch,
            params.dtype,
            arithmetic.gate,
            &weights.gate,
            x,
            &mut gate,
        )?;
        self.matmul(batch, params.dtype, arithmetic.up, &weights.up, x, &mut up)?;
        self.swiglu(batch, params, &gate, &up, &mut act)?;
        self.matmul(
            batch,
            params.dtype,
            arithmetic.down,
            &weights.down,
            &act,
            out,
        )
    }

    /// Encodes [`feed_forward`](Self::feed_forward) with `terms`, each product's term `T`, if it has one: the gate's and the up
    /// projection's added before the activation, the down projection's after. With none, it is `feed_forward` itself. The
    /// default runs the products one by one, each with its term; backends override it with the grouping their fused form uses,
    /// the terms after their products, so that terms at their identity give that form's bytes.
    #[expect(
        clippy::too_many_arguments,
        reason = "the operands of a layer and its terms"
    )]
    fn feed_forward_with<T: Term<Self>>(
        &self,
        batch: &mut Self::Batch,
        params: &SwigluParams,
        weights: &SwigluWeights<Self::Matrix>,
        arithmetic: &SwigluWeights<WeightArithmetic>,
        terms: &SwigluTerms<'_, T::Record>,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<()>
    where
        Self: Sized,
    {
        if terms.gate.is_none() && terms.up.is_none() && terms.down.is_none() {
            return self.feed_forward(batch, params, weights, arithmetic, x, out);
        }
        check_weights::<Self, Q>(self, params, weights)?;
        let (hidden, between) = (params.hidden, params.intermediate);
        let rows = params.count::<Self>(x);
        params.rows(rows).check_bytes(x.byte_len())?;
        params.rows(rows).check_bytes(out.byte_len())?;
        let inner = params.inner(rows);
        let [mut gate_out, mut up_out, mut act] = [
            self.alloc_unset(&inner)?,
            self.alloc_unset(&inner)?,
            self.alloc_unset(&inner)?,
        ];
        let dtype = params.dtype;
        // A product of `matrix`, `[outputs, inputs]`, with its term, if it has one.
        let product = |batch: &mut Self::Batch,
                       (matrix, arithmetic, [outputs, inputs]): (
            &Self::Matrix,
            WeightArithmetic,
            [usize; 2],
        ),
                       term: Option<(&T::Record, AddAt)>,
                       x: &Self::Buffer,
                       out: &mut Self::Buffer| match term {
            None => self.matmul(batch, dtype, arithmetic, matrix, x, out),
            Some((record, at)) => {
                let usage = TermUse {
                    dtype,
                    arithmetic,
                    at,
                    inputs,
                    outputs,
                };
                T::product::<Q>(self, batch, usage, matrix, record, x, out)
            }
        };
        batch.atomically(|batch| {
            let gate = (&weights.gate, arithmetic.gate, [between, hidden]);
            product(batch, gate, terms.gate, x, &mut gate_out)?;
            let up = (&weights.up, arithmetic.up, [between, hidden]);
            product(batch, up, terms.up, x, &mut up_out)?;
            self.swiglu(batch, params, &gate_out, &up_out, &mut act)?;
            let down = (&weights.down, arithmetic.down, [hidden, between]);
            product(batch, down, terms.down, &act, out)
        })
    }
}

/// Fails unless `weights` are the shapes a layer of `params` needs: gate and up `[intermediate, hidden]`, down
/// `[hidden, intermediate]`.
pub fn check_weights<B: Linear<Q>, Q: QuantFormat>(
    backend: &B,
    params: &SwigluParams,
    weights: &SwigluWeights<B::Matrix>,
) -> Result<()> {
    let (hidden, between) = (params.hidden, params.intermediate);
    let shapes = [
        (&weights.gate, [between, hidden]),
        (&weights.up, [between, hidden]),
        (&weights.down, [hidden, between]),
    ];
    match shapes
        .into_iter()
        .find(|(m, shape)| backend.shape(m) != *shape)
    {
        Some((matrix, shape)) => Err(Error::Shape(format!(
            "a {:?} matrix in a feed-forward layer where {shape:?} is needed",
            backend.shape(matrix)
        ))),
        None => Ok(()),
    }
}

/// Each product's term, if it has one, and where it is added.
pub type SwigluTerms<'a, R> = SwigluWeights<Option<(&'a R, AddAt)>>;

/// Visits a SwiGLU's term slots by name: `gate`, `up` and `down`.
pub fn swiglu_slots<R>(
    terms: &mut SwigluWeights<TermSlot<R>>,
    visit: &mut impl SlotVisit<R>,
) -> Result<()> {
    visit.slot(&["gate"], &mut terms.gate)?;
    visit.slot(&["up"], &mut terms.up)?;
    visit.slot(&["down"], &mut terms.down)
}

/// A [`FeedForward`] whose rows don't depend on the other rows of the call, as exact mode requires.
pub trait ExactFeedForward<Q: QuantFormat>: FeedForward<Q> {}

/// The gradients of a SwiGLU's activation.
pub trait SwigluBack: SwigluActivation {
    /// Encodes, for each value of the forward's `gate` and `up` (`inputs`) and of `dy`, after the forward's clamp:
    /// `dgate = dy · up · silu'(gate)` and `dup = dy · T(silu(gate))`, the value the forward multiplied `up` by, in `f32`. A value at or
    /// past a limit has no gradient.
    fn swiglu_back(
        &self,
        batch: &mut Self::Batch,
        params: &SwigluParams,
        inputs: [&Self::Buffer; 2],
        dy: &Self::Buffer,
        gradients: [Contribution<'_, Self>; 2],
    ) -> Result<()>;
}

/// The input gradient of a [`FeedForward`] layer with frozen weights.
pub trait FeedForwardBack<Q: QuantFormat>:
    FeedForward<Q> + LinearBack<Q> + SwigluBack + AddGradient
{
    /// Encodes the gradient of the forward's `x` from `dy`. The default makes the gate and up projections again from `x`, then
    /// runs the down projection's, the activation's, the gate's and the up's backward, in that order, adding the up's into the
    /// gate's; an added contribution is made whole first. Backends override it with a fused kernel with the same roundings and sums.
    #[expect(
        clippy::too_many_arguments,
        reason = "the operands of a layer's backward"
    )]
    fn feed_forward_back(
        &self,
        batch: &mut Self::Batch,
        params: &SwigluParams,
        weights: &SwigluWeights<Self::Matrix>,
        arithmetic: &SwigluWeights<WeightArithmetic>,
        x: &Self::Buffer,
        dy: &Self::Buffer,
        dx: Contribution<'_, Self>,
    ) -> Result<()> {
        let rows = params.count::<Self>(x);
        params.rows(rows).check_bytes(x.byte_len())?;
        let gradients = |width| TensorDesc::new(DType::F32, [rows, width]);
        gradients(params.hidden).check_bytes(dy.byte_len())?;
        let inner = params.inner(rows);
        let [mut gate, mut up] = [self.alloc(&inner)?, self.alloc(&inner)?];
        let dtype = params.dtype;
        self.matmul(batch, dtype, arithmetic.gate, &weights.gate, x, &mut gate)?;
        self.matmul(batch, dtype, arithmetic.up, &weights.up, x, &mut up)?;
        let inner = gradients(params.intermediate);
        let [mut dact, mut dgate, mut dup] = [
            self.alloc(&inner)?,
            self.alloc(&inner)?,
            self.alloc(&inner)?,
        ];
        let (down, arithmetic_down) = (&weights.down, arithmetic.down);
        self.linear_back(
            batch,
            dtype,
            arithmetic_down,
            down,
            dy,
            Contribution::written(&mut dact),
        )?;
        let written = [
            Contribution::written(&mut dgate),
            Contribution::written(&mut dup),
        ];
        self.swiglu_back(batch, params, [&gate, &up], &dact, written)?;
        // An added contribution is made whole first.
        let mut whole = if dx.add {
            Some(self.alloc(&gradients(params.hidden))?)
        } else {
            None
        };
        let sum = whole.as_mut().unwrap_or(&mut *dx.out);
        let (gate, up) = (
            (&weights.gate, arithmetic.gate),
            (&weights.up, arithmetic.up),
        );
        self.linear_back(
            batch,
            dtype,
            gate.1,
            gate.0,
            &dgate,
            Contribution::written(&mut *sum),
        )?;
        self.linear_back(batch, dtype, up.1, up.0, &dup, Contribution::added(sum))?;
        if let Some(whole) = whole {
            self.add_gradient(batch, &whole, dx.out)?;
        }
        Ok(())
    }
}
