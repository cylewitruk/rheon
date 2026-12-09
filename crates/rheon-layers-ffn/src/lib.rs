//! Dense feed-forward layers: SwiGLU, `down · (silu(gate · x) × (up · x))`.

#![forbid(unsafe_code)]

use rheon_core::{
    Activations, Backend, Batch as _, DType, DeviceBuffer as _, Error, QuantFormat,
    RecordArithmetic, Result, TensorDesc, WeightArithmetic,
};
use std::marker::PhantomData;

use rheon_layers_base::{
    AddAt, AddGradient, Contribution, CopyRows, Linear, LinearBack, LinearGrad, ProductGrads,
    Shares, SlotVisit, Term, TermBack, TermRows, TermSlot, TermUse, TrainedSlot,
    product_again_with, product_back_with, record_slot, trained_slot, trains,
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
    /// Where its activation rounds, and where an expert's pick's weight applies.
    pub arithmetic: SwigluArithmetic,
}

/// The choices of a SwiGLU's arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SwigluArithmetic {
    /// Where the activation rounds.
    pub rounding: SwigluRounding,
    /// Where an expert's pick's weight applies.
    pub weight: PickWeight,
}

impl SwigluArithmetic {
    /// Each choice's default.
    pub const DEFAULT: Self = Self {
        rounding: SwigluRounding::Twice,
        weight: PickWeight::Output,
    };

    /// Fails unless it is the default, for a backend that computes no other.
    pub fn check_default(&self) -> Result<()> {
        if *self == Self::DEFAULT {
            Ok(())
        } else {
            Err(Error::Unsupported(
                "a SwiGLU of other than the default arithmetic",
            ))
        }
    }
}

impl Default for SwigluArithmetic {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Where a SwiGLU's activation rounds to `T`, after the clamp.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SwigluRounding {
    /// `T(T(silu(gate)) × up)`.
    #[default]
    Twice,
    /// `T(silu(gate) · up)`, in `f32`.
    Once,
}

/// Where an expert's pick's weight applies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PickWeight {
    /// On the expert's output, where the experts' outputs are combined.
    #[default]
    Output,
    /// On the activation, in `f32`, before it rounds to the down product's input: `T(w · silu(gate) · up)`, or `T(w · T(silu(gate))
    /// × up)` rounding twice. The combine then adds the outputs as they are.
    Activation,
}

/// Limits are compared by their bits.
impl PartialEq for SwigluParams {
    fn eq(&self, other: &Self) -> bool {
        let sizes = |p: &Self| {
            let clamp = p.clamp.map(f32::to_bits);
            (
                p.dtype,
                p.hidden,
                p.intermediate,
                clamp,
                p.stacked,
                p.arithmetic,
            )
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
    /// Encodes `out` elementwise, after the clamp: `T(T(silu(gate)) × up)`, or `T(silu(gate) · up)` as its
    /// [rounding](SwigluArithmetic::rounding) says; SiLU is computed in `f32`.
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

    /// Encodes [`feed_forward_back`](Self::feed_forward_back) of a layer with `terms`, each product's term `T`, if it has one, and
    /// their gradients in progress, `grads`, of those that train: the gradient of the forward's `x` from `dy` (`operands`), if
    /// `dx` is given, and the terms' gradients. With no terms, it is `feed_forward_back` itself. The default runs
    /// [`swiglu_back_with`] on the layer's products.
    #[expect(
        clippy::too_many_arguments,
        reason = "the operands of a layer's backward and its terms"
    )]
    fn feed_forward_back_with<T: TermBack<Self>>(
        &self,
        batch: &mut Self::Batch,
        params: &SwigluParams,
        weights: &SwigluWeights<Self::Matrix>,
        arithmetic: &SwigluWeights<WeightArithmetic>,
        (terms, grads): (&SwigluTerms<'_, T::Record>, &mut SwigluGrads<T::Grads>),
        operands: [&Self::Buffer; 2],
        dx: Option<Contribution<'_, Self>>,
    ) -> Result<()>
    where
        Self: Sized + LinearGrad + CopyRows,
    {
        let slots = trained::<T::Record, T::Grads>(terms, grads)?;
        if slots.gate.is_none() && slots.up.is_none() && slots.down.is_none() {
            let [x, dy] = operands;
            return dx.map_or(Ok(()), |dx| {
                batch.atomically(|batch| {
                    self.feed_forward_back(batch, params, weights, arithmetic, x, dy, dx)
                })
            });
        }
        check_weights::<Self, Q>(self, params, weights)?;
        let products = Plain::<Self, Q> {
            weights,
            arithmetic,
            dtype: params.dtype,
            format: PhantomData,
        };
        swiglu_back_with::<Self, T, _>(self, batch, params, &products, slots, operands, dx)
    }
}

/// Each product's term's gradient in progress, if it trains, and where the term is added.
pub type SwigluGrads<G> = SwigluWeights<TermSlot<G>>;

/// A SwiGLU's terms, each with its gradient in progress, if it trains.
pub type SwigluTrained<'a, R, G> = SwigluWeights<TrainedSlot<'a, R, G>>;

/// Each of `terms` with its gradient in progress from `grads`. Fails, before anything is encoded, for a gradient whose term's slot
/// is empty or says another place.
pub fn trained<'a, R, G>(
    terms: &SwigluTerms<'a, R>,
    grads: &'a mut SwigluGrads<G>,
) -> Result<SwigluTrained<'a, R, G>> {
    Ok(SwigluWeights {
        gate: trained_slot(terms.gate, &mut grads.gate)?,
        up: trained_slot(terms.up, &mut grads.up)?,
        down: trained_slot(terms.down, &mut grads.down)?,
    })
}

/// A SwiGLU's products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    /// The gate.
    Gate,
    /// The up projection.
    Up,
    /// The down projection.
    Down,
}

impl<M> SwigluWeights<M> {
    /// The product `which`'s.
    pub const fn of(&self, which: Projection) -> &M {
        match which {
            Projection::Gate => &self.gate,
            Projection::Up => &self.up,
            Projection::Down => &self.down,
        }
    }
}

/// What [`swiglu_back_with`] runs of each of a SwiGLU's products: made again with its term, as its forward made it, and its
/// backward with its term.
pub trait SwigluProducts<B: LinearGrad, T: TermBack<B>> {
    /// Encodes the product `which` of rows `x` again, with the term in `slot`, into `out`, and gives the base output a term that
    /// reads it read.
    fn again(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        which: Projection,
        slot: TermSlot<&T::Record>,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<Option<B::Buffer>>;

    /// Encodes the product `which`'s backward with the term in `slot`, as [`product_back_with`] does.
    fn back(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        which: Projection,
        slot: TrainedSlot<'_, T::Record, T::Grads>,
        rows: TermRows<'_, B>,
        asked: ProductGrads<'_, B>,
    ) -> Result<()>;
}

/// A layer's plain products, of matrices in format `Q`.
struct Plain<'a, B: Linear<Q>, Q: QuantFormat> {
    weights: &'a SwigluWeights<B::Matrix>,
    arithmetic: &'a SwigluWeights<WeightArithmetic>,
    dtype: DType,
    format: PhantomData<Q>,
}

impl<B, Q, T> SwigluProducts<B, T> for Plain<'_, B, Q>
where
    B: LinearBack<Q> + LinearGrad + AddGradient,
    Q: QuantFormat,
    T: TermBack<B>,
{
    fn again(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        which: Projection,
        slot: TermSlot<&T::Record>,
        x: &B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<Option<B::Buffer>> {
        let types = (self.dtype, *self.arithmetic.of(which));
        product_again_with::<B, Q, T>(backend, batch, types, self.weights.of(which), slot, x, out)
    }

    fn back(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        which: Projection,
        slot: TrainedSlot<'_, T::Record, T::Grads>,
        rows: TermRows<'_, B>,
        asked: ProductGrads<'_, B>,
    ) -> Result<()> {
        let (types, matrix) = (
            (self.dtype, *self.arithmetic.of(which)),
            self.weights.of(which),
        );
        product_back_with::<B, Q, T>(backend, batch, types, matrix, slot, rows, asked)
    }
}
/// Encodes a SwiGLU's backward with terms, `slots`, from its products' and its activation's: the gradient of the forward's `x` from
/// `dy` (`operands`), if `dx` is given, and the gradients of the terms that train. It makes the gate and up products and the
/// activation again; then runs the down product's backward, and, where `dx` or the gate's or the up's term needs them, the
/// activation's, the gate's and the up's. The up's share of `dx` is added to the gate's, and the whole is then added once. Either all
/// of it is encoded, or, if it fails, none.
pub fn swiglu_back_with<B, T, P>(
    backend: &B,
    batch: &mut B::Batch,
    params: &SwigluParams,
    products: &P,
    slots: SwigluTrained<'_, T::Record, T::Grads>,
    [x, dy]: [&B::Buffer; 2],
    dx: Option<Contribution<'_, B>>,
) -> Result<()>
where
    B: SwigluBack + AddGradient + CopyRows + LinearGrad,
    T: TermBack<B>,
    P: SwigluProducts<B, T>,
{
    let rows = params.count::<B>(x);
    params.rows(rows).check_bytes(x.byte_len())?;
    let gradients = |width| TensorDesc::new(DType::F32, [rows, width]);
    gradients(params.hidden).check_bytes(dy.byte_len())?;
    let mut shares = Shares::new(backend, dx, [rows, params.hidden])?;
    let SwigluWeights { gate, up, down } = slots;
    let inner_asked = shares.asked() || trains(&gate) || trains(&up);
    if !inner_asked && !trains(&down) {
        return Ok(());
    }
    let alloc = |desc: &TensorDesc| backend.alloc_unset(desc);
    let inner = params.inner(rows);
    let [mut gate_out, mut up_out, mut act] = [alloc(&inner)?, alloc(&inner)?, alloc(&inner)?];
    let inner = gradients(params.intermediate);
    let [mut dact, mut dgate, mut dup] = [alloc(&inner)?, alloc(&inner)?, alloc(&inner)?];
    batch.atomically(|batch| {
        let gate_base = products.again(
            backend,
            batch,
            Projection::Gate,
            record_slot(&gate),
            x,
            &mut gate_out,
        )?;
        let up_base = products.again(
            backend,
            batch,
            Projection::Up,
            record_slot(&up),
            x,
            &mut up_out,
        )?;
        backend.swiglu(batch, params, &gate_out, &up_out, &mut act)?;
        let down_base = match record_slot(&down) {
            Some(slot) if T::READS_BASE => {
                let mut out = alloc(&params.rows(rows))?;
                products.again(backend, batch, Projection::Down, Some(slot), &act, &mut out)?
            }
            _ => None,
        };
        let asked = ProductGrads::input(inner_asked.then(|| Contribution::written(&mut dact)));
        let base = down_base.as_ref();
        let rows_of = TermRows { x: &act, base, dy };
        products.back(backend, batch, Projection::Down, down, rows_of, asked)?;
        if !inner_asked {
            return Ok(());
        }
        let written = [
            Contribution::written(&mut dgate),
            Contribution::written(&mut dup),
        ];
        backend.swiglu_back(batch, params, [&gate_out, &up_out], &dact, written)?;
        let parts = [
            (Projection::Gate, gate, gate_base, &dgate),
            (Projection::Up, up, up_base, &dup),
        ];
        for (which, slot, base, dy) in parts {
            if !shares.asked() && !trains(&slot) {
                continue;
            }
            let rows_of = TermRows {
                x,
                base: base.as_ref(),
                dy,
            };
            let asked = ProductGrads::input(shares.share());
            products.back(backend, batch, which, slot, rows_of, asked)?;
        }
        shares.finish(backend, batch)
    })
}
