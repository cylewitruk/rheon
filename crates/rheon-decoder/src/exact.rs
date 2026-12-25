//! Exact mode for a decoder: each row's bytes its own, whatever the width of the call that makes them, or how a prompt is cut.

use rheon_core::{Architecture, Backend, Experts, QuantFormat, TableRows, capability::ExactOn};
use rheon_layers::{
    base::ExactTerm,
    moe::{ExactExperts, ExactRouted, ExactRoutes, MoeCombine},
    residual::{ExactResidual, ResidualKind},
};
use rheon_mixers::TokenMixer;

use crate::{
    Decoder, DraftJoin, DraftShortcut, Ends, Feed, Model, Routed, TokenPart,
    spec::{Choices, Described, TokenPartOf},
};

/// A piece that gives each row alone on `B` with weights in `Q`: under fixed arithmetic and the same history, the rows it writes and
/// the states it updates don't depend on the rows beside it in a call, nor on how a prompt is cut into steps. Arithmetic chosen by a
/// step's shape, as a replay rounds by its rows, is outside the claim: a cut that changes it may change bytes.
///
/// One claim covers every role its type fills: a mixer or one of attention's pieces, a feed, a token part, ends or how they pick rows,
/// a join of a layer that guesses, or a decoder's experts. A piece claims it where tests show it, bounded by the backend's claims for
/// the ops it runs ([`ExactLinear`](rheon_layers::base::ExactLinear), …); a piece of one's own claims it in its own crate.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't claim that it gives each row alone on `{B}` with weights in `{Q}`",
    label = "this doesn't implement `ExactPiece<{B}, {Q}>`",
    note = "a piece claims it where tests show it; a model composed in code is exact only where each piece it chose does"
)]
pub trait ExactPiece<B: Backend, Q: QuantFormat>: 'static {}

/// A model's claim that its choices give each row alone on `B`: its mixer, its feed, its token parts, its ends and its join, as exact
/// mode requires. The decoder's residuals, experts and terms are asked apart ([`ExactOn`]).
///
/// A model composed in code has it where each piece it chose claims [`ExactPiece`]:
///
/// ```
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::{ExactModel, spec::{Composed, Described}};
/// use rheon_mixers::Attention;
///
/// fn exact<M: ExactModel<Backend>>() {}
/// exact::<Described<Composed<Attention>, Dense>>();
/// ```
///
/// A piece of one's own that claims nothing leaves it out:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::{ExactModel, spec::{Composed, Describe, Described}};
///
/// struct Mine;
///
/// impl Describe for Mine {
///     type Description = ();
/// }
///
/// fn exact<M: ExactModel<Backend>>() {}
/// exact::<Described<Composed<Mine>, Dense>>();
/// ```
///
/// As does one of two kinds of mixers:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::{ExactModel, spec::{Composed, Describe, Described}};
/// use rheon_mixers::{Attention, Either};
///
/// struct Mine;
///
/// impl Describe for Mine {
///     type Description = ();
/// }
///
/// fn exact<M: ExactModel<Backend>>() {}
/// exact::<Described<Composed<Either<Attention, Mine>>, Dense>>();
/// ```
///
/// How ends pick the rows that they score claims it apart from them, on the backend that the model runs on:
///
/// ```compile_fail,E0277
/// use rheon_backend_cpu::Backend;
/// use rheon_core::Dense;
/// use rheon_decoder::{Copied, ExactModel, Gated, Table, spec::{Composed, Described}};
/// use rheon_layers::residual::Plain;
/// use rheon_mixers::Attention;
///
/// struct Mine;
///
/// type Of<P> = Described<Composed<Attention, Gated, Plain, Table<P>>, Dense>;
///
/// fn exact<M: ExactModel<Backend>>() {}
/// exact::<Of<Copied>>();
/// exact::<Of<Mine>>();
/// ```
///
/// A model made by hand claims it itself, as its own arithmetic ([`Model::arithmetic`]) may round by a step's shape.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't claim that its choices give each row alone on `{B}`",
    label = "this doesn't implement `ExactModel<{B}>`"
)]
pub trait ExactModel<B: Backend>: Model {}

/// Each piece chosen claims it: the rows' arithmetic is its descriptions', whatever a step's shape.
impl<B, C, Q, H> ExactModel<B> for Described<C, Q, H>
where
    B: Backend,
    C: Choices<Shortcut: ResidualKind>,
    Q: QuantFormat,
    H: TableRows,
    C::TokenMixer: ExactPiece<B, Q>,
    C::Feed: ExactPiece<B, Q>,
    TokenPartOf<C, H>: ExactPiece<B, Q>,
    C::Ends: ExactPiece<B, Q> + Ends<B, Q, Picking: ExactPiece<B, Q>>,
    C::Join: ExactPiece<B, Q>,
{
}

/// Routed experts give each row alone where they run, are routed, and are run from routes on the device each row alone.
impl<B, Q, X, R, S, D> ExactPiece<B, Q> for Routed<B, X, R, S, D>
where
    B: MoeCombine,
    Q: QuantFormat,
    X: Experts<By: ExactExperts<B, X>>,
    R: ExactRoutes<B>,
    S: 'static,
    D: ExactRouted<B, X, R>,
{
}

/// A decoder, dense or of routed experts, is exact where its model claims it, its experts' part does, and its residuals and terms are.
impl<M, B, E, T, O> ExactOn<B> for Decoder<M, B, E, T, O>
where
    M: ExactModel<B>,
    Self: Architecture<B>,
    B: ExactResidual<M::Shortcut> + ExactResidual<DraftShortcut<M>>,
    E: ExactPiece<B, M::Quant>,
    T: ExactTerm<B>,
    M::TokenMixer: TokenMixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
}
