//! Exact mode for a decoder: each row's bytes its own, whatever the width of the call that makes them.

use rheon_core::{Architecture, Backend, Experts, capability::ExactOn};
use rheon_layers::{
    base::ExactTerm,
    moe::{ExactExperts, ExactRouted, ExactRoutes, MoeCombine},
    residual::ExactResidual,
};
use rheon_mixers::Mixer;

use crate::{Decoder, DraftJoin, DraftShortcut, Ends, Feed, Model, Routed, StateOf, TokenPart};

/// A model's evidence that its own choices give each row alone on `B`: its mixer, its feed, its token parts, its ends and its join, as
/// exact mode requires. The decoder's residuals, routed experts and terms are asked apart.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't claim that its choices give each row alone on `{B}`",
    label = "this doesn't implement `ExactModel<{B}>`"
)]
pub trait ExactModel<B: Backend>: Model {}

/// A decoder of routed experts is exact where its model claims it, its residuals and terms are, and its experts run, are routed and
/// are run from routes on the device each row alone.
impl<M, B, X, R, S, D, T, O> ExactOn<B> for Decoder<M, B, Routed<B, X, R, S, D>, T, O>
where
    M: ExactModel<B>,
    Self: Architecture<B>,
    B: ExactResidual<M::Shortcut> + ExactResidual<DraftShortcut<M, B>> + MoeCombine,
    X: Experts<By: ExactExperts<B, X>>,
    R: ExactRoutes<B>,
    D: ExactRouted<B, X, R>,
    T: ExactTerm<B>,
    M::Mixer: Mixer<B, M::Quant>,
    M::Feed: Feed<B, M::Quant>,
    M::Tokens: TokenPart<B, M::Quant, StateOf<M, B>>,
    M::Ends: Ends<B, M::Quant>,
    M::Join: DraftJoin<B, M::Quant>,
{
}
