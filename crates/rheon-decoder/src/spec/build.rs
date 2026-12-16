//! A resolved spec made into a decoder: each part sharing its declaration's weights.

use std::{borrow::Cow, marker::PhantomData, sync::Arc};

use rheon_core::{Error, QuantFormat, Result, TensorSource};
use rheon_layers::{
    base::Linear,
    residual::{Residual, ResidualKind},
};
use rheon_mixers::Mixer;

use super::{
    Choices, Desc, LoadEnds, LoadFeed, LoadMixer, LoadShortcut, LoadedDeclaration, Resolved, load,
};
use crate::{
    Decoder, Ends, Feed, Layout, Loaded, Model, Never, NoDraft, NoExperts, NoTokens, Part, Work,
};

/// The model that a spec of choices `C` describes, its weights stored in format `Q`. Its settings are the resolved spec, shared with
/// whoever runs it, whose layout each step borrows.
pub struct Described<C, Q>(PhantomData<fn() -> (C, Q)>);

impl<C, Q> Model for Described<C, Q>
where
    C: Choices<Shortcut: ResidualKind>,
    Q: QuantFormat,
{
    type Config = Arc<Resolved<C>>;
    type Quant = Q;
    type Mixer = C::Mixer;
    type Feed = C::Feed;
    type Tokens = C::Tokens;
    type Shortcut = C::Shortcut;
    type Ends = C::Ends;
    type Join = C::Join;

    fn layout(config: &Arc<Resolved<C>>) -> Result<Layout> {
        Ok(config.layout().clone())
    }

    fn layout_ref(config: &Arc<Resolved<C>>) -> Result<Cow<'_, Layout>> {
        Ok(Cow::Borrowed(config.layout()))
    }

    fn ends(config: &Arc<Resolved<C>>) -> &[u32] {
        config.stops()
    }

    fn declared(config: &Arc<Resolved<C>>) -> &[u32] {
        config.declared()
    }
}

/// The decoder that `resolved` describes, on `backend`, its weights read from `source` in `format`: each declaration loaded once,
/// and every part that runs it sharing its weights and those of its entry into the streams. The decoder's settings are `resolved`,
/// held once by `Arc`.
///
/// It builds a model without routed experts, parts of tokens or a layer that guesses; one with them is refused when the program
/// is built:
///
/// ```compile_fail,E0271
/// use std::sync::Arc;
///
/// use rheon_backend_cpu::Backend;
/// use rheon_core::{Dense, Result, TensorSource};
/// use rheon_decoder::{
///     Gated, NoDraft, NoTokens, Table,
///     spec::{Composed, Describe, Resolved, build},
/// };
/// use rheon_layers::residual::Plain;
/// use rheon_mixers::Attention;
///
/// /// Routed experts of the caller's own.
/// struct Mine;
///
/// impl Describe for Mine {
///     type Description = ();
/// }
///
/// type Routed = Composed<Attention, Gated, Plain, Table, NoTokens, NoDraft, Mine>;
///
/// fn built(resolved: Resolved<Routed>, source: &impl TensorSource) -> Result<()> {
///     build(resolved, Arc::new(Backend::new()), &Dense, source).map(drop)
/// }
/// ```
pub fn build<C, B, Q, T>(
    resolved: Resolved<C>,
    backend: Arc<B>,
    format: &Q,
    source: &T,
) -> Result<Decoder<Described<C, Q>, B>>
where
    C: Choices<Tokens = NoTokens, Join = NoDraft, Experts = NoExperts, Shortcut: ResidualKind>,
    B: Linear<Q> + Residual<C::Shortcut>,
    Q: QuantFormat,
    T: TensorSource,
    C::Mixer: Mixer<B, Q>,
    C::Feed: Feed<B, Q>,
    C::Ends: Ends<B, Q>,
    Desc<C::Mixer>: LoadMixer<B, Q, C::Mixer>,
    Desc<C::Feed>: LoadFeed<B, Q, C::Feed>,
    Desc<C::Shortcut>: LoadShortcut<B, Q, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, Q, C::Ends>,
{
    let spec = load(&resolved, &*backend, format, source)?;

    // Each declaration's weights once, and the entry's, for every part that runs it to share.
    let declarations: Vec<Work<_, _, Never>> = (spec.declarations.into_iter())
        .map(|declaration| match declaration {
            LoadedDeclaration::Mixer(params, weights, entry) => {
                Work::Mixer((params, Arc::new(weights), Arc::new(entry)))
            }
            LoadedDeclaration::Feed(params, weights, entry) => {
                Work::Feed((params, Arc::new(weights), Arc::new(entry)))
            }
        })
        .collect();

    let runs = resolved.layout().iter().zip(resolved.declared());
    let mut parts = Vec::with_capacity(resolved.layout().len());
    for (at, (work, &declared)) in runs.enumerate() {
        let part = match (work, &declarations[declared as usize]) {
            (Work::Mixer(uses), Work::Mixer((params, weights, entry))) => Part {
                work: Work::Mixer((uses.clone(), params.clone(), Arc::clone(weights))),
                shortcut: Some(Arc::clone(entry)),
            },
            (Work::Feed(()), Work::Feed((params, weights, entry))) => Part {
                work: Work::Feed((params.clone(), Arc::clone(weights))),
                shortcut: Some(Arc::clone(entry)),
            },
            _ => {
                return Err(Error::InvalidConfig(format!(
                    "part {at} of another kind than declaration {declared}"
                )));
            }
        };
        parts.push(part);
    }

    let loaded = Loaded {
        states: spec.states,
        parts,
        shortcut: spec.shortcut,
        last: spec.last,
        ends: spec.ends,
        draft: None,
    };
    Decoder::new(backend, Arc::new(resolved), loaded)
}
