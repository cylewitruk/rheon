//! A model composed in code ([`Engine::composed`](super::Engine::composed)), built alone from tensors of a folder or without one:
//!
//! ```ignore
//! let mut ready = rheon::Engine::composed(spec)
//!     .with_tensors(Tensors::of(&source).stored_as::<Dense>())
//!     .using_backend(backend)
//!     .build()?;
//! ```
//!
//! Its spec says what it is: no `config.json` describes it. A folder's, if it has one, says what it does of how its weights are
//! quantized, and nothing else is read of the folder. Every matrix that the spec loads is held against the format before a value is
//! read ([`Tensors::format`]), as the source holds it; tensors that it doesn't load are left alone. A reply ends at the spec's stops
//! alone.
//!
//! It has no experts to choose for, nor other ranks to route to:
//!
//! ```compile_fail,E0599
//! # use rheon::{Engine, decoder::spec::{Composed, Spec}, mixers::Attention};
//! # fn composed(spec: Spec<Composed<Attention>>) {
//! let builder = Engine::composed(spec).with_experts(|experts| experts.without_guesses());
//! # }
//! ```
//!
//! ```compile_fail,E0599
//! # use rheon::{Engine, decoder::spec::{Composed, Spec}, mixers::Attention, transport::inproc::Requester};
//! # fn composed(spec: Spec<Composed<Attention>>, link: Requester) {
//! let builder = Engine::composed(spec).routing_over(link, |ranks| ranks);
//! # }
//! ```
//!
//! And a family's model, which its folder's `config.json` describes, isn't built from tensors without one:
//!
//! ```compile_fail,E0277
//! # use rheon::{Dense, Engine, TensorFile, builder::Prepare, family::Tensors};
//! # use rheon::{layers::base::{BestTokens, ChooseTokens}, testing::{MadeUp, Ops}};
//! # fn folderless(backend: impl Prepare + Ops + BestTokens + ChooseTokens, file: &TensorFile) {
//! let ready = Engine::for_model::<MadeUp>()
//!     .with_tensors(Tensors::of(file).stored_as::<Dense>())
//!     .using_backend(backend)
//!     .build();
//! # }
//! ```

use std::{collections::BTreeSet, sync::Arc};

use rheon_core::{Error, Listed, QuantFormat, ReadBack, Result};
use rheon_decoder::{
    Decoder, Ends, Feed, NoDraft, NoExperts, NoTokens,
    spec::{self, Choices, Desc, Described, LoadEnds, LoadFeed, LoadMixer, LoadShortcut, Spec},
};
use rheon_layers::{
    base::{BestTokens, ChoosingOn, Linear},
    residual::{Residual, ResidualKind},
};
use rheon_mixers::Mixer;
use rheon_settings::Settings;

use super::{
    Alone, Build, EngineOn, ExpertChoices, NoText, Prepare, ReadyOn, Slot,
    family::{Form, Loaded, Reads, Tensors},
    parts,
    sections::ComposedSettings,
    tensors::Dir,
};

/// A model composed in code of choices `C`, its matrices stored in format `Q`, on backend `B`.
pub type ComposedModel<B, C, Q> = Decoder<Described<C, Q>, B>;

/// Its engine, alone.
pub type ComposedEngine<B, C, Q> = EngineOn<B, ComposedModel<B, C, Q>>;

/// Its engine, ready.
pub type ReadyComposed<B, C, Q> = ReadyOn<B, ComposedModel<B, C, Q>>;

impl<'a, B, C, T, F, D> Build<B, Spec<C>, Tensors<'a, T, F, D>, NoText, ExpertChoices> for Alone
where
    B: Prepare + BestTokens + ReadBack + Linear<F::Quant> + Residual<C::Shortcut>,
    C: Choices<Tokens = NoTokens, Join = NoDraft, Experts = NoExperts, Shortcut: ResidualKind>,
    T: Listed,
    F: Form,
    D: Dir,
    C::Mixer: Mixer<B, F::Quant>,
    C::Feed: Feed<B, F::Quant>,
    C::Ends: Ends<B, F::Quant>,
    Desc<C::Mixer>: LoadMixer<B, F::Quant, C::Mixer>,
    Desc<C::Feed>: LoadFeed<B, F::Quant, C::Feed>,
    Desc<C::Shortcut>: LoadShortcut<B, F::Quant, C::Shortcut>,
    Desc<C::Ends>: LoadEnds<B, F::Quant, C::Ends>,
    Slot: ChoosingOn<B>,
{
    type Ready = ReadyComposed<B, C, F::Quant>;

    /// Reads the engine's and the backend's settings; resolves the spec; makes the format of the tensors' files and the call, every
    /// matrix that the spec loads held against it; prepares the backend; loads the model; makes the engine, which ends a reply at the
    /// spec's stops. Fails for a folder of experts of their own, which it doesn't read.
    fn build(
        self,
        spec: Spec<C>,
        backend: B,
        tensors: Tensors<'a, T, F, D>,
        mut settings: Settings,
        NoText: NoText,
        _: ExpertChoices,
    ) -> Result<Self::Ready> {
        let settings = ComposedSettings::<B>::read(&mut settings)?;
        if tensors.experts.is_some() {
            return Err(Error::InvalidConfig(
                "a model composed in code reads no folder of experts of their own".into(),
            ));
        }

        let resolved = spec.resolve()?;
        let names = resolved.names();
        let format = tensors.format(&|tensor: &str| reads::<F::Quant>(&names, tensor))?;

        let (backend, hold) = backend.prepare(&settings.backend)?;
        let model = spec::build(resolved, Arc::clone(&backend), &format, tensors.source)?;
        let (config, state) = (Arc::clone(model.config()), model.state()?);
        let loaded = Loaded::new(model, config, state);

        // No folder's end tokens: the spec's alone.
        let engine = parts::engine_settings(&settings.engine, None)?;
        let on_device = settings.engine.choose_on_device;
        ReadyOn::new((backend, hold), loaded, (engine, on_device), ())
    }
}

/// What a spec that loads the matrices `names` reads `tensor` as: part of a matrix, if it is a part of one of them as format `Q` names
/// it; else nothing.
fn reads<Q: QuantFormat>(names: &BTreeSet<String>, tensor: &str) -> Reads {
    let loaded = Q::matrix_of(tensor).is_some_and(|matrix| names.contains(matrix));
    if loaded {
        Reads::Matrix
    } else {
        Reads::Nothing
    }
}
