//! A release of a model: the model, held to the sizes it was released in.
//!
//! A family's crate names one by its sizes:
//!
//! ```ignore
//! /// Its sizes.
//! pub struct SmallSizes;
//!
//! impl Sizes for SmallSizes {
//!     type Model = Routed;
//!     const NAME: &'static str = "Made-Up-Small";
//!
//!     fn sizes(config: &Config) -> Vec<Size> {
//!         vec![Size::new("layers", config.layers, 2)]
//!     }
//! }
//!
//! /// Made-Up-Small.
//! pub type MadeUpSmall = Release<SmallSizes>;
//! ```

use std::{collections::BTreeMap, marker::PhantomData, path::Path, sync::Arc};

use rheon_chat::Fallback;
use rheon_core::{
    Backend, Error, ExpertArithmetic, ExpertCatalog, ExpertKey, ExpertStore, FromFiles, Listed,
    Result, TensorSource,
};
use rheon_devices::VisitDevices;
use rheon_experts_ssd::contiguous::{Manifest, Progress};
use rheon_predict::{Gate, Order};
use rheon_settings::{self as settings, Settings};
use rheon_tokens::Tokens;
use serde_json::Value;

use super::{
    ModelError,
    family::{
        Chosen, ConfigOf, ExpertParts, ExpertSource, Form, FromFolder, LoadDense, LoadRouted,
        Loaded, Loading, Migrate, Model, Opened, OptionsOf, Tensors, Told,
    },
    guesser::Routers,
    text::{HasText, HasTokenizer},
};
use crate::migrate::MigrateSettings;

/// The sizes of a release.
pub trait Sizes: 'static {
    /// The model it is a release of.
    type Model: Model;
    /// Its name.
    const NAME: &'static str;

    /// Each size that `config` has, and the release's.
    fn sizes(config: &ConfigOf<Self::Model>) -> Vec<Size>;
}

/// A size of a config, and a release's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    /// Its name, as `config.json` has it where it does.
    pub name: &'static str,
    /// The config's.
    pub config: usize,
    /// The release's.
    pub release: usize,
}

impl Size {
    /// The size `name`, `config` in a config and `release` in the release.
    pub const fn new(name: &'static str, config: usize, release: usize) -> Self {
        Self {
            name,
            config,
            release,
        }
    }
}

/// The release of the sizes `S`: its model in everything, also where a trait has a default, but that it refuses a folder of other sizes.
pub struct Release<S>(PhantomData<fn() -> S>);

impl<S: Sizes> Model for Release<S> {
    type Family = <S::Model as Model>::Family;
    type Kind = <S::Model as Model>::Kind;
    const NAME: &'static str = S::NAME;
    const OWN_EXPERTS: bool = S::Model::OWN_EXPERTS;
    const TABLES: bool = S::Model::TABLES;

    fn tagged(document: &Value) -> bool {
        S::Model::tagged(document)
    }

    fn fits(config: &ConfigOf<Self>) -> bool {
        S::Model::fits(config) && Self::check(config).is_ok()
    }

    /// The first size that differs is named.
    fn check(config: &ConfigOf<Self>) -> Result<()> {
        S::Model::check(config)?;
        let other = (S::sizes(config).into_iter()).find(|size| size.config != size.release);
        other.map_or(Ok(()), |size| {
            Err(Error::request(ModelError::Size {
                model: S::NAME,
                name: size.name,
                release: size.release,
                config: size.config,
            }))
        })
    }

    fn options(settings: &mut Settings) -> settings::Result<OptionsOf<Self>> {
        S::Model::options(settings)
    }

    fn migrating(config: &ConfigOf<Self>, options: &OptionsOf<Self>) -> OptionsOf<Self> {
        S::Model::migrating(config, options)
    }
}

impl<S: Sizes<Model: HasTokenizer>> HasTokenizer for Release<S> {
    fn tokenizer(dir: &Path) -> rheon_chat::Result<Tokens> {
        S::Model::tokenizer(dir)
    }

    fn ends(config: &ConfigOf<Self>) -> &[u32] {
        S::Model::ends(config)
    }
}

impl<S: Sizes<Model: HasText>> HasText for Release<S> {
    type Format = <S::Model as HasText>::Format;

    fn format(dir: &Path, ends: Fallback<'_>) -> rheon_chat::Result<Self::Format> {
        S::Model::format(dir, ends)
    }
}

impl<Q: FromFiles, S: Sizes<Model: Migrate<Q>>> Migrate<Q> for Release<S> {
    type Experts = <S::Model as Migrate<Q>>::Experts;

    fn every_expert<T: TensorSource>(
        tensors: &Opened<'_, T, Q>,
        config: ConfigOf<Self>,
        options: &OptionsOf<Self>,
    ) -> Result<ExpertCatalog<Self::Experts>> {
        S::Model::every_expert(tensors, config, options)
    }

    /// As its model does, of a folder of the release's sizes.
    fn migrate<T: Listed>(
        tensors: &Tensors<'_, T, impl Form<Quant = Q>>,
        options: &OptionsOf<Self>,
        settings: &MigrateSettings,
        dest: &Path,
        progress: Option<fn(Progress)>,
    ) -> Result<Manifest> {
        tensors.config::<Self>().map_err(Error::request)?;
        S::Model::migrate(tensors, options, settings, dest, progress)
    }

    /// As its model does, of a folder of the release's sizes.
    fn verify<T: Listed>(
        tensors: &Tensors<'_, T, impl Form<Quant = Q>>,
        options: &OptionsOf<Self>,
        settings: &MigrateSettings,
        dest: &Path,
    ) -> Result<Manifest> {
        tensors.config::<Self>().map_err(Error::request)?;
        S::Model::verify(tensors, options, settings, dest)
    }
}

impl<B: Backend, Q: FromFiles, S: Sizes<Model: LoadDense<B, Q>>> LoadDense<B, Q> for Release<S> {
    type Model = <S::Model as LoadDense<B, Q>>::Model;

    fn load<T: TensorSource>(
        backend: Arc<B>,
        tensors: &Opened<'_, T, Q>,
        config: ConfigOf<Self>,
        options: &OptionsOf<Self>,
        with: &mut Loading<'_>,
    ) -> Result<Loaded<B, Self::Model>> {
        S::Model::load(backend, tensors, config, options, with)
    }
}

impl<Q: FromFiles, S: Sizes<Model: ExpertSource<Q>>> ExpertSource<Q> for Release<S> {
    type Experts = <S::Model as ExpertSource<Q>>::Experts;
    type Prepared<'a, T: TensorSource + 'a> = <S::Model as ExpertSource<Q>>::Prepared<'a, T>;

    fn opened<'p, 'a, T: TensorSource + 'a>(
        prepared: &'p Self::Prepared<'a, T>,
    ) -> &'p Opened<'a, T, Q> {
        S::Model::opened(prepared)
    }

    fn catalog<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        source: &impl TensorSource,
    ) -> Result<ExpertCatalog<Self::Experts>> {
        S::Model::catalog(prepared, source)
    }

    fn runs<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>, key: ExpertKey) -> bool {
        S::Model::runs(prepared, key)
    }

    fn arithmetic<'p, 'a: 'p, T: TensorSource + 'a>(
        prepared: &'p Self::Prepared<'a, T>,
    ) -> &'p impl ExpertArithmetic<Self::Experts> {
        S::Model::arithmetic(prepared)
    }

    fn top<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> usize {
        S::Model::top(prepared)
    }
}

impl<Q: FromFiles, S: Sizes<Model: FromFolder<Q>>> FromFolder<Q> for Release<S> {
    fn prepare<'a, T: TensorSource + 'a>(
        tensors: Opened<'a, T, Q>,
        config: (ConfigOf<Self>, &Value),
        options: &OptionsOf<Self>,
    ) -> Result<Self::Prepared<'a, T>> {
        S::Model::prepare(tensors, config, options)
    }

    fn prepare_serving<'a, T: TensorSource + 'a>(
        tensors: Opened<'a, T, Q>,
        config: (ConfigOf<Self>, &Value),
        options: &OptionsOf<Self>,
    ) -> Result<Self::Prepared<'a, T>> {
        S::Model::prepare_serving(tensors, config, options)
    }

    fn shared<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> Value {
        S::Model::shared(prepared)
    }
}

impl<Q: FromFiles, S: Sizes<Model: Told<Q>>> Told<Q> for Release<S> {
    fn told<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        chosen: (&Chosen<ConfigOf<Self>>, &OptionsOf<Self>),
    ) -> Result<Value> {
        S::Model::told(prepared, chosen)
    }

    fn agrees<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        chosen: &Chosen<ConfigOf<Self>>,
        theirs: &Value,
    ) -> Result<()> {
        S::Model::agrees(prepared, chosen, theirs)
    }
}

impl<Q: FromFiles, S: Sizes<Model: Routers<Q>>> Routers<Q> for Release<S> {
    type Score = <S::Model as Routers<Q>>::Score;
    type Pick = <S::Model as Routers<Q>>::Pick;

    fn routers<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
    ) -> Result<BTreeMap<u16, Gate<Self::Score, Self::Pick>>> {
        S::Model::routers(prepared)
    }

    fn order<'a, T: TensorSource + 'a>(prepared: &Self::Prepared<'a, T>) -> Order {
        S::Model::order(prepared)
    }
}

impl<B: Backend, Q: FromFiles, S: Sizes<Model: LoadRouted<B, Q>>> LoadRouted<B, Q> for Release<S> {
    type Model<E: ExpertStore<B> + 'static> = <S::Model as LoadRouted<B, Q>>::Model<E>;

    fn devices<'a, T: TensorSource + 'a>(
        prepared: &Self::Prepared<'a, T>,
        visit: &mut impl VisitDevices,
    ) -> Result<()> {
        S::Model::devices(prepared, visit)
    }

    fn load<'a, T: TensorSource + 'a, E: ExpertStore<B> + 'static>(
        backend: Arc<B>,
        prepared: &Self::Prepared<'a, T>,
        parts: ExpertParts<Self::Experts, E>,
        with: &mut Loading<'_>,
    ) -> Result<Loaded<B, Self::Model<E>>> {
        S::Model::load(backend, prepared, parts, with)
    }
}
