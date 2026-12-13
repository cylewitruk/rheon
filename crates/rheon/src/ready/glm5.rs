//! GLM-5 as a family of the builder: the first target, its experts read from the model's files past the system's cache, alone or split
//! over two ranks, guessing tokens and experts ahead. The reference's tuning is built in ([`REFERENCE`]); each host adds its own paths
//! and room.
//!
//! The routing rank's experts are those its disks hold; every other, the extra layer's included, runs on the rank that serves.

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use rheon_arch_glm5::{Config, Coverage, Parts, Preset};
use rheon_core::{
    Backend, DType, Described, ExpertCatalog, ExpertKey, LayerNames, Layered, Profile, Result,
    TensorSource,
};
use rheon_experts::Stacks;
use rheon_experts_ssd::contiguous::{self, Manifest, Progress};
use rheon_layers::moe::{Best, Sigmoid};
use rheon_predict::Gate;
use rheon_quant_mlx::Affine;
use rheon_transport::Requests;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    family::{ExpertParts, Family, Folder, LoadRouted, Loaded, Migrate, Routed, tagged_as},
    parts::{self, failed},
    sections::{
        EngineSettings, GuessSettings, HostSettings, LinkSettings, LoadSettings, PlacementSettings,
        StoreSettings,
    },
};
pub use crate::migrate::MigrateSettings;

/// The reference's tuning, in TOML.
pub const REFERENCE: &str = include_str!("../../ready/glm5-flash.toml");

/// The model's experts.
pub type Experts = <Preset<Affine> as Parts>::Experts;
/// The model on backend `B` over store `S`.
pub type Model<B, S> = rheon_arch_glm5::Glm5<B, Preset<Affine>, S>;

/// GLM-5.
pub struct Glm5;

/// The settings, a section for each part.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Settings {
    /// The model.
    pub model: ModelSettings,
    /// The engine.
    pub engine: EngineSettings,
    /// The store of experts.
    pub store: StoreSettings,
    /// Guessed experts.
    pub guesses: GuessSettings,
    /// The link between the hosts.
    pub link: LinkSettings,
    /// Who runs which expert.
    pub placement: PlacementSettings,
    /// The host.
    pub host: HostSettings,
    /// A migration of the model's folder.
    pub migrate: MigrateSettings,
}

/// How a model's arithmetic rounds.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Rounding {
    /// rheon's own: as seldom as the model's code, or less.
    Native,
    /// As the engine that runs are replayed from.
    Replay,
}

/// How the model runs.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelSettings {
    /// How its arithmetic rounds.
    pub profile: Rounding,
    /// Whether its extra layer guesses the token after each step's last.
    pub drafts: bool,
}

impl Family for Glm5 {
    const NAME: &'static str = "glm5";
    type Settings = Settings;
    const PRESET: &'static str = REFERENCE;
    type Config = Config;
    type Kind = Routed;

    fn tagged(document: &Value) -> bool {
        tagged_as(document, &["glm5_next"], &["glm5_next_text"])
    }

    fn engine(settings: &Settings) -> &EngineSettings {
        &settings.engine
    }

    fn host(settings: &Settings) -> &HostSettings {
        &settings.host
    }
}

/// A folder of GLM-5, read once.
pub struct Prepared<'a, T> {
    folder: Folder<'a, T>,
    /// Its config as `config.json` has it, for comparing with the other rank's.
    read: Config,
    /// With the settings' rounding.
    config: Config,
    format: Affine,
    /// What both ranks must share, but `read`.
    shared: Value,
    /// `config.json` as it is.
    whole: Value,
    /// Whether the extra layer runs.
    drafts: bool,
}

/// The model's settings in `folder`, as `settings` say.
fn prepared<'a, T>(folder: &Folder<'a, T>, settings: &Settings) -> Result<Prepared<'a, T>> {
    let document = fs::read_to_string(folder.dir.join("config.json")).map_err(failed)?;
    let whole: Value = serde_json::from_str(&document).map_err(failed)?;
    let read: Config = serde_json::from_str(&document).map_err(failed)?;
    let config = read.clone().with_profile(match settings.model.profile {
        Rounding::Native => Profile::Native,
        Rounding::Replay => Profile::Replay,
    });
    let format: Affine = serde_json::from_value(whole["quantization"].clone()).map_err(failed)?;
    let model = serde_json::to_value(&settings.model).map_err(failed)?;
    let shared = serde_json::json!({"quantization": whole["quantization"], "model": model});
    Ok(Prepared {
        folder: Folder { ..*folder },
        read,
        config,
        format,
        shared,
        whole,
        drafts: settings.model.drafts,
    })
}

/// [`Glm5`] on a backend.
macro_rules! glm5_on {
    ($b:ty) => {
        impl LoadRouted<$b> for Glm5 {
            type Experts = Experts;
            type Model = Model<$b, Arc<parts::Store<$b, Experts>>>;
            type Prepared<'a, T: TensorSource + 'a> = Prepared<'a, T>;
            type Score = Sigmoid;
            type Pick = Best;

            fn store(settings: &Settings) -> &StoreSettings {
                &settings.store
            }

            fn load_settings(_: &Settings) -> LoadSettings {
                LoadSettings::default()
            }

            fn guesses(settings: &Settings) -> &GuessSettings {
                &settings.guesses
            }

            fn link(settings: &Settings) -> &LinkSettings {
                &settings.link
            }

            fn placement(settings: &Settings) -> &PlacementSettings {
                &settings.placement
            }

            fn prepare<'a, T: TensorSource + 'a>(
                folder: &Folder<'a, T>,
                settings: &Settings,
            ) -> Result<Prepared<'a, T>> {
                prepared(folder, settings)
            }

            fn whole<'p, 'a, T: TensorSource + 'a>(prepared: &'p Prepared<'a, T>) -> &'p Value {
                &prepared.whole
            }

            fn agrees<'a, T: TensorSource + 'a>(
                prepared: &Prepared<'a, T>,
                theirs: &Value,
            ) -> Result<()> {
                parts::agrees(theirs, &prepared.read)
            }

            fn shared<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T>) -> Value {
                prepared.shared.clone()
            }

            fn expert_names<'a, T: TensorSource + 'a>(
                prepared: &Prepared<'a, T>,
            ) -> Result<Vec<LayerNames>> {
                rheon_arch_glm5::expert_names::<Experts>(&prepared.config)
            }

            fn described<'a, T: TensorSource + 'a, L: Requests>(
                prepared: &Prepared<'a, T>,
                link: &L,
                names: &[LayerNames],
            ) -> Result<Described> {
                rheon_parallel_expert::described(
                    link,
                    &prepared.format,
                    prepared.folder.tensors,
                    names,
                )
            }

            fn catalog<'a, T: TensorSource + 'a>(
                prepared: &mut Prepared<'a, T>,
                described: Described,
            ) -> Result<Arc<ExpertCatalog<Experts>>> {
                let source = Layered(prepared.folder.tensors, described);
                let catalog = rheon_arch_glm5::catalog::<Experts>(
                    &prepared.config,
                    &prepared.format,
                    &source,
                );
                Ok(Arc::new(catalog?))
            }

            fn experts<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T>) -> (&'a Path, Stacks) {
                (prepared.folder.dir, Stacks::default())
            }

            fn tensors<'p, 'a, T: TensorSource + 'a>(
                prepared: &'p Prepared<'a, T>,
            ) -> &'p (impl TensorSource + 'a) {
                prepared.folder.tensors
            }

            /// The extra layer's only if it guesses.
            fn runs<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T>, key: ExpertKey) -> bool {
                usize::from(key.layer) < prepared.config.layers.len() || prepared.drafts
            }

            fn arithmetic<'p, 'a, T: TensorSource + 'a>(
                prepared: &'p Prepared<'a, T>,
            ) -> &'p impl rheon_core::ExpertArithmetic<Experts> {
                &prepared.config
            }

            fn top<'a, T: TensorSource + 'a>(prepared: &Prepared<'a, T>) -> usize {
                prepared.config.router.top
            }

            /// Its routers rank as the model's route does: a sigmoid of `f32` logits, then the best with the correction bias.
            fn routers<'a, T: TensorSource + 'a>(
                prepared: &Prepared<'a, T>,
            ) -> Result<BTreeMap<u16, Gate<Sigmoid, Best>>> {
                let routers = rheon_arch_glm5::routers(&prepared.config, prepared.folder.tensors)?;
                (routers.into_iter())
                    .map(|(layer, router)| {
                        let experts = router.bias.len();
                        let gate = Gate::<Sigmoid, Best>::new(
                            router.weight,
                            experts,
                            DType::F32,
                            router.bias,
                        )?;
                        Ok((layer, gate))
                    })
                    .collect()
            }

            /// With its extra layer if the settings say.
            fn load<'a, T: TensorSource + 'a>(
                backend: Arc<$b>,
                prepared: &Prepared<'a, T>,
                (catalog, store): ExpertParts<$b, Experts>,
            ) -> Result<Loaded<$b, Model<$b, Arc<parts::Store<$b, Experts>>>>> {
                let coverage = Coverage::default();
                let tensors = prepared.folder.tensors;
                let model = Model::load(
                    backend,
                    prepared.config.clone(),
                    &prepared.format,
                    tensors,
                    catalog,
                    store,
                    &coverage,
                )?;
                let model = if prepared.drafts {
                    model.with_drafts(&prepared.format, tensors, &coverage)?
                } else {
                    model
                };
                let (config, state) = (model.config().clone(), model.state()?);
                Ok(Loaded::new(model, config, state))
            }
        }
    };
}

#[cfg(feature = "cpu")]
glm5_on!(rheon_backend_cpu::Backend);
#[cfg(all(feature = "metal", target_os = "macos"))]
glm5_on!(rheon_backend_metal::Backend);

/// The catalog of every expert `folder` holds, as it reads them alone.
fn local_catalog<T: TensorSource>(
    folder: &Folder<'_, T>,
    prepared: &Prepared<'_, T>,
) -> Result<Arc<ExpertCatalog<Experts>>> {
    let catalog =
        rheon_arch_glm5::catalog::<Experts>(&prepared.config, &prepared.format, folder.tensors);
    Ok(Arc::new(catalog?))
}

/// Migrates `folder`'s model to `dest` as `settings.migrate` says: its experts laid out contiguously, and with `weights`, its other
/// weights and files too. `progress` hears where it is.
///
/// The catalog is built from this folder alone, so the folder must describe every expert, as a whole checkpoint does; a folder
/// holding only some, as a routing rank's may, would need the other rank's descriptions, which only come over the link.
pub fn migrate<T: TensorSource>(
    folder: &Folder<'_, T>,
    settings: &Settings,
    dest: &Path,
    progress: Option<fn(Progress)>,
) -> Result<Manifest> {
    let catalog = local_catalog(folder, &prepared(folder, settings)?)?;
    let stacks = Stacks::default();
    let writing = settings.migrate.writing(&catalog, &stacks, progress)?;
    contiguous::write(&catalog, folder.dir, &stacks, dest, &writing)
}

/// Reads everything of the contiguous copy at `dest` of `folder`'s experts, and the checkpoint's files, against its manifest.
pub fn verify_experts<T: TensorSource>(
    folder: &Folder<'_, T>,
    settings: &Settings,
    dest: &Path,
) -> Result<Manifest> {
    let catalog = local_catalog(folder, &prepared(folder, settings)?)?;
    (settings.migrate).verify(dest, &catalog, folder.dir, &Stacks::default())
}

impl Migrate for Glm5 {
    fn migrate<T: TensorSource>(
        folder: &Folder<'_, T>,
        settings: &Settings,
        dest: &Path,
        progress: Option<fn(Progress)>,
    ) -> Result<Manifest> {
        folder.read_by::<Self>()?;
        migrate(folder, settings, dest, progress)
    }

    fn verify<T: TensorSource>(
        folder: &Folder<'_, T>,
        settings: &Settings,
        dest: &Path,
    ) -> Result<Manifest> {
        folder.read_by::<Self>()?;
        verify_experts(folder, settings, dest)
    }
}

/// The experts of a model's folder, as an engine holds them: the backend, their catalog and their store, which records only if
/// `settings.store.record` names a file, saved there when this is dropped. For a program that drives the store alone, such as a replay
/// of a recording.
pub struct Stored<B: Backend> {
    /// The backend.
    pub backend: Arc<B>,
    /// The experts' catalog.
    pub catalog: Arc<ExpertCatalog<Experts>>,
    /// Their store.
    pub store: Arc<parts::Store<B, Experts>>,
    /// Experts each token uses.
    pub per_token: usize,
    /// Last, so that it saves what the rest let go of.
    _saved: Option<parts::Saved>,
}

/// Builds the experts of `folder`'s model on `backend` as the engines do, with `settings`.
pub fn stored<B: Backend, T: TensorSource>(
    backend: Arc<B>,
    folder: &Folder<'_, T>,
    settings: &Settings,
) -> Result<Stored<B>> {
    let prepared = prepared(folder, settings)?;
    let catalog = local_catalog(folder, &prepared)?;
    let disks = parts::disks(
        Arc::clone(&catalog),
        folder.dir,
        &Stacks::default(),
        &settings.store,
    )?;
    let store = parts::store(&backend, disks, &settings.store)?;
    let saved = parts::saved(&store, &settings.store);
    Ok(Stored {
        backend,
        catalog,
        store: Arc::new(store),
        per_token: prepared.config.router.top,
        _saved: saved,
    })
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rheon_core::Error;

    use super::*;

    #[test]
    fn the_reference_reads_with_a_hosts_room_and_nothing_left_over() {
        let with_room = || Glm5::layers().set("store.gib", 40.into()).unwrap();
        let read = Glm5::settings(with_room()).unwrap();
        assert!(read.unread.is_empty(), "{:?}", read.unread);
        assert_eq!(read.settings.guesses.ahead, [8, 6, 4, 2]);
        assert_eq!(read.settings.link.small_frames, Some([5, 9]));
        assert_eq!(read.settings.model.profile, Rounding::Native);
        // A host's room is its own: without it, nothing is read. A rounding that doesn't exist isn't either.
        assert!(Glm5::settings(Glm5::layers()).is_err());
        assert!(Glm5::settings(with_room().change("model.profile=fast").unwrap()).is_err());
        // Copies are paletted unless the source's matrices are kept.
        assert_eq!(read.settings.migrate.encoding.as_deref(), Some("paletted"));
        let kept = Glm5::settings(with_room().change("migrate.encoding=plain").unwrap()).unwrap();
        assert_eq!(kept.settings.migrate.encoding.as_deref(), Some("plain"));
        // The setting that `encoding` replaced is refused, naming it.
        let got = Glm5::settings(with_room().change("migrate.palette=false").unwrap());
        assert_matches!(&got, Err(Error::InvalidConfig(m)) if m.contains("migrate.encoding"));
        // GPU times are written only where a host says.
        assert_eq!(read.settings.host.gpu_times, None);
        let timed = Glm5::settings(with_room().set("host.gpu_times", "/a/file".into()).unwrap());
        assert_eq!(
            timed.unwrap().settings.host.gpu_times,
            Some("/a/file".into())
        );
    }
}

/// GLM-5's text files: its checkpoint's template and `tokenizer.json`.
#[cfg(feature = "chat")]
mod text_files {
    use std::path::Path;

    use rheon_arch_glm5::chat;
    use rheon_tokens::Tokens;

    use super::{
        super::text::{HasText, HasTokenizer, tokenizer_json},
        Glm5,
    };

    impl HasTokenizer for Glm5 {
        fn tokenizer(dir: &Path) -> rheon_chat::Result<Tokens> {
            tokenizer_json(dir)
        }
    }

    impl HasText for Glm5 {
        type Format = chat::Glm5;

        fn format(dir: &Path) -> rheon_chat::Result<chat::Glm5> {
            chat::format(dir)
        }
    }
}
