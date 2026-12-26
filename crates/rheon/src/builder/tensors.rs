//! A model's tensors, as its folders store them and as its family reads them.
//!
//! The caller opens them and gives them away ([`Tensors`]), of a folder or without one ([`Tensors::of`]), and says what format they are stored
//! in ([`Tensors::stored_as`]). The builder makes that format from the folders' files, finds under which of its names each folder keeps
//! the family's tensors ([`Names`]), and holds every matrix against the format before it reads a value ([`Opened`]; for a model
//! composed in code, [`Tensors::format`]). [`find_form`] tells which of a list of formats a folder is in.
//!
//! Tensors that don't say aren't taken:
//!
//! ```compile_fail,E0277
//! # use rheon::{Engine, family::Tensors, safetensors::Checkpoint, testing::MadeUp};
//! # fn unsaid(tensors: Tensors<Checkpoint<Vec<u8>>>) {
//! let builder = Engine::for_model::<MadeUp>().with_tensors(tensors);
//! # }
//! ```

use std::{
    borrow::Cow,
    collections::BTreeMap,
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
};

use rheon_core::{Error, Files, FromFiles, LayerNames, Listed, QuantFormat, Result, TensorSource};
use rheon_experts::{Home, Stacked, Stacks, Ways};
use rheon_sample::{Fallback, settings};
use serde_json::Value;

use super::{
    ModelError,
    family::{ConfigOf, Family as _, Model, OptionsOf},
    parts::Ending,
};

/// Failures selecting or validating the storage format of model tensors.
#[derive(Debug, thiserror::Error)]
pub enum FormatError {
    /// The operation needs a folder.
    #[error("these tensors have no folder to read")]
    Folder,
    /// The format rejected the supplied metadata or weights.
    #[error("{path:?}: {source}")]
    Invalid {
        /// Folder, if any.
        path: Option<PathBuf>,
        /// Format error.
        source: Error,
    },
    /// A matrix has the wrong format.
    #[error("{path:?}: {stored}, which isn't {expected}")]
    Matrix {
        /// Folder, if any.
        path: Option<PathBuf>,
        /// Matrix name.
        name: String,
        /// Storage description.
        stored: String,
        /// Requested format.
        expected: &'static str,
    },
    /// No matrix uses the declared quantization.
    #[error(
        "{path:?}: config.json has a {section}, but {name} isn't quantized, nor any other matrix"
    )]
    Quantization {
        /// Folder, if any.
        path: Option<PathBuf>,
        /// Matrix name.
        name: String,
        /// Configuration section.
        section: String,
    },
    /// No embedding matches the model.
    #[error("{path:?} has no embedding of {model}: {sought:?}")]
    Embedding {
        /// Folder, if any.
        path: Option<PathBuf>,
        /// Model name.
        model: &'static str,
        /// Candidate tensor names.
        sought: Vec<String>,
    },
    /// The caller named an unavailable format.
    #[error("a form {name:?} isn't built in for {model}: `--stored-as` takes {available}")]
    Unknown {
        /// Requested format.
        name: String,
        /// Model name.
        model: &'static str,
        /// Built-in formats.
        available: String,
    },
    /// No built-in format matches the matrices.
    #[error(
        "{path:?}: {stored}, and the model's matrices together in no form built in for {model}: {available}"
    )]
    Incompatible {
        /// Folder, if any.
        path: Option<PathBuf>,
        /// Matrix name.
        name: String,
        /// Storage description.
        stored: String,
        /// Model name.
        model: &'static str,
        /// Built-in formats.
        available: String,
    },
    /// Storage cannot be inferred without an expert.
    #[error(
        "{path:?} holds no routed expert, which doesn't tell how they are stored: `--stored-as` says it, one of {available}"
    )]
    NoExpert {
        /// Expert folder.
        path: PathBuf,
        /// Built-in formats.
        available: String,
    },
}

/// A model's tensors, which the caller has opened: mapping them is a promise that they don't change, which only the caller can
/// make. With `F`, the form they are stored in, once it is said; and `D`, their folder, or [`NoFolder`].
///
/// They own what was opened, `T`: it goes once the engine is built, unless that reads experts from it ([`Given`](super::store::Given)). A clone
/// shares it, for another engine or a worker. It may be borrowed instead, if no store holds it (`Given` does), and then has to outlive
/// an engine with routed experts, whose type names `T`:
///
/// ```no_run
/// # use std::path::Path;
/// # use rheon::{family::Tensors, safetensors::Checkpoint};
/// # fn main() -> Result<(), rheon::safetensors::Error> {
/// # let dir = Path::new("model");
/// let tensors = Tensors::new(dir, Checkpoint::read(dir)?);
/// let shared = tensors.clone();
///
/// let checkpoint = Checkpoint::read(dir)?;
/// let lent = Tensors::new(dir, &checkpoint);
/// # Ok(())
/// # }
/// ```
pub struct Tensors<T, F = Unsaid, D = PathBuf> {
    /// The model's folder, with `config.json` and the checkpoint's files.
    pub dir: D,
    /// Its tensors, as stored. One rank's of several may lack experts that another has.
    pub source: Arc<T>,
    /// A folder of the routed experts, read in place of the checkpoint's, and its tensors, for a model that reads one.
    pub experts: Option<(PathBuf, Arc<T>)>,
    /// The form they are stored in.
    pub form: F,
}

impl<T, F: Clone, D: Clone> Clone for Tensors<T, F, D> {
    fn clone(&self) -> Self {
        Self {
            dir: self.dir.clone(),
            source: Arc::clone(&self.source),
            experts: self.experts.clone(),
            form: self.form.clone(),
        }
    }
}

/// No folder: tensors given alone ([`Tensors::of`]).
#[derive(Clone, Copy, Debug)]
pub struct NoFolder;

/// Where tensors are kept: in a folder, `PathBuf`, or in none, [`NoFolder`].
pub trait Dir {
    /// The folder, if they have one.
    fn folder(&self) -> Option<&Path>;
}

impl Dir for PathBuf {
    fn folder(&self) -> Option<&Path> {
        Some(self)
    }
}

impl Dir for NoFolder {
    fn folder(&self) -> Option<&Path> {
        None
    }
}

/// The form that tensors are stored in, not said yet.
#[derive(Clone, Copy, Debug)]
pub struct Unsaid;

/// Tensors stored in format `Q`, and what the call says of it, if anything.
#[derive(Clone, Copy, Debug)]
pub struct StoredAs<Q>(Option<Q>);

/// The form that tensors are said to be stored in.
#[diagnostic::on_unimplemented(
    message = "these tensors don't say what format they are stored in",
    label = "`{Self}` names no format",
    note = "`Tensors::stored_as::<Q>()` says it: `Q` is `Dense` for unquantized weights, or a quantization's type; `stored_with` also gives its numbers"
)]
pub trait Form {
    /// The format.
    type Quant: FromFiles;

    /// What the call says of it.
    fn said(&self) -> Option<&Self::Quant>;
}

impl<Q: FromFiles> Form for StoredAs<Q> {
    type Quant = Q;

    fn said(&self) -> Option<&Q> {
        self.0.as_ref()
    }
}

impl<T> Tensors<T> {
    /// Those of the folder `dir`, `source`, its experts among them.
    pub fn new(dir: impl Into<PathBuf>, source: T) -> Self {
        Self {
            dir: dir.into(),
            source: Arc::new(source),
            experts: None,
            form: Unsaid,
        }
    }
}

impl<T> Tensors<T, Unsaid, NoFolder> {
    /// `source` alone, without a folder, for a model composed in code: one in memory, or the files of a folder that it doesn't read.
    pub fn of(source: T) -> Self {
        Self {
            dir: NoFolder,
            source: Arc::new(source),
            experts: None,
            form: Unsaid,
        }
    }
}

impl<T, D> Tensors<T, Unsaid, D> {
    /// They are stored in format `Q`, whose numbers, if it has any, the files say.
    pub fn stored_as<Q: FromFiles>(self) -> Tensors<T, StoredAs<Q>, D> {
        self.formed(StoredAs(None))
    }

    /// They are stored in the format of `numbers`, which the files must not say otherwise.
    pub fn stored_with<Q: FromFiles>(self, numbers: Q) -> Tensors<T, StoredAs<Q>, D> {
        self.formed(StoredAs(Some(numbers)))
    }

    fn formed<F>(self, form: F) -> Tensors<T, F, D> {
        Tensors {
            dir: self.dir,
            source: self.source,
            experts: self.experts,
            form,
        }
    }
}

impl<T, F, D> Tensors<T, F, D> {
    /// With the routed experts read from a folder of their own, `dir`, whose tensors are `source`.
    #[must_use]
    pub fn experts_from(self, dir: impl Into<PathBuf>, source: T) -> Self {
        Self {
            experts: Some((dir.into(), Arc::new(source))),
            ..self
        }
    }
}

impl<T: Listed, F: Form, D: Dir> Tensors<T, F, D> {
    /// The format they are stored in, as their files and the call say, every matrix that `read_as` reads as one held against it: it
    /// holds the matrix, which is stored as its files and the call say, and if their folder's `config.json` describes a quantization,
    /// some matrix is quantized. Fails naming the matrix. Reads descriptors alone.
    pub fn format(&self, read_as: &impl Fn(&str) -> Reads) -> Result<F::Quant> {
        let dir = self.dir.folder();
        let config = dir
            .map(|dir| settings(dir, "config.json"))
            .transpose()
            .map_err(Error::request)?;
        let folder = Folder {
            dir,
            config: config.flatten().unwrap_or_default(),
            source: &*self.source,
            view: &*self.source,
            read_as,
        };
        folder.format(self.form.said(), |reads| reads == Reads::Matrix, true)
    }
}

impl<T, F> Tensors<T, F> {
    /// Fails for a folder of experts given to model `M`, if it reads none.
    pub fn read_by<M: Model>(&self) -> Result<()> {
        if self.experts.is_some() && !M::OWN_EXPERTS {
            return Err(Error::request(ModelError::ExpertFolder(M::NAME)));
        }
        Ok(())
    }

    /// The folder's `config.json`, as model `M`'s family reads it and as it is. Fails unless `M` is of the sizes it says.
    pub fn config<M: Model>(&self) -> Result<(ConfigOf<M>, Value), ModelError> {
        let whole = settings(&self.dir, "config.json")?.ok_or_else(|| self.no_config())?;
        let config = self.parse_config::<M>(&whole)?;
        M::check(&config).map_err(|source| ModelError::Validation {
            model: M::NAME,
            source,
        })?;
        Ok((config, whole))
    }

    /// The config of model `M` that `source` selects and the one that runs, as `options` change it, with the folder's `config.json`, if
    /// it has one: before any tensor is opened. Fails if the folder's `config.json` isn't JSON, if it isn't what [`ConfigSource::Given`]
    /// gives, or if the config that runs doesn't hold together ([`Family::validate`](super::family::Family::validate)) or isn't of the sizes `M` is released in.
    pub fn chosen<M: Model>(
        &self,
        source: ConfigSource<ConfigOf<M>>,
        options: &OptionsOf<M>,
    ) -> Result<Chosen<ConfigOf<M>>, ModelError> {
        let document = settings(&self.dir, "config.json")?;
        let (selected, file) = match (source, &document) {
            (ConfigSource::Read, Some(whole)) => (self.parse_config::<M>(whole)?, true),
            (ConfigSource::Read, None) => return Err(self.no_config()),
            (ConfigSource::Given(given), Some(whole)) => {
                let read = self
                    .parse_config::<M>(whole)
                    .map_err(|source| ModelError::Given(Box::new(source)))?;
                if read != given {
                    return Err(ModelError::Conflict(self.dir.clone()));
                }
                (given, true)
            }
            (ConfigSource::Given(given), None) | (ConfigSource::Overridden(given), _) => {
                (given, false)
            }
        };

        let running = M::Family::running(selected.clone(), options);
        M::Family::validate(&running).map_err(|source| ModelError::Validation {
            model: M::NAME,
            source,
        })?;
        M::check(&running).map_err(|source| ModelError::Validation {
            model: M::NAME,
            source,
        })?;
        Ok(Chosen {
            selected,
            running,
            document: document.unwrap_or_default(),
            file,
        })
    }

    /// Parses a family configuration without dropping its file and parser.
    fn parse_config<M: Model>(&self, document: &Value) -> Result<ConfigOf<M>, ModelError> {
        M::Family::config(document).map_err(|source| ModelError::Family {
            path: self.dir.join("config.json"),
            family: M::Family::NAME,
            source,
        })
    }

    /// The folder has no configuration document.
    fn no_config(&self) -> ModelError {
        ModelError::Missing(self.dir.clone())
    }
}

/// Where a family's model takes its config from.
#[derive(Clone, Debug)]
pub enum ConfigSource<C> {
    /// Its folder's `config.json`.
    Read,
    /// This, which its folder's `config.json`, if it has one, must read as.
    Given(C),
    /// This, whatever its folder's `config.json` says.
    Overridden(C),
}

/// A family's model's config, as chosen for a run ([`Tensors::chosen`]).
#[derive(Clone, Debug)]
pub struct Chosen<C> {
    /// The config selected, before options: read, or given in code.
    pub selected: C,
    /// The config that runs: the selected one, as the options change it.
    pub running: C,
    /// The folder's `config.json`, or null without one: what says how its weights are quantized.
    pub document: Value,
    /// Whether the selected config is the file's: read, or given as it reads.
    pub file: bool,
}

impl<C> Chosen<C> {
    /// What a reply's end tokens are where `generation_config.json` names none: the file's, of a config that is; else `given`, the
    /// model's own.
    pub const fn fallback<'e>(&self, given: &'e [u32]) -> Fallback<'e> {
        if self.file {
            Fallback::ConfigJson
        } else {
            Fallback::Given(given)
        }
    }

    /// Where an engine of a model of the folder `dir` reads its end tokens.
    pub const fn ending<'d>(&self, dir: &'d Path) -> Ending<'d> {
        if self.file {
            Ending::Files(dir)
        } else {
            Ending::Given(dir)
        }
    }
}

/// What a family reads a tensor as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reads {
    /// Part of a matrix in the checkpoint's format; or of none, such as a norm.
    Matrix,
    /// Part of a routed expert's matrix.
    Expert,
    /// Part of a table, which the family reads in a form of its own.
    Table,
    /// Nothing: the model never loads it.
    Nothing,
}

/// The names that a folder may keep a family's tensors under.
#[derive(Clone, Debug)]
pub struct Names {
    /// Where the family's own names are, if it has but one such place; else they are where the model's folder keeps them.
    pub own: Option<Home>,
    /// Where a folder may keep them, one at least.
    pub homes: Vec<Home>,
    /// The embedding's matrix, after a home's prefix: it tells where a folder keeps the model.
    pub embedding: &'static str,
    /// How a folder may stack the routed experts, beside each expert's tensors on their own.
    pub stacks: Vec<Stacks>,
}

impl Names {
    /// One place, `home`, where its embedding is called `embedding`, and no stacks.
    pub fn only(home: Home, embedding: &'static str) -> Self {
        Self {
            own: Some(home),
            homes: vec![home],
            embedding,
            stacks: Vec::new(),
        }
    }

    /// The name that `name`, as a folder stores it, has in its home, the one of the longest prefix that it begins with; none if it is in
    /// none.
    fn inside<'n>(&self, name: &'n str) -> Option<&'n str> {
        let rests = self
            .homes
            .iter()
            .filter_map(|home| name.strip_prefix(home.prefix));
        rests.min_by_key(|rest| rest.len())
    }

    /// Whether the tensor `name`, as a folder stores it, is of a text model with the layers `layers.{l}` of `layers`, and the tensors that
    /// begin with each of `others` beside them, all in its home.
    pub fn of_text(&self, name: &str, layers: Range<usize>, others: &[&str]) -> bool {
        self.inside(name).is_some_and(|rest| {
            let Some((first, rest)) = rest.split_once('.') else {
                return false;
            };
            let layer = || rest.split('.').next()?.parse::<usize>().ok();
            others.contains(&first)
                || (first == "layers" && layer().is_some_and(|layer| layers.contains(&layer)))
        })
    }

    /// Whether the tensor `name`, as a folder stores it, is a part of a head in any of its homes.
    pub fn of_head(&self, name: &str) -> bool {
        let part = |home: &Home| Some(name.strip_prefix(home.head)?.starts_with('.'));
        self.homes.iter().any(|home| part(home) == Some(true))
    }

    /// Every way in which a folder may keep the routed experts, named as in the home `own`.
    fn ways(&self, own: Home) -> Ways {
        Ways::new(own, &self.homes, self.stacks.clone())
    }
}

/// A model's folders opened: each one's tensors by the family's own names, and the format they are stored in, every matrix of them held
/// against it. Or tensors without a folder, of a model composed in code, by the names its spec gives them.
pub struct Opened<T, Q> {
    /// The model's folder, if it has one.
    pub dir: Option<PathBuf>,
    /// Where the family's own names are: none of a model composed in code, whose spec names its tensors in full.
    pub home: Home,
    /// The model folder's tensors.
    pub tensors: Stacked<Arc<T>>,
    /// How their matrices are stored.
    pub format: Q,
    /// The routed experts, of the model's folder or of one of their own.
    pub experts: OpenedExperts<T, Q>,
}

/// The folder that routed experts are read from, as [`Opened`] has the model's.
pub struct OpenedExperts<T, Q> {
    /// The folder, if they have one.
    pub dir: Option<PathBuf>,
    /// Its tensors.
    pub tensors: Stacked<Arc<T>>,
    /// The experts that the model loads, by layer, as the family names them.
    pub names: Vec<LayerNames>,
    /// Every way in which this folder, or another of the same experts, may keep them.
    pub ways: Ways,
    /// How their matrices are stored.
    pub format: Q,
    /// What the folder's config and the call say of any expert, those that it lacks too: not what its files' metadata does, which a copy of
    /// some experts has of those alone.
    pub said: Q,
}

impl<T: Listed, Q: FromFiles> Opened<T, Q> {
    /// `tensors`, of model `M` of `config`, the config that runs, as `options` say, whose folder's `config.json` is `whole` (null without
    /// one); its experts among them if `routed`. Fails, naming the matrix, if one that the model reads lacks a part, or isn't stored as the format holds it, or as the
    /// files or the call say; and if a config describes a quantization that none of its folder's matrices is in. Reads descriptors alone.
    pub fn of<M: Model>(
        tensors: &Tensors<T, impl Form<Quant = Q>>,
        (config, whole): (&ConfigOf<M>, &Value),
        options: &OptionsOf<M>,
        routed: bool,
    ) -> Result<Self> {
        let (names, said) = (M::Family::names(), tensors.form.said());
        let read_as = M::Family::reads(config, options);
        let apart = tensors.experts.is_some();
        let model = Folder {
            config: whole.clone(),
            ..Folder::of(&tensors.dir, &*tensors.source, &names, &read_as)
        };
        let reads = |reads| reads == Reads::Matrix || (reads == Reads::Expert && !apart);
        let format = model.format::<Q>(said, reads, !routed)?;
        // The experts as named in a home.
        let in_home = |own: Home| {
            let experts = routed.then(|| M::Family::experts(config, options, own));
            Ok::<_, Error>((names.ways(own), experts.transpose()?.unwrap_or_default()))
        };
        let embedded = model.home::<Q>(&names);
        let mut own = names.own.or(embedded).unwrap_or(names.homes[0]);
        let (mut ways, mut experts) = in_home(own)?;
        let mut kept = model.kept(&ways, &experts, &format);
        // A folder without the embedding, as a serving rank's may be, keeps the model where it has its experts, if their names tell.
        let by_experts = (kept.as_ref().map(|kept| kept.home().unwrap_or(own)))
            .filter(|home| (tensors.source.names()).any(|name| name.starts_with(home.prefix)));
        let home = embedded.or(by_experts).or(names.own);
        let home = home.ok_or_else(|| model.no_home::<M>(&names))?;
        if names.own.is_none() && own != home {
            own = home;
            (ways, experts) = in_home(own)?;
            kept = model.kept(&ways, &experts, &format);
        }
        let mut experts = OpenedExperts {
            dir: Some(tensors.dir.clone()),
            tensors: Stacked {
                source: Arc::clone(&tensors.source),
                stacks: kept.unwrap_or_else(|| ways.each_in(home)),
            },
            names: experts,
            format: format.clone(),
            said: model.said(said)?,
            ways: ways.clone(),
        };
        if let Some((dir, source)) = &tensors.experts {
            let folder = Folder {
                config: settings(dir, "config.json")
                    .map_err(Error::request)?
                    .unwrap_or_default(),
                ..Folder::of(dir, &**source, &names, &read_as)
            };
            let format = folder.format::<Q>(said, |reads| reads == Reads::Expert, false)?;
            let kept = folder.kept(&ways, &experts.names, &format);
            experts = OpenedExperts {
                dir: Some(dir.clone()),
                tensors: Stacked {
                    source: Arc::clone(source),
                    stacks: kept.unwrap_or_else(|| ways.each_in(home)),
                },
                format,
                said: folder.said(said)?,
                ..experts
            };
        }
        Ok(Self {
            dir: Some(tensors.dir.clone()),
            home: own,
            tensors: Stacked {
                source: Arc::clone(&tensors.source),
                stacks: ways.each_in(home),
            },
            format,
            experts,
        })
    }

    /// `tensors`, of a model composed in code that reads each as `read_as` says, a folder's `config.json`, if they have one, read for
    /// what it says of quantization alone; its routed experts' matrices, by layer, as `experts` names them of the format and of the
    /// tensors, beside what else it gives. Fails as [`of`](Self::of) does. Reads descriptors alone.
    pub fn described<E>(
        tensors: &Tensors<T, impl Form<Quant = Q>, impl Dir>,
        read_as: &impl Fn(&str) -> Reads,
        experts: impl FnOnce(&Q, &Stacked<Arc<T>>) -> Result<(Vec<LayerNames>, E)>,
    ) -> Result<(Self, E)> {
        let dir = tensors.dir.folder();
        let config = dir
            .map(|dir| settings(dir, "config.json"))
            .transpose()
            .map_err(Error::request)?;
        let ways = Ways::default();
        let folder = Folder {
            dir,
            config: config.flatten().unwrap_or_default(),
            source: &*tensors.source,
            view: Stacked {
                source: &*tensors.source,
                stacks: ways.each(),
            },
            read_as,
        };
        let said = tensors.form.said();
        let reads = |reads| reads == Reads::Matrix || reads == Reads::Expert;
        let format = folder.format::<Q>(said, reads, false)?;

        // Named in full, as the spec names them.
        let view = Stacked {
            source: Arc::clone(&tensors.source),
            stacks: Stacks::default(),
        };
        let (names, given) = experts(&format, &view)?;
        let kept = folder.kept(&ways, &names, &format);
        let experts = OpenedExperts {
            dir: dir.map(Path::to_owned),
            tensors: Stacked {
                source: Arc::clone(&tensors.source),
                stacks: kept.unwrap_or_default(),
            },
            names,
            ways,
            format: format.clone(),
            said: folder.said(said)?,
        };
        let opened = Self {
            dir: dir.map(Path::to_owned),
            home: Home::new("", ""),
            tensors: view,
            format,
            experts,
        };
        Ok((opened, given))
    }
}

impl<T, Q> Opened<T, Q> {
    /// The model's folder. Fails for tensors without one.
    pub fn folder(&self) -> Result<&Path> {
        self.dir.as_deref().ok_or_else(no_folder)
    }
}

impl<T, Q> OpenedExperts<T, Q> {
    /// Their folder. Fails for tensors without one.
    pub fn folder(&self) -> Result<&Path> {
        self.dir.as_deref().ok_or_else(no_folder)
    }
}

/// That tensors have no folder, where one is read.
fn no_folder() -> Error {
    Error::request(FormatError::Folder)
}

/// One folder, or tensors without one, and how its matrices are seen: as a family stacks its experts, `V`, or as they are.
struct Folder<'a, 'r, T, R, V = Stacked<&'a T>> {
    dir: Option<&'a Path>,
    /// Its `config.json`, if it is asked what that says.
    config: Value,
    /// Its tensors, as stored.
    source: &'a T,
    /// What its matrices are read from.
    view: V,
    /// What the model reads each as.
    read_as: &'r R,
}

/// A format's [`QuantFormat::matrix_of`].
type MatrixOf = fn(&str) -> Option<&str>;

impl<'a, 'r, T: Listed, R: Fn(&str) -> Reads> Folder<'a, 'r, T, R> {
    /// The folder `dir` of the tensors `source`, whose settings may call experts by any stacks of `names`, each read as `read_as` says.
    fn of(dir: &'a Path, source: &'a T, names: &Names, read_as: &'r R) -> Self {
        let stacks = names.ways(names.homes[0]).each();
        Self {
            dir: Some(dir),
            config: Value::Null,
            source,
            view: Stacked { source, stacks },
            read_as,
        }
    }
}

impl<T: Listed, R: Fn(&str) -> Reads, V: TensorSource> Folder<'_, '_, T, R, V> {
    /// The matrices, and what else is called `weight`, of those tensors that `reads` picks by what the family reads them as, in order:
    /// those that one of `formats` names a part of, each with what it is read as.
    fn matrices(
        &self,
        reads: impl Fn(Reads) -> bool,
        formats: &[MatrixOf],
    ) -> BTreeMap<&str, Reads> {
        (self.source.names())
            .map(|name| (name, (self.read_as)(name)))
            .filter(|(_, read)| reads(*read))
            .flat_map(|(name, read)| formats.iter().filter_map(move |of| Some((of(name)?, read))))
            .collect()
    }

    /// Whether the unquantized `name` is a matrix, or a stack of them, and no norm.
    fn is_matrix(&self, name: &str) -> bool {
        let weight = self.view.tensor(&format!("{name}.weight"));
        weight.is_none_or(|weight| weight.desc().shape.len() > 1)
    }

    /// Whether it has a tensor of a routed expert.
    fn has_experts(&self) -> bool {
        (self.source.names()).any(|name| (self.read_as)(name) == Reads::Expert)
    }

    /// The format it is stored in, by its files and the call (`said`), every matrix that `reads` picks held against it; and unless
    /// experts may be missing that another rank has (`whole`, or it has some), against what its config says of any.
    fn format<Q: FromFiles>(
        &self,
        said: Option<&Q>,
        reads: impl Fn(Reads) -> bool + Copy,
        whole: bool,
    ) -> Result<Q> {
        let files = Files {
            config: self.config.clone(),
            metadata: self.source.metadata().collect(),
        };
        let wrong = |source| {
            Error::request(FormatError::Invalid {
                path: self.dir.map(Path::to_owned),
                source,
            })
        };
        let format = Q::from_files(&files, said).map_err(wrong)?;
        let section = files.sections().next();
        let (mut quantized, mut plain) = (false, None);
        for (name, read) in self.matrices(reads, &[Q::matrix_of]) {
            let held = Q::held(&self.view, name).ok_or_else(|| {
                Error::request(FormatError::Matrix {
                    path: self.dir.map(Path::to_owned),
                    name: name.to_owned(),
                    stored: self.stored(name),
                    expected: Q::NAME,
                })
            })?;
            let agrees = if read == Reads::Expert {
                format.expert_agrees(&self.view, name, None)
            } else {
                format.agrees(&self.view, name, None)
            };
            agrees.map_err(wrong)?;
            quantized |= held;
            // Whether the config exempts this one, by the first name it may be called that it has a word for; asked only while a plain
            // matrix that it doesn't exempt is still sought.
            let exempt = || {
                section.is_some_and(|(_, section)| {
                    let called = self.view.called(name);
                    let entry = called.iter().find_map(|name| section.get(&**name));
                    entry == Some(&Value::Bool(false))
                })
            };
            if !quantized && plain.is_none() && !held && !exempt() && self.is_matrix(name) {
                plain = Some(name);
            }
        }
        if let (Some((section, _)), Some(plain), false) = (section, plain, quantized)
            && (whole || (reads(Reads::Expert) && self.has_experts()))
        {
            return Err(Error::request(FormatError::Quantization {
                path: self.dir.map(Path::to_owned),
                section: section.to_owned(),
                name: plain.to_owned(),
            }));
        }
        Ok(format)
    }

    /// What its config and the call (`said`) say alone.
    fn said<Q: FromFiles>(&self, said: Option<&Q>) -> Result<Q> {
        let files = Files {
            config: self.config.clone(),
            metadata: Vec::new(),
        };
        Q::from_files(&files, said)
    }

    /// How the matrix `name` is stored: its tensors, with their types.
    fn stored(&self, name: &str) -> String {
        let source = self.source;
        let parts: BTreeMap<&str, Cow<'_, str>> = (source.names())
            .filter_map(|tensor| Some((tensor, tensor.strip_prefix(name)?.strip_prefix('.')?)))
            .filter(|(_, part)| !part.contains('.'))
            .filter_map(|(tensor, part)| {
                let dtype = match (source.tensor(tensor), source.raw(tensor)) {
                    (Some(view), _) => Cow::Owned(format!("{:?}", view.desc().dtype)),
                    (None, raw) => Cow::Borrowed(raw?.0),
                };
                Some((part, dtype))
            })
            .collect();
        let parts: Vec<String> = (parts.iter())
            .map(|(part, dtype)| format!("{part} of {dtype}"))
            .collect();
        format!("{name} is stored as {}", parts.join(", "))
    }

    /// Where it keeps the model: the home of `names` that has the embedding, as `Q` stores it, or the only one; none for a folder without one.
    fn home<Q: QuantFormat>(&self, names: &Names) -> Option<Home> {
        if let [only] = names.homes[..] {
            return Some(only);
        }
        let held = |home: &&Home| {
            let embedding = format!("{}{}", home.prefix, names.embedding);
            Q::held(&self.view, &embedding).is_some()
        };
        names.homes.iter().find(held).copied()
    }

    /// That it keeps no model `M` in any home of `names`.
    fn no_home<M: Model>(&self, names: &Names) -> Error {
        let sought = names.homes.iter();
        let sought = sought.map(|home| format!("{}{}", home.prefix, names.embedding));
        let sought: Vec<String> = sought.collect();
        Error::request(FormatError::Embedding {
            path: self.dir.map(Path::to_owned),
            model: M::NAME,
            sought,
        })
    }

    /// How it keeps `experts`, of `ways`, stored as `format` holds them: as the most are whole, else as it has parts of the most; none if it
    /// has none.
    fn kept<Q: FromFiles>(
        &self,
        ways: &Ways,
        experts: &[LayerNames],
        format: &Q,
    ) -> Option<Stacks> {
        if !self.has_experts() {
            return None;
        }
        let experts = experts.iter().flat_map(|layer| &layer.experts);
        let experts: Vec<&[String]> = experts.map(Vec::as_slice).collect();
        let source = self.source;
        let whole = |way: &Stacks| {
            let there = Stacked {
                source,
                stacks: way.clone(),
            };
            let held = |name: &String| {
                Q::held(&there, name).is_some() && format.expert_agrees(&there, name, None).is_ok()
            };
            let whole = experts.iter().filter(|expert| expert.iter().all(held));
            whole.count()
        };
        (ways.find(experts.len(), whole))
            .or_else(|| ways.find_parts(&experts, source.names(), Q::matrix_of))
    }
}

/// What is done with the format `Q`, once a model's tensors are found to be in it.
#[diagnostic::on_unimplemented(
    message = "`{Self}` doesn't visit the format `{Q}`",
    label = "a list's visitor visits each of its formats",
    note = "implement `VisitForm<{Q}>` for `{Self}`, with the `Output` it has for the list's other formats, or leave `{Q}` out of the list"
)]
pub trait VisitForm<Q: FromFiles> {
    /// What it gives: the same for every format of a list.
    type Output;

    /// Visits `Q`.
    fn visit(self) -> Self::Output;
}

/// A list of formats, a tuple of them, each of which `V` visits.
pub trait Forms<V, T> {
    /// What `V` gives.
    type Output;

    /// What is asked of each, in the list's order.
    fn asked() -> Vec<AskedForm<T>>;

    /// What `visit` gives for the format at `at`.
    fn visit(at: usize, visit: V) -> Self::Output;
}

/// What finding a form asks of a format, of a folder's tensors `T`.
pub struct AskedForm<T> {
    name: &'static str,
    matrix_of: MatrixOf,
    held: fn(&Stacked<&T>, &str) -> Option<bool>,
}

impl<T: TensorSource> AskedForm<T> {
    /// Of the format `Q`.
    fn of<Q: FromFiles>() -> Self {
        Self {
            name: Q::NAME,
            matrix_of: Q::matrix_of,
            held: |source, name| Q::held(source, name),
        }
    }
}

/// A list of each number of formats.
macro_rules! impl_forms_tuple {
    ($first:ident $(, $rest:ident)*) => {
        impl<V, T: TensorSource, $first: FromFiles $(, $rest: FromFiles)*> Forms<V, T> for ($first, $($rest,)*)
        where
            V: VisitForm<$first> $(+ VisitForm<$rest, Output = <V as VisitForm<$first>>::Output>)*,
        {
            type Output = <V as VisitForm<$first>>::Output;

            fn asked() -> Vec<AskedForm<T>> {
                vec![AskedForm::of::<$first>() $(, AskedForm::of::<$rest>())*]
            }

            fn visit(at: usize, visit: V) -> Self::Output {
                let mut places = 0..;
                if places.next() == Some(at) {
                    return VisitForm::<$first>::visit(visit);
                }
                $(
                    if places.next() == Some(at) {
                        return VisitForm::<$rest>::visit(visit);
                    }
                )*
                unreachable!("format {at} of a list of fewer")
            }
        }
    };
}

impl_forms_tuple!(A);
impl_forms_tuple!(A, B);
impl_forms_tuple!(A, B, C);
impl_forms_tuple!(A, B, C, D);

/// What `visit` gives for the format of the list `L` that `tensors`, of model `M`, its config `config` as read, run as `options` say, are in: the one a caller names,
/// `given`; else the first that holds each of the matrices that the model reads, and some of them quantized, if any is. Fails if none does, or if a folder of
/// experts of their own holds none and no other matrix is quantized, which tells nothing of how they are stored.
pub fn find_form<M, L, V, T>(
    tensors: &Tensors<T>,
    (config, options): (&ConfigOf<M>, &OptionsOf<M>),
    given: Option<&str>,
    visit: V,
) -> Result<L::Output>
where
    M: Model,
    L: Forms<V, T>,
    T: Listed,
{
    tensors.read_by::<M>()?;
    let all = L::asked();
    let built_in = || {
        all.iter()
            .map(|asked| asked.name)
            .collect::<Vec<_>>()
            .join(", ")
    };
    if let Some(name) = given {
        let at = all.iter().position(|asked| asked.name == name);
        let at = at.ok_or_else(|| {
            Error::request(FormatError::Unknown {
                name: name.into(),
                model: M::NAME,
                available: built_in(),
            })
        })?;
        return Ok(L::visit(at, visit));
    }
    let running = M::Family::running(config.clone(), options);
    let (names, read_as) = (M::Family::names(), M::Family::reads(&running, options));
    let mut folders = vec![(
        Folder::of(&tensors.dir, &*tensors.source, &names, &read_as),
        vec![Reads::Matrix],
    )];
    match &tensors.experts {
        Some((dir, source)) => {
            let folder = Folder::of(dir, &**source, &names, &read_as);
            folders.push((folder, vec![Reads::Expert]));
        }
        None => folders[0].1.push(Reads::Expert),
    }
    let formats: Vec<MatrixOf> = all.iter().map(|asked| asked.matrix_of).collect();
    // Of each format: whether a matrix is quantized in it, until one isn't held.
    let mut fitting: Vec<Option<bool>> = vec![Some(false); all.len()];
    for (folder, reads) in &folders {
        for name in folder
            .matrices(|read| reads.contains(&read), &formats)
            .into_keys()
        {
            for (asked, fits) in all.iter().zip(&mut fitting) {
                *fits = (fits.zip((asked.held)(&folder.view, name)))
                    .map(|(any, quantized)| any || quantized);
            }
            if fitting.iter().all(Option::is_none) {
                return Err(Error::request(FormatError::Incompatible {
                    path: folder.dir.map(Path::to_owned),
                    name: name.to_owned(),
                    stored: folder.stored(name),
                    model: M::NAME,
                    available: built_in(),
                }));
            }
        }
    }
    let quantized = fitting.iter().position(|fits| *fits == Some(true));
    if let (None, Some((dir, _))) = (quantized, &tensors.experts)
        && !folders[1].0.has_experts()
    {
        return Err(Error::request(FormatError::NoExpert {
            path: dir.to_owned(),
            available: built_in(),
        }));
    }
    let at = quantized.or_else(|| fitting.iter().position(Option::is_some));
    Ok(L::visit(at.unwrap_or(0), visit))
}
