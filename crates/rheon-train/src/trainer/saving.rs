//! A trainer's versions: saved into a run's folder, and gone on from.

use std::{
    collections::{BTreeMap, BTreeSet},
    num::ParseIntError,
};

use rheon_core::{
    Backend, Error, ParamKey, ReadBack, TensorFile, TensorView, capability::Trains,
    pass::TrainsPass,
};
use rheon_layers::base::{Adapted, SavesTerms, Version, adapted_of, name_adapted};

use super::Trainer;
use crate::{Manifest, Run, RunError, SavesState};

/// Failures reading or writing a trainer checkpoint.
#[derive(Debug, thiserror::Error)]
pub enum CheckpointError {
    /// Reading or publishing a generation failed.
    #[error("{0}")]
    Run(#[from] RunError),
    /// Model, tensor or optimizer validation or execution failed. See [`Error::fault`] for impact.
    #[error("{0}")]
    Component(#[from] Error),
    /// The trainer metadata or tensor names are invalid.
    #[error("{0}")]
    State(#[from] StateError),
    /// The checkpoint must account for parameter owners outside the trainer.
    #[error("checkpoint requires files for every parameter owner")]
    Owners,
}

/// The outcome of a trainer checkpoint operation.
type Result<T> = std::result::Result<T, CheckpointError>;

/// Invalid trainer metadata or tensor keys.
#[derive(Debug, thiserror::Error)]
pub enum StateError {
    /// A list of keys could not be serialized.
    #[error("encoding {key}: {source}")]
    Encode {
        /// Metadata key.
        key: &'static str,
        /// Serialization error.
        source: serde_json::Error,
    },
    /// The optimizer returned a field name containing a separator.
    #[error("optimizer field {field} contains a separator")]
    Field {
        /// Optimizer field name.
        field: String,
    },
    /// An expected metadata key is absent.
    #[error("a trainer's state without {key}")]
    Missing {
        /// Requested key.
        key: &'static str,
    },
    /// The optimizer kind differs.
    #[error("saved optimizer {actual}, expected {expected}")]
    Optimizer {
        /// Observed value.
        actual: String,
        /// Required value.
        expected: &'static str,
    },
    /// Optimizer settings differ.
    #[error("optimizer settings {actual:?}, expected {expected:?}")]
    Settings {
        /// Observed value.
        actual: BTreeMap<String, String>,
        /// Required value.
        expected: BTreeMap<String, String>,
    },
    /// The trainer and manifest refer to different generations.
    #[error("trainer generation {actual}, expected {expected}")]
    Generation {
        /// Observed value.
        actual: u64,
        /// Required value.
        expected: u64,
    },
    /// The number of published updates differs.
    #[error("trainer update count {actual}, expected {expected}")]
    Count {
        /// Observed value.
        actual: u64,
        /// Required value.
        expected: u32,
    },
    /// The base or terms differ.
    #[error("trainer model {actual}, expected {expected}")]
    Model {
        /// Observed value.
        actual: Box<Adapted>,
        /// Required value.
        expected: Box<Adapted>,
    },
    /// The list of parameters or states differs.
    #[error("{key} names {actual:?}, expected {expected:?}")]
    Keys {
        /// Requested key.
        key: &'static str,
        /// Observed value.
        actual: BTreeSet<String>,
        /// Required value.
        expected: BTreeSet<String>,
    },
    /// An integer field is malformed.
    #[error("invalid integer at {key}: {source}")]
    Number {
        /// Requested key.
        key: &'static str,
        /// Original failure.
        source: ParseIntError,
    },
    /// The list of keys is malformed.
    #[error("invalid list at {key}: {source}")]
    List {
        /// Requested key.
        key: &'static str,
        /// Original failure.
        source: serde_json::Error,
    },
    /// The tensor name does not identify a parameter.
    #[error("a trainer's state's {name}, of no key")]
    Unqualified {
        /// Name in the input.
        name: String,
    },
    /// There is no corresponding state.
    #[error("a state's {name}, of no state it names")]
    Unlisted {
        /// Name in the input.
        name: String,
    },
}

/// The trainer's owner name in a run.
pub const OWNER: &str = "trainer";
/// Its terms' file.
pub const TERMS: &str = "terms.safetensors";
/// Its own state's file.
pub const STATE: &str = "trainer.safetensors";

const KIND: &str = "rheon.optimizer";
const SETTING: &str = "rheon.optimizer.";
const COUNT: &str = "rheon.count";
const GENERATION: &str = "rheon.generation";
const KEYS: &str = "rheon.keys";
const DATA: &str = "rheon.data";
const STATES: &str = "rheon.states";

impl<B, A, Q, O, P, R> Trainer<B, A, Q, O, P, R>
where
    B: Backend + ReadBack,
    A: Trains<B> + SavesTerms<B>,
    P: SavesState<B>,
    R: TrainsPass<B>,
{
    /// Saves the trainer's current version into `run`, between updates, with `data`, the caller's place in its data: its owner's
    /// folder, then the manifest. Gives the version's generation.
    pub fn save(&self, run: &mut Run, data: &str) -> Result<u64> {
        self.trainer_only()?;
        let generation = run.next_generation()?;
        let mut owning = run.stage(generation, OWNER)?;
        for (name, file) in self.files(run, generation, data)? {
            owning.write(name, &file)?;
        }
        let owned = owning.publish()?;
        run.commit(generation, self.count, vec![owned])?;
        Ok(generation)
    }

    /// Rejects a trainer-only checkpoint when a pass owns trainable records.
    fn trainer_only(&self) -> Result<()> {
        let mut owners = Vec::new();
        self.passes.parameter_owners(&mut owners);
        if !owners.is_empty() {
            return Err(CheckpointError::Owners);
        }
        Ok(())
    }

    /// Checks that resuming will restore every parameter owner.
    fn trainer_manifest<'r>(&self, run: &'r Run) -> Result<&'r Manifest> {
        self.trainer_only()?;
        let manifest = run.manifest();
        if manifest.owners.keys().any(|name| name != OWNER) {
            return Err(CheckpointError::Owners);
        }
        Ok(manifest)
    }

    /// The files of the trainer's version `generation` of `run`, with `data`, by name: its terms' and its own state's.
    pub fn files(
        &self,
        run: &Run,
        generation: u64,
        data: &str,
    ) -> Result<[(&'static str, TensorFile); 2]> {
        let adapted = adapted(run, generation);
        let terms = self.model.write_terms(&adapted)?;
        let mut state = TensorFile::default();
        let meta = &mut state.metadata;
        meta.insert(KIND.into(), P::KIND.into());
        for (name, value) in self.optimizer.settings() {
            meta.insert(format!("{SETTING}{name}"), value);
        }
        meta.insert(COUNT.into(), self.count.to_string());
        meta.insert(GENERATION.into(), generation.to_string());
        meta.insert(KEYS.into(), names(KEYS, &self.keys)?);
        meta.insert(STATES.into(), names(STATES, self.states.keys())?);
        meta.insert(DATA.into(), data.into());
        name_adapted(meta, &adapted);
        for (key, record) in &self.states {
            for (field, desc, bytes) in P::write(&self.backend, record)? {
                if field.contains('.') {
                    return Err(StateError::Field { field }.into());
                }
                state.insert(format!("{key}.{field}"), desc, bytes)?;
            }
        }
        Ok([(TERMS, terms), (STATE, state)])
    }

    /// Goes on from `run`'s current version: its terms in place of the model's, its optimizer's states and its count. Gives back the
    /// caller's place in its data. Reads and checks the version whole first; a refusal leaves the trainer as it was.
    pub fn go_on(&mut self, run: &Run) -> Result<String> {
        let manifest = self.trainer_manifest(run)?;
        let terms = run.read(OWNER, TERMS)?;
        let state = run.read(OWNER, STATE)?;
        let meta = |key: &'static str| {
            state
                .metadata
                .get(key)
                .map(String::as_str)
                .ok_or(StateError::Missing { key })
        };
        let kind = meta(KIND)?;
        if kind != P::KIND {
            return Err(StateError::Optimizer {
                actual: kind.into(),
                expected: P::KIND,
            }
            .into());
        }

        let saved: BTreeMap<&str, &str> = (state.metadata.iter())
            .filter_map(|(k, v)| Some((k.strip_prefix(SETTING)?, v.as_str())))
            .collect();
        let settings = self.optimizer.settings();
        let here: BTreeMap<&str, &str> = settings
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        if saved != here {
            let actual = saved
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v.to_owned()))
                .collect();
            return Err(StateError::Settings {
                actual,
                expected: settings,
            }
            .into());
        }

        let number = |key: &'static str| {
            meta(key)?
                .parse::<u64>()
                .map_err(|source| StateError::Number { key, source })
        };
        let generation = number(GENERATION)?;
        if generation != manifest.generation {
            return Err(StateError::Generation {
                actual: generation,
                expected: manifest.generation,
            }
            .into());
        }
        let count = number(COUNT)?;
        if count != u64::from(manifest.count) {
            return Err(StateError::Count {
                actual: count,
                expected: manifest.count,
            }
            .into());
        }
        let expected = adapted(run, generation);
        for named in [adapted_of(&state)?, adapted_of(&terms)?] {
            if named != expected {
                return Err(StateError::Model {
                    actual: Box::new(named),
                    expected: Box::new(expected),
                }
                .into());
            }
        }

        let listed = |key: &'static str| {
            serde_json::from_str::<BTreeSet<String>>(meta(key)?)
                .map_err(|source| StateError::List { key, source })
        };
        let (keys, ours) = (
            listed(KEYS)?,
            (self.keys.iter()).map(ToString::to_string).collect(),
        );
        if keys != ours {
            return Err(StateError::Keys {
                key: KEYS,
                actual: keys,
                expected: ours,
            }
            .into());
        }
        let holding = listed(STATES)?;
        let every = if count == 0 { BTreeSet::new() } else { ours };
        if holding != every {
            return Err(StateError::Keys {
                key: STATES,
                actual: holding,
                expected: every,
            }
            .into());
        }

        let data = meta(DATA)?.to_owned();
        let states = self.states_of(&state, &holding)?;
        self.model.read_terms(&terms, &expected.base)?;
        self.states = states;
        self.count = manifest.count;
        Ok(data)
    }

    /// The optimizer's state of each trained record that `holding` names, from its fields in `file`, uploaded.
    fn states_of(
        &self,
        file: &TensorFile,
        holding: &BTreeSet<String>,
    ) -> Result<BTreeMap<ParamKey, P::State>> {
        let mut fields: BTreeMap<&str, BTreeMap<&str, TensorView<'_>>> = BTreeMap::new();
        for (name, (desc, bytes)) in &file.tensors {
            let (key, field) = name
                .rsplit_once('.')
                .ok_or_else(|| StateError::Unqualified { name: name.clone() })?;
            if !holding.contains(key) {
                return Err(StateError::Unlisted { name: name.clone() }.into());
            }
            let view = TensorView::new(desc.clone(), bytes)?;
            fields.entry(key).or_default().insert(field, view);
        }
        let mut states = BTreeMap::new();
        for key in &self.keys {
            let name = key.to_string();
            if holding.contains(&name) {
                let own = fields.remove(name.as_str()).unwrap_or_default();
                let params = self.model.params(key)?;
                states.insert(key.clone(), P::read(&self.backend, &params, &own)?);
            }
        }
        Ok(states)
    }
}

/// `keys`' names, as a JSON list.
fn names<'k>(
    key: &'static str,
    keys: impl IntoIterator<Item = &'k ParamKey>,
) -> std::result::Result<String, StateError> {
    let names: Vec<String> = keys.into_iter().map(ToString::to_string).collect();
    serde_json::to_string(&names).map_err(|source| StateError::Encode { key, source })
}

/// The model a trainer's version `generation` of `run` is: its base, and its terms named for the run, revised by the generation.
fn adapted(run: &Run, generation: u64) -> Adapted {
    let manifest = run.manifest();
    Adapted {
        base: manifest.base(),
        terms: Version {
            name: manifest.name.clone(),
            revision: generation.to_string(),
        },
    }
}
