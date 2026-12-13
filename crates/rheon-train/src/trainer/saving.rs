//! A trainer's versions: saved into a run's folder, and gone on from.

use std::collections::{BTreeMap, BTreeSet};

use rheon_core::{
    Backend, Error, ParamKey, ReadBack, Result, TensorFile, TensorView, capability::Trains,
};
use rheon_layers::base::{Adapted, SavesTerms, Version, adapted_of, name_adapted};

use super::Trainer;
use crate::{Run, SavesState};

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

impl<B, A, Q, O, P> Trainer<B, A, Q, O, P>
where
    B: Backend + ReadBack,
    A: Trains<B> + SavesTerms<B>,
    P: SavesState<B>,
{
    /// Saves the trainer's current version into `run`, between updates, with `data`, the caller's place in its data: its owner's
    /// folder, then the manifest. Gives the version's generation.
    pub fn save(&self, run: &mut Run, data: &str) -> Result<u64> {
        let generation = run.next_generation()?;
        let mut owning = run.stage(generation, OWNER)?;
        for (name, file) in self.files(run, generation, data)? {
            owning.write(name, &file)?;
        }
        let owned = owning.publish()?;
        run.commit(generation, self.count, vec![owned])?;
        Ok(generation)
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
        meta.insert(KEYS.into(), names(&self.keys)?);
        meta.insert(STATES.into(), names(self.states.keys())?);
        meta.insert(DATA.into(), data.into());
        name_adapted(meta, &adapted);
        for (key, record) in &self.states {
            for (field, desc, bytes) in P::write(&self.backend, record)? {
                if field.contains('.') {
                    return Err(Error::InvalidConfig(format!(
                        "a state's field named {field}"
                    )));
                }
                state.insert(format!("{key}.{field}"), desc, bytes)?;
            }
        }
        Ok([(TERMS, terms), (STATE, state)])
    }

    /// Goes on from `run`'s current version: its terms in place of the model's, its optimizer's states and its count. Gives back the
    /// caller's place in its data. Reads and checks the version whole first; a refusal leaves the trainer as it was.
    pub fn go_on(&mut self, run: &Run) -> Result<String> {
        let manifest = run.manifest();
        let terms = run.read(OWNER, TERMS)?;
        let state = run.read(OWNER, STATE)?;
        let meta = |key: &str| {
            (state.metadata.get(key).map(String::as_str))
                .ok_or_else(|| Error::InvalidConfig(format!("a trainer's state without {key}")))
        };
        let refused = |what: &str, saved: &str, here: &str| {
            Err(Error::InvalidConfig(format!(
                "a trainer's state of {what} {saved}, not {here}"
            )))
        };
        if meta(KIND)? != P::KIND {
            return refused("optimizer", meta(KIND)?, P::KIND);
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
            return refused("settings", &format!("{saved:?}"), &format!("{here:?}"));
        }
        let number = |key: &str| {
            meta(key)?.parse::<u64>().map_err(|_| {
                Error::InvalidConfig(format!("a trainer's state whose {key} isn't a number"))
            })
        };
        let generation = number(GENERATION)?;
        if generation != manifest.generation {
            return refused(
                "generation",
                &generation.to_string(),
                &manifest.generation.to_string(),
            );
        }
        let count = number(COUNT)?;
        if count != u64::from(manifest.count) {
            return refused("count", &count.to_string(), &manifest.count.to_string());
        }
        let expected = adapted(run, generation);
        for named in [adapted_of(&state)?, adapted_of(&terms)?] {
            if named != expected {
                return refused("model", &named.to_string(), &expected.to_string());
            }
        }
        let listed = |key: &str| {
            serde_json::from_str::<BTreeSet<String>>(meta(key)?)
                .map_err(|e| Error::InvalidConfig(format!("a trainer's state's {key}: {e}")))
        };
        let (keys, ours) = (
            listed(KEYS)?,
            (self.keys.iter()).map(ToString::to_string).collect(),
        );
        if keys != ours {
            return refused("keys", &format!("{keys:?}"), &format!("{ours:?}"));
        }
        let holding = listed(STATES)?;
        let every = if count == 0 { BTreeSet::new() } else { ours };
        if holding != every {
            return refused("states of", &format!("{holding:?}"), &format!("{every:?}"));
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
            let (key, field) = name.rsplit_once('.').ok_or_else(|| {
                Error::InvalidConfig(format!("a trainer's state's {name}, of no key"))
            })?;
            if !holding.contains(key) {
                return Err(Error::InvalidConfig(format!(
                    "a state's {name}, of no state it names"
                )));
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
fn names<'k>(keys: impl IntoIterator<Item = &'k ParamKey>) -> Result<String> {
    let names: Vec<String> = keys.into_iter().map(ToString::to_string).collect();
    serde_json::to_string(&names).map_err(|e| Error::Backend(e.to_string()))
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
