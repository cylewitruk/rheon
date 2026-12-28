//! An owner's part of a training manifest, staged and installed through the trainer.

use std::collections::BTreeMap;

use rheon_core::{
    Error, QuantFormat, ReadBack, Records as _, TensorFile, TensorView, pass::ParameterOwner,
};
use rheon_layers::{
    base::{TermBack, TermFile, decode, encode},
    moe::{swiglu_record, terms::EXPERT_TERM_ADD},
};
use rheon_parallel_expert::{OwnerVersion, UpdateError};
use rheon_train::{CheckpointError, OwnerRestore, Receipt, RestoresOwners, Run, SavesState};

use crate::{Owner, owner::Version, owner_name};

const TERMS: &str = "terms.safetensors";
const STATE: &str = "optimizer.safetensors";
const VERSION: &str = "rheon.expert.version";

type Result<T> = std::result::Result<T, CheckpointError>;

/// Uploaded owner state checked against the manifest and the owner's configured slots.
pub struct PreparedOwner<'a, B: ReadBack, Q: QuantFormat, T: TermBack<B>, O: SavesState<B>, S> {
    owner: &'a Owner<B, Q, T, O, S>,
    checked: OwnerRestore,
    loaded: Version<B, T, O>,
}

impl<B: ReadBack, Q: QuantFormat, T: TermBack<B>, O: SavesState<B>, S> RestoresOwners
    for PreparedOwner<'_, B, Q, T, O, S>
{
    fn ready(&self, into: &mut Vec<OwnerRestore>) {
        into.push(self.checked.clone());
    }

    fn restore(self) {
        let mut state = self.owner.state();
        state.base = self.loaded;
        state.candidate = None;
        state.pending = None;
        state.last = None;
    }
}

impl<B, Q, T, O, S> Owner<B, Q, T, O, S>
where
    B: ReadBack,
    Q: QuantFormat,
    T: TermBack<B> + TermFile<B>,
    O: SavesState<B>,
{
    /// Stages the selected version's terms and optimizer buffers, under this rank's manifest entry.
    pub fn save(&self, run: &Run, generation: u64, version: OwnerVersion) -> Result<Receipt> {
        if self.layout().kind() != T::KIND {
            return Err(CheckpointError::Owners);
        }
        let state = self.state();
        let named = state.version(version)?;
        let backend = &*self.backend;
        let records = named
            .slots
            .iter()
            .map(|(product, (term, _))| {
                product
                    .address()
                    .map(|name| (name, (term, EXPERT_TERM_ADD)))
            })
            .collect::<rheon_core::Result<Vec<_>>>()?;
        let owner = owner_name(self.layout().rank());
        let terms = encode::<B, T>(backend, &run.adapted(generation), records)?;
        let mut optimizer = TensorFile {
            metadata: self.metadata(run, &owner, generation, version)?,
            ..TensorFile::default()
        };
        for (product, (_, state)) in &named.slots {
            let name = product.address()?;
            for (field, desc, bytes) in O::write(backend, state)? {
                if field.contains('.') {
                    return Err(Error::mismatch(UpdateError::Layout).into());
                }
                optimizer.insert(format!("{name}.{field}"), desc, bytes)?;
            }
        }
        drop(state);

        let owner = ParameterOwner {
            name: owner,
            instance: self.layout().instance(),
            version: version.id,
        };
        let mut staged = run.stage_parameters(generation, &owner, version.count)?;
        staged.write(TERMS, &terms)?;
        staged.write(STATE, &optimizer)?;
        Ok(staged.publish()?)
    }

    /// Loads a manifest's owner state without installing it. Call between updates,
    /// once the old session has no outstanding requests.
    pub fn prepare_resume(&self, run: &Run) -> Result<PreparedOwner<'_, B, Q, T, O, S>> {
        if self.layout().kind() != T::KIND {
            return Err(CheckpointError::Owners);
        }
        let owner = owner_name(self.layout().rank());
        let manifest = run.manifest();
        let terms = run.read(&owner, TERMS)?;
        let optimizer = run.read(&owner, STATE)?;
        let version = OwnerVersion {
            id: optimizer
                .metadata
                .get(VERSION)
                .and_then(|id| id.parse().ok())
                .ok_or(CheckpointError::Owners)?,
            count: manifest.count,
        };
        if optimizer.metadata != self.metadata(run, &owner, manifest.generation, version)? {
            return Err(CheckpointError::Owners);
        }
        let (adapted, mut terms) = decode::<B, T>(&self.backend, &terms, &manifest.base())?;
        if adapted != run.adapted(manifest.generation) {
            return Err(CheckpointError::Owners);
        }

        let state = self.state();
        if state.pending.is_some() {
            return Err(Error::contract(UpdateError::Attempt).into());
        }
        let mut fields: BTreeMap<&str, BTreeMap<&str, TensorView<'_>>> = BTreeMap::new();
        for (name, (desc, value)) in &optimizer.tensors {
            let (product, field) = name.rsplit_once('.').ok_or(CheckpointError::Owners)?;
            fields
                .entry(product)
                .or_default()
                .insert(field, TensorView::new(desc.clone(), value)?);
        }
        let mut slots = BTreeMap::new();
        for (&key, (configured, _)) in &state.base.slots {
            let address = key.address()?;
            let (record, at) = terms.remove(&address).ok_or(CheckpointError::Owners)?;
            let layer = self.catalog.layer(key.key.layer)?;
            let matrices = swiglu_record(layer.params(), layer.of(key.key)?)?;
            let matrix = &matrices[key.projection as usize];
            T::fits(&record, [matrix.rows, matrix.cols])?;
            T::fits_as(&record, configured)?;
            if at != EXPERT_TERM_ADD || T::configuration(&record) != T::configuration(configured) {
                return Err(CheckpointError::Owners);
            }
            let params = T::params(&record);
            let name = address.to_string();
            let fields = fields.remove(name.as_str()).unwrap_or_default();
            let optimizer = O::read(&self.backend, &params, &fields)?;
            slots.insert(key, (record, optimizer));
        }
        if !fields.is_empty() || !terms.is_empty() {
            return Err(CheckpointError::Owners);
        }
        Ok(PreparedOwner {
            owner: self,
            checked: OwnerRestore {
                run: manifest.id.clone(),
                generation: manifest.generation,
                owner: ParameterOwner {
                    name: owner,
                    instance: self.layout().instance(),
                    version: version.id,
                },
            },
            loaded: Version {
                stamp: version,
                slots,
            },
        })
    }

    /// Owner and version identity, with the optimizer's entire recipe.
    fn metadata(
        &self,
        run: &Run,
        owner: &str,
        generation: u64,
        version: OwnerVersion,
    ) -> Result<BTreeMap<String, String>> {
        let mut entries = BTreeMap::from([
            ("rheon.expert.run".to_owned(), run.manifest().id.clone()),
            ("rheon.expert.owner".to_owned(), owner.to_owned()),
            ("rheon.expert.generation".to_owned(), generation.to_string()),
            ("rheon.expert.steps".to_owned(), version.count.to_string()),
            ("rheon.expert.optimizer".to_owned(), O::KIND.to_owned()),
            (VERSION.to_owned(), version.id.to_string()),
            ("rheon.expert.layout".to_owned(), self.layout().profile()?),
        ]);
        entries.extend(
            self.optimizer
                .settings()
                .into_iter()
                .map(|(key, value)| (format!("rheon.expert.optimizer.{key}"), value)),
        );
        Ok(entries)
    }
}
