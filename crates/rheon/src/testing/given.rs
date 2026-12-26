//! What a family's model given its config in code must do, whatever the family: one suite, handed a way to build it.

use std::{fmt::Debug, fs, path::Path};

use crate::builder::{BuildError, BuildResult, ModelError};
use rheon_core::{Drive, Error, ReadBack};
use rheon_states::States;
use rheon_testing::{
    baselines::{self, KeptBytes, Naming, Read},
    folder::Folder,
};

use crate::builder::{
    Builder, OfFamily, ServedExperts,
    family::{ConfigOf, ConfigSource, Model},
    worker::ModelFiles,
};

/// `builder` with its config taken as `source` says: read, or given by `with_config` or `override_config`.
pub fn sourced<M: Model, T, Bk, X, E>(
    builder: Builder<OfFamily<M>, T, Bk, X, E>,
    source: ConfigSource<ConfigOf<M>>,
) -> Builder<OfFamily<M>, T, Bk, X, E> {
    match source {
        ConfigSource::Read => builder,
        ConfigSource::Given(config) => builder.with_config(config),
        ConfigSource::Overridden(config) => builder.override_config(config),
    }
}

/// `experts`, their model's config taken as `source` says, as [`sourced`] takes it.
pub fn sourced_experts<M: Model, T, F, S, G>(
    experts: ServedExperts<ModelFiles<'_, M, T, F>, S, G>,
    source: ConfigSource<ConfigOf<M>>,
) -> ServedExperts<ModelFiles<'_, M, T, F>, S, G> {
    match source {
        ConfigSource::Read => experts,
        ConfigSource::Given(config) => experts.with_config(config),
        ConfigSource::Overridden(config) => experts.override_config(config),
    }
}

/// What `model`, of `config`, gives of a sequence that starts `empty` and reads `prompt` in two steps, as bytes: the scores of every
/// row and what each of its states keeps, after each step.
pub fn stepped<B, A, S>(
    backend: &B,
    model: (&A, &A::Config),
    empty: States<B, S>,
    prompt: &[u32],
) -> Vec<u8>
where
    B: ReadBack,
    S: KeptBytes<B>,
    A: Drive<B, State = States<B, S>>,
{
    let writers = (0..empty.params().len()).map(|at| (u16::try_from(at).unwrap(), at.to_string()));
    let naming = Naming {
        scores: "scores",
        writers: writers.collect(),
    };
    let (first, rest) = prompt.split_at(prompt.len() / 2);
    let reads = [Read::of(first), Read::of(rest)];
    baselines::file(&baselines::baseline(backend, model, empty, &reads, &naming))
}

/// A copy of the folder `dir` without its `config.json`.
pub fn without_config(dir: &Path) -> Folder {
    let copy = Folder::new("without-config");
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() && path.file_name().is_some_and(|name| name != "config.json") {
            fs::copy(&path, copy.0.join(path.file_name().unwrap())).unwrap();
        }
    }
    copy
}

/// A family's configs for the suite: as its folder's `config.json` reads, changed in a setting its tensors allow, and changed in a
/// shape they don't have, which the tensor `tensor` is then read at.
pub struct Configs<'t, C> {
    /// As read.
    pub read: C,
    /// Changed in a setting the tensors allow.
    pub allowed: C,
    /// Changed in a shape the tensors don't have.
    pub shape: C,
    /// What the error for `shape` names.
    pub tensor: &'t str,
}

/// Holds a family's model of the folder `dir` to the contract of a config given in code, of `configs`; `run` builds it of a folder, its
/// config taken as a source says ([`sourced`]), and gives what its engine read and decoded, as bytes: each pick with its log
/// probabilities ([`picks`](super::picks)), and the scores of every row and the kept states ([`stepped`]). The same config from the file,
/// from code over the folder and from code over a copy without `config.json` gives the same bytes; a setting the tensors allow is
/// refused by `with_config`, naming `override_config`, and taken by `override_config`, unlike the config read; a shape they don't have
/// is refused by both, naming the tensor. What the setting allowed gave is returned.
pub fn holds_given_config<C: Clone + Debug, R: PartialEq + Debug>(
    dir: &Path,
    configs: &Configs<'_, C>,
    run: impl Fn(&Path, ConfigSource<C>) -> BuildResult<R>,
) -> R {
    let Configs {
        read,
        allowed,
        shape,
        tensor,
    } = configs;
    let bare = without_config(dir);

    // The same config from the file and from code.
    let want = run(dir, ConfigSource::Read).unwrap();
    assert_eq!(run(dir, ConfigSource::Given(read.clone())).unwrap(), want);
    let given = run(&bare.0, ConfigSource::Given(read.clone())).unwrap();
    assert_eq!(given, want, "without config.json");

    // A setting the tensors allow.
    let refused = run(dir, ConfigSource::Given(allowed.clone()));
    std::assert_matches!(refused, Err(BuildError::Model(ModelError::Conflict(path))) if path == dir);
    let taken = run(dir, ConfigSource::Overridden(allowed.clone())).unwrap();
    assert_ne!(taken, want, "{allowed:?} runs as read");

    // A shape they don't have.
    assert_names(
        run(&bare.0, ConfigSource::Given(shape.clone())),
        tensor,
        shape,
    );
    assert_names(
        run(dir, ConfigSource::Overridden(shape.clone())),
        tensor,
        shape,
    );
    taken
}

/// Checks the shape rejection and that the diagnostic identifies the input tensor.
fn assert_names<C: Debug, R: Debug>(got: BuildResult<R>, what: &str, config: &C) {
    let error = got.expect_err(&format!("{config:?} taken"));
    std::assert_matches!(&error, BuildError::Component(Error::Mismatch(_)));
    assert!(error.to_string().contains(what), "{config:?}: {error}");
}
