//! What the builder does of its own on any backend: what it checks of a model's experts, where one rank alone runs them, and what
//! ranks agree on.

use std::{collections::BTreeMap, path::Path};

use rheon_core::{
    DType, Error, Expert as _, ExpertArithmetic, ExpertCatalog, ExpertKey, ExpertLayout, Experts,
    Numbers, RecordArithmetic, Result, WeightArithmetic, error::Cause,
};
use rheon_layers::{
    base::Reads,
    moe::{MoeCombine, RunsExperts, check_reads},
};
use rheon_parallel_expert::{CannotRun, Placement, Quantized, differing};
use rheon_sample::Fallback;
use serde::Deserialize as _;
use serde_json::{Value, json};

use super::choices::{EngineChoices, Validation};
use super::{BuildError, BuildResult};

/// A disagreement between the local model and a peer.
#[derive(Debug, thiserror::Error)]
pub enum AgreementError {
    /// The shared configuration cannot be read by the selected family.
    #[error("{family}'s config: {source}")]
    Family {
        /// Family used by this rank.
        family: &'static str,
        /// Original parser failure.
        source: Cause,
    },
    /// The agreement is malformed.
    #[error("invalid model agreement: {0}")]
    Document(#[from] serde_json::Error),
    /// One rank did not send a settings object.
    #[error("shared settings that can't be read")]
    Shared,
    /// The ranks use different settings.
    #[error("the hosts' {key} differ: {here} here, {there} there")]
    Setting {
        /// Setting name.
        key: String,
        /// Local value.
        here: Box<Value>,
        /// Peer value.
        there: Box<Value>,
    },
    /// The ranks use different arithmetic.
    #[error("the hosts' experts' arithmetic differ: {here:?} here, {there:?} there")]
    Arithmetic {
        /// Local arithmetic.
        here: Numbers,
        /// Peer arithmetic.
        there: Numbers,
    },
    /// An expert is stored differently on the two ranks.
    #[error("the hosts' experts of layer {} differ: expert {} is {here:?} here, {there:?} there", .key.layer, .key.expert)]
    Expert {
        /// Expert in question.
        key: ExpertKey,
        /// Local formats.
        here: Vec<String>,
        /// Peer formats.
        there: Vec<String>,
    },
    /// The ranks requested different checks.
    #[error("the hosts' validation differ: {} here, {} there", json!(.here), json!(.there))]
    Level {
        /// Local level.
        here: Validation,
        /// Peer level.
        there: Validation,
    },
    /// The ranks selected different models.
    #[error("the hosts' model settings differ")]
    Model,
    /// The routing rank has no configuration to send.
    #[error(
        "the rank that routes tells the others its folder's config.json, which it doesn't have"
    )]
    Missing,
    /// The file would select another model.
    #[error(
        "the rank that routes tells the others its folder's config.json, which doesn't read as its config, given in code"
    )]
    Different,
}

/// A model and its expert implementation do not fit together.
#[derive(Debug, thiserror::Error)]
pub enum ExpertError {
    /// A backend cannot read one matrix.
    #[error(
        "{name}, stored as {layout}, with {weights:?} weights and {dtype:?} activations: {source}"
    )]
    Matrix {
        /// Matrix name.
        name: String,
        /// Backend layout description.
        layout: String,
        /// Arithmetic applied to the weights.
        weights: WeightArithmetic,
        /// Activation type.
        dtype: DType,
        /// Backend refusal.
        source: Error,
    },
    /// The implementation rejected the layer.
    #[error("layer {layer}'s experts: {source}")]
    Layer {
        /// Layer index.
        layer: u16,
        /// Implementation refusal.
        source: Error,
    },
    /// The remote matrix has the wrong format.
    #[error("{name} isn't stored as {expected}")]
    Format {
        /// Matrix name.
        name: String,
        /// Expected format.
        expected: &'static str,
    },
    /// A peer described incompatible weights.
    #[error("layer {}'s expert {}: {source}", .key.layer, .key.expert)]
    Description {
        /// Expert in question.
        key: ExpertKey,
        /// Original mismatch.
        source: Error,
    },
    /// The spec omits a routed layer.
    #[error("layer {layer}'s experts aren't the spec's")]
    Spec {
        /// Layer index.
        layer: u16,
    },
}

/// Where an engine's end tokens are read, beside its model's own.
#[derive(Clone, Copy, Debug)]
pub enum Ending<'a> {
    /// Nowhere: the model's own are its only ones.
    Own,
    /// The files of a folder whose `config.json` is the model's config: its `generation_config.json`, else its `config.json`.
    Files(&'a Path),
    /// The `generation_config.json` of a folder whose model's config is given in code, else the model's own.
    Given(&'a Path),
}

/// The engine's settings: what `choices` say, eight saved points, and the end tokens that `ending` reads, which replace the model's own,
/// `model`, if it reads any.
pub fn engine_settings(
    choices: &EngineChoices,
    ending: Ending<'_>,
    model: &[u32],
) -> Result<rheon_sched_single::Settings, rheon_sample::SettingsFileError> {
    let ends = match ending {
        Ending::Own => None,
        Ending::Files(dir) => rheon_sample::checkpoint_ends(dir)?,
        Ending::Given(dir) => {
            let generation = rheon_sample::settings(dir, "generation_config.json")?;
            let given = Fallback::Given(model);
            rheon_sample::ends_after(dir, &generation.unwrap_or_default(), given)?
        }
    };
    Ok(rheon_sched_single::Settings {
        chunk: choices.prompt_chunk,
        picks_on_device: choices.picks_on_device,
        points: 8,
        ends,
    })
}

/// Whether rank `rank` has, by `has`, every expert that `placement` gives it; if not, the first it lacks is named.
pub fn holds(
    placement: &Placement,
    rank: u16,
    has: impl Fn(ExpertKey) -> bool,
) -> Result<(), CannotRun> {
    let lacked = placement.keys_of(rank).find(|&key| !has(key));
    lacked.map_or(Ok(()), |key| Err(CannotRun::Missing { key, target: rank }))
}

/// Those of the experts of `catalog` that `keys` name, by layer, that `backend` can't run, each with why: it doesn't read them
/// ([`reads`]), or their way of running refuses their layer ([`runs`]).
pub fn refused<B, X>(
    backend: &B,
    catalog: &ExpertCatalog<X>,
    keys: &[ExpertKey],
    arithmetic: &impl ExpertArithmetic<X>,
) -> BuildResult<BTreeMap<ExpertKey, String>>
where
    B: MoeCombine + Reads<ExpertLayout<X>>,
    X: Experts<By: RunsExperts<B, X>>,
{
    let mut refused = BTreeMap::new();
    for layer in keys.chunk_by(|a, b| a.layer == b.layer) {
        if let Some(why) = refusal(runs::<B, X>(catalog, layer))? {
            refused.extend(layer.iter().map(|&key| (key, why.clone())));
            continue;
        }
        let records = arithmetic.expert_arithmetic(layer[0].layer);
        for &key in layer {
            let why = refusal(reads_expert(backend, catalog, key, &records))?;
            refused.extend(why.map(|why| (key, why)));
        }
    }
    Ok(refused)
}

/// Why `checked` refuses an expert, if it does. Fails if it failed otherwise, as when its device is lost.
fn refusal(checked: BuildResult<()>) -> BuildResult<Option<String>> {
    match checked {
        Err(BuildError::Expert(
            ref why @ (ExpertError::Matrix { ref source, .. }
            | ExpertError::Layer { ref source, .. }),
        )) if source.fault().is_none() => Ok(Some(why.to_string())),
        other => other.map(|()| None),
    }
}

/// Fails if a matrix of one of the experts of `catalog` that `keys` name, those a rank runs, is stored as no kernel of `backend`
/// reads, as stored or decoded, with the weights it may use, and the activations of the expert's layer: matrix `i` of a record with the
/// choice for it of each of the layer's choices that `arithmetic` gives. The first such is named, with the weights.
pub fn reads<B: Reads<ExpertLayout<X>>, X: Experts>(
    backend: &B,
    catalog: &ExpertCatalog<X>,
    keys: impl IntoIterator<Item = ExpertKey>,
    arithmetic: &impl ExpertArithmetic<X>,
) -> BuildResult<()> {
    let mut layers: BTreeMap<u16, Vec<RecordArithmetic>> = BTreeMap::new();
    for key in keys {
        let records =
            (layers.entry(key.layer)).or_insert_with(|| arithmetic.expert_arithmetic(key.layer));
        reads_expert(backend, catalog, key, records)?;
    }
    Ok(())
}

/// As [`reads`], of the expert `key` alone, with each of `records`.
fn reads_expert<B: Reads<ExpertLayout<X>>, X: Experts>(
    backend: &B,
    catalog: &ExpertCatalog<X>,
    key: ExpertKey,
    records: &[RecordArithmetic],
) -> BuildResult<()> {
    let dtype = X::Kind::activations(catalog.layer(key.layer)?.params()).dtype;
    let (layout, names) = (catalog.layout(key)?, catalog.matrices(key)?);
    for record in records {
        check_reads(backend, layout, dtype, record).map_err(|(at, e)| {
            let (name, matrix) = (&names[at], &layout.matrices()[at]);
            ExpertError::Matrix {
                name: name.to_owned(),
                layout: format!("{:?}", matrix.layout),
                weights: record.at(at),
                dtype,
                source: e,
            }
        })?;
    }
    Ok(())
}

/// Fails if the experts of a layer of `catalog` that `keys` name, those a rank runs, are of settings that their way of running refuses
/// ([`RunsExperts::check`]), naming the layer.
pub fn runs<B: MoeCombine, X: Experts<By: RunsExperts<B, X>>>(
    catalog: &ExpertCatalog<X>,
    keys: &[ExpertKey],
) -> BuildResult<()> {
    let mut last = None;
    for layer in keys.iter().map(|key| key.layer) {
        // A layer's keys are asked of once in a row.
        if last.replace(layer) == Some(layer) {
            continue;
        }
        let params = catalog.layer(layer)?.params();
        X::By::check(params).map_err(|error| ExpertError::Layer {
            layer,
            source: error,
        })?;
    }
    Ok(())
}

/// What the rank that routes and one that serves must share, as the rank that routes tells it at the strict level
/// ([`Validation::Strict`]): the model, as `model` writes it; `shared`, an object of the settings both read alike, as the family names
/// them; the arithmetic that the experts' format carries; and how the experts it has are quantized.
pub fn agreement(
    model: &Value,
    shared: &Value,
    arithmetic: &Numbers,
    quantized: &Quantized,
) -> Vec<u8> {
    let all = json!({
        "validation": Validation::Strict, "model": model, "shared": shared, "arithmetic": arithmetic,
        "experts": quantized,
    });
    all.to_string().into_bytes()
}

/// What the rank that routes tells at the trusting level ([`Validation::Trust`]): its level alone.
pub fn trusting() -> Vec<u8> {
    json!({ "validation": Validation::Trust })
        .to_string()
        .into_bytes()
}

/// Checks `theirs`, as [`agreement`] wrote it, against this rank's own, at the strict level: their level, the model, as `agrees` reads
/// it (so that formatting doesn't count), each of `shared`'s settings, the format's `arithmetic`, and how the experts that both have are
/// quantized. Fails naming the first part that differs.
pub fn check(
    theirs: &[u8],
    agrees: impl Fn(&Value) -> Result<()>,
    shared: &Value,
    arithmetic: &Numbers,
    quantized: &Quantized,
) -> Result<()> {
    let theirs = levels_agree(theirs, Validation::Strict).map_err(Error::request)?;
    agrees(&theirs["model"])?;
    let there = Quantized::deserialize(&theirs["experts"])
        .map_err(AgreementError::from)
        .map_err(Error::request)?;
    let their_arithmetic = Numbers::deserialize(&theirs["arithmetic"])
        .map_err(AgreementError::from)
        .map_err(Error::request)?;
    let (ours, theirs) = (shared.as_object(), theirs["shared"].as_object());
    let (Some(ours), Some(theirs)) = (ours, theirs) else {
        return Err(Error::request(AgreementError::Shared));
    };
    let keys = ours
        .keys()
        .chain(theirs.keys().filter(|key| !ours.contains_key(*key)));
    if let Some(key) = keys
        .into_iter()
        .find(|key| ours.get(*key) != theirs.get(*key))
    {
        return Err(Error::request(AgreementError::Setting {
            key: key.clone(),
            here: Box::new(ours.get(key).cloned().unwrap_or_default()),
            there: Box::new(theirs.get(key).cloned().unwrap_or_default()),
        }));
    }
    if their_arithmetic != *arithmetic {
        return Err(Error::request(AgreementError::Arithmetic {
            here: arithmetic.clone(),
            there: their_arithmetic,
        }));
    }
    if let Some((key, [here, there])) = differing(quantized, &there) {
        return Err(Error::request(AgreementError::Expert {
            key,
            here: here.to_vec(),
            there: there.to_vec(),
        }));
    }
    Ok(())
}

/// Checks `theirs`, as the rank that routes told it, at the trusting level: their level alone.
pub fn trusts(theirs: &[u8]) -> Result<()> {
    levels_agree(theirs, Validation::Trust)
        .map(drop)
        .map_err(Error::request)
}

/// `theirs`, read, if the level it says is `ours`; else fails naming both.
fn levels_agree(theirs: &[u8], ours: Validation) -> Result<Value, AgreementError> {
    let theirs: Value = serde_json::from_slice(theirs)?;
    let level = Validation::deserialize(&theirs["validation"])?;
    if level != ours {
        return Err(AgreementError::Level {
            here: ours,
            there: level,
        });
    }
    Ok(theirs)
}

/// Fails unless `theirs`, another rank's config, as this rank reads it, is this rank's own, `config`.
pub fn agrees<C: PartialEq>(theirs: &C, config: &C) -> Result<()> {
    if theirs != config {
        return Err(Error::request(AgreementError::Model));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use rheon_testing::cause;
    use std::assert_matches;

    use serde_json::json;

    use super::*;
    use crate::migrate::fixture::catalog;

    /// A failure made up.
    #[derive(Debug, thiserror::Error)]
    #[error("made up")]
    struct Failed;

    /// No arithmetic of a format's own.
    const NONE: Numbers = Numbers::new();

    #[test]
    fn hosts_agree_on_the_model_as_read_and_name_what_differs() {
        let config = json!({"hidden": 8, "layers": [1, 2]});
        let shared = json!({"model": {"profile": "native"}, "tables": {"threads": 4}});
        let same = |theirs: &Value| agrees(theirs, &config);
        let none = BTreeMap::new();
        // The same, however written.
        let theirs = agreement(
            &json!({"layers": [1, 2], "hidden": 8}),
            &shared,
            &NONE,
            &none,
        );
        check(&theirs, same, &shared, &NONE, &none).unwrap();
        let other = agreement(
            &json!({"hidden": 16, "layers": [1, 2]}),
            &shared,
            &NONE,
            &none,
        );
        let error = check(&other, same, &shared, &NONE, &none).unwrap_err();
        assert_matches!(cause(&error), AgreementError::Model);
        let other = agreement(
            &config,
            &json!({"model": {"profile": "replay"}, "tables": {"threads": 4}}),
            &NONE,
            &none,
        );
        let error = check(&other, same, &shared, &NONE, &none).unwrap_err();
        assert_matches!(cause(&error), AgreementError::Setting { key, .. } if key == "model");
        // A setting left out by either host differs.
        let more = json!({"model": {"profile": "native"}, "tables": {"threads": 4}, "x": 1});
        let error = (check(
            &agreement(&config, &more, &NONE, &none),
            same,
            &shared,
            &NONE,
            &none,
        ))
        .unwrap_err();
        assert_matches!(cause(&error), AgreementError::Setting { key, .. } if key == "x");
        assert!(check(&theirs, same, &more, &NONE, &none).is_err());
        assert!(check(b"not json", same, &shared, &NONE, &none).is_err());
    }

    #[test]
    fn hosts_agree_on_their_validation_and_trusting_ones_compare_nothing_else() {
        let (config, shared, none) = (json!({"hidden": 8}), json!({}), BTreeMap::new());
        let same = |theirs: &Value| agrees(theirs, &config);
        let strict = agreement(&config, &shared, &NONE, &none);
        check(&strict, same, &shared, &NONE, &none).unwrap();
        trusts(&trusting()).unwrap();

        // Levels that differ are refused, either way, naming both.
        let error = trusts(&strict).unwrap_err();
        assert_matches!(
            cause(&error),
            AgreementError::Level {
                here: Validation::Trust,
                there: Validation::Strict
            }
        );
        let error = check(&trusting(), same, &shared, &NONE, &none).unwrap_err();
        assert_matches!(
            cause(&error),
            AgreementError::Level {
                here: Validation::Strict,
                there: Validation::Trust
            }
        );
    }

    #[test]
    fn hosts_agree_on_the_quantization_of_the_experts_both_have() {
        let (config, shared) = (json!({"hidden": 8}), json!({}));
        // Experts 0 to 5 of a layer, all alike; or some of one.
        let of_layer = |layer: u16, ways: &[(&str, [u16; 2])]| {
            let ways = (ways.iter()).map(|(said, run)| (vec![(*said).to_owned()], vec![*run]));
            (layer, ways.collect::<Vec<_>>())
        };
        let all = |layer, said| of_layer(layer, &[(said, [0, 5])]);
        let config_agrees = |theirs: &Value| agrees(theirs, &config);
        let check = |theirs: &[(u16, _)], ours: &[(u16, _)]| {
            let of = |layers: &[(u16, _)]| -> Quantized { layers.iter().cloned().collect() };
            let theirs = agreement(&config, &shared, &NONE, &of(theirs));
            check(&theirs, config_agrees, &shared, &NONE, &of(ours))
        };
        let (four, eight) = ("affine of bits 4", "affine of bits 8");
        let mixed = [all(0, four), all(1, eight)];
        check(&mixed, &mixed).unwrap();
        // A host that has none of a layer, or of it other experts, tells nothing of the other's.
        check(&[all(0, four)], &[all(1, eight)]).unwrap();
        check(&[], &[all(1, eight)]).unwrap();
        check(
            &[of_layer(1, &[(four, [0, 2])])],
            &[of_layer(1, &[(eight, [3, 5])])],
        )
        .unwrap();
        for ours in [
            all(1, eight),
            of_layer(1, &[(four, [0, 2]), (eight, [3, 5])]),
        ] {
            let error = check(&[all(0, four), all(1, four)], &[all(0, four), ours]).unwrap_err();
            assert_matches!(
                cause(&error),
                AgreementError::Expert {
                    key: ExpertKey { layer: 1, .. },
                    ..
                }
            );
        }
    }

    /// What a device can't run others may; a device that is lost ends the build.
    #[test]
    fn a_lost_device_does_not_only_refuse_an_expert() {
        let layer = |source| Err(BuildError::Expert(ExpertError::Layer { layer: 3, source }));
        let why = refusal(layer(Error::backend(Failed))).unwrap().unwrap();
        assert!(why.contains("layer 3's experts"), "{why}");
        assert_eq!(refusal(Ok(())).unwrap(), None);
        let lost = refusal(layer(Error::DeviceLost(Cause::new(Failed)))).unwrap_err();
        assert_matches!(
            lost,
            BuildError::Expert(ExpertError::Layer {
                source: Error::DeviceLost(_),
                ..
            })
        );
    }

    #[test]
    fn a_rank_lacks_what_the_placement_gives_it_from_layers_it_never_had() {
        // The routing rank has a layer 9 the serving rank lacks, and gives it one of its experts.
        let placement = Placement::by_rule(0, [(3, 4), (9, 2)], |key| u16::from(key.expert == 1));
        let has = |key: ExpertKey| key.layer == 3;
        let error = holds(&placement, 1, has).unwrap_err();
        assert_matches!(
            error,
            CannotRun::Missing {
                key: ExpertKey { layer: 9, .. },
                target: 1
            }
        );
        holds(&placement, 1, |_| true).unwrap();
        holds(&placement, 0, |key| key.expert != 1).unwrap();
    }

    #[test]
    fn a_rank_that_lacks_an_expert_its_placement_gives_it_fails() {
        let catalog = catalog();
        let layers = catalog.layers();
        let counts = layers.map(|(layer, experts)| (layer, experts.count()));
        let placement = Placement::by_rule(0, counts, |_| 0);
        holds(&placement, 0, |_| true).unwrap();
        let got = holds(&placement, 0, |key| key.expert == 0);
        assert_matches!(got, Err(CannotRun::Missing { target: 0, .. }));
    }

    /// Of a catalog's experts, which ones a rank runs with its weights' choices: those of the paletted affine format.
    #[cfg(all(feature = "backend-metal", feature = "quant-mlx", target_os = "macos"))]
    mod on_metal {
        use std::assert_matches;

        use rheon_backend_metal::Backend;
        use rheon_core::{
            DType,
            WeightArithmetic::{Fused, Rounded, Stored},
        };

        use crate::{
            builder::{
                BuildError,
                parts::{ExpertError, reads},
            },
            testing::paletted as fixture,
        };

        /// Expert 1 of two is paletted: products read it with any weights, decoded where they don't read it in place. Both need activations
        /// of their scales' type, which Metal reads.
        #[test]
        fn a_rank_runs_paletted_experts_with_any_weights_and_fails_for_scales_it_does_not_read() {
            let backend = Backend::new().unwrap();
            let catalog = fixture::experts(DType::BF16);
            let all = || fixture::KEYS;
            reads(
                &backend,
                &catalog,
                all(),
                &fixture::flat(&[Fused, Stored, Rounded]),
            )
            .unwrap();
            // Scales that Metal doesn't read, and scales of another type than the activations.
            for (scales, first) in [(DType::F16, "e0.gate"), (DType::F32, "e0.gate")] {
                let catalog = fixture::experts(scales);
                let got = reads(&backend, &catalog, all(), &fixture::flat(&[Fused]));
                assert_matches!(
                    got,
                    Err(BuildError::Expert(ExpertError::Matrix { name, .. }))
                        if name == first, "{scales:?}"
                );
                let got = reads(
                    &backend,
                    &catalog,
                    [fixture::KEYS[1]],
                    &fixture::flat(&[Fused]),
                );
                assert_matches!(got, Err(BuildError::Expert(ExpertError::Matrix{layout,..})) if layout.contains("Paletted"), "{scales:?}");
            }
        }

        /// Records of five matrices, the second and fourth plain and the others paletted, each with its own weights.
        #[test]
        fn records_of_both_kinds_run_with_their_own_choices() {
            let backend = Backend::new().unwrap();
            let matrices = ["gate", "bias_a", "up", "bias_b", "down"];
            let paletted = |name: &str| !name.contains("bias");
            let catalog =
                fixture::catalog_of::<fixture::Five>((), &matrices, DType::BF16, &paletted);
            let as_it_runs = fixture::Every(vec![[Fused, Stored, Rounded, Stored, Fused].into()]);
            reads(&backend, &catalog, fixture::KEYS, &as_it_runs).unwrap();
        }
    }
}
