//! Experts declared for their records alone (`Spec::declare_records`): taken wherever experts are asked for, their weights chosen and
//! told, while no part runs them and the decoder loads nothing of them; a catalog may lack them where they are optional, but holds them
//! whole and of their settings where it has them; and ranks compare them by their kind, key and expert alone.

use std::{assert_matches, error::Error as _, sync::Arc};

use rheon_backend_cpu::Backend;
use rheon_core::{
    CombineOrder, Dense, Error, ExpertArithmetic, ExpertCatalog, RecordArithmetic, Result,
    TensorFile, WeightArithmetic, records::RecordError,
};
use rheon_decoder::spec::CatalogMismatch;
use rheon_decoder::spec::Difference;
use rheon_decoder::spec::ResolveError;
use rheon_decoder::{
    Gated, NoDraft, NoTokens, ProductsOf, Table,
    spec::{
        self, ComparedChoices, Composed, ExpertsSpec, GatedSpec, Name, OfScoresSpec, Passed,
        PlainSpec, Resolved, RouteSpec, RoutedExperts, RouterSpec, RoutesSpec, Spec, TableSpec,
        build_with,
    },
};
use rheon_experts::Resident;
use rheon_layers::ffn::SwigluParams;
use rheon_layers::{
    ffn::SwigluArithmetic,
    moe::{Best, Normalize, OfScores, Parted, Softmax, Swiglu},
    residual::{NormRounding, Plain},
};
use rheon_mixers::Attention;
use rheon_testing::cause;

use made::{
    Experts,
    alone::{self, COUNT, HIDDEN, VOCAB},
    expert_tensors,
};

mod made;

const INNER: usize = 4;
const PROMPT: [u32; 5] = [3, 1, 4, 5, 9];
const DECODED: [u32; 2] = [2, 6];

/// The key of the experts declared for their records alone, after the layer's.
const RECORDS: u16 = 1;

type Choices = Composed<
    Attention,
    Gated,
    Plain,
    Table,
    NoTokens,
    NoDraft,
    RoutedExperts<Swiglu, Parted<Softmax, Best, OfScores>>,
>;
type Built = spec::Built<Choices, Backend, Dense, Resident<Backend>>;

/// Experts `inner` wide, named as the made-up model names its records, choosing `weights`.
fn expert(inner: usize, weights: WeightArithmetic) -> GatedSpec {
    GatedSpec {
        names: ["gate", "up", "down"].map(String::from),
        weights,
        ..GatedSpec::new(inner, SwigluArithmetic::DEFAULT)
    }
}

/// The experts of the layer that runs: routed by `layers.0.router`, required.
fn running() -> ExpertsSpec<GatedSpec> {
    ExpertsSpec {
        router: RouterSpec {
            name: "router".into(),
            ..RouterSpec::default()
        },
        ..ExpertsSpec::new(expert(INNER, WeightArithmetic::Stored))
    }
}

/// Experts declared for their records alone: `inner` wide, choosing `weights`, which a checkpoint may lack.
fn dormant(inner: usize, weights: WeightArithmetic) -> ExpertsSpec<GatedSpec> {
    ExpertsSpec {
        optional: true,
        ..ExpertsSpec::new(expert(inner, weights))
    }
}

/// The same, stored.
fn dormant_of(inner: usize) -> ExpertsSpec<GatedSpec> {
    dormant(inner, WeightArithmetic::Stored)
}

/// The made-up model of one layer of experts alone, its running experts `layer`, and what `declare` declares first, before its layer.
fn described(
    layer: &ExpertsSpec<GatedSpec>,
    declare: impl FnOnce(&mut Spec<Choices>),
) -> Spec<Choices> {
    let routes = RoutesSpec {
        experts: COUNT,
        top: 2,
        route: RouteSpec {
            rounded: false,
            order: CombineOrder::ExpertId,
            weigh: OfScoresSpec {
                normalize: Normalize::Always,
                epsilon: 0.0,
                scale: 1.0,
                rounded: false,
            },
            pick: (),
        },
    };
    let embedding = Name::root("embed");
    let mut spec = Spec::new(HIDDEN)
        .routes(routes)
        .joins(PlainSpec {
            eps: 1e-6,
            rounding: NormRounding::Once,
        })
        .ends(TableSpec {
            vocab: VOCAB,
            logits: None,
            embedding: embedding.clone(),
            head: embedding,
            tied: true,
        });
    declare(&mut spec);
    spec.layers(1, |declaring| {
        declaring.experts(layer.clone(), "").after("norm");
    })
    .last("norm")
}

/// The made-up model with `records` declared for their records alone under `extra`, numbered [`RECORDS`], before its layer.
fn with_records(records: ExpertsSpec<GatedSpec>) -> Spec<Choices> {
    described(&running(), |spec| {
        spec.declare_records(records, Name::root("extra"), RECORDS);
    })
}

/// The made-up model's tensors, and of the experts declared for their records alone those of `held`, `inner` wide.
fn tensors(held: &[usize], inner: usize) -> TensorFile {
    let mut file = alone::swiglu_tensors(&alone::swiglu(INNER));
    for (name, tensor) in expert_tensors(&alone::swiglu(inner), COUNT).tensors {
        let record = name.strip_prefix("0.").unwrap();
        let expert: usize = record.split('.').next().unwrap().parse().unwrap();
        if held.contains(&expert) {
            file.tensors
                .insert(format!("extra.experts.{record}"), tensor);
        }
    }
    file
}

/// The catalog of `resolved`'s experts that `file` holds, with gaps for the others.
fn held(resolved: &Resolved<Choices>, file: &TensorFile) -> Result<ExpertCatalog<Experts>> {
    let experts = resolved.experts()?;
    ExpertCatalog::held(
        &Dense,
        file,
        experts.iter().map(|(names, params)| (names, *params)),
    )
}

/// The model that `spec` describes of `file`, its experts those of `catalog`, or else those `file` holds, all held.
fn built(
    spec: Spec<Choices>,
    file: &TensorFile,
    catalog: Option<ExpertCatalog<Experts>>,
) -> Result<Built> {
    let resolved = spec.resolve()?.typed(&Dense, file)?;
    let catalog = match catalog {
        Some(catalog) => catalog,
        None => held(&resolved, file)?,
    };
    let catalog = Arc::new(catalog);
    let store = alone::held(&catalog, file);
    build_with(
        resolved,
        Arc::new(Backend::new()),
        &Dense,
        file,
        (catalog, store),
    )
}

/// What the model that `spec` describes gives of `file`, its experts those `file` holds.
fn scores(spec: Spec<Choices>, file: &TensorFile) -> Result<Vec<u32>> {
    let model = built(spec, file, None)?;
    let start = |model: &Built| model.state().unwrap();
    Ok(alone::scores(
        (&model, model.config()),
        start,
        [&PROMPT, &DECODED],
    ))
}

/// The catalog of what `file` holds of the experts that `spec` describes.
fn catalog(spec: Spec<Choices>, file: &TensorFile) -> ExpertCatalog<Experts> {
    let resolved = spec.resolve().unwrap().typed(&Dense, file).unwrap();
    held(&resolved, file).unwrap()
}

#[test]
fn experts_declared_for_their_records_alone_are_taken_where_experts_are_asked_for_and_run_nowhere()
{
    let plain = described(&running(), |_| {}).resolve().unwrap();
    let records = with_records(dormant_of(INNER));

    // Declared first, as a declaration of their own; nothing else changes: no part, no state, no name that loading reads, though they
    // have no entry into the streams.
    assert_eq!(records.declarations().len(), 2);
    let resolved = records.resolve().unwrap();
    assert_eq!(resolved.layout(), plain.layout());
    assert_eq!(resolved.declared(), [1]);
    assert_eq!(resolved.writers(), plain.writers());
    assert_eq!(resolved.names(), plain.names());
    assert_eq!(resolved.experts_order(), [0]);
    assert!(!resolved.runs_experts(RECORDS));

    // Their records, by key, under their name from the root.
    let layers = resolved.layer_names().unwrap();
    let keys: Vec<u16> = layers.iter().map(|layer| layer.layer).collect();
    assert_eq!(keys, [0, RECORDS]);
    assert_eq!(layers[1].experts[3][2], "extra.experts.3.down");
    assert!(layers[1].optional);
    assert!(resolved.records().unwrap().contains("extra.experts.0.gate"));
}

#[test]
fn experts_declared_for_their_records_alone_choose_their_weights_and_are_told_them() {
    let fused = RecordArithmetic::from([WeightArithmetic::Fused; 3]);
    let resolved = with_records(dormant(INNER, WeightArithmetic::Fused))
        .rows(alone::T)
        .resolve()
        .unwrap();

    // The plan's choice and what a serving rank is told, as of experts that run; the running layer's stays as stored.
    assert_eq!(resolved.arithmetic(ProductsOf::Experts(RECORDS)), fused);
    let told = |key| ExpertArithmetic::<Experts>::expert_arithmetic(&resolved, key);
    assert_eq!(told(RECORDS), [fused]);
    assert_eq!(told(0), [RecordArithmetic::default()]);

    // Their settings are known beside the others'.
    let params = resolved.expert_params().unwrap();
    assert_eq!(params.keys().copied().collect::<Vec<_>>(), [0, RECORDS]);
    assert_eq!(params[&RECORDS].intermediate, INNER);
}

#[test]
fn a_catalog_may_lack_optional_records_alone_but_holds_them_whole_and_of_their_settings() {
    let want = scores(described(&running(), |_| {}), &tensors(&[], INNER)).unwrap();
    assert_ne!(want, Vec::<u32>::new());
    let records = || with_records(dormant_of(INNER));

    // Absent or whole, the model gives its bytes, the records declared before its layer.
    for held in [&[][..], &[0, 1, 2, 3]] {
        let file = tensors(held, INNER);
        assert_eq!(scores(records(), &file).unwrap(), want, "{held:?}");
    }

    // Some of them alone: refused, naming the first missing.
    let got = built(records(), &tensors(&[1, 3], INNER), None).map(drop);
    assert_matches!(got, Err(Error::Request(cause)) if matches!(cause.source().and_then(|e| e.downcast_ref()), Some(RecordError::Gap { layer: 1,expert:0,.. })));

    // Of other settings than they are described with.
    let wider = tensors(&[0, 1, 2, 3], 6);
    let other = catalog(with_records(dormant_of(6)), &wider);
    let got = built(records(), &wider, Some(other)).map(drop);
    let error = got.unwrap_err();
    let mismatch = cause::<CatalogMismatch<SwigluParams>>(&error);
    assert_eq!(mismatch.layer, 1);
    assert_eq!(mismatch.actual_params.intermediate, 6);
    assert_eq!(mismatch.expected_params.intermediate, INNER);

    // Required, absent: refused.
    let required = with_records(ExpertsSpec {
        optional: false,
        ..dormant_of(INNER)
    });
    let file = tensors(&[], INNER);
    let without = catalog(described(&running(), |_| {}), &file);
    let got = built(required, &file, Some(without)).map(drop);
    assert_matches!(got, Err(Error::Request(cause)) if matches!(cause.source().and_then(|e| e.downcast_ref()), Some(RecordError::MissingLayer { layer: 1 })));

    // Experts that run, optional and absent, are refused all the same.
    let optional = ExpertsSpec {
        optional: true,
        ..running()
    };
    let mut lacking = tensors(&[0, 1, 2, 3], INNER);
    lacking
        .tensors
        .retain(|name, _| !name.starts_with("layers.0.experts."));
    let spec = described(&optional, |spec| {
        spec.declare_records(dormant_of(INNER), Name::root("extra"), RECORDS);
    });
    let got = built(spec, &lacking, None).map(drop);
    assert_matches!(
        got, Err(Error::Request(cause))
            if matches!(cause.source().and_then(|e| e.downcast_ref()), Some(RecordError::MissingLayer { layer: 0 }))
    );
}

#[test]
fn experts_declared_to_run_may_be_missing_whole_while_nothing_runs_them() {
    let want = scores(described(&running(), |_| {}), &tensors(&[], INNER)).unwrap();

    // Optional experts declared with an entry into the streams, which is there, and none of their records.
    let mut file = tensors(&[], INNER);
    let norm = file.tensors["norm.weight"].clone();
    file.tensors.insert("extra_norm.weight".into(), norm);
    let declared = || {
        let mut part = None;
        let spec = described(&running(), |spec| {
            let (name, entry) = (Name::root("extra"), Name::root("extra_norm"));
            part = Some(spec.declare_experts(dormant_of(INNER), name, entry, RECORDS));
        });
        (spec, part.unwrap())
    };

    // Run nowhere, they may be missing whole; run, they are required.
    assert_eq!(scores(declared().0, &file).unwrap(), want);
    let (mut spec, part) = declared();
    spec.run_part(part, None, Passed::default()).unwrap();
    let got = built(spec, &file, None).map(drop);
    assert_matches!(got, Err(Error::Request(cause)) if matches!(cause.source().and_then(|e| e.downcast_ref()), Some(RecordError::MissingLayer { layer: 1 })));
}

#[test]
fn records_alone_are_numbered_apart_from_every_other_experts() {
    // Numbered as the layer's.
    let twice = described(&running(), |spec| {
        spec.declare_records(dormant_of(INNER), Name::root("extra"), 0);
    });
    let error = twice.resolve().unwrap_err();
    assert_matches!(
        cause::<ResolveError>(&error),
        ResolveError::Duplicate { layer: 0 }
    );

    // Without the spec's routes.
    let mut unrouted = Spec::<Choices>::new(HIDDEN)
        .joins(PlainSpec {
            eps: 1e-6,
            rounding: NormRounding::Once,
        })
        .ends(TableSpec {
            vocab: VOCAB,
            logits: None,
            embedding: Name::root("embed"),
            head: Name::root("embed"),
            tied: true,
        })
        .last("norm");
    unrouted.declare_records(dormant_of(INNER), Name::root("extra"), RECORDS);
    let error = unrouted.resolve().unwrap_err();
    assert_matches!(cause::<ResolveError>(&error), ResolveError::Routes);
}

#[test]
fn ranks_compare_records_alone_by_their_kind_key_and_expert() {
    let compared =
        |spec: Spec<Choices>| <Choices as ComparedChoices>::compared(&spec.resolve().unwrap());
    let here = compared(with_records(dormant_of(INNER)));

    // Held otherwise: named elsewhere, required, routed by another router read otherwise; still alike.
    let held = ExpertsSpec {
        records: "switch".into(),
        router: RouterSpec {
            name: "gate".into(),
            rounded: true,
            pick: Some("bias".into()),
        },
        optional: false,
        ..dormant_of(INNER)
    };
    let there = described(&running(), |spec| {
        spec.declare_records(held, Name::under("elsewhere"), RECORDS);
    });
    spec::agree(&here, &compared(there)).unwrap();

    // Of other weights, or numbered otherwise.
    let fused = compared(with_records(dormant(INNER, WeightArithmetic::Fused)));
    let error = spec::agree(&here, &fused).unwrap_err();
    assert!(
        cause::<Difference>(&error)
            .path
            .starts_with("declarations.0.records.settings"),
        "{error}"
    );
    let renumbered = described(&running(), |spec| {
        spec.declare_records(dormant_of(INNER), Name::root("extra"), 7);
    });
    let error = spec::agree(&here, &compared(renumbered)).unwrap_err();
    assert!(
        cause::<Difference>(&error)
            .path
            .starts_with("declarations.0.key"),
        "{error}"
    );

    // Experts declared to run, though none does, aren't records alone.
    let declared = described(&running(), |spec| {
        let (name, entry) = (Name::root("extra"), Name::root("extra_norm"));
        spec.declare_experts(dormant_of(INNER), name, entry, RECORDS);
    });
    let error = spec::agree(&here, &compared(declared)).unwrap_err();
    assert!(
        cause::<Difference>(&error)
            .path
            .starts_with("declarations.0"),
        "{error}"
    );
}
