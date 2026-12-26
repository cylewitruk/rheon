//! The crate's expert and picks: in a whole model, GLM-5's spec with pieces of its own, built in code and through the builder, with
//! experts stored in two ways, and split over two emulated hosts.

use std::{assert_matches, sync::Arc};

use foreign_expert::{Squared, SquaredParams, experts_of, spec};
use rheon_arch_glm5::ConfigError;
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Activations, Backend as _, CombineOrder, Completion as _, DType, Dense, Expert as _,
    ExpertCatalog, ExpertKey, Picks, Priority, Queue as _, RecordArithmetic, Records as _,
    RouteRow, Routing, Sequence, TensorFile, ir::StepShape,
};
use rheon_experts::{OnDemand, SourceReader};
use rheon_layers::moe::{
    ByParts, MoeCombine as _, PickRows, RunsExperts, Sum, pick_order, request,
};

use rheon_testing::cause;

use common::{
    EXPERTS, HIDDEN, INNER, Mine, SLOTS, TOP, built, checkpoint, config, expert, run_with, values,
};

mod common;

fn params() -> SquaredParams {
    SquaredParams {
        activations: Activations {
            dtype: DType::F32,
            width: HIDDEN,
        },
        inner: INNER,
    }
}

fn layer() -> (Arc<ExpertCatalog<Mine>>, TensorFile) {
    let mut weights = TensorFile::default();
    let mut names = Vec::new();
    for e in 0..EXPERTS {
        expert(&mut weights, &e.to_string(), e);
        names.push(["up", "offset", "down"].map(|p| format!("{e}.{p}")).into());
    }
    let mut catalog = ExpertCatalog::default();
    catalog.add(&Dense, &weights, 0, params(), &names).unwrap();
    (Arc::new(catalog), weights)
}

/// What expert `expert` makes of `x`, from its definition.
fn plain(expert: usize, x: &[f32]) -> Vec<f32> {
    let matrix = |part: &str, len| values(&format!("{expert}.{part}.weight"), len);
    let product = |m: &[f32], x: &[f32]| -> Vec<f32> {
        let rows = m.chunks(x.len());
        rows.map(|m| m.iter().zip(x).map(|(m, x)| m * x).sum())
            .collect()
    };
    let up = product(&matrix("up", INNER * HIDDEN), x);
    let offset = matrix("offset", INNER);
    let act: Vec<f32> = up
        .iter()
        .zip(&offset)
        .map(|(u, o)| (u + o).max(0.0))
        .map(|u| u * u)
        .collect();
    product(&matrix("down", HIDDEN * INNER), &act)
}

fn route() -> Routing {
    let row = |ids: [u16; 2], weights: [f32; 2]| RouteRow {
        ids: ids.into(),
        weights: weights.into(),
    };
    Routing {
        rows: vec![row([3, 0], [0.25, 0.5]), row([4, 3], [1.0, 2.0])],
        order: CombineOrder::ExpertId,
    }
}

#[test]
fn experts_stored_in_two_ways_run_whole_and_split() {
    let (catalog, weights) = layer();
    let records = catalog.layer(0).unwrap();
    assert_eq!(records.layouts().len(), 2);
    let size = |expert| records.of(ExpertKey { layer: 0, expert }).unwrap().size();
    assert!(size(1) < size(0));

    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let store = || {
        let reader = SourceReader::new(Arc::clone(&catalog), weights.clone());
        OnDemand::new(Arc::new(Backend::new()), SLOTS, reader).unwrap()
    };
    let x = values("x", 2 * HIDDEN);
    let input = Buffer::from_f32s(&x);
    let (route, rows) = (route(), params().activations);
    let none = RecordArithmetic::default();

    let whole = store();
    let mut batch = queue.batch();
    let experts = request(&whole, 0, &Picks::all(&route), Priority::Demand).unwrap();
    let mut out = backend.alloc(&rows.rows(2)).unwrap();
    <ByParts as RunsExperts<Backend, Mine>>::block(
        &backend,
        &mut batch,
        records.params(),
        records,
        &none,
        &input,
        &route,
        experts,
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let got = out.to_f32s();

    // As the definition says.
    for (row, (route, got)) in route.rows.iter().zip(got.chunks(HIDDEN)).enumerate() {
        let mut want = vec![0.0_f32; HIDDEN];
        for (&id, weight) in route.ids.iter().zip(&route.weights) {
            let made = plain(id.into(), &x[row * HIDDEN..][..HIDDEN]);
            want.iter_mut()
                .zip(made)
                .for_each(|(w, m)| *w += weight * m);
        }
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-5 * w.abs().max(1.0), "{got:?} {want:?}");
        }
    }

    // Two hosts, each with its own store: one has the even experts, the other the odd ones.
    let hosts = [store(), store()];
    let mut batch = queue.batch();
    let parts: Vec<_> = hosts
        .iter()
        .zip([0, 1])
        .map(|(store, odd)| {
            let picks = Picks::select(&route, |id| id % 2 == odd);
            let experts = request(store, 0, &picks, Priority::Demand).unwrap();
            let picks = pick_order(&experts);
            let mut made = backend.alloc(&rows.rows(picks.len())).unwrap();
            <ByParts as RunsExperts<Backend, Mine>>::experts(
                &backend,
                &mut batch,
                records.params(),
                records,
                &none,
                &input,
                experts,
                &mut made,
            )
            .unwrap();
            (picks, made)
        })
        .collect();
    let parts: Vec<_> = parts
        .iter()
        .map(|(picks, rows)| PickRows { picks, rows })
        .collect();
    let mut split = backend.alloc(&rows.rows(2)).unwrap();
    backend
        .moe_combine(
            &mut batch,
            &Squared::activations(&params()),
            &route,
            &parts,
            Sum::Weighted,
            &mut split,
        )
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(out.to_bytes(), split.to_bytes());
}

#[test]
fn a_whole_model_runs_with_the_crates_own_parts() {
    let model = built(&config(), &checkpoint());
    let tokens: [u32; 3] = [3, 1, 4];
    // Each sequence has as many tokens. The router may be told other tokens than the model is.
    let run_with = |shape, sequences: &mut [&mut Sequence<_, Backend>], tokens: &[u32], told| {
        run_with((&model, model.config()), shape, sequences, tokens, told)
    };
    let run = |shape, sequence: &mut Sequence<_, Backend>, tokens: &[u32]| {
        run_with(shape, &mut [sequence], tokens, None)
    };
    let mut whole = Sequence::new(model.state().unwrap());
    let (picked, logits) = run(StepShape::Prefill { tokens: 3 }, &mut whole, &tokens);
    let want: Vec<Vec<u16>> = tokens
        .iter()
        .map(|&t| experts_of(t as usize, TOP, EXPERTS).collect())
        .collect();
    assert_eq!(picked, want);
    assert!(logits.iter().all(|v| v.is_finite()) && logits.iter().any(|v| *v != 0.0));

    // Word by word, the same picks and the same scores.
    let mut one = Sequence::new(model.state().unwrap());
    let decoded: Vec<_> = tokens
        .iter()
        .map(|&t| run(StepShape::Decode { sequences: 1 }, &mut one, &[t]))
        .collect();
    assert_eq!(
        decoded.iter().flat_map(|d| d.0.clone()).collect::<Vec<_>>(),
        want
    );
    assert_eq!(
        decoded.iter().flat_map(|d| d.1.clone()).collect::<Vec<_>>(),
        logits
    );

    // Two sequences in one step, whose routers read other tokens.
    let mut pair = [(); 2].map(|()| Sequence::new(model.state().unwrap()));
    let [a, b] = &mut pair;
    let shape = StepShape::Decode { sequences: 2 };
    let (picked, _) = run_with(shape, &mut [a, b], &[3, 1], Some(&[7, 2]));
    let want: Vec<Vec<u16>> = [7, 2].map(|t| experts_of(t, TOP, EXPERTS).collect()).into();
    assert_eq!(picked, want);
}

/// Composed through the builder, over its tensors in memory, the model gives the bytes of the one built in code.
#[cfg(unix)]
#[test]
fn through_the_builder_it_is_the_model_built_in_code() {
    use rheon::{Engine, family::Tensors, settings::Layers, testing::cores};
    use rheon_core::capability::ExactOn;

    fn exact<A: ExactOn<Backend>>(_: &A) {}

    let (config, weights) = (config(), checkpoint());
    let mut ready = Engine::composed(spec(&config).unwrap())
        .with_tensors(Tensors::of(weights.clone()).stored_as::<Dense>())
        .on(&cores())
        .with_settings(
            Layers::new()
                .change("store.gib=1")
                .and_then(|layers| layers.change(&format!("store.slots={SLOTS}")))
                .unwrap()
                .settings()
                .unwrap(),
        )
        .build()
        .unwrap();
    let composed = ready.engine().model();
    exact(composed);
    let by_code = built(&config, &weights);

    // A prompt, then a word, each read by both.
    let tokens: [u32; 4] = [3, 1, 4, 1];
    let mut sequences = (
        Sequence::new(composed.state().unwrap()),
        Sequence::new(by_code.state().unwrap()),
    );
    for (shape, read) in [
        (StepShape::Prefill { tokens: 3 }, &tokens[..3]),
        (StepShape::Decode { sequences: 1 }, &tokens[3..]),
    ] {
        let got = run_with(
            (composed, composed.config()),
            shape,
            &mut [&mut sequences.0],
            read,
            None,
        );
        let want = run_with(
            (&by_code, by_code.config()),
            shape,
            &mut [&mut sequences.1],
            read,
            None,
        );
        assert_eq!(got.0, want.0);
        let bits = |logits: &[f32]| logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got.1), bits(&want.1));
    }
    ready.finish(Ok(())).unwrap();
}

/// Settings that don't make sense together, as a router of no experts, are refused before any table of tokens is made.
#[test]
fn experts_that_are_none_are_refused() {
    let mut none = config();
    none.router.experts = 0;
    let refused = spec(&none).map(drop).unwrap_err();
    assert_matches!(
        cause(&refused),
        ConfigError::Sizes {
            what: "a model",
            ..
        }
    );
}
