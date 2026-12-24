//! Gated streams, attention whose reading an index picks, and norms kept less one, described: the matrices a spec of them names, the
//! states an index keeps and refuses, and their weights as they load.

use std::{assert_matches, sync::Arc};

use rheon_backend_cpu::{Backend, Matrix};
use rheon_core::{
    DType, Dense, Error, TensorDesc, TensorFile,
    ir::{Effect, StateUse},
};
use rheon_decoder::spec::LayerLoadError;
use rheon_decoder::{
    Gated,
    spec::{
        AttentionSpec, Composed, GatedSpec, GatedStreamsSpec, GroupedSpec, HeadSizes, IndexedSpec,
        LoadCx, LoadReading, LoadShortcut, LoadTokenMixer, Name, NormWeight, Spec, TableSpec,
    },
};
use rheon_layers::residual::ResidualError;
use rheon_layers::{
    attn::{AttendParams, Frequencies, PooledIndex, Scaling, Softmax, sources::All},
    base::{Linear, Product, load::Loader},
    ffn::SwigluArithmetic,
    residual::GatedStreams,
};
use rheon_mixers::{Attention, Grouped, Indexed, IndexedParams, NoNorms, Rotary};
use rheon_testing::cause;
use rheon_testing::values;

const HIDDEN: usize = 8;

fn heads() -> HeadSizes {
    HeadSizes {
        heads: 2,
        key_heads: 1,
        key: 4,
        value: 4,
        scale: 0.5,
    }
}

fn frequencies() -> Frequencies {
    Frequencies {
        dim: 4,
        theta: 10_000.0,
        scaling: Scaling::None,
    }
}

fn index() -> IndexedSpec {
    let index = PooledIndex {
        heads: 2,
        dim: 4,
        topk: 4,
        block: 2,
        tail: true,
    };
    IndexedSpec::new(index, frequencies(), 1e-6)
}

/// Attention of plain keys, `keyed` or not, read as `reading` says.
fn attention<A>(reading: A, keyed: bool) -> AttentionSpec<GroupedSpec, A, (), (), Frequencies> {
    AttentionSpec {
        heads: heads(),
        shift: 0,
        keys: GroupedSpec {
            keyed,
            ..GroupedSpec::default()
        },
        reading,
        combine: (),
        norms: (),
        rotation: frequencies(),
    }
}

fn used(effect: Effect) -> StateUse {
    StateUse { state: 0, effect }
}

/// `values` as `dtype` under `name`.
fn put(file: &mut TensorFile, name: &str, dtype: DType, shape: &[usize], values: &[f32]) {
    let desc = TensorDesc::new(dtype, shape);
    file.insert(name.into(), desc, values::bytes(dtype, values))
        .unwrap();
}

/// `count` made-up values.
fn made(count: usize) -> Vec<f32> {
    #[expect(clippy::cast_precision_loss, reason = "small")]
    (0..count).map(|i| (i % 7) as f32 / 8.0 - 0.25).collect()
}

/// What loads from `file` onto `backend`, rows of `f32`.
fn loading<'a>(
    backend: &'a Backend,
    file: &'a TensorFile,
) -> LoadCx<'a, Backend, Dense, TensorFile> {
    let loader = Loader {
        backend,
        format: &Dense,
        source: file,
    };
    LoadCx::new(loader, DType::F32, HIDDEN)
}

#[test]
fn gated_streams_name_an_entrys_injection_and_not_the_last_merges() {
    type Streamed = Composed<Attention, Gated, GatedStreams>;
    let spec = Spec::<Streamed>::new(HIDDEN)
        .joins(GatedStreamsSpec::new(4, 2, 1e-6))
        .ends(TableSpec {
            vocab: 16,
            logits: None,
            embedding: Name::under("embed_tokens"),
            head: Name::root("lm_head"),
            tied: false,
        })
        .layers(1, |layer| {
            layer
                .token_mixer(attention((), true), "self_attn")
                .after("attn_hyper_connection");
            (layer.feed(GatedSpec::new(16, SwigluArithmetic::DEFAULT), "mlp"))
                .after("mlp_hyper_connection");
        })
        .last("hyper_connection_mixer")
        .within("model");
    let names: Vec<String> = spec.resolve().unwrap().names().into_iter().collect();

    let mut want = vec!["lm_head".to_owned(), "model.embed_tokens".into()];
    let layer = "model.layers.0";
    let products = ["q", "k", "v", "o"].map(|p| format!("{layer}.self_attn.{p}_proj"));
    let feed = ["gate", "up", "down"].map(|p| format!("{layer}.mlp.{p}_proj"));
    want.extend(products.into_iter().chain(feed));
    // Each entry's mixer injects; the last merge's doesn't.
    let mixer = ["hc_norm", "input_mix_weight_down", "input_mix_weight_up"];
    for entry in ["attn_hyper_connection", "mlp_hyper_connection"] {
        let parts = mixer.iter().chain(&["block_inject_weight"]);
        want.extend(parts.map(|part| format!("{layer}.{entry}.{part}")));
    }
    want.extend(mixer.map(|part| format!("model.hyper_connection_mixer.{part}")));
    want.sort();
    assert_eq!(names, want);
}

#[test]
fn an_index_writes_its_state_and_attention_over_all_rows_may_read_anothers() {
    type IndexedAttention = Attention<Grouped, Indexed, Softmax, NoNorms, Rotary>;
    type AllRows = Attention<Grouped, All, Softmax, NoNorms, Rotary>;
    let (backend, file) = (Backend::new(), TensorFile::default());
    let cx = loading(&backend, &file);

    // An index writes its pooled rows beside the keys; a run that only reads them is refused.
    let indexed = attention(index(), true);
    let states =
        |effect| LoadTokenMixer::<_, _, IndexedAttention>::states(&indexed, &cx, &[used(effect)]);
    let [(keys, pooled)] = <[_; 1]>::try_from(states(Effect::Writes).unwrap()).unwrap();
    let attend = AttendParams {
        dtype: DType::F32,
        heads: 2,
        key_heads: 1,
        key: 4,
        value: 4,
        scale: 0.5,
    };
    let settings = IndexedParams {
        index: index().index,
        rotated: 4,
        eps: 1e-6,
    };
    assert_eq!(keys, Grouped::state(&attend, None).unwrap());
    assert_eq!(pooled, Indexed::state(DType::F32, &settings).unwrap());
    for effect in [Effect::ReadsStep, Effect::ReadsKept] {
        assert_matches!(
            cause::<LayerLoadError>(&states(effect).unwrap_err()),
            LayerLoadError::IndexWrite
        );
    }

    // Attention over all rows that makes no keys reads another layer's, keeping nothing of its own.
    let reads = attention((), false);
    for effect in [Effect::ReadsStep, Effect::ReadsKept] {
        let states = LoadTokenMixer::<_, _, AllRows>::states(&reads, &cx, &[used(effect)]).unwrap();
        assert!(states.is_empty(), "{effect:?}");
    }
    let writes = LoadTokenMixer::<_, _, AllRows>::states(&reads, &cx, &[used(Effect::Writes)]);
    assert_matches!(writes, Err(Error::Request(_)));
}

#[test]
fn a_norm_kept_less_one_loads_as_it_is_applied() {
    let mut file = TensorFile::default();
    put(&mut file, "norm.weight", DType::BF16, &[2], &[0.5, -0.25]);
    let backend = Backend::new();
    let cx = loading(&backend, &file);

    let loaded = |norm: NormWeight| {
        values::floats(DType::F32, &norm.load(&cx, "norm", 2).unwrap().to_bytes())
    };
    assert_eq!(loaded(NormWeight::AsApplied), [0.5, -0.25]);
    assert_eq!(loaded(NormWeight::LessOne), [1.5, 0.75]);
}

#[test]
fn an_index_reads_its_queries_and_key_of_one_matrix_and_turns_by_the_attentions_table() {
    let mut file = TensorFile::default();
    let rows = (2 + 1) * 4;
    put(
        &mut file,
        "a.indexer.index_qk_proj.weight",
        DType::F32,
        &[rows, HIDDEN],
        &made(rows * HIDDEN),
    );
    for norm in ["q_layernorm", "k_layernorm"] {
        put(
            &mut file,
            &format!("a.indexer.{norm}.weight"),
            DType::F32,
            &[4],
            &[0.0, 0.5, 1.0, -1.0],
        );
    }
    let backend = Backend::new();
    let mut cx = loading(&backend, &file);
    let attend = AttendParams {
        dtype: DType::F32,
        heads: 2,
        key_heads: 1,
        key: 4,
        value: 4,
        scale: 0.5,
    };
    let spec = IndexedSpec {
        norm: NormWeight::LessOne,
        ..index()
    };

    let (params, weights) =
        LoadReading::<_, _, Indexed>::load(&spec, &mut cx, &attend, "a").unwrap();
    assert_eq!((params.rotated, params.index), (4, spec.index));
    let applied = values::floats(DType::F32, &weights.k_norm.to_bytes());
    assert_eq!(applied, [1.0, 1.5, 2.0, 0.0]);
    // The queries' rows, then the key's.
    let shape =
        |product: &Product<Matrix, Backend>| Linear::<Dense>::shape(&backend, &product.matrix);
    assert_eq!(shape(&weights.queries), [2 * 4, HIDDEN]);
    assert_eq!(shape(&weights.key), [4, HIDDEN]);
    // One table, the attention's.
    assert!(Arc::ptr_eq(
        &weights.frequencies,
        &cx.table(&frequencies()).unwrap()
    ));

    // An index whose heads turn wider than they are is refused.
    let wide = IndexedSpec {
        frequencies: Frequencies {
            dim: 6,
            ..frequencies()
        },
        ..index()
    };
    let refused = LoadReading::<_, _, Indexed>::load(&wide, &mut cx, &attend, "a");
    assert_matches!(refused.map(|_| ()), Err(Error::Request(_)));
}

#[test]
fn a_mixer_of_the_streams_is_kept_in_its_type_where_its_matrices_share_one() {
    let (streams, rank) = (2, 3);
    let wide = streams * HIDDEN;
    let file_of = |inject: DType| {
        let mut file = TensorFile::default();
        for name in ["entry", "last"] {
            put(
                &mut file,
                &format!("{name}.hc_norm.weight"),
                DType::F32,
                &[wide],
                &made(wide),
            );
            put(
                &mut file,
                &format!("{name}.input_mix_weight_down.weight"),
                DType::BF16,
                &[rank, wide],
                &made(rank * wide),
            );
            put(
                &mut file,
                &format!("{name}.input_mix_weight_up.weight"),
                DType::BF16,
                &[wide, rank],
                &made(rank * wide),
            );
        }
        put(
            &mut file,
            "entry.block_inject_weight.weight",
            inject,
            &[streams, wide],
            &made(streams * wide),
        );
        file
    };
    let spec = GatedStreamsSpec {
        norm: NormWeight::LessOne,
        ..GatedStreamsSpec::new(streams, rank, 1e-6)
    };
    let backend = Backend::new();

    // An entry injects; the last merge doesn't, and reads no injection.
    let file = file_of(DType::BF16);
    let mut cx = loading(&backend, &file);
    let entry = LoadShortcut::<_, _, GatedStreams>::entry(&spec, &mut cx, "entry").unwrap();
    let last = LoadShortcut::<_, _, GatedStreams>::last(&spec, &mut cx, "last").unwrap();
    assert_eq!((entry.stored, entry.inject.is_some()), (DType::BF16, true));
    assert_eq!((last.stored, last.inject.is_some()), (DType::BF16, false));
    let norm = values::floats(DType::F32, &last.norm.to_bytes());
    let want: Vec<f32> = made(wide).iter().map(|w| 1.0 + w).collect();
    assert_eq!(norm, want);

    // Matrices of two types are widened to `f32`.
    let file = file_of(DType::F32);
    let mut widened = loading(&backend, &file);
    let entry = LoadShortcut::<_, _, GatedStreams>::entry(&spec, &mut widened, "entry").unwrap();
    assert_eq!(entry.stored, DType::F32);
    assert_eq!(entry.down.to_bytes().len(), rank * wide * 4);
}

#[test]
fn streams_or_a_rank_of_none_are_refused_before_anything_is_read() {
    let (backend, file) = (Backend::new(), TensorFile::default());
    let mut cx = loading(&backend, &file);
    for (streams, rank) in [(0, 3), (2, 0)] {
        let spec = GatedStreamsSpec::new(streams, rank, 1e-6);
        let entry = LoadShortcut::<_, _, GatedStreams>::entry(&spec, &mut cx, "entry");
        let last = LoadShortcut::<_, _, GatedStreams>::last(&spec, &mut cx, "last");
        for loaded in [entry, last] {
            assert_matches!(
                cause::<ResidualError>(&loaded.map(drop).unwrap_err()),
                ResidualError::Gated { .. },
                "{streams} streams, rank {rank}"
            );
        }
    }
}
