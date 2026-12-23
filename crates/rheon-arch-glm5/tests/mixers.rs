//! GLM-5's attention described: each layer's description and the weights its profile chooses, the names it loads, what it reads apart,
//! the states it keeps, what it refuses before reading, its rounding by rows, and what ranks compare of it.

use std::{assert_matches, collections::BTreeSet, sync::Arc};

use rheon_arch_glm5::{
    AttentionKind, Checkpoint, Choices, Config, DeltaSpec, LatentSpec, Preset,
    mixers::{self, Delta, DeltaLayer, Latent, LatentLayer},
    testing::{
        self as made, HIDDEN,
        loaded::{self, TOKENS, catalog, config, drafting},
        steps,
    },
};
use rheon_backend_cpu::Backend;
use rheon_core::{
    DType, Dense, Error, Profile, QuantFormat, TensorFile, TensorSource, TensorView,
    WeightArithmetic::{Fused, Stored},
    ir::{Effect, StateUse, StepShape},
};
use rheon_decoder::spec::Difference;
use rheon_decoder::{
    NoFeed,
    spec::{
        Compared, Composed, Desc, LoadCx, LoadMixer, Name, Named as _, PlainSpec, Spec, TableSpec,
        Value, agree, tree,
    },
};
use rheon_layers::base::load::LoadError;
use rheon_layers::{
    attn::{Chunk, PooledIndex, Rounding},
    base::load::Loader,
    residual::NormRounding,
};
use rheon_mixers::{Either, Or};
use rheon_quant_mlx::Affine;
use rheon_testing::cause;

const PROFILES: [Profile; 2] = [Profile::Replay, Profile::Native];

/// The made-up model's attention, in GLM-5's two kinds.
type Attention = Either<Delta, Latent>;

/// The name of layer `layer`'s attention.
fn attention_of(layer: usize) -> String {
    format!("model.language_model.layers.{layer}.self_attn")
}

/// A source that reads nothing: a read fails the test.
struct Untouched;

impl TensorSource for Untouched {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        panic!("{name} was read");
    }
}

/// What loading has at hand on the CPU, for rows of a model of `c`, its tensors in `source` stored in `format`.
fn cx<'a, Q, T>(
    backend: &'a Backend,
    format: &'a Q,
    source: &'a T,
    c: &Config,
) -> LoadCx<'a, Backend, Q, T> {
    let loader = Loader {
        backend,
        format,
        source,
    };
    LoadCx::new(loader, c.dtype, c.hidden)
}

#[test]
fn each_layer_is_described_with_its_profiles_choices() {
    for profile in PROFILES {
        let c = drafting(DType::F32).with_profile(profile);
        let choices = Choices::new(&c);

        // The model's own layers, then the one that guesses.
        for layer in 0..c.layers.len() + c.drafts.len() {
            let described = mixers::attention(&c, layer).unwrap();
            match (c.kinds(layer).0, described) {
                (AttentionKind::Delta, Or::First(delta)) => {
                    let want = DeltaLayer {
                        params: c.delta,
                        arithmetic: choices.delta(),
                    };
                    assert_eq!(delta.layer(c.dtype, c.hidden), want, "{profile:?} {layer}");
                }
                (AttentionKind::Latent, Or::Second(latent)) => {
                    let want = LatentLayer {
                        params: c.latent,
                        arithmetic: choices.latent(),
                    };
                    assert_eq!(latent.layer(c.dtype, c.hidden), want, "{profile:?} {layer}");
                    assert_eq!(latent.query_rank, c.query_rank);
                }
                (kind, described) => panic!("layer {layer} of {kind:?} described as {described:?}"),
            }
        }
    }

    // In the native profile, heads' maps and the index's gate are as stored; the others fused.
    let native = config(DType::F32).with_profile(Profile::Native);
    let latent = LatentSpec::of(&native).unwrap().arithmetic;
    assert_eq!([latent.keys, latent.values, latent.gate], [Stored; 3]);
    assert_eq!([latent.q_a, latent.o, latent.query], [Fused; 3]);
}

/// The matrices of `tensors` under `under`, as format `Q` names the matrix each tensor is a part of.
fn matrices<Q: QuantFormat>(tensors: &TensorFile, under: &str) -> BTreeSet<String> {
    let under = format!("{under}.");
    (tensors.tensors.keys())
        .filter(|name| name.starts_with(&under))
        .filter_map(|name| Q::matrix_of(name))
        .map(String::from)
        .collect()
}

#[test]
fn the_specs_name_exactly_the_matrices_they_load() {
    let dense = made::weights();
    let fourbit = steps::Made::new(DType::BF16, steps::Format::FourBit);
    let models = [
        (
            drafting(DType::F32),
            &dense,
            matrices::<Dense> as fn(&_, &_) -> _,
        ),
        (
            steps::drafting(DType::BF16),
            fourbit.tensors(),
            matrices::<Affine>,
        ),
    ];

    for (c, tensors, matrices) in models {
        for layer in 0..c.layers.len() + c.drafts.len() {
            let under = attention_of(layer);
            let named: BTreeSet<String> = (mixers::attention(&c, layer).unwrap())
                .names(Some(&under))
                .into_iter()
                .collect();
            assert_eq!(named, matrices(tensors, &under), "{under}");

            // What is read as stored isn't named.
            let apart = [
                "A_log",
                "dt_bias",
                "compress_gate",
                "compress_ape",
                "k_norm.bias",
            ];
            for name in &named {
                assert!(!apart.iter().any(|part| name.ends_with(part)), "{name}");
            }
        }
    }
}

#[test]
fn the_index_gate_is_read_apart_and_unquantized() {
    let c = config(DType::F32);

    // A spec of one layer of each kind doesn't name the gate.
    let mut layer = 0;
    let spec = Spec::<Composed<Attention, NoFeed>>::new(HIDDEN)
        .joins(PlainSpec {
            eps: 1e-5,
            rounding: NormRounding::Twice,
        })
        .ends(TableSpec {
            vocab: made::VOCAB,
            logits: None,
            embedding: Name::under("embed_tokens"),
            head: Name::root("lm_head"),
            tied: false,
        })
        .last("norm")
        .within("model.language_model")
        .layers(2, |declaring| {
            let described = mixers::attention(&c, layer).unwrap();
            declaring
                .mixer(described, "self_attn")
                .after("input_layernorm");
            layer += 1;
        });
    let names = spec.resolve().unwrap().names();
    let index = format!("{}.indexer", attention_of(1));
    assert!(names.contains(&format!("{index}.wk")));
    assert!(!names.contains(&format!("{index}.index_kpool_compress_gate")));

    // A four-bit checkpoint loads, its gate stored as it is, which the format alone doesn't read.
    let c = steps::config(DType::BF16);
    let made = steps::Made::new(DType::BF16, steps::Format::FourBit);
    let format = steps::Format::FourBit.affine();
    let gate = format!("{index}.index_kpool_compress_gate");
    assert!(format.matrix(made.tensors(), &gate, None).is_err());
    let backend = Backend::new();
    let mut cx = cx(&backend, &format, made.tensors(), &c);
    let latent = LatentSpec::of(&c).unwrap();
    LoadMixer::<_, _, Latent>::load(&latent, &mut cx, &attention_of(1)).unwrap();
}

#[test]
fn delta_ranks_are_read_apart() {
    let load = |f_b: [usize; 2]| {
        // The gate's rank is 4, the decay's 2.
        let mut weights = made::weights();
        for layer in [0, 2] {
            let under = attention_of(layer);
            made::add(
                &mut weights,
                &format!("{under}.g_a_proj.weight"),
                &[4, HIDDEN],
            );
            made::add(&mut weights, &format!("{under}.g_b_proj.weight"), &[6, 4]);
            made::add(&mut weights, &format!("{under}.f_b_proj.weight"), &f_b);
        }
        let checkpoint = Checkpoint {
            format: &Dense,
            tensors: &weights,
        };
        let experts = (catalog(), loaded::experts::<Backend>());
        rheon_arch_glm5::load::<_, Preset<Dense>, _>(
            Arc::new(Backend::new()),
            config(DType::F32),
            checkpoint,
            experts,
        )
    };

    let model = load([6, 2]).unwrap();
    let logits = loaded::decode(&model, &mut loaded::sequence(&model), &TOKENS);
    assert_eq!(logits.len(), TOKENS.len() * made::VOCAB * 4);

    // The decay's second product at the gate's rank.
    let error = load([6, 4]).err();
    assert_matches!(
        cause::<LoadError>(&error.unwrap()),
        LoadError::Matrix { name, got: [6, 4], want: [6, 2] }
            if name == "model.language_model.layers.0.self_attn.f_b_proj"
    );
}

#[test]
fn states_are_one_written_use_of_each_kind() {
    let c = config(DType::F32);
    let backend = Backend::new();
    let cx = cx(&backend, &Dense, &Untouched, &c);
    let used = |effect| StateUse { state: 0, effect };
    let writes = used(Effect::Writes);

    for layer in [0, 1] {
        let described = mixers::attention(&c, layer).unwrap();
        let states =
            |uses: &[StateUse]| LoadMixer::<_, _, Attention>::states(&described, &cx, uses);

        // One use, written: the layer's own state.
        let want = match described {
            Or::First(delta) => Or::First(delta.layer(c.dtype, c.hidden).state().unwrap()),
            Or::Second(latent) => Or::Second(latent.layer(c.dtype, c.hidden).state().unwrap()),
        };
        assert_eq!(states(&[writes]).unwrap(), [want], "{layer}");

        // None, two, or one only read.
        let reads = [used(Effect::ReadsStep), used(Effect::ReadsKept)];
        for uses in [&[][..], &[writes, writes]] {
            assert_matches!(states(uses), Err(Error::Request(_)), "{layer}: {uses:?}");
        }
        for uses in [&reads[..1], &reads[1..]] {
            assert_matches!(
                states(uses),
                Err(Error::InvalidConfig(_)),
                "{layer}: {uses:?}"
            );
        }
    }
}

#[test]
fn descriptions_made_directly_are_checked_before_loading() {
    let c = config(DType::F32);
    let backend = Backend::new();
    let mut cx = cx(&backend, &Dense, &Untouched, &c);
    let writes = [StateUse {
        state: 0,
        effect: Effect::Writes,
    }];
    let most = 1 << 20;

    // Sizes of none or past 2²⁰, and products too large, of delta attention.
    let delta = DeltaSpec::of(&c);
    let deltas = [
        DeltaSpec { heads: 0, ..delta },
        DeltaSpec {
            dim: most + 1,
            ..delta
        },
        DeltaSpec {
            heads: most,
            dim: most,
            taps: most,
            ..delta
        },
    ];
    for spec in deltas {
        assert_matches!(spec.check(), Err(Error::InvalidConfig(_)), "{spec:?}");
        let loaded = LoadMixer::<_, _, Delta>::load(&spec, &mut cx, "delta");
        assert_matches!(loaded.err(), Some(Error::InvalidConfig(_)), "{spec:?}");
        let states = LoadMixer::<_, _, Delta>::states(&spec, &cx, &writes);
        assert_matches!(states, Err(Error::InvalidConfig(_)), "{spec:?}");
    }

    // The same of latent attention, and an index that ranks part of a block.
    let latent = LatentSpec::of(&c).unwrap();
    let index = |change: fn(&mut PooledIndex)| {
        let mut index = latent.index;
        change(&mut index);
        LatentSpec { index, ..latent }
    };
    let latents = [
        LatentSpec { heads: 0, ..latent },
        LatentSpec {
            latent: most + 1,
            ..latent
        },
        LatentSpec {
            heads: most,
            query: most,
            value: most,
            latent: most,
            ..latent
        },
        index(|i| i.block = 0),
        index(|i| i.topk = 5),
    ];
    for spec in latents {
        assert_matches!(spec.check(HIDDEN), Err(Error::InvalidConfig(_)), "{spec:?}");
        let loaded = LoadMixer::<_, _, Latent>::load(&spec, &mut cx, "latent");
        assert_matches!(loaded.err(), Some(Error::InvalidConfig(_)), "{spec:?}");
        let states = LoadMixer::<_, _, Latent>::states(&spec, &cx, &writes);
        assert_matches!(states, Err(Error::InvalidConfig(_)), "{spec:?}");
    }

    // An index that leaves out each row's unfinished block isn't supported.
    let untailed = index(|i| i.tail = false);
    let loaded = LoadMixer::<_, _, Latent>::load(&untailed, &mut cx, "latent");
    assert_matches!(loaded.err(), Some(Error::Unsupported(_)));
}

#[test]
fn replay_rounds_by_rows_up_to_sixteen() {
    let layer = |profile| {
        let c = config(DType::F32).with_profile(profile);
        LatentSpec::of(&c).unwrap().layer(c.dtype, c.hidden)
    };
    let (replay, native) = (layer(Profile::Replay), layer(Profile::Native));
    let topk = replay.params.index.unwrap().topk;
    let chunk = |rounding| Chunk { rows: 1, rounding };
    // Row by row from `start`: as dense, up to `topk` places, then by the index.
    let by_rows = |start: usize, rows: usize| -> Vec<Chunk> {
        (start..start + rows)
            .map(|at| {
                chunk(if at < topk {
                    Rounding::Staged
                } else {
                    Rounding::Once
                })
            })
            .collect()
    };

    // A prompt chunk of up to 16 tokens rounds row by row; a longer one in stages, whole.
    let prefill = |tokens| StepShape::Prefill { tokens };
    assert_eq!(replay.chunks(prefill(16), 0, 16), by_rows(0, 16));
    let whole = Chunk {
        rows: 17,
        rounding: Rounding::Staged,
    };
    assert_eq!(replay.chunks(prefill(17), 0, 17), [whole]);

    // A chunk is long by its tokens, not its rows: 16 tokens with the row that waited are still rounded row by row.
    assert_eq!(replay.chunks(prefill(16), 8, 17), by_rows(8, 17));

    // The row whose place is `topk` is the last in stages.
    assert_eq!(
        by_rows(topk - 1, 2),
        [chunk(Rounding::Staged), chunk(Rounding::Once)]
    );

    // Decoded and checked rows, row by row.
    let decode = StepShape::Decode { sequences: 1 };
    assert_eq!(replay.chunks(decode, topk - 1, 1), by_rows(topk - 1, 1));
    assert_eq!(replay.chunks(decode, topk, 1), by_rows(topk, 1));
    let verify = StepShape::Verify { draft: 2 };
    assert_eq!(replay.chunks(verify, 2, 3), by_rows(2, 3));

    // Natively, every row rounds once, in one chunk.
    let once = Chunk {
        rows: 17,
        rounding: Rounding::Once,
    };
    assert_eq!(native.chunks(prefill(17), 0, 17), [once]);
}

/// `tree` as another rank reads it.
fn sent(tree: &Value) -> Value {
    serde_json::from_str(&tree.to_string()).unwrap()
}

/// A change to a description of piece `P`, and the path of the setting it changes under `settings`.
type Change<P> = (&'static str, fn(&mut Desc<P>));

/// Checks that `changes`, each alone, make `desc`'s tree differ from its own, at the change's path.
fn told_apart<P: Compared>(desc: &Desc<P>, changes: &[Change<P>]) {
    let here = tree::<P>(desc);
    agree(&here, &sent(&here)).unwrap();
    for (path, change) in changes {
        let mut other = desc.clone();
        change(&mut other);
        let error = agree(&here, &sent(&tree::<P>(&other))).unwrap_err();
        assert_eq!(cause::<Difference>(&error).path, format!("settings.{path}"));
    }
}

#[test]
fn ranks_compare_every_size_and_choice() {
    let c = config(DType::F32);

    told_apart::<Delta>(
        &DeltaSpec::of(&c),
        &[
            ("heads", |d| d.heads += 1),
            ("dim", |d| d.dim += 1),
            ("taps", |d| d.taps += 1),
            ("bound", |d| d.bound = -4.0),
            ("norm_eps", |d| d.norm_eps = 1e-6),
            ("arithmetic", |d| d.arithmetic.profile = Profile::Native),
            ("arithmetic", |d| d.arithmetic.q = Fused),
            ("arithmetic", |d| d.arithmetic.k = Fused),
            ("arithmetic", |d| d.arithmetic.v = Fused),
            ("arithmetic", |d| d.arithmetic.f_a = Fused),
            ("arithmetic", |d| d.arithmetic.f_b = Fused),
            ("arithmetic", |d| d.arithmetic.g_a = Fused),
            ("arithmetic", |d| d.arithmetic.g_b = Fused),
            ("arithmetic", |d| d.arithmetic.b = Fused),
            ("arithmetic", |d| d.arithmetic.o = Fused),
        ],
    );

    told_apart::<Latent>(
        &LatentSpec::of(&c).unwrap(),
        &[
            ("heads", |l| l.heads += 1),
            ("query", |l| l.query += 1),
            ("value", |l| l.value += 1),
            ("latent", |l| l.latent += 1),
            ("norm_eps", |l| l.norm_eps = 1e-6),
            ("index.heads", |l| l.index.heads += 1),
            ("index.dim", |l| l.index.dim += 1),
            ("index.topk", |l| l.index.topk += 2),
            ("index.block", |l| l.index.block += 1),
            ("index.tail", |l| l.index.tail = false),
            ("query_rank", |l| l.query_rank = None),
            ("arithmetic", |l| l.arithmetic.profile = Profile::Native),
            ("arithmetic", |l| l.arithmetic.q_a = Fused),
            ("arithmetic", |l| l.arithmetic.q_b = Fused),
            ("arithmetic", |l| l.arithmetic.kv_a = Fused),
            ("arithmetic", |l| l.arithmetic.keys = Fused),
            ("arithmetic", |l| l.arithmetic.values = Fused),
            ("arithmetic", |l| l.arithmetic.o = Fused),
            ("arithmetic", |l| l.arithmetic.query = Fused),
            ("arithmetic", |l| l.arithmetic.key = Fused),
            ("arithmetic", |l| l.arithmetic.weight = Fused),
            ("arithmetic", |l| l.arithmetic.gate = Fused),
        ],
    );
}
