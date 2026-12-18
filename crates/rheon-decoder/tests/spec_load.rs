//! Models described in code, resolved, loaded and built: their parts' states numbered and checked, each declaration loaded once
//! however many parts run it and its weights shared by them, rotation tables made once each, and what can't be resolved or loaded
//! refused.

use std::{
    alloc::{self, GlobalAlloc, System},
    assert_matches,
    borrow::Cow,
    cell::{Cell, RefCell},
    collections::BTreeMap,
    marker::PhantomData,
    ptr,
    sync::Arc,
};

use rheon_backend_cpu::Backend;
use rheon_core::{
    Architecture as _, DType, Dense, Drive as _, Error, Sequence, TensorDesc, TensorFile,
    TensorSource, TensorView,
    ir::{Effect, PlanCtx, StateUse, StepShape},
    lower::Arch,
};
use rheon_decoder::{
    Decoder, DraftJoin, DraftLayout, Ends, Feed, Gated, KeptOf, Layout, Model as _, NoFeed,
    NoTokens, StreamJoin, Table, Uses, Work,
    spec::{
        self, AttentionSpec, Choices, ComparedChoices as _, Composed, Describe, GatedSpec,
        GroupedSpec, HeadSizes, InMemory, Layer, LoadCx, LoadMixer, LoadedDeclaration, Name, Named,
        Passed, PlainSpec, Resolved, Running, Spec, StreamJoinSpec, TableSpec, UsedState, build,
        load,
    },
};
use rheon_layers::{
    attn::{Frequencies, Scaling, Softmax, sources::All},
    ffn::SwigluArithmetic,
    residual::{NormRounding, Plain, ResidualKind},
};
use rheon_mixers::{Attention, Grouped, Mixer, NoNorms, NoRotation};
use rheon_states::{self, KeptPaired, RowTensor, RowsParams};

mod made;

/// Attention and a gated feed, as Llama is.
type Llamalike = Composed<Attention>;

/// A model of Llama's choices, described in code.
type Described = Decoder<spec::Described<Llamalike, Dense>, Backend>;

/// What a sequence of it keeps.
type KeptStates = rheon_states::States<Backend, KeptOf<spec::Described<Llamalike, Dense>, Backend>>;

/// Attention without a rotation, alone.
type Unturned = Composed<Attention<Grouped, All, Softmax, NoNorms, NoRotation>, NoFeed>;

const HIDDEN: usize = 8;
const VOCAB: usize = 11;
const INNER: usize = 16;

fn frequencies(theta: f64) -> Frequencies {
    Frequencies {
        dim: 4,
        theta,
        scaling: Scaling::None,
    }
}

fn heads() -> HeadSizes {
    HeadSizes {
        heads: 2,
        key_heads: 1,
        key: 4,
        value: 4,
        scale: 0.5,
    }
}

fn attention_of<R>(rotation: R, keyed: bool) -> AttentionSpec<GroupedSpec, (), (), (), R> {
    AttentionSpec {
        heads: heads(),
        shift: 0,
        keys: GroupedSpec {
            keyed,
            ..GroupedSpec::default()
        },
        reading: (),
        combine: (),
        norms: (),
        rotation,
    }
}

fn attention() -> AttentionSpec<GroupedSpec, (), (), (), Frequencies> {
    attention_of(frequencies(10_000.0), true)
}

fn plain() -> PlainSpec {
    PlainSpec {
        eps: 1e-6,
        rounding: NormRounding::Twice,
    }
}

fn ends() -> TableSpec {
    TableSpec {
        vocab: VOCAB,
        logits: None,
        embedding: Name::under("embed_tokens"),
        head: Name::root("lm_head"),
        tied: true,
    }
}

/// An empty spec of its settings.
fn spec<C: rheon_decoder::spec::Choices<Shortcut = rheon_layers::residual::Plain>>() -> Spec<C>
where
    rheon_decoder::spec::Desc<C::Ends>: From<TableSpec>,
{
    Spec::<C>::new(HIDDEN)
        .joins(plain())
        .ends(ends().into())
        .last("norm")
        .within("model")
}

/// Made-up `f32`s of `shape` under `name`.
fn put(file: &mut TensorFile, name: &str, shape: &[usize]) {
    let count: usize = shape.iter().product();
    let seed: usize = name.bytes().map(usize::from).sum();
    let bytes = (0..count)
        .flat_map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "small")]
            let value = ((seed * 7 + i * 13) % 31) as f32 / 31.0 - 0.5;
            value.to_le_bytes()
        })
        .collect();
    file.tensors
        .insert(name.into(), (TensorDesc::new(DType::F32, shape), bytes));
}

/// Weights of `layers` layers of attention and a feed, and the ends, under the names a Llama has.
fn weights(layers: usize) -> TensorFile {
    let mut file = TensorFile::default();
    for n in 0..layers {
        let layer = format!("model.layers.{n}");
        for (part, shape) in [
            ("q_proj", [8, HIDDEN]),
            ("k_proj", [4, HIDDEN]),
            ("v_proj", [4, HIDDEN]),
            ("o_proj", [HIDDEN, 8]),
        ] {
            put(
                &mut file,
                &format!("{layer}.self_attn.{part}.weight"),
                &shape,
            );
        }
        for (part, shape) in [
            ("gate_proj", [INNER, HIDDEN]),
            ("up_proj", [INNER, HIDDEN]),
            ("down_proj", [HIDDEN, INNER]),
        ] {
            put(&mut file, &format!("{layer}.mlp.{part}.weight"), &shape);
        }
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            put(&mut file, &format!("{layer}.{norm}.weight"), &[HIDDEN]);
        }
    }
    put(&mut file, "model.norm.weight", &[HIDDEN]);
    put(&mut file, "model.embed_tokens.weight", &[VOCAB, HIDDEN]);
    file
}

/// A source that counts the reads of each tensor.
struct Counted(TensorFile, RefCell<BTreeMap<String, usize>>);

impl TensorSource for Counted {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        *self.1.borrow_mut().entry(name.into()).or_default() += 1;
        self.0.tensor(name)
    }
}

fn layer<C: Choices<Mixer = Attention, Feed = Gated>>(declaring: &mut Layer<'_, C>) {
    declaring
        .mixer(attention(), "self_attn")
        .after("input_layernorm");
    declaring
        .feed(GatedSpec::new(INNER, SwigluArithmetic::DEFAULT), "mlp")
        .after("post_attention_layernorm");
}

fn resolved_of(spec: Spec<Llamalike>) -> Resolved<Llamalike> {
    spec.resolve().unwrap()
}

#[test]
fn an_ordinary_model_resolves_to_a_part_a_run_and_a_state_a_mixer() {
    let resolved = resolved_of(spec::<Llamalike>().layers(2, layer));
    let writes = |state| {
        Work::Mixer(rheon_decoder::Uses::from(StateUse {
            state,
            effect: Effect::Writes,
        }))
    };
    assert_eq!(
        resolved.layout(),
        &[writes(0), Work::Feed(()), writes(1), Work::Feed(())]
    );
    assert_eq!(resolved.declared(), [0, 1, 2, 3]);
    assert_eq!(resolved.writers(), [0, 2]);

    // Loaded: the row type the embedding is stored in, a state's settings a mixer, a declaration each.
    let loaded = load(&resolved, &Backend::new(), &Dense, &weights(2), &InMemory).unwrap();
    assert_eq!(loaded.dtype, DType::F32);
    assert_eq!((loaded.states.len(), loaded.declarations.len()), (2, 4));
}

#[test]
fn layers_run_twice_load_once_and_keep_a_state_a_run() {
    let source = |spec: Spec<Llamalike>| {
        let counted = Counted(weights(2), RefCell::default());
        let loaded = load(
            &resolved_of(spec),
            &Backend::new(),
            &Dense,
            &counted,
            &InMemory,
        )
        .unwrap();
        (
            loaded.states.len(),
            loaded.declarations.len(),
            counted.1.into_inner(),
        )
    };
    let once = {
        let mut spec = spec::<Llamalike>();
        let layers = spec.declare_layers(2, layer);
        spec.run(&layers).unwrap();
        source(spec)
    };
    let twice = {
        let mut spec = spec::<Llamalike>();
        let layers = spec.declare_layers(2, layer);
        spec.run(&layers).unwrap();
        spec.run(&layers).unwrap();
        let resolved = spec.resolve().unwrap();
        assert_eq!(resolved.layout().len(), 8);
        assert_eq!(resolved.declared(), [0, 1, 2, 3, 0, 1, 2, 3]);
        assert_eq!(resolved.writers(), [0, 2, 4, 6]);
        let counted = Counted(weights(2), RefCell::default());
        let loaded = load(&resolved, &Backend::new(), &Dense, &counted, &InMemory).unwrap();
        (
            loaded.states.len(),
            loaded.declarations.len(),
            counted.1.into_inner(),
        )
    };
    // Four states, four declarations, every tensor read as often as for one pass, norms included.
    assert_eq!((twice.0, twice.1), (4, 4));
    assert_eq!(once.0, 2);
    assert_eq!(twice.2, once.2);
    assert!(
        twice
            .2
            .contains_key("model.layers.1.post_attention_layernorm.weight")
    );
}

#[test]
fn a_rotation_table_is_made_once_for_its_frequencies() {
    let tables = |thetas: [f64; 2]| {
        let mut spec = spec::<Llamalike>();
        for (n, theta) in thetas.into_iter().enumerate() {
            let piece = attention_of(frequencies(theta), true);
            let handle = spec.declare_mixer(
                piece,
                &format!("layers.{n}.self_attn"),
                &format!("layers.{n}.input_layernorm"),
            );
            spec.run_part(handle, None, Passed::default()).unwrap();
        }
        let resolved = spec.resolve().unwrap();
        let loaded = load(&resolved, &Backend::new(), &Dense, &weights(2), &InMemory).unwrap();
        let [first, second] = &loaded.declarations[..] else {
            unreachable!("two declarations");
        };
        let (LoadedDeclaration::Mixer(_, first, _), LoadedDeclaration::Mixer(_, second, _)) =
            (first, second)
        else {
            unreachable!("mixers");
        };
        Arc::ptr_eq(&first.rotation, &second.rotation)
    };
    assert!(tables([10_000.0, 10_000.0]));
    assert!(!tables([10_000.0, 500_000.0]));

    // None without a rotation.
    let mut spec = spec::<Unturned>();
    let handle = spec.declare_mixer(
        attention_of((), true),
        "layers.0.self_attn",
        "layers.0.input_layernorm",
    );
    spec.run_part(handle, None, Passed::default()).unwrap();
    let loaded = load(
        &spec.resolve().unwrap(),
        &Backend::new(),
        &Dense,
        &weights(1),
        &InMemory,
    )
    .unwrap();
    assert_eq!(loaded.declarations.len(), 1);
}

/// A spec of one mixer a run, each run given `states`, or a state of its own; its mixers keyed if `keyed`.
fn runs(given: &[Option<Vec<UsedState>>], keyed: &[bool]) -> Spec<Llamalike> {
    let mut spec = spec::<Llamalike>();
    for (n, (states, &keyed)) in given.iter().zip(keyed).enumerate() {
        let piece = attention_of(frequencies(10_000.0), keyed);
        let handle = spec.declare_mixer(
            piece,
            &format!("layers.{n}.self_attn"),
            &format!("layers.{n}.input_layernorm"),
        );
        spec.run_part(handle, states.clone(), Passed::default())
            .unwrap();
    }
    spec
}

fn named(name: &str, effect: Effect) -> UsedState {
    UsedState::named(name, effect)
}

#[test]
fn states_are_numbered_as_their_writers_run_and_checked_by_who_writes_them() {
    // A state of its own, then a named one: each numbered as its writer runs.
    let resolved = runs(
        &[None, Some(vec![named("keys", Effect::Writes)])],
        &[true, true],
    )
    .resolve()
    .unwrap();
    assert_eq!(resolved.writers(), [0, 1]);
    assert_eq!(
        (resolved.state("keys"), resolved.state("other")),
        (Some(1), None)
    );

    // Read in the step after its writer; what is kept, before it. Both load, a part that keeps nothing writing none.
    for readers in [
        [
            Some(vec![named("keys", Effect::Writes)]),
            Some(vec![named("keys", Effect::ReadsStep)]),
        ],
        [
            Some(vec![named("keys", Effect::ReadsKept)]),
            Some(vec![named("keys", Effect::Writes)]),
        ],
    ] {
        // The writer makes keys; the reader makes none.
        let keyed = readers.each_ref().map(|states| {
            states
                .as_ref()
                .is_some_and(|states| states[0].effect == Effect::Writes)
        });
        let resolved = runs(&readers, &keyed).resolve().unwrap();
        assert_eq!(resolved.state("keys"), Some(0));
        let loaded = load(&resolved, &Backend::new(), &Dense, &weights(2), &InMemory).unwrap();
        assert_eq!(loaded.states.len(), 1);
    }

    // Refused: read in the step before its writer, two writers, a state used twice by one part, a state that no part writes, a state
    // of a part's own read.
    for (given, reason) in [
        (
            vec![
                Some(vec![named("keys", Effect::ReadsStep)]),
                Some(vec![named("keys", Effect::Writes)]),
            ],
            "part 0 reads state `keys` in the step before its writer runs",
        ),
        (
            vec![
                Some(vec![named("keys", Effect::Writes)]),
                Some(vec![named("keys", Effect::Writes)]),
            ],
            "state `keys` written by two parts",
        ),
        (
            vec![Some(vec![
                named("keys", Effect::Writes),
                named("keys", Effect::ReadsKept),
            ])],
            "part 0 uses state `keys` twice",
        ),
        (
            vec![None, Some(vec![named("keys", Effect::ReadsKept)])],
            "part 1 uses state `keys`, which no part writes",
        ),
        (
            vec![Some(vec![UsedState {
                effect: Effect::ReadsKept,
                ..UsedState::own()
            }])],
            "part 0 reads a state of its own, which it can only write",
        ),
    ] {
        let keyed = vec![true; given.len()];
        assert_matches!(
            runs(&given, &keyed).resolve().map(|_| ()),
            Err(Error::InvalidConfig(m)) if m == reason,
            "{given:?}"
        );
    }

    // A mixer that keeps no keys of its own, run writing one, is refused as it loads.
    let resolved = runs(&[None], &[false]).resolve().unwrap();
    assert_matches!(
        load(&resolved, &Backend::new(), &Dense, &weights(1), &InMemory).map(|_| ()),
        Err(Error::InvalidConfig(_))
    );
}

#[test]
fn states_of_their_own_and_named_ones_are_numbered_together_as_their_writers_run() {
    // DeepSeek-V4.1's shape: each layer writes a window of its own; the first writes entries that the others read in the step.
    let entries = |effect| named("entries", effect);
    let given = [
        Some(vec![UsedState::own(), entries(Effect::Writes)]),
        Some(vec![UsedState::own(), entries(Effect::ReadsStep)]),
        Some(vec![UsedState::own(), entries(Effect::ReadsStep)]),
    ];
    let resolved = runs(&given, &[true; 3]).resolve().unwrap();

    // The first's window and entries, then each later window, numbered in turn; the entries read by their number.
    let used = |state, effect| StateUse { state, effect };
    let mixer = |states: [StateUse; 2]| {
        Work::Mixer(Uses {
            states: states.into(),
            reads: Vec::new(),
            writes: Vec::new(),
        })
    };
    assert_eq!(
        resolved.layout(),
        &[
            mixer([used(0, Effect::Writes), used(1, Effect::Writes)]),
            mixer([used(2, Effect::Writes), used(1, Effect::ReadsStep)]),
            mixer([used(3, Effect::Writes), used(1, Effect::ReadsStep)]),
        ]
    );
    assert_eq!(resolved.writers(), [0, 0, 1, 2]);
    assert_eq!(resolved.state("entries"), Some(1));
}

#[test]
fn a_layer_run_again_that_writes_a_named_state_and_states_given_to_a_feed_are_refused() {
    // A layer whose mixer writes a named state, run `passes` times.
    let run = |passes: usize| {
        let mut spec = spec::<Llamalike>();
        let layers = spec.declare_layers(1, |declaring| {
            declaring
                .mixer(attention(), "self_attn")
                .after("input_layernorm")
                .uses([named("keys", Effect::Writes)]);
        });
        for _ in 0..passes {
            spec.run(&layers).unwrap();
        }
        spec.resolve()
    };
    // Run once, it resolves; run again, it writes that state twice.
    assert_eq!(run(1).unwrap().state("keys"), Some(0));
    assert_matches!(
        run(2).map(|_| ()),
        Err(Error::InvalidConfig(m)) if m == "state `keys` written by two parts"
    );

    // States given to a feed.
    let given = spec::<Llamalike>().layers(1, |declaring| {
        layer(declaring);
        declaring.uses([]);
    });
    assert_matches!(
        given.resolve().map(|_| ()),
        Err(Error::InvalidConfig(m)) if m == "part 1, of kind Feed, is given states: only a mixer's are"
    );
}

#[test]
fn values_are_numbered_as_they_are_written_and_those_that_dont_resolve_are_refused() {
    let mixer = |spec: &mut Spec<Llamalike>, n: usize, reads: &[&str], writes: &[&str]| {
        let handle = spec.declare_mixer(
            attention(),
            &format!("layers.{n}.self_attn"),
            &format!("layers.{n}.input_layernorm"),
        );
        let passed = Passed {
            reads: reads.iter().map(|&value| value.into()).collect(),
            writes: writes.iter().map(|&value| value.into()).collect(),
        };
        spec.run_part(handle, None, passed).unwrap();
    };
    let refused = |spec: Spec<Llamalike>, reason: &str| {
        assert_matches!(spec.resolve().map(|_| ()), Err(Error::InvalidConfig(m)) if m == reason);
    };

    // Numbered as written, whatever they are named; read by their numbers.
    let mut passing = spec::<Llamalike>();
    mixer(&mut passing, 0, &[], &["picks", "candidates"]);
    mixer(&mut passing, 1, &["candidates"], &["after"]);
    let resolved = passing.resolve().unwrap();
    assert_eq!(resolved.values(), ["picks", "candidates", "after"]);
    assert_eq!(
        (resolved.value("after"), resolved.value("other")),
        (Some(2), None)
    );
    let Work::Mixer(uses) = &resolved.layout()[1] else {
        unreachable!("a mixer")
    };
    assert_eq!((&uses.reads[..], &uses.writes[..]), (&[1][..], &[2][..]));

    // A value read before it is written, or written twice.
    let mut early = spec::<Llamalike>();
    mixer(&mut early, 0, &["picks"], &["picks"]);
    refused(
        early,
        "part 0 reads value `picks`, which no part before it writes",
    );
    let mut twice = spec::<Llamalike>();
    for n in 0..2 {
        mixer(&mut twice, n, &[], &["picks"]);
    }
    refused(twice, "value `picks` written twice");
}

#[test]
fn ranks_compare_states_and_values_by_number_not_by_name() {
    // A mixer that writes a state and a value, and one that reads both, the state as `effect` says.
    let compared = |state: &str, value: &str, effect: Effect| {
        let mut spec = spec::<Llamalike>();
        for (n, effect) in [Effect::Writes, effect].into_iter().enumerate() {
            let handle = spec.declare_mixer(
                attention_of(frequencies(10_000.0), n == 0),
                &format!("layers.{n}.self_attn"),
                &format!("layers.{n}.input_layernorm"),
            );
            let passed = match effect {
                Effect::Writes => Passed {
                    reads: Vec::new(),
                    writes: vec![value.into()],
                },
                _ => Passed {
                    reads: vec![value.into()],
                    writes: Vec::new(),
                },
            };
            let states = vec![named(state, effect)];
            spec.run_part(handle, Some(states), passed).unwrap();
        }
        Llamalike::compared(&spec.resolve().unwrap())
    };

    // Renamed consistently, the same tree; read otherwise, another.
    let here = compared("keys", "picks", Effect::ReadsStep);
    assert_eq!(compared("first", "chosen", Effect::ReadsStep), here);
    spec::agree(&here, &compared("first", "chosen", Effect::ReadsStep)).unwrap();
    assert_matches!(
        spec::agree(&here, &compared("keys", "picks", Effect::ReadsKept)),
        Err(Error::InvalidConfig(_))
    );
}

#[test]
fn settings_that_dont_resolve_are_refused() {
    let refused = |spec: Spec<Llamalike>| {
        assert_matches!(spec.resolve().map(|_| ()), Err(Error::InvalidConfig(_)));
    };

    // A feed that passes values.
    let mut passing = spec::<Llamalike>();
    let feed = passing.declare_feed(
        GatedSpec::new(INNER, SwigluArithmetic::DEFAULT),
        "layers.0.mlp",
        "layers.0.post_attention_layernorm",
    );
    passing
        .run_part(
            feed,
            None,
            Passed {
                reads: Vec::new(),
                writes: vec!["picks".into()],
            },
        )
        .unwrap();
    refused(passing);

    // A part without its entry's name.
    refused(spec::<Llamalike>().layers(1, |declaring| {
        declaring.mixer(attention(), "self_attn");
    }));

    // No ends, shortcut or last merge.
    refused(
        Spec::<Llamalike>::new(HIDDEN)
            .joins(plain())
            .last("norm")
            .layers(1, layer),
    );
    refused(
        Spec::<Llamalike>::new(HIDDEN)
            .ends(ends())
            .last("norm")
            .layers(1, layer),
    );
    refused(
        Spec::<Llamalike>::new(HIDDEN)
            .joins(plain())
            .ends(ends())
            .layers(1, layer),
    );
}

#[test]
fn a_model_of_mixers_alone_loads_without_a_feed() {
    type Mixers = Composed<Attention, NoFeed, rheon_layers::residual::Plain, Table>;
    let spec = spec::<Mixers>().layers(2, |declaring| {
        declaring
            .mixer(attention(), "self_attn")
            .after("input_layernorm");
    });
    let loaded = load(
        &spec.resolve().unwrap(),
        &Backend::new(),
        &Dense,
        &weights(2),
        &InMemory,
    )
    .unwrap();
    assert_eq!((loaded.states.len(), loaded.declarations.len()), (2, 2));
}

#[test]
fn rotations_of_another_width_than_keys_are_refused_before_loading() {
    let mut odd = attention();
    odd.rotation.dim = 2;
    let spec = spec::<Llamalike>().layers(1, |declaring| {
        declaring
            .mixer(odd.clone(), "self_attn")
            .after("input_layernorm");
    });
    let loaded = load(
        &spec.resolve().unwrap(),
        &Backend::new(),
        &Dense,
        &weights(1),
        &InMemory,
    );
    assert_matches!(loaded.map(|_| ()), Err(Error::InvalidConfig(_)));
}

#[test]
fn one_keyed_attention_writes_its_keys_in_one_run_and_reads_them_in_another() {
    let mut spec = spec::<Llamalike>();
    let handle = spec.declare_mixer(
        attention(),
        "layers.0.self_attn",
        "layers.0.input_layernorm",
    );
    let writes = vec![named("keys", Effect::Writes)];
    spec.run_part(handle, Some(writes), Passed::default())
        .unwrap();
    let reads = vec![named("keys", Effect::ReadsStep)];
    spec.run_part(handle, Some(reads), Passed::default())
        .unwrap();
    let loaded = load(
        &spec.resolve().unwrap(),
        &Backend::new(),
        &Dense,
        &weights(1),
        &InMemory,
    )
    .unwrap();
    assert_eq!((loaded.states.len(), loaded.declarations.len()), (1, 1));
}

/// A probe of as many states as it says it keeps.
#[derive(Clone, Debug, PartialEq)]
pub struct Keeping(usize);

impl Describe for made::Probe {
    type Description = Keeping;
}

/// It reads no weights.
impl Named for Keeping {
    fn names(&self, _: Option<&str>) -> Vec<String> {
        Vec::new()
    }
}

impl LoadMixer<Backend, Dense, made::Probe> for Keeping {
    fn states<T: TensorSource>(
        &self,
        cx: &LoadCx<'_, Backend, Dense, T>,
        _: &[StateUse],
    ) -> rheon_core::Result<Vec<RowsParams>> {
        let row = RowTensor {
            dtype: cx.dtype,
            width: HIDDEN,
        };
        let params = RowsParams {
            tensors: vec![row],
            window: None,
        };
        Ok(vec![params; self.0])
    }

    fn load<T: TensorSource>(
        &self,
        _: &mut LoadCx<'_, Backend, Dense, T>,
        _: &str,
    ) -> rheon_core::Result<(usize, ())> {
        Ok((0, ()))
    }
}

#[test]
fn a_mixer_keeps_exactly_the_states_its_run_writes() {
    type Probed = Composed<made::Probe, NoFeed>;
    // A run writing `writes` states of its own, of a mixer that keeps `kept`.
    let loads = |writes: usize, kept: usize| {
        let mut spec = spec::<Probed>();
        let handle = spec.declare_mixer(
            Keeping(kept),
            "layers.0.self_attn",
            "layers.0.input_layernorm",
        );
        let states = vec![UsedState::own(); writes];
        spec.run_part(handle, Some(states), Passed::default())
            .unwrap();
        load(
            &spec.resolve().unwrap(),
            &Backend::new(),
            &Dense,
            &weights(1),
            &InMemory,
        )
        .map(|loaded| loaded.states.len())
    };
    assert_eq!(loads(0, 0).unwrap(), 0);
    assert_eq!(loads(2, 2).unwrap(), 2);
    for (writes, kept) in [(2, 1), (2, 3), (0, 1)] {
        assert_matches!(
            loads(writes, kept),
            Err(Error::InvalidConfig(_)),
            "{writes}, {kept}"
        );
    }
}

#[test]
fn settings_that_cant_be_loaded_are_refused_before_their_weights() {
    let loads = |spec: Spec<Llamalike>| {
        let resolved = spec.layers(1, layer).resolve().unwrap();
        load(&resolved, &Backend::new(), &Dense, &weights(1), &InMemory).map(|_| ())
    };
    // Rows of no width, or of integers; ends of no tokens, or scored in another type.
    assert_matches!(
        loads(
            Spec::new(0)
                .joins(plain())
                .ends(ends())
                .last("norm")
                .within("model")
        ),
        Err(Error::InvalidConfig(_))
    );
    assert_matches!(
        loads(spec::<Llamalike>().rows(DType::U32)),
        Err(Error::InvalidConfig(_))
    );
    let ends_of = |vocab, logits| TableSpec {
        vocab,
        logits,
        ..ends()
    };
    assert_matches!(
        loads(spec::<Llamalike>().ends(ends_of(0, None))),
        Err(Error::InvalidConfig(_))
    );
    assert_matches!(
        loads(spec::<Llamalike>().ends(ends_of(VOCAB, Some(DType::BF16)))),
        Err(Error::Unsupported(_))
    );
}

#[test]
fn more_parts_than_the_decoder_numbers_or_a_declaration_without_its_entry_are_refused() {
    // As many parts as a `u16` numbers, the decoder's bound, resolve; one more doesn't.
    let many = |parts| {
        let mut many = spec::<Llamalike>();
        let handle = many.declare_mixer(
            attention(),
            "layers.0.self_attn",
            "layers.0.input_layernorm",
        );
        for _ in 0..parts {
            many.run_part(handle, Some(Vec::new()), Passed::default())
                .unwrap();
        }
        many.resolve().map(|_| ())
    };
    let most = usize::from(u16::MAX) + 1;
    assert!(many(most).is_ok());
    assert_matches!(many(most + 1), Err(Error::InvalidConfig(_)));

    // Declared without its entry, and run nowhere.
    let mut unused = spec::<Llamalike>().layers(1, layer);
    unused.declare_layers(1, |declaring| {
        declaring.mixer(attention(), "self_attn");
    });
    assert_matches!(unused.resolve().map(|_| ()), Err(Error::InvalidConfig(_)));
}

/// `weights(layers)`, then layers `layers..2 * layers` copying them in order.
fn copied(layers: usize) -> TensorFile {
    let mut file = weights(layers);
    let copies: Vec<_> = (file.tensors.iter())
        .filter_map(|(name, tensor)| {
            let rest = name.strip_prefix("model.layers.")?;
            let (layer, rest) = rest.split_once('.')?;
            let layer: usize = layer.parse().ok()?;
            Some((
                format!("model.layers.{}.{rest}", layer + layers),
                tensor.clone(),
            ))
        })
        .collect();
    file.tensors.extend(copies);
    file
}

/// What a sequence of `model` keeps after a step: each state's rows of keys, then of values, with their places.
type Kept = Vec<[Vec<(usize, usize, Vec<u8>)>; 2]>;

/// What `sequence` keeps in each of `states` states, and that it keeps no more.
fn kept(sequence: &Sequence<KeptStates, Backend>, states: usize) -> Kept {
    assert!(sequence.state().kept(states).is_none());
    (0..states)
        .map(|state| {
            let Some(KeptPaired::Plain(rows)) = sequence.state().kept(state) else {
                unreachable!("a trunk's rows")
            };
            [0, 1].map(|tensor| {
                (rows.tensor(tensor))
                    .map(|cached| (cached.start, cached.rows, cached.buffer.to_bytes()))
                    .collect()
            })
        })
        .collect()
}

/// The bits of `model`'s scores and what its sequence keeps, at each step of a sequence: a prompt in two pieces, then decodes.
fn steps(model: &Described, states: usize) -> Vec<(Vec<u32>, Kept)> {
    let mut sequence = Sequence::new(model.state().unwrap());
    let mut scores = Vec::new();
    let decode = StepShape::Decode { sequences: 1 };
    let prefill = |tokens| StepShape::Prefill { tokens };
    for (tokens, shape) in [
        (&[1, 4, 7][..], prefill(3)),
        (&[2, 9], prefill(2)),
        (&[5], decode),
        (&[3], decode),
    ] {
        let plan =
            Described::plan(model.config(), shape, &mut PlanCtx::new(&Backend::new())).unwrap();
        let ran = made::run(
            model,
            &Arch(model),
            plan,
            (&mut [&mut sequence], tokens),
            &made::How::default(),
        );
        scores.push((ran.scores(), kept(&sequence, states)));
    }
    scores
}

#[test]
fn layers_run_twice_share_their_weights_and_give_the_bytes_of_their_copies() {
    let mut passes = spec::<Llamalike>();
    let layers = passes.declare_layers(2, layer);
    passes.run(&layers).unwrap();
    passes.run(&layers).unwrap();
    let twice = passes.resolve().unwrap();
    let twice = build(twice, Arc::new(Backend::new()), &Dense, &weights(2)).unwrap();
    let copies = spec::<Llamalike>().layers(4, layer).resolve().unwrap();
    let copies = build(copies, Arc::new(Backend::new()), &Dense, &copied(2)).unwrap();

    // The same scores and kept rows at every step, prompts and decodes, with a state a run.
    let ran = steps(&twice, 4);
    // Keys and values of every state, at every step.
    let tensors: Vec<_> = ran
        .iter()
        .flat_map(|(_, kept)| kept.iter().flatten())
        .collect();
    assert_eq!(tensors.len(), 4 * 4 * 2);
    assert!(tensors.iter().all(|rows| !rows.is_empty()));
    assert_eq!(ran, steps(&copies, 4));

    // One copy of each declaration's weights and entry, shared by its two runs; none between declarations or in the copies.
    let shared = |model: &Described, a: usize, b: usize| {
        let (a, b) = (&model.loaded().parts[a], &model.loaded().parts[b]);
        let entries = Arc::ptr_eq(a.shortcut.as_ref().unwrap(), b.shortcut.as_ref().unwrap());
        let weights = match (&a.work, &b.work) {
            (Work::Mixer((_, _, a)), Work::Mixer((_, _, b))) => Arc::ptr_eq(a, b),
            (Work::Feed((_, a)), Work::Feed((_, b))) => Arc::ptr_eq(a, b),
            _ => unreachable!("parts of one kind"),
        };
        assert_eq!(weights, entries);
        weights
    };
    for part in 0..4 {
        assert!(shared(&twice, part, part + 4));
        assert!(!shared(&copies, part, part + 4));
    }
    assert!(!shared(&twice, 0, 2));
    let Work::Mixer((_, _, weights)) = &twice.loaded().parts[0].work else {
        unreachable!()
    };
    assert_eq!(Arc::strong_count(weights), 2);
}

/// Counts the allocations of the thread that asks it to.
struct Counting;

thread_local! {
    static COUNTED: Cell<Option<usize>> = const { Cell::new(None) };
}

// SAFETY: it only counts, and leaves every allocation to the system's allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: alloc::Layout) -> *mut u8 {
        COUNTED.with(|counted| counted.set(counted.get().map(|n| n + 1)));
        // SAFETY: as the caller promises.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: alloc::Layout) {
        // SAFETY: as the caller promises.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// How many allocations `f` makes on this thread.
fn allocations(f: impl FnOnce()) -> usize {
    COUNTED.with(|counted| counted.set(Some(0)));
    f();
    COUNTED.with(|counted| counted.take().unwrap())
}

/// Choices `C`, with the settings of a described model, but a layer that guesses that each step copies, and its layout too if
/// `LAYOUT`.
struct Copied<C, const LAYOUT: bool>(PhantomData<fn() -> C>);

impl<C: Choices<Shortcut: ResidualKind>, const LAYOUT: bool> rheon_decoder::Model
    for Copied<C, LAYOUT>
{
    type Config = Arc<Resolved<C>>;
    type Quant = Dense;
    type Mixer = C::Mixer;
    type Feed = C::Feed;
    type Tokens = NoTokens;
    type Shortcut = C::Shortcut;
    type Ends = C::Ends;
    type Join = C::Join;

    fn layout(config: &Arc<Resolved<C>>) -> rheon_core::Result<Layout> {
        Ok(config.layout().clone())
    }

    fn layout_ref(config: &Arc<Resolved<C>>) -> rheon_core::Result<Cow<'_, Layout>> {
        if LAYOUT {
            Self::layout(config).map(Cow::Owned)
        } else {
            Ok(Cow::Borrowed(config.layout()))
        }
    }

    fn draft(config: &Arc<Resolved<C>>) -> rheon_core::Result<Option<DraftLayout>> {
        Ok(config.draft().map(|draft| draft.layout().clone()))
    }
}

/// Llama's choices, with a layer that guesses joined as Qwen4's is.
type Guessing = Composed<Attention, Gated, Plain, Table, NoTokens, StreamJoin>;

/// How many allocations a plan of `resolved`'s model of each shape makes, borrowed and copied as [`Copied`] copies it.
fn planned<C, const LAYOUT: bool>(resolved: Spec<C>) -> Vec<[usize; 2]>
where
    C: Choices<Shortcut = Plain, Tokens = NoTokens>,
    C::Mixer: Mixer<Backend, Dense>,
    C::Feed: Feed<Backend, Dense>,
    C::Ends: Ends<Backend, Dense>,
    C::Join: DraftJoin<Backend, Dense, Shortcut<Plain> = Plain>,
{
    let resolved = Arc::new(resolved.resolve().unwrap());
    let running = Running::from(Arc::clone(&resolved));
    let backend = Backend::new();
    let shapes = [
        StepShape::Decode { sequences: 1 },
        StepShape::Prefill { tokens: 5 },
    ];
    (shapes.into_iter())
        .map(|shape| {
            let borrowed = allocations(|| {
                Decoder::<spec::Described<C, Dense>, Backend>::plan(
                    &running,
                    shape,
                    &mut PlanCtx::new(&backend),
                )
                .unwrap();
            });
            let copied = allocations(|| {
                Decoder::<Copied<C, LAYOUT>, Backend>::plan(
                    &resolved,
                    shape,
                    &mut PlanCtx::new(&backend),
                )
                .unwrap();
            });
            [borrowed, copied]
        })
        .collect()
}

#[test]
fn a_described_models_plan_borrows_its_layout_and_its_layer_that_guesses() {
    let plain = spec::<Llamalike>().layers(4, layer);
    let guessing = spec::<Guessing>().layers(4, layer).draft(
        StreamJoinSpec::new(1, 1e-6),
        Name::root("mtp"),
        |draft| {
            draft.layer("layers.0", layer).last("norm");
        },
    );
    // Its layout, and then its layer that guesses alone, copied.
    let plans = planned::<_, true>(plain).into_iter();
    for [borrowed, copied] in plans.chain(planned::<_, false>(guessing)) {
        assert!(borrowed < copied, "{borrowed} {copied}");
    }
}

#[test]
fn a_described_model_borrows_its_layout_and_ends_with_its_stops() {
    let resolved = spec::<Llamalike>().layers(1, layer).stops(&[3, 8]);
    let model = build(
        resolved.resolve().unwrap(),
        Arc::new(Backend::new()),
        &Dense,
        &weights(1),
    );
    let model = model.unwrap();
    let layout = spec::Described::<Llamalike, Dense>::layout_ref(model.config()).unwrap();
    assert_matches!(layout, Cow::Borrowed(layout) if ptr::eq(layout, model.config().resolved().layout()));
    assert_eq!(model.ends(), [3, 8]);
}

#[test]
fn a_spec_names_exactly_the_matrices_it_loads() {
    // A keyed layer, then one that reads its keys and makes none.
    let readers = [
        Some(vec![named("keys", Effect::Writes)]),
        Some(vec![named("keys", Effect::ReadsStep)]),
    ];
    let resolved = runs(&readers, &[true, false]).resolve().unwrap();
    let names: Vec<_> = resolved.names().into_iter().collect();
    let mut want = ["lm_head", "model.embed_tokens", "model.norm"]
        .map(String::from)
        .to_vec();
    for (layer, products) in [(0, &["q", "k", "v", "o"][..]), (1, &["q", "o"])] {
        want.push(format!("model.layers.{layer}.input_layernorm"));
        let products = products.iter();
        want.extend(products.map(|p| format!("model.layers.{layer}.self_attn.{p}_proj")));
    }
    want.sort();
    assert_eq!(names, want);

    // With a feed, its products and its entry too.
    let names = resolved_of(spec::<Llamalike>().layers(1, layer)).names();
    for name in [
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "post_attention_layernorm",
    ] {
        assert!(names.contains(&format!("model.layers.0.{name}")), "{name}");
    }
}
