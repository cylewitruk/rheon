//! Models described in code, resolved and loaded: their parts' states numbered and checked, each declaration loaded once however
//! many parts run it, rotation tables made once each, and what can't be resolved or loaded refused.

use std::{assert_matches, cell::RefCell, collections::BTreeMap, sync::Arc};

use rheon_backend_cpu::Backend;
use rheon_core::{
    DType, Dense, Error, TensorDesc, TensorFile, TensorSource, TensorView,
    ir::{Effect, StateUse},
};
use rheon_decoder::{
    NoFeed, Table, Work,
    spec::{
        AttentionSpec, Composed, Describe, GatedSpec, GroupedSpec, HeadSizes, LoadCx, LoadMixer,
        LoadedDeclaration, Name, Passed, PlainSpec, Resolved, Spec, States, TableSpec, load,
    },
};
use rheon_layers::{
    attn::{Frequencies, Scaling, Softmax, sources::All},
    ffn::SwigluArithmetic,
    residual::NormRounding,
};
use rheon_mixers::{Attention, Grouped, NoNorms, NoRotation};
use rheon_states::{RowTensor, RowsParams};

mod made;

/// Attention and a gated feed, as Llama is.
type Llamalike = Composed<Attention>;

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

fn layer(declaring: &mut rheon_decoder::spec::Layer<'_, Llamalike>) {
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
    let loaded = load(&resolved, &Backend::new(), &Dense, &weights(2)).unwrap();
    assert_eq!(loaded.dtype, DType::F32);
    assert_eq!((loaded.states.len(), loaded.declarations.len()), (2, 4));
}

#[test]
fn layers_run_twice_load_once_and_keep_a_state_a_run() {
    let source = |spec: Spec<Llamalike>| {
        let counted = Counted(weights(2), RefCell::default());
        let loaded = load(&resolved_of(spec), &Backend::new(), &Dense, &counted).unwrap();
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
        let loaded = load(&resolved, &Backend::new(), &Dense, &counted).unwrap();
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
        let loaded = load(&resolved, &Backend::new(), &Dense, &weights(2)).unwrap();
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
    )
    .unwrap();
    assert_eq!(loaded.declarations.len(), 1);
}

/// A spec of one mixer a run, each run given `states`, or a state of its own; its mixers keyed if `keyed`.
fn runs(given: &[Option<Vec<StateUse>>], keyed: &[bool]) -> Spec<Llamalike> {
    let mut spec = spec::<Llamalike>();
    for (n, (states, &keyed)) in given.iter().zip(keyed).enumerate() {
        let piece = attention_of(frequencies(10_000.0), keyed);
        let handle = spec.declare_mixer(
            piece,
            &format!("layers.{n}.self_attn"),
            &format!("layers.{n}.input_layernorm"),
        );
        spec.run_part(handle, states.clone().map(States::Given), Passed::default())
            .unwrap();
    }
    spec
}

fn used(state: u16, effect: Effect) -> StateUse {
    StateUse { state, effect }
}

#[test]
fn states_are_numbered_named_first_and_checked_by_who_writes_them() {
    // A state named after a fresh one keeps its number; the fresh one takes the next.
    let resolved = runs(&[None, Some(vec![used(0, Effect::Writes)])], &[true, true])
        .resolve()
        .unwrap();
    assert_eq!(resolved.writers(), [1, 0]);

    // Read in the step after its writer; what is kept, before it. Both load, a part that keeps nothing writing none.
    for readers in [
        [None, Some(vec![used(0, Effect::ReadsStep)])],
        [
            Some(vec![used(0, Effect::ReadsKept)]),
            Some(vec![used(0, Effect::Writes)]),
        ],
    ] {
        let keyed = [readers[0].is_none(), readers[0].is_some()];
        let resolved = runs(&readers, &keyed).resolve().unwrap();
        let loaded = load(&resolved, &Backend::new(), &Dense, &weights(2)).unwrap();
        assert_eq!(loaded.states.len(), 1);
    }

    // Refused: read in the step before its writer, two writers, a state used twice by one part, a state that no part writes.
    for given in [
        vec![
            Some(vec![used(0, Effect::ReadsStep)]),
            Some(vec![used(0, Effect::Writes)]),
        ],
        vec![
            Some(vec![used(0, Effect::Writes)]),
            Some(vec![used(0, Effect::Writes)]),
        ],
        vec![Some(vec![
            used(0, Effect::Writes),
            used(0, Effect::ReadsKept),
        ])],
        vec![Some(vec![used(1, Effect::Writes)])],
    ] {
        let keyed = vec![true; given.len()];
        assert_matches!(
            runs(&given, &keyed).resolve().map(|_| ()),
            Err(Error::InvalidConfig(_)),
            "{given:?}"
        );
    }

    // A mixer that keeps no keys of its own, run writing one, is refused as it loads.
    let resolved = runs(&[None], &[false]).resolve().unwrap();
    assert_matches!(
        load(&resolved, &Backend::new(), &Dense, &weights(1)).map(|_| ()),
        Err(Error::InvalidConfig(_))
    );
}

#[test]
fn values_and_settings_that_dont_resolve_are_refused() {
    let refused = |spec: Spec<Llamalike>| {
        assert_matches!(spec.resolve().map(|_| ()), Err(Error::InvalidConfig(_)));
    };
    let mixer = |spec: &mut Spec<Llamalike>, n: usize, passed: Passed| {
        let handle = spec.declare_mixer(
            attention(),
            &format!("layers.{n}.self_attn"),
            &format!("layers.{n}.input_layernorm"),
        );
        spec.run_part(handle, None, passed).unwrap();
    };

    // A value read before it is written, or written twice.
    let mut early = spec::<Llamalike>();
    mixer(
        &mut early,
        0,
        Passed {
            reads: vec![0],
            writes: Vec::new(),
        },
    );
    refused(early);
    let mut twice = spec::<Llamalike>();
    for n in 0..2 {
        mixer(
            &mut twice,
            n,
            Passed {
                reads: Vec::new(),
                writes: vec![0],
            },
        );
    }
    refused(twice);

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
                writes: vec![0],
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
    spec.run_part(handle, None, Passed::default()).unwrap();
    let reads = vec![used(0, Effect::ReadsStep)];
    spec.run_part(handle, Some(States::Given(reads)), Passed::default())
        .unwrap();
    let loaded = load(
        &spec.resolve().unwrap(),
        &Backend::new(),
        &Dense,
        &weights(1),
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
    // A run writing `writes` states, of a mixer that keeps `kept`.
    let loads = |writes: u16, kept: usize| {
        let mut spec = spec::<Probed>();
        let handle = spec.declare_mixer(
            Keeping(kept),
            "layers.0.self_attn",
            "layers.0.input_layernorm",
        );
        let states = (0..writes)
            .map(|state| used(state, Effect::Writes))
            .collect();
        spec.run_part(handle, Some(States::Given(states)), Passed::default())
            .unwrap();
        load(
            &spec.resolve().unwrap(),
            &Backend::new(),
            &Dense,
            &weights(1),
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
        load(&resolved, &Backend::new(), &Dense, &weights(1)).map(|_| ())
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
    let mut many = spec::<Llamalike>();
    let handle = many.declare_mixer(
        attention(),
        "layers.0.self_attn",
        "layers.0.input_layernorm",
    );
    for _ in 0..=usize::from(u16::MAX) {
        many.run_part(handle, Some(States::Given(Vec::new())), Passed::default())
            .unwrap();
    }
    assert_matches!(many.resolve().map(|_| ()), Err(Error::InvalidConfig(_)));

    // Declared without its entry, and run nowhere.
    let mut unused = spec::<Llamalike>().layers(1, layer);
    unused.declare_layers(1, |declaring| {
        declaring.mixer(attention(), "self_attn");
    });
    assert_matches!(unused.resolve().map(|_| ()), Err(Error::InvalidConfig(_)));
}
