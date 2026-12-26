//! A model composed in code through the builder on the CPU: over tensors in memory or a folder's, it gives the logits and the tokens
//! of the same spec built and run by hand; it reads the engine's settings, ends at the spec's stops alone, and reads no more of a
//! folder than what its `config.json` says of quantization; every matrix the spec names is held against the format, and tensors it
//! doesn't name are left alone; and so for a model with routed experts, read from the tensors given, by any name the source calls them.

#![cfg(unix)]

use rheon::sample::SettingsFileError;
use rheon::{
    builder::{BuildError, ModelError, tensors::FormatError},
    quant::QuantError,
    quant_mlx::MetadataError,
    sched_single::SettingsError,
    testing::cores,
};
use rheon_testing::cause;
use std::{
    borrow::Cow,
    collections::BTreeMap,
    fmt::Write as _,
    fs, iter,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use rheon::{
    Backend as _, CombineOrder, DType, Dense, Drive, Engine, Listed, ProductKey, Sequence,
    TensorDesc, TensorFile, TensorSource, TensorView,
    builder::sections::ComposedSettings,
    cpu::Backend,
    decoder::{
        Gated, NGrams, NoDraft, NoTokens, StreamJoin, Table,
        spec::{
            self, AttentionSpec, Choices, Composed, Desc, Describe, ExpertsSpec, FeedChoice,
            GatedSpec, GroupedSpec, HeadSizes, InMemory, Layer, NGramsSpec, Name, Named as _,
            OfScoresSpec, Passed, PlainSpec, RouteSpec, RoutedExperts, RoutesSpec, Spec,
            StreamJoinSpec, TableSpec, TokensChoice, UsedState,
        },
    },
    family::Tensors,
    ir::Effect,
    layers::{
        attn::{Frequencies, Scaling},
        base::{AddAt, LowRank, LowRankRecord, TermRecords},
        embed::NGramHash,
        ffn::SwigluArithmetic,
        moe::{Best, Normalize, OfScores, Parted, Softmax, Swiglu},
        residual::{NormRounding, Plain},
    },
    mixers::{Attention, Either, GatedDelta, Or},
    quant_mlx::{Affine, AffineParams},
    safetensors::Checkpoint,
    sample::checkpoint_ends,
    sched_single::{self, Settings as EngineSettings},
    settings::{Layers, Settings},
    testing::{
        forms::{copies, folder, in_groups, save},
        picks,
    },
};
use rheon_testing::{
    baselines::{self, Naming, Read},
    fixtures,
    folder::Folder as Made,
    recorded::Recorded,
    steps::step,
    values,
};

mod elsewhere;

/// Attention and a gated feed, as Llama is.
type Llamalike = Composed<Attention>;

/// Attention and routed experts, routes landing on the host.
type Routedlike = RoutedOf<Attention>;

/// The same of mixer `M`.
type RoutedOf<M> = Composed<
    M,
    Gated,
    Plain,
    Table,
    NoTokens,
    NoDraft,
    RoutedExperts<Swiglu, Parted<Softmax, Best, OfScores>>,
>;

/// Llama's choices, with a layer that guesses joined as Qwen4's is.
type Guessing = GuessingOf<Attention>;

/// The same of mixer `M`.
type GuessingOf<M> = Composed<M, Gated, Plain, Table, NoTokens, StreamJoin>;

/// Attention, or gated delta attention, which no layer runs but whose state holds the n-grams'; a gated feed; and n-grams.
type Tokened = Composed<Either<GatedDelta, Attention>, Gated, Plain, Table, NGrams>;

/// Experts in each part of [`Routedlike`]'s model.
const EXPERTS: usize = 4;

const HIDDEN: usize = 32;
const INNER: usize = 64;
const VOCAB: usize = 40;
const LAYERS: usize = 2;

/// The prompt every run reads.
const PROMPT: [u32; 8] = [1, 7, 3, 20, 8, 34, 6, 1];
/// Tokens decoded after it, at most.
const NEW: usize = 10;

/// Attention with keys and values of its own if `keyed`, its products under Llama's names.
fn attention(keyed: bool) -> AttentionSpec<GroupedSpec, (), (), (), Frequencies> {
    AttentionSpec {
        heads: HeadSizes {
            heads: 4,
            key_heads: 2,
            key: 8,
            value: 8,
            scale: 8f32.sqrt().recip(),
        },
        shift: 0,
        keys: GroupedSpec {
            keyed,
            ..GroupedSpec::default()
        },
        reading: (),
        combine: (),
        norms: (),
        rotation: Frequencies {
            dim: 8,
            theta: 10_000.0,
            scaling: Scaling::None,
        },
    }
}

/// A model's settings, its ends, its last merge and its prefix, as a small Llama's, ending at `stops`; nothing declared yet.
fn bare<C: Choices<Shortcut = Plain, Ends = Table>>(stops: &[u32]) -> Spec<C> {
    bare_with(table(), stops)
}

/// The embedding and the head of a small Llama, apart.
fn table() -> TableSpec {
    TableSpec {
        vocab: VOCAB,
        logits: None,
        embedding: Name::under("embed_tokens"),
        head: Name::root("lm_head"),
        tied: false,
    }
}

/// [`bare`]'s, of `ends`.
fn bare_with<C: Choices<Shortcut = Plain>>(ends: Desc<C::Ends>, stops: &[u32]) -> Spec<C> {
    Spec::new(HIDDEN)
        .joins(PlainSpec {
            eps: 1e-5,
            rounding: NormRounding::Twice,
        })
        .ends(ends)
        .last("norm")
        .within("model")
        .stops(stops)
}

/// A small Llama of [`LAYERS`] layers, described in code under the names its checkpoints give it, ending at `stops`.
fn spec(stops: &[u32]) -> Spec<Llamalike> {
    let feed = GatedSpec::new(INNER, SwigluArithmetic::DEFAULT);
    bare(stops).layers(LAYERS, |layer| {
        layer
            .token_mixer(attention(true), "self_attn")
            .after("input_layernorm");
        layer
            .feed(feed.clone(), "mlp")
            .after("post_attention_layernorm");
    })
}

/// [`spec`]'s model, but each layer's feed is routed experts, two of [`EXPERTS`] a row, under `mlp`.
fn routed() -> Spec<Routedlike> {
    routed_of(|| attention(true))
}

/// Routes to two of [`EXPERTS`] a row.
fn two_a_row() -> RoutesSpec<RouteSpec<OfScoresSpec>> {
    let route = RouteSpec {
        rounded: false,
        order: CombineOrder::ExpertId,
        weigh: OfScoresSpec {
            normalize: Normalize::Always,
            epsilon: 0.0,
            scale: 1.0,
            rounded: false,
        },
        pick: (),
    };
    RoutesSpec {
        experts: EXPERTS,
        top: 2,
        route,
    }
}

/// The same, of the mixer that `mixer` describes.
fn routed_of<M: Describe>(mixer: impl Fn() -> Desc<M>) -> Spec<RoutedOf<M>> {
    let experts = ExpertsSpec::new(GatedSpec::new(INNER, SwigluArithmetic::DEFAULT));
    bare(&[]).routes(two_a_row()).layers(LAYERS, |layer| {
        layer
            .token_mixer(mixer(), "self_attn")
            .after("input_layernorm");
        layer
            .experts(experts.clone(), "mlp")
            .after("post_attention_layernorm");
    })
}

/// [`spec`]'s model, but its layers after the first make no keys and values, and read the first's.
fn sharing() -> Spec<Llamalike> {
    sharing_of(attention)
}

/// The same, of the mixer that `mixer` describes, with keys and values of its own or without.
fn sharing_of<M: Describe>(mixer: impl Fn(bool) -> Desc<M>) -> Spec<Composed<M>> {
    let mut spec = bare(&[]);
    for n in 0..LAYERS {
        let keyed = n == 0;
        let (name, entry) = (
            format!("layers.{n}.self_attn"),
            format!("layers.{n}.input_layernorm"),
        );
        let mixer = spec.declare_token_mixer(mixer(keyed), &name, &entry);
        let effect = if keyed {
            Effect::Writes
        } else {
            Effect::ReadsStep
        };
        let states = vec![UsedState::named("first", effect)];
        spec.run_part(mixer, Some(states), Passed::default())
            .unwrap();

        let feed = GatedSpec::new(INNER, SwigluArithmetic::DEFAULT);
        let (name, entry) = (
            format!("layers.{n}.mlp"),
            format!("layers.{n}.post_attention_layernorm"),
        );
        let feed = spec.declare_feed(feed, &name, &entry);
        spec.run_part(feed, None, Passed::default()).unwrap();
    }
    spec
}

/// `file` with made-up `f32` weights `name` of `shape`.
fn add(file: &mut TensorFile, name: &str, shape: &[usize]) {
    let seed = name
        .bytes()
        .fold(7, |seed, b| (seed * 31 + usize::from(b)) % 9973);
    let made = values::around(shape.iter().product(), seed, 0.5);
    let desc = TensorDesc::new(DType::F32, shape);
    let bytes = values::bytes(DType::F32, &made);
    file.insert(format!("{name}.weight"), desc, bytes).unwrap();
}

/// Made-up weights of [`routed`]'s model: [`weights`], each layer's feed in place of its router and experts.
fn routed_weights() -> TensorFile {
    let mut file = weights();
    file.tensors.retain(|name, _| !name.contains(".mlp."));
    for layer in 0..LAYERS {
        let name = |part: &str| format!("model.layers.{layer}.mlp.{part}");
        add(&mut file, &name("gate"), &[EXPERTS, HIDDEN]);
        for expert in 0..EXPERTS {
            for (part, shape) in [
                ("gate_proj", [INNER, HIDDEN]),
                ("up_proj", [INNER, HIDDEN]),
                ("down_proj", [HIDDEN, INNER]),
            ] {
                add(
                    &mut file,
                    &name(&format!("experts.{expert}.{part}")),
                    &shape,
                );
            }
        }
    }
    file
}

/// Made-up `f32` weights of [`spec`]'s model.
fn weights() -> TensorFile {
    let mut file = TensorFile::default();
    let mut add = |name: &str, shape: &[usize]| add(&mut file, name, shape);
    add("model.embed_tokens", &[VOCAB, HIDDEN]);
    add("lm_head", &[VOCAB, HIDDEN]);
    add("model.norm", &[HIDDEN]);
    for layer in 0..LAYERS {
        let name = |part: &str| format!("model.layers.{layer}.{part}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            add(&name(norm), &[HIDDEN]);
        }
        for (part, shape) in [
            ("self_attn.q_proj", [32, HIDDEN]),
            ("self_attn.k_proj", [16, HIDDEN]),
            ("self_attn.v_proj", [16, HIDDEN]),
            ("self_attn.o_proj", [HIDDEN, 32]),
            ("mlp.gate_proj", [INNER, HIDDEN]),
            ("mlp.up_proj", [INNER, HIDDEN]),
            ("mlp.down_proj", [HIDDEN, INNER]),
        ] {
            add(&name(part), &shape);
        }
    }
    file
}

/// The settings of `changes`.
fn settings(changes: &[&str]) -> Settings {
    let layers = (changes.iter()).try_fold(Layers::new(), |layers, change| layers.change(change));
    layers.unwrap().settings().unwrap()
}

/// The model of `$spec` through the builder over `$tensors`, with `$settings`.
macro_rules! built {
    ($spec:expr, $tensors:expr, $settings:expr) => {
        Engine::composed($spec)
            .with_tensors($tensors)
            .on(&cores())
            .with_settings($settings)
            .build()
    };
}

/// Why the builder refuses [`spec`]'s model, or `$spec`'s, over `$tensors`.
macro_rules! refused {
    ($tensors:expr) => {
        refused!(spec(&[]), $tensors)
    };
    ($spec:expr, $tensors:expr) => {{
        let got = built!($spec, $tensors, Settings::default());
        got.err().expect("refused")
    }};
}

/// The picks of `spec`'s model, built by hand from `file` and run by an engine that reads `chunk` tokens a step.
fn by_hand(spec: Spec<Llamalike>, file: &TensorFile, chunk: usize) -> Vec<u8> {
    let backend = Arc::new(Backend::new());
    let resolved = spec.resolve().unwrap();
    let model = spec::build(resolved, Arc::clone(&backend), &Dense, file).unwrap();
    let (config, state) = (model.config().clone(), model.state().unwrap());
    let queue = backend.new_queue().unwrap();
    // As the builder makes them of the `engine` section, with no folder's ends.
    let settings = EngineSettings {
        chunk,
        picks_on_device: false,
        points: 8,
        ends: None,
    };
    let mut engine =
        sched_single::Engine::new(backend, model, config, state, queue, (), settings, ()).unwrap();
    picks(&mut engine, &PROMPT, NEW)
}

/// The bits of the logits of each row of [`PROMPT`], read as one step by `model` of `config`, from its empty `state`.
fn logits_of<A: Drive<Backend>>(model: &A, config: &A::Config, state: A::State) -> Vec<u32> {
    let mut sequence = Sequence::new(state);
    let logits = step(
        &Backend::new(),
        (model, config),
        &mut sequence,
        &PROMPT,
        None,
    );
    logits.into_iter().map(f32::to_bits).collect()
}

/// [`logits_of`] a model, of its own config and empty state.
macro_rules! logits {
    ($model:expr) => {{
        let model = $model;
        logits_of(model, model.config(), model.state().unwrap())
    }};
}

#[test]
fn a_model_composed_over_tensors_in_memory_is_the_one_built_by_hand() {
    let file = weights();
    let mut ready = built!(
        spec(&[]),
        Tensors::of(&file).stored_as::<Dense>(),
        Settings::default()
    )
    .unwrap();

    // The model's logits, stepped by hand.
    let resolved = spec(&[]).resolve().unwrap();
    let want = spec::build(resolved, Arc::new(Backend::new()), &Dense, &file).unwrap();
    assert_eq!(logits!(ready.engine().model()), logits!(&want));

    // Its tokens, through the engine.
    let want = by_hand(spec(&[]), &file, 512);
    assert!(want.len() > 4 * 40, "{} bytes", want.len());
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
    ready.finish(Ok(())).unwrap();
}

#[test]
fn the_engine_reads_its_settings() {
    let file = weights();
    let tensors = Tensors::of(&file).stored_as::<Dense>();

    // Read in chunks of three, as an engine made by hand that reads as many.
    let mut ready = built!(spec(&[]), tensors.clone(), settings(&["engine.chunk=3"])).unwrap();
    assert_eq!(
        picks(ready.engine(), &PROMPT, NEW),
        by_hand(spec(&[]), &file, 3)
    );

    // Chunks of no tokens are the engine's to refuse.
    let got = built!(spec(&[]), tensors, settings(&["engine.chunk=0"]));
    std::assert_matches!(
        got.map(drop),
        Err(BuildError::Scheduler(SettingsError::ZeroChunk))
    );
}

/// Tensors given away go once the engine is built, unless it reads its experts from them.
#[test]
fn tensors_go_once_nothing_reads_them() {
    let tensors = Tensors::of(weights()).stored_as::<Dense>();
    let held = Arc::downgrade(&tensors.source);
    let ready = built!(spec(&[]), tensors, Settings::default()).unwrap();
    assert_eq!(held.strong_count(), 0);
    ready.finish(Ok(())).unwrap();

    // Those of a model with experts go with its engine, once the store's threads have ended.
    let tensors = Tensors::of(routed_weights()).stored_as::<Dense>();
    let held = Arc::downgrade(&tensors.source);
    let room = settings(&["store.gib=1", "store.slots=8"]);
    let ready = built!(routed(), tensors, room).unwrap();
    assert!(held.strong_count() > 0);
    ready.finish(Ok(())).unwrap();
    let end = Instant::now() + Duration::from_secs(10);
    while held.strong_count() > 0 {
        assert!(Instant::now() < end, "still held");
        thread::yield_now();
    }
}

#[test]
fn a_reply_ends_at_the_specs_stops_alone() {
    let made = Made::new("composed-ends");
    save(&made.0, &weights());
    let tensors = Checkpoint::read(&made.0).unwrap();
    // The folder's end tokens, which a family's model would end at.
    let generation = r#"{"eos_token_id": [5, 9]}"#;
    fs::write(made.0.join("generation_config.json"), generation).unwrap();
    assert_eq!(checkpoint_ends(&made.0).unwrap(), Some(vec![5, 9]));

    for stops in [&[3, 30][..], &[]] {
        let folder = Tensors::new(&made.0, &tensors).stored_as::<Dense>();
        let mut ready = built!(spec(stops), folder, Settings::default()).unwrap();
        assert_eq!(ready.engine().ends(), stops);
    }
}

#[test]
fn a_folders_config_is_read_for_quantization_alone() {
    let file = weights();
    let want = by_hand(spec(&[]), &file, 512);

    // Without a config, or with one of another model's sizes, the model is the spec's.
    let absent = Made::new("composed-no-config");
    save(&absent.0, &file);
    let other = folder(
        "composed-other-config",
        r#"{"hidden_size": 7, "num_hidden_layers": 9}"#,
        &file,
    );
    for made in [&absent, &other] {
        let tensors = Checkpoint::read(&made.0).unwrap();
        let folder = Tensors::new(&made.0, &tensors).stored_as::<Dense>();
        let mut ready = built!(spec(&[]), folder, Settings::default()).unwrap();
        assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
    }

    // One that isn't JSON is refused.
    let made = folder("composed-bad-config", "{not json", &file);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let error = refused!(Tensors::new(&made.0, &tensors).stored_as::<Dense>());
    std::assert_matches!(cause(&error), SettingsFileError::Json { path, .. } if path.ends_with("config.json"));
}

#[test]
fn a_folder_of_experts_is_refused() {
    let (file, made) = (weights(), Made::new("composed-experts"));
    let tensors = Tensors::of(&file).experts_from(&made.0, &file);
    let error = refused!(tensors.stored_as::<Dense>());
    std::assert_matches!(cause(&error), ModelError::ExpertFolder(_));
}

/// `file` with a tensor of words, which no format here holds as a matrix, named `name`.
fn with_words(file: &TensorFile, name: &str) -> TensorFile {
    let mut file = file.clone();
    let desc = TensorDesc::new(DType::U32, [4, 4]);
    file.insert(name.into(), desc, vec![0; 64]).unwrap();
    file
}

#[test]
fn tensors_it_doesnt_load_are_left_alone() {
    let file = weights();
    let want = by_hand(spec(&[]), &file, 512);

    // Of a tower it doesn't read, and beside a part's products, under its name.
    let file = with_words(&file, "vision.patch.weight");
    let file = with_words(&file, "model.layers.0.self_attn.extra.weight");
    let tensors = Tensors::of(&file).stored_as::<Dense>();
    let mut ready = built!(spec(&[]), tensors, Settings::default()).unwrap();
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
}

#[test]
fn a_quantized_matrix_it_doesnt_load_doesnt_make_the_model_quantized() {
    // Every matrix it loads plain, and one beside them quantized, under a config that says it is.
    let extra = "model.layers.0.self_attn.extra";
    let mut file = weights();
    let floats = values::around(32 * HIDDEN, 3, 0.5);
    let desc = TensorDesc::new(DType::F32, [32, HIDDEN]);
    let bytes = values::bytes(DType::F32, &floats);
    file.insert(format!("{extra}.weight"), desc, bytes).unwrap();
    let [file, _] = copies(&file, params(), DType::F32, |name| name == extra);
    assert!(file.tensors.contains_key(&format!("{extra}.scales")));

    let made = folder("composed-extra-quantized", &config(""), &file);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let error = refused!(Tensors::new(&made.0, &tensors).stored_as::<Affine>());
    std::assert_matches!(cause(&error), FormatError::Quantization { name, .. } if name == "lm_head");
}

#[test]
fn attention_without_keys_of_its_own_holds_none_against_the_format() {
    let file = weights();
    let want = by_hand(sharing(), &file, 512);

    // The later layers' keys and values, which they don't load, in words.
    let later = |part: &str| format!("model.layers.1.self_attn.{part}.weight");
    let mut words = file.clone();
    for part in ["k_proj", "v_proj"] {
        words.tensors.remove(&later(part)).unwrap();
        words = with_words(&words, &later(part));
    }
    let tensors = Tensors::of(&words).stored_as::<Dense>();
    let mut ready = built!(sharing(), tensors, Settings::default()).unwrap();
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);

    // A layer that makes its own holds them against it.
    let error = refused!(Tensors::of(&words).stored_as::<Dense>());
    std::assert_matches!(
        cause(&error),
        FormatError::Matrix { name, .. }
            if name == "model.layers.1.self_attn.k_proj"
    );
}

#[test]
fn a_missing_tensor_or_a_format_the_files_contradict_is_refused() {
    let mut file = weights();
    file.tensors.remove("model.layers.1.mlp.up_proj.weight");
    let error = refused!(Tensors::of(&file).stored_as::<Dense>());
    std::assert_matches!(
        cause(&error),
        QuantError::MissingWeight { name }
            if name == "model.layers.1.mlp.up_proj"
    );

    // Quantized matrices, said to be plain.
    let file = weights();
    let [quantized, _] = copies(&file, params(), DType::F32, |name| in_groups(&file, name));
    let error = refused!(Tensors::of(&quantized).stored_as::<Dense>());
    std::assert_matches!(
        cause(&error),
        FormatError::Matrix { name, expected, .. }
            if name == "lm_head" && *expected == "dense"
    );
}

/// How [`quantized`]'s matrices are.
fn params() -> AffineParams {
    AffineParams::new(4, 32).unwrap()
}

/// [`weights`] with every matrix that `picks` names quantized as [`params`] say.
fn quantized(picks: impl Fn(&str) -> bool) -> TensorFile {
    let file = weights();
    let [quantized, _] = copies(&file, params(), DType::F32, |name| {
        in_groups(&file, name) && picks(name)
    });
    quantized
}

/// What a `config.json` says of [`params`], and of `more` matrices.
fn config(more: &str) -> String {
    format!(r#"{{"quantization": {{"bits": 4, "group_size": 32{more}}}}}"#)
}

/// `file`, its metadata saying that its matrices are of `bits` in groups of 32.
fn numbered(file: &TensorFile, bits: &str) -> TensorFile {
    let numbers = [("bits", bits), ("group_size", "32")];
    TensorFile {
        metadata: numbers
            .map(|(key, value)| (key.into(), value.into()))
            .into(),
        ..file.clone()
    }
}

#[test]
fn quantization_is_read_of_a_folders_config_the_files_metadata_or_the_call() {
    let quantized = quantized(|_| true);
    assert!(
        quantized
            .tensors
            .contains_key("model.layers.0.mlp.up_proj.scales")
    );

    // Said by a folder's config, by the files' metadata alone, or by the call: one model.
    let made = folder("composed-affine", &config(""), &quantized);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let mut ready = built!(
        spec(&[]),
        Tensors::new(&made.0, &tensors).stored_as::<Affine>(),
        Settings::default()
    )
    .unwrap();
    let want = picks(ready.engine(), &PROMPT, NEW);

    let described = numbered(&quantized, "4");
    let mut ready = built!(
        spec(&[]),
        Tensors::of(&described).stored_as::<Affine>(),
        Settings::default()
    )
    .unwrap();
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);

    let said = Tensors::of(&quantized).stored_with(Affine::from(params()));
    let mut ready = built!(spec(&[]), said, Settings::default()).unwrap();
    assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);

    // Metadata of other numbers than the matrices', and a call that the metadata contradicts, are refused.
    let eight = AffineParams::new(8, 32).unwrap();
    let eights = numbered(&quantized, "8");
    let error = refused!(Tensors::of(&eights).stored_as::<Affine>());
    std::assert_matches!(cause(&error), MetadataError::Group { said, .. } if *said == eight);
    let error = refused!(Tensors::of(&described).stored_with(Affine::from(eight)));
    std::assert_matches!(cause(&error), MetadataError::Conflict { .. });
}

#[test]
fn a_config_that_says_more_is_quantized_than_is_is_refused() {
    // A quantization over plain matrices alone.
    let made = folder("composed-plain-said-quantized", &config(""), &weights());
    let tensors = Checkpoint::read(&made.0).unwrap();
    let error = refused!(Tensors::new(&made.0, &tensors).stored_as::<Affine>());
    std::assert_matches!(cause(&error), FormatError::Quantization { name, .. } if name == "lm_head");

    // A plain matrix that it names quantized.
    let q = "model.layers.0.self_attn.q_proj";
    let file = quantized(|name| name != q);
    let more = format!(r#", "{q}": {{"bits": 4, "group_size": 32}}"#);
    let made = folder("composed-named-quantized", &config(&more), &file);
    let tensors = Checkpoint::read(&made.0).unwrap();
    let error = refused!(Tensors::new(&made.0, &tensors).stored_as::<Affine>());
    std::assert_matches!(cause(&error), MetadataError::Dense { name, .. } if name == q);
}

/// `source`, whose settings may also call a matrix by the name `alias` gives it, if any, as a checkpoint of its own names may.
#[derive(Clone)]
struct Aliased<S, A> {
    source: S,
    alias: A,
}

impl<S: TensorSource, A: Fn(&str) -> Option<String>> TensorSource for Aliased<S, A> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.source.tensor(name)
    }

    fn called<'n>(&self, name: &'n str) -> Vec<Cow<'n, str>> {
        let alias = (self.alias)(name).map(Cow::Owned);
        iter::once(Cow::Borrowed(name)).chain(alias).collect()
    }
}

impl<S: Listed, A: Fn(&str) -> Option<String>> Listed for Aliased<S, A> {
    fn names(&self) -> impl Iterator<Item = &str> {
        self.source.names()
    }

    fn metadata(&self) -> impl Iterator<Item = &BTreeMap<String, String>> {
        self.source.metadata()
    }
}

#[test]
fn a_matrix_is_held_against_what_the_files_say_of_it_by_any_name_the_source_calls_it() {
    let q = "model.layers.0.self_attn.q_proj";
    let plain_q = quantized(|name| name != q);

    // The files' metadata says the matrix is quantized, by the name the source also calls it.
    let block = |more: &str| {
        let numbers = format!(r#"{{"bits": 4, "group_size": 32{more}}}"#);
        TensorFile {
            metadata: [("quantization".into(), numbers)].into(),
            ..plain_q.clone()
        }
    };
    let (said, unsaid) = (block(r#", "q": {"bits": 4, "group_size": 32}"#), block(""));
    let aliased = |source| Aliased {
        source,
        alias: |name: &str| (name == q).then(|| "q".to_owned()),
    };

    let mut ready = built!(
        spec(&[]),
        Tensors::of(&aliased(&unsaid)).stored_as::<Affine>(),
        Settings::default()
    )
    .unwrap();
    picks(ready.engine(), &PROMPT, NEW);
    let error = refused!(Tensors::of(&aliased(&said)).stored_as::<Affine>());
    std::assert_matches!(cause(&error), MetadataError::Dense { name, .. } if name == q);
}

/// A matrix that lacks a part is refused before any weight is read: here the head, which is read last, of tensors that lack the first
/// matrix read too, the first layer's keys.
#[test]
fn a_quantized_matrix_without_all_its_parts_is_refused_first() {
    let first = "model.layers.0.self_attn.k_proj";
    let mut file = quantized(|_| true);
    file.tensors
        .retain(|name, _| !name.starts_with(&format!("{first}.")));

    for part in ["weight", "scales", "biases"] {
        let mut lacking = file.clone();
        lacking.tensors.remove(&format!("lm_head.{part}")).unwrap();
        let error = refused!(Tensors::of(&lacking).stored_as::<Affine>());
        if part == "biases" {
            std::assert_matches!(
                cause(&error),
                QuantError::MissingPart { name, part, .. }
                    if name == "lm_head" && part == "biases"
            );
        } else {
            std::assert_matches!(
                cause(&error),
                FormatError::Matrix { name, expected, .. }
                    if name == "lm_head" && *expected == "affine"
            );
        }
    }

    // With all of them, the first is missed once weights are read.
    let error = refused!(Tensors::of(&file).stored_as::<Affine>());
    std::assert_matches!(cause(&error), QuantError::MissingWeight { name } if name == first);
}

#[test]
fn a_config_exempts_plain_matrices_by_any_name_the_source_calls_them() {
    let file = weights();
    let matrices = (file.tensors.iter())
        .filter(|(_, (desc, _))| desc.shape.len() > 1)
        .filter_map(|(name, _)| name.strip_suffix(".weight"));
    let matrices: Vec<&str> = matrices.collect();
    let want = by_hand(spec(&[]), &file, 512);

    // A quantization that says each matrix it loads isn't quantized: by its own name, or by another the source calls it.
    for named in [
        |name: &str| name.to_owned(),
        |name: &str| format!("alias.{name}"),
    ] {
        let exempt = (matrices.iter()).fold(String::new(), |mut exempt, name| {
            write!(exempt, r#", "{}": false"#, named(name)).unwrap();
            exempt
        });
        let made = folder("composed-exempt", &config(&exempt), &file);
        let checkpoint = Checkpoint::read(&made.0).unwrap();
        let aliased = Aliased {
            source: &checkpoint,
            alias: |name: &str| Some(format!("alias.{name}")),
        };
        let tensors = Tensors::new(&made.0, &aliased).stored_as::<Affine>();
        let mut ready = built!(spec(&[]), tensors, Settings::default()).unwrap();
        assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
    }
}

/// [`routed_weights`] with every matrix that `picks` names quantized as [`params`] say.
fn routed_quantized(picks: impl Fn(&str) -> bool) -> TensorFile {
    let file = routed_weights();
    let [quantized, _] = copies(&file, params(), DType::F32, |name| {
        in_groups(&file, name) && picks(name)
    });
    quantized
}

/// Room for every expert of [`routed`]'s model.
fn room() -> Settings {
    settings(&["store.gib=1", "store.slots=8"])
}

/// A source whose settings may also call one matrix by another name, which experts read from the tensors given can hold.
type Calling<S> = Aliased<Arc<S>, fn(&str) -> Option<String>>;

#[test]
fn a_routed_models_matrices_are_held_against_what_the_files_say_by_any_name_the_source_calls_them()
{
    // A matrix it loads, and an expert's, each left plain and called `called` too.
    let q: fn(&str) -> Option<String> =
        |name| (name == "model.layers.0.self_attn.q_proj").then(|| "called".into());
    let e: fn(&str) -> Option<String> =
        |name| (name == "model.layers.0.mlp.experts.1.up_proj").then(|| "called".into());
    for (plain, alias) in [
        ("model.layers.0.self_attn.q_proj", q),
        ("model.layers.0.mlp.experts.1.up_proj", e),
    ] {
        let plain_one = routed_quantized(|name| name != plain);
        let block = |more: &str| {
            let numbers = format!(r#"{{"bits": 4, "group_size": 32{more}}}"#);
            Arc::new(TensorFile {
                metadata: [("quantization".into(), numbers)].into(),
                ..plain_one.clone()
            })
        };
        let said = block(r#", "called": {"bits": 4, "group_size": 32}"#);
        let unsaid = block("");

        // Unsaid, it is built and runs; said quantized by the other name, it is refused, naming it.
        let unsaid: Calling<TensorFile> = Aliased {
            source: unsaid,
            alias,
        };
        let mut ready =
            built!(routed(), Tensors::of(unsaid).stored_as::<Affine>(), room()).unwrap();
        picks(ready.engine(), &PROMPT, NEW);
        ready.finish(Ok(())).unwrap();
        let said: Calling<TensorFile> = Aliased {
            source: said,
            alias,
        };
        let got = built!(routed(), Tensors::of(said).stored_as::<Affine>(), room());
        let error = got.err().expect("refused");
        std::assert_matches!(cause(&error), MetadataError::Dense { name, .. } if name == plain);
    }
}

#[test]
fn experts_that_run_nowhere_keep_their_records_and_hold_no_router_against_the_format() {
    // [`routed`]'s model, and a part of experts declared from the root and run nowhere, keyed after its layers.
    let unused = || {
        let mut spec = routed();
        let experts = ExpertsSpec::new(GatedSpec::new(INNER, SwigluArithmetic::DEFAULT));
        let (name, entry) = (Name::root("unused.mlp"), Name::root("unused.norm"));
        spec.declare_experts(experts, name, entry, 7);
        spec
    };

    // Their records and entry, plain; their router quantized, which no other matrix is.
    let mut file = routed_weights();
    add(&mut file, "unused.norm", &[HIDDEN]);
    add(&mut file, "unused.mlp.gate", &[EXPERTS, HIDDEN]);
    for expert in 0..EXPERTS {
        let record = |part: &str| format!("unused.mlp.experts.{expert}.{part}");
        add(&mut file, &record("gate_proj"), &[INNER, HIDDEN]);
        add(&mut file, &record("up_proj"), &[INNER, HIDDEN]);
        add(&mut file, &record("down_proj"), &[HIDDEN, INNER]);
    }
    let [file, _] = copies(&file, params(), DType::F32, |name| {
        name == "unused.mlp.gate"
    });
    assert!(file.tensors.contains_key("unused.mlp.gate.scales"));

    let resolved = unused().resolve().unwrap();
    assert!(!resolved.names().contains("unused.mlp.gate"));
    assert!(
        resolved
            .records()
            .unwrap()
            .contains("unused.mlp.experts.0.gate_proj")
    );
    let mut ready = built!(unused(), Tensors::of(file).stored_as::<Dense>(), room()).unwrap();
    picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(())).unwrap();
}

#[test]
fn a_config_exempts_a_routed_models_plain_matrices_by_any_name_the_source_calls_them() {
    let file = routed_weights();
    let matrices = (file.tensors.iter())
        .filter(|(_, (desc, _))| desc.shape.len() > 1)
        .filter_map(|(name, _)| name.strip_suffix(".weight"));
    let matrices: Vec<&str> = matrices.collect();
    let plain = Arc::new(file.clone());
    let mut ready = built!(
        routed(),
        Tensors::of(Arc::clone(&plain)).stored_as::<Dense>(),
        room()
    )
    .unwrap();
    let want = picks(ready.engine(), &PROMPT, NEW);
    ready.finish(Ok(())).unwrap();

    // A quantization that says each matrix it loads, and each expert's, isn't quantized: by its own name, or by another the source
    // calls it.
    for named in [
        |name: &str| name.to_owned(),
        |name: &str| format!("alias.{name}"),
    ] {
        let exempt = (matrices.iter()).fold(String::new(), |mut exempt, name| {
            write!(exempt, r#", "{}": false"#, named(name)).unwrap();
            exempt
        });
        let made = folder("composed-routed-exempt", &config(&exempt), &file);
        let checkpoint = Arc::new(Checkpoint::read(&made.0).unwrap());
        let aliased: Calling<Checkpoint<Vec<u8>>> = Aliased {
            source: checkpoint,
            alias: |name: &str| Some(format!("alias.{name}")),
        };
        let tensors = Tensors::new(&made.0, aliased).stored_as::<Affine>();
        let mut ready = built!(routed(), tensors, room()).unwrap();
        assert_eq!(picks(ready.engine(), &PROMPT, NEW), want);
        ready.finish(Ok(())).unwrap();
    }
}

/// [`spec`]'s model and a layer that guesses under `mtp` from the root, of attention over pairs and a feed, joined as Qwen4's is.
fn guessing() -> Spec<Guessing> {
    guessing_of(|| attention(true))
}

/// The same, of the mixer that `mixer` describes.
fn guessing_of<M: Describe>(mixer: impl Fn() -> Desc<M>) -> Spec<GuessingOf<M>> {
    let feed = GatedSpec::new(INNER, SwigluArithmetic::DEFAULT);
    let layer = |layer: &mut Layer<'_, GuessingOf<M>>| {
        layer
            .token_mixer(mixer(), "self_attn")
            .after("input_layernorm");
        layer
            .feed(feed.clone(), "mlp")
            .after("post_attention_layernorm");
    };
    bare(&[]).layers(LAYERS, layer).draft(
        StreamJoinSpec::new(1, 1e-5),
        Name::root("mtp"),
        |draft| {
            draft.layer("layers.0", |own| {
                layer(own);
            });
            draft.last("norm");
        },
    )
}

/// The bits of the scores of each head that `model`, of `config`, gives from its empty `state`: [`PROMPT`] read, then a token decoded,
/// guessed after with the next.
fn guessed<A: Drive<Backend>>(model: &A, config: &A::Config, state: A::State) -> Vec<u32> {
    let mut sequence = Sequence::new(state);
    let backend = Backend::new();
    let mut scores = step(&backend, (model, config), &mut sequence, &PROMPT, None);
    scores.extend(step(
        &backend,
        (model, config),
        &mut sequence,
        &[14],
        Some(7),
    ));
    scores.into_iter().map(f32::to_bits).collect()
}

/// Made-up `f32` weights of [`guessing`]'s model: [`weights`], and its layer that guesses'.
fn guessing_weights() -> TensorFile {
    let mut file = weights();
    add_guessing(&mut file);
    file
}

/// `file` with made-up weights of a layer that guesses, as [`guessing`] names them.
fn add_guessing(file: &mut TensorFile) {
    for part in ["input_layernorm", "post_attention_layernorm"] {
        add(file, &format!("mtp.layers.0.{part}"), &[HIDDEN]);
    }
    for (part, shape) in [
        ("self_attn.q_proj", [32, HIDDEN]),
        ("self_attn.k_proj", [16, HIDDEN]),
        ("self_attn.v_proj", [16, HIDDEN]),
        ("self_attn.o_proj", [HIDDEN, 32]),
        ("mlp.gate_proj", [INNER, HIDDEN]),
        ("mlp.up_proj", [INNER, HIDDEN]),
        ("mlp.down_proj", [HIDDEN, INNER]),
    ] {
        add(file, &format!("mtp.layers.0.{part}"), &shape);
    }
    for norm in ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"] {
        add(file, &format!("mtp.{norm}"), &[HIDDEN]);
    }
    for product in ["fc_embedding", "fc_hidden"] {
        add(file, &format!("mtp.{product}"), &[HIDDEN, HIDDEN]);
    }
}

#[test]
fn a_dense_spec_with_a_layer_that_guesses_loads_through_the_builder_as_it_is_built_by_hand() {
    let file = guessing_weights();

    // By hand, and through the builder, as a dense model composed in code loads.
    let resolved = Arc::new(guessing().resolve().unwrap().typed(&Dense, &file).unwrap());
    let backend = Arc::new(Backend::new());
    let model = spec::build_shared(resolved, backend, &Dense, &file, (), &InMemory).unwrap();
    let want = guessed(&model, model.config(), model.state().unwrap());
    // Both heads score a decoded token.
    assert_eq!(want.len(), (PROMPT.len() + 2) * VOCAB);

    let tensors = Tensors::of(&file).stored_as::<Dense>();
    let mut ready = built!(guessing(), tensors, Settings::default()).unwrap();
    let model = ready.engine().model();
    assert!(model.config().resolved().draft().is_some());
    assert_eq!(guessed(model, model.config(), model.state().unwrap()), want);
}

/// N-grams of three tokens, of two tables of each length, of 48 rows two wide in all.
fn ngrams() -> NGramsSpec {
    let hash = NGramHash {
        n: 3,
        tables: 2,
        multipliers: vec![3, 1_000_003, 12_345_679],
        sizes: vec![7, 11, 13, 17],
        offsets: vec![0, 7, 18, 31],
        fill: 5,
        stop: Some(5),
    };
    NGramsSpec::new(hash, [48, 2], [4, 3], 1, 1e-5)
}

/// [`spec`]'s model, with n-grams before its last layer.
fn tokened() -> Spec<Tokened> {
    let feed = GatedSpec::new(INNER, SwigluArithmetic::DEFAULT);
    let mut layers = 0..;
    bare(&[]).layers(LAYERS, |layer| {
        if layers.next() == Some(LAYERS - 1) {
            layer.tokens(ngrams(), "ple");
        }
        layer
            .token_mixer(Or::Second(attention(true)), "self_attn")
            .after("input_layernorm");
        layer
            .feed(feed.clone(), "mlp")
            .after("post_attention_layernorm");
    })
}

/// Made-up `f32` weights of [`tokened`]'s model: [`weights`], and its n-grams', their tables in two shards.
fn tokened_weights() -> TensorFile {
    let mut file = weights();
    add_ngrams(&mut file, LAYERS - 1);
    file
}

/// `file` with made-up weights of the [`ngrams`] before layer `layer`.
fn add_ngrams(file: &mut TensorFile, layer: usize) {
    let ple = format!("model.layers.{layer}.ple");
    for shard in 0..2 {
        let name = format!("{ple}.ple_embedding.ngram_embedding.shard_{shard}");
        add(file, &name, &[24, 2]);
    }
    for (part, shape) in [
        ("key_proj", &[HIDDEN, 8][..]),
        ("value_proj", &[HIDDEN, 8]),
        ("norm_key", &[HIDDEN]),
        ("norm_query", &[HIDDEN]),
        ("norm_conv", &[HIDDEN]),
        ("conv1d", &[HIDDEN, 1, 4]),
    ] {
        add(file, &format!("{ple}.{part}"), shape);
    }
}

#[test]
fn a_model_composed_with_ngrams_reads_its_tables_as_its_settings_say() {
    let file = tokened_weights();
    let resolved = tokened().resolve().unwrap();
    let want = logits!(&spec::build(resolved, Arc::new(Backend::new()), &Dense, &file).unwrap());

    // Without a folder, its tables are read into memory; said to be on disk, it is refused.
    let tensors = Tensors::of(&file).stored_as::<Dense>();
    let mut ready = built!(tokened(), tensors.clone(), Settings::default()).unwrap();
    assert_eq!(logits!(ready.engine().model()), want);
    assert_eq!(ready.table_reads().gathers, 0);
    let refused = built!(tokened(), tensors, settings(&["tables.on_disk=true"]));
    std::assert_matches!(refused.map(drop), Err(BuildError::TablesWithoutFolder));

    // In a folder, their rows are read from its files, of no section or a partial one; said not to be, into memory.
    let made = Made::new("composed-ngrams");
    save(&made.0, &file);
    let checkpoint = Checkpoint::read(&made.0).unwrap();
    let folder = Tensors::new(&made.0, &checkpoint).stored_as::<Dense>();
    for (changes, from_disk) in [
        (&[][..], true),
        (&["tables.threads=2"], true),
        (&["tables.on_disk=false"], false),
    ] {
        let mut ready = built!(tokened(), folder.clone(), settings(changes)).unwrap();
        assert_eq!(logits!(ready.engine().model()), want, "{changes:?}");
        assert_eq!(ready.table_reads().gathers > 0, from_disk, "{changes:?}");
    }
}

/// A model of [`Attention`], and of the feed and the n-grams that `feed` and `tokens` describe of each layer, by number.
fn parted<F: FeedChoice, T: TokensChoice>(
    feed: impl Fn(usize) -> Desc<F>,
    tokens: impl Fn(usize) -> Desc<T>,
) -> Spec<Composed<Attention, F, Plain, Table, T>> {
    let mut layers = 0..;
    bare(&[]).layers(LAYERS, |layer| {
        let at = layers.next().unwrap();
        layer.tokens(tokens(at), "ple");
        layer
            .token_mixer(attention(true), "self_attn")
            .after("input_layernorm");
        layer
            .feed(feed(at), "mlp")
            .after("post_attention_layernorm");
    })
}

/// Made-up weights of [`parted`]'s model.
fn parted_weights() -> TensorFile {
    let mut file = weights();
    for layer in 0..LAYERS {
        add_ngrams(&mut file, layer);
    }
    file
}

/// Feeds and token parts of two kinds are what each is alone, also with terms on their products, at the same addresses.
#[test]
fn feeds_and_ngrams_of_two_kinds_are_what_each_is_alone() {
    let file = parted_weights();
    let feed = || GatedSpec::new(INNER, SwigluArithmetic::DEFAULT);
    let plain = || parted::<Gated, NGrams>(|_| feed(), |_| ngrams());
    let either = || {
        parted::<Either<Gated, Gated>, Either<NGrams, NGrams>>(
            |layer| match layer {
                0 => Or::First(feed()),
                _ => Or::Second(feed()),
            },
            |layer| match layer {
                0 => Or::Second(ngrams()),
                _ => Or::First(ngrams()),
            },
        )
    };

    // Terms on a feed and on n-grams of each kind: a layer's parts are its n-grams, its mixer and its feed.
    let backend = Backend::new();
    let records = || -> TermRecords<LowRankRecord<Backend>> {
        let record = |[rows, cols]: [usize; 2], seed| {
            let made = |len, seed| {
                let desc = TensorDesc::new(DType::F32, [len]);
                let bytes = values::bytes(DType::F32, &values::around(len, seed, 0.5));
                backend
                    .upload(&TensorView::new(desc, &bytes).unwrap())
                    .unwrap()
            };
            let (a, b) = (made(2 * cols, seed), made(2 * rows, seed + 1));
            LowRankRecord {
                a,
                b,
                rank: 2,
                scale: 0.5,
            }
        };
        [
            ("parts.0.value", [HIDDEN, 8]),
            ("parts.2.up", [INNER, HIDDEN]),
            ("parts.3.key", [HIDDEN, 8]),
            ("parts.5.down", [HIDDEN, INNER]),
        ]
        .into_iter()
        .enumerate()
        .map(|(seed, (at, shape))| {
            let key = ProductKey::parse(at).unwrap();
            (key, (record(shape, 3 * seed), AddAt::Rounded))
        })
        .collect()
    };
    macro_rules! logits_of {
        ($spec:expr) => {{
            let build = || {
                let resolved = $spec.resolve().unwrap();
                spec::build(resolved, Arc::new(Backend::new()), &Dense, &file).unwrap()
            };
            let adapted = build().with_term_records::<LowRank>(records()).unwrap();
            assert_eq!(adapted.term_records().unwrap().len(), 4);
            [logits!(&build()), logits!(&adapted)]
        }};
    }
    let want = logits_of!(plain());
    assert_eq!(logits_of!(either()), want);
    assert_ne!(want[0], want[1]);

    // Its tables are named whichever kind it is.
    let named = ngrams().tables(Some("ple"));
    let kinds: [Desc<Either<NGrams, NGrams>>; 2] = [Or::First(ngrams()), Or::Second(ngrams())];
    assert_eq!(named.len(), 1);
    assert!(kinds.iter().all(|kind| kind.tables(Some("ple")) == named));
}

#[test]
fn the_tables_section_is_read_where_the_models_choices_may_have_tables() {
    let given = || settings(&["tables.threads=2", "tables.window=4"]);

    // Left unread for a model whose choices have no tables.
    let mut unread = given();
    ComposedSettings::<Backend>::read(&mut unread, cores().reference().id(), false).unwrap();
    assert_eq!(unread.unread(), ["tables"]);

    // Read for one that may have them, a part of the section said, and what no setting is named left unread.
    let mut read = given();
    let tables = ComposedSettings::<Backend>::read(&mut read, cores().reference().id(), true)
        .unwrap()
        .tables
        .unwrap();
    assert_eq!(read.unread(), ["tables.window"]);
    assert_eq!((tables.on_disk, tables.threads), (None, 2));
}

#[test]
fn layers_that_read_the_firsts_keys_keep_the_bytes_recorded() {
    let resolved = sharing().resolve().unwrap();
    // One state, the first layer's keys and values, which every later layer reads in the step.
    assert_eq!(resolved.writers(), [0]);
    let backend = Arc::new(Backend::new());
    let model = spec::build(resolved, Arc::clone(&backend), &Dense, &weights()).unwrap();

    // The prompt in two pieces, then two decodes: each step's logits and the first layer's kept keys and values.
    let naming = Naming {
        scores: "logits",
        writers: [(0, "part.0".into())].into(),
    };
    let reads = [&PROMPT[..5], &PROMPT[5..], &[2], &[9]].map(Read::of);
    let named = baselines::baseline(
        &*backend,
        (&model, model.config()),
        model.state().unwrap(),
        &reads,
        &naming,
    );
    let recorded = Recorded::new(fixtures!().path("recorded"));
    recorded.check_tensors("sharing", &baselines::file(&named));
}
