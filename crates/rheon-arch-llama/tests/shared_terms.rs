//! Terms on a declaration that a looped Llama runs twice: read by every run, beside terms of a part's own, frozen beneath terms
//! that train, and refused where they can't be. The looped model is the `plain_f32` fixture's layers run twice in turn; the copied
//! model declares them twice, its second set of layers reading the first's tensors.

use std::{
    alloc::{self, GlobalAlloc, System},
    assert_matches,
    cell::Cell,
    path::Path,
    sync::{Arc, OnceLock},
};

use rheon_arch_llama::{self as llama, Config, Llama, LlamaChoices};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Architecture, Backend as _, Dense, Error, ParamKey, ProductKey, Sequence, Step, TensorSource,
    TensorView,
    capability::Trains,
    ir::{Bindings, Bound, Effect, PlanCtx, StepShape},
    lower::Arch,
};
use rheon_decoder::SharedError;
use rheon_decoder::{
    Decoder, DecoderTerms, NoExperts, Overlaid,
    spec::{self, Declaration, Described, Passed, Spec, UsedState},
};
use rheon_layers::base::{
    Adapted, AddAt, LowRank, LowRankRecord, SavesTerms as _, TermRecords, Version, decode,
};
use rheon_testing::cause;
use rheon_testing::values::near;
use rheon_train::{Adam, CrossEntropy, Trainer};
use rheon_weights_safetensors::Safetensors;
use sequences::update;

#[path = "sequences/mod.rs"]
mod sequences;
#[path = "shared_terms/train.rs"]
mod train;

/// A Llama with terms installed by address.
type Shared = Decoder<Described<LlamaChoices, Dense>, Backend, NoExperts, LowRank, Overlaid>;

const RANK: usize = 2;
const QUERIES: [usize; 2] = [24, 24];
const VALUES: [usize; 2] = [6, 24];
const OUTPUT: [usize; 2] = [24, 24];
const UP: [usize; 2] = [40, 24];
const DOWN: [usize; 2] = [24, 40];

/// The fixture's settings and weights, read once.
fn fixture() -> (Config, Arc<Safetensors<Vec<u8>>>) {
    static READ: OnceLock<(Config, Arc<Safetensors<Vec<u8>>>)> = OnceLock::new();
    let (config, file) = READ.get_or_init(|| {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/model_plain_f32.safetensors");
        let file = Safetensors::read(&path).unwrap();
        let config = serde_json::from_str(&file.metadata()["config"]).unwrap();
        (config, Arc::new(file))
    });
    (config.clone(), Arc::clone(file))
}

/// The fixture's weights, layer `n` of a deeper model reading layer `n` modulo the fixture's.
struct Weights {
    file: Arc<Safetensors<Vec<u8>>>,
    layers: usize,
}

impl TensorSource for Weights {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let name = match name.strip_prefix("model.layers.") {
            Some(rest) => {
                let (layer, rest) = rest.split_once('.')?;
                let layer: usize = layer.parse().ok()?;
                format!("model.layers.{}.{rest}", layer % self.layers)
            }
            None => name.to_owned(),
        };
        self.file.get(&format!("w.{name}"))
    }
}

/// The model `spec` describes, of the fixture's weights.
fn built(spec: Spec<LlamaChoices>) -> Llama<Backend, Dense> {
    let (config, file) = fixture();
    let weights = Weights {
        file,
        layers: config.layers,
    };
    spec::build(
        spec.resolve().unwrap(),
        Arc::new(Backend::new()),
        &Dense,
        &weights,
    )
    .unwrap()
}

/// The fixture's layers run twice in turn: parts 6 to 11 run the declarations of parts 0 to 5.
fn looped() -> Llama<Backend, Dense> {
    let (config, _) = fixture();
    let mut spec = llama::spec(&config).unwrap();
    for run in spec.runs().to_vec() {
        spec.run_part(run.part, None, Passed::default()).unwrap();
    }
    built(spec)
}

/// The fixture's layers declared twice, each declaration run once.
fn copied() -> Llama<Backend, Dense> {
    let (config, _) = fixture();
    let deeper = Config {
        layers: 2 * config.layers,
        ..config
    };
    built(llama::spec(&deeper).unwrap())
}

/// The fixture's layers run once, the first's keys and values named, then the first layer's attention again reading those it wrote in
/// the step, and its feed: part 6 runs declaration 0 and makes no keys, part 7 declaration 1.
fn reading() -> Llama<Backend, Dense> {
    let (config, _) = fixture();
    let llama = llama::spec(&config).unwrap();
    let [
        Declaration::TokenMixer(attention),
        Declaration::Feed(feed),
        ..,
    ] = llama.declarations()
    else {
        unreachable!("Llama's layers are attention and a feed")
    };

    // Llama's spec, its first layer's state named.
    let mut spec = Spec::new(config.hidden)
        .joins(*llama.shortcut().unwrap())
        .ends(llama.ends_of().unwrap().clone())
        .last("norm")
        .within("model")
        .stops(&config.ends);
    if let Some(dtype) = config.dtype {
        spec = spec.rows(dtype);
    }
    let mut first = true;
    let layers = spec.declare_layers(config.layers, |layer| {
        layer
            .token_mixer(attention.piece.clone(), "self_attn")
            .after("input_layernorm");
        if first {
            layer.uses([UsedState::named("first", Effect::Writes)]);
            first = false;
        }
        layer
            .feed(feed.piece.clone(), "mlp")
            .after("post_attention_layernorm");
    });
    spec.run(&layers).unwrap();

    let [mixer, feed] = [0, 1].map(|at| layers[0].runs()[at].part);
    let reads = vec![UsedState::named("first", Effect::ReadsStep)];
    spec.run_part(mixer, Some(reads), Passed::default())
        .unwrap();
    spec.run_part(feed, None, Passed::default()).unwrap();
    built(spec)
}

/// A made-up record of a product of `outputs` and `inputs`, its values from `seed`.
fn record(seed: usize, [outputs, inputs]: [usize; 2]) -> LowRankRecord<Backend> {
    #[expect(clippy::cast_precision_loss, reason = "small made-up values")]
    let values = |len: usize, salt: usize| -> Vec<f32> {
        (0..len)
            .map(|n| ((n * 7 + seed * 13 + salt * 5) % 17) as f32 / 34.0 - 0.25)
            .collect()
    };
    LowRankRecord {
        a: Buffer::from_f32s(&values(RANK * inputs, 0)),
        b: Buffer::from_f32s(&values(outputs * RANK, 1)),
        rank: RANK,
        scale: 0.5,
    }
}

/// Records at addresses, each of its seed and product's shape.
fn records(terms: &[(&str, usize, [usize; 2])]) -> TermRecords<LowRankRecord<Backend>> {
    (terms.iter())
        .map(|&(at, seed, shape)| {
            let key = ProductKey::parse(at).unwrap();
            (key, (record(seed, shape), AddAt::Rounded))
        })
        .collect()
}

/// `model` with `terms` at their addresses.
fn with(model: Llama<Backend, Dense>, terms: &[(&str, usize, [usize; 2])]) -> Shared {
    model.with_term_records(records(terms)).unwrap()
}

/// The bits of `model`'s scores of a prompt and then of one token decoded after it, the second read from the state the first left;
/// and how many allocations its steps' encoding made on this thread.
fn scores<A: Architecture<Backend>>(
    model: &A,
    config: &A::Config,
    state: A::State,
) -> (Vec<u32>, usize) {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut sequence = Sequence::new(state);
    let (mut out, mut made) = (Vec::new(), 0);
    for tokens in [&[3_u32, 7, 1, 9, 12][..], &[4]] {
        let shape = match tokens.len() {
            1 => StepShape::Decode { sequences: 1 },
            rows => StepShape::Prefill { tokens: rows },
        };
        let plan = A::plan(config, shape, &mut PlanCtx::new(&backend)).unwrap();
        let mut step = Step::new(&queue);
        step.stage(&mut sequence, tokens.len()).unwrap();
        let mut values = Bindings::new(&plan);
        let bytes = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let tokens_in = Bound::Buffer(Buffer::from_bytes(bytes));
        values.bind(plan.inputs()[0], tokens_in).unwrap();
        made += allocations(|| {
            step.encode(&plan, &Arch(model), &mut values, &[&sequence])
                .unwrap();
        });
        let rows = [tokens.len()];
        step.submit(&queue)
            .unwrap()
            .finish(&mut [&mut sequence], &rows)
            .unwrap();
        let last = plan.stages().last().unwrap().outputs[0];
        let scored = values.buffer(last).unwrap().to_f32s();
        out.extend(scored.iter().map(|v| v.to_bits()));
    }
    (out, made)
}

/// [`scores`] of a decoder.
fn scored(model: &Shared) -> (Vec<u32>, usize) {
    scores(model, model.config(), model.state().unwrap())
}

#[test]
fn one_record_on_a_declaration_is_read_by_every_run() {
    let shared = with(looped(), &[("declared.0.keys.queries", 1, QUERIES)]);
    let on_each = [
        ("parts.0.keys.queries", 1, QUERIES),
        ("parts.6.keys.queries", 1, QUERIES),
    ];
    let copied = with(copied(), &on_each);
    assert_eq!(scored(&shared).0, scored(&copied).0);

    // The term changes the scores, and on the second run too.
    let plain = with(looped(), &[]);
    let first = with(looped(), &[("parts.0.keys.queries", 1, QUERIES)]);
    assert_ne!(scored(&shared).0, scored(&plain).0);
    assert_ne!(scored(&shared).0, scored(&first).0);
}

#[test]
fn a_part_reads_its_declarations_terms_beside_its_own() {
    let shared = with(
        looped(),
        &[
            ("declared.0.keys.queries", 1, QUERIES),
            ("parts.0.keys.values", 2, VALUES),
        ],
    );
    let copied = with(
        copied(),
        &[
            ("parts.0.keys.queries", 1, QUERIES),
            ("parts.6.keys.queries", 1, QUERIES),
            ("parts.0.keys.values", 2, VALUES),
        ],
    );
    assert_eq!(scored(&shared).0, scored(&copied).0);
}

#[test]
fn a_feed_reads_its_declarations_terms_beside_its_own() {
    let shared = with(
        looped(),
        &[("declared.1.up", 1, UP), ("parts.1.down", 2, DOWN)],
    );
    let copied = with(
        copied(),
        &[
            ("parts.1.up", 1, UP),
            ("parts.7.up", 1, UP),
            ("parts.1.down", 2, DOWN),
        ],
    );
    assert_eq!(scored(&shared).0, scored(&copied).0);
    assert_ne!(scored(&shared).0, scored(&with(looped(), &[])).0);
}

#[test]
fn a_part_takes_its_declarations_slots_by_name_where_a_run_lacks_some() {
    // Part 6 reads part 0's keys and values, so its walk has no slots for them: the output is its second slot, and part 0's fourth.
    let local = [("parts.0.keys.values", 2, VALUES)];
    let shared = with(
        reading(),
        &[local[0], ("declared.0.keys.output", 3, OUTPUT)],
    );
    let on_each = with(
        reading(),
        &[
            local[0],
            ("parts.0.keys.output", 3, OUTPUT),
            ("parts.6.keys.output", 3, OUTPUT),
        ],
    );
    assert_eq!(scored(&shared).0, scored(&on_each).0);

    // A term on keys that part 6 doesn't make is refused, naming it.
    let refused =
        reading().with_term_records::<LowRank>(records(&[("declared.0.keys.keys", 4, VALUES)]));
    assert_matches!(
        cause::<SharedError>(&refused.map(drop).unwrap_err()),
        SharedError::Unused { part: 6, .. }
    );
}

#[test]
fn reading_a_declarations_terms_allocates_nothing_more() {
    let shared = with(looped(), &[("declared.0.keys.queries", 1, QUERIES)]);
    let on_each = [
        ("parts.0.keys.queries", 1, QUERIES),
        ("parts.6.keys.queries", 1, QUERIES),
    ];
    let own = with(looped(), &on_each);
    let (bits, made) = scored(&shared);
    let (want, own_made) = scored(&own);
    assert_eq!(bits, want);
    assert_eq!(made, own_made);

    // Terms installed whole, each part reading its own alone, allocate as those installed by address.
    let model = looped();
    let terms = DecoderTerms::from_records(model.loaded(), records(&on_each)).unwrap();
    let whole = model.with_terms::<LowRank>(terms).unwrap();
    let (bits, made) = scores(&whole, whole.config(), whole.state().unwrap());
    assert_eq!((bits, made), (want, own_made));
}

#[test]
fn terms_that_cant_be_read_together_are_refused() {
    let refused = |model: Llama<Backend, Dense>, terms: &[(&str, usize, [usize; 2])]| {
        model.with_term_records::<LowRank>(records(terms)).map(drop)
    };

    // A product with a term of its own and one of its declaration's.
    let both = [
        ("declared.0.keys.queries", 1, QUERIES),
        ("parts.6.keys.queries", 2, QUERIES),
    ];
    assert_matches!(
        cause::<SharedError>(&refused(looped(), &both).unwrap_err()),
        SharedError::Duplicate { part: 6, .. }
    );

    // One that doesn't fit its product.
    assert_matches!(
        refused(looped(), &[("declared.0.keys.queries", 1, VALUES)]),
        Err(_)
    );

    // A declaration's terms on a model that runs it once, whose parts' addresses are as they were.
    assert_matches!(
        refused(copied(), &[("declared.0.keys.queries", 1, QUERIES)]),
        Err(Error::Request(_))
    );
    let once = with(copied(), &[("parts.0.keys.queries", 1, QUERIES)]);
    let addresses: Vec<String> = (once.term_records().unwrap().keys())
        .map(ToString::to_string)
        .collect();
    assert_eq!(addresses, ["parts.0.keys.queries"]);
}

#[test]
fn a_declarations_terms_are_saved_and_read_by_their_address() {
    let written = [
        ("declared.0.keys.queries", 1, QUERIES),
        ("parts.0.keys.values", 2, VALUES),
    ];
    let saved = with(looped(), &written);
    let file = saved.write_terms(&adapted("1")).unwrap();
    let (_, read) = decode::<Backend, LowRank>(&Backend::new(), &file, &base("1")).unwrap();
    let again = looped().with_term_records::<LowRank>(read).unwrap();
    assert_eq!(scored(&again).0, scored(&saved).0);

    // Read into a model of others' terms of the same shapes, in place of its own.
    let mut other = with(
        looped(),
        &[
            ("declared.0.keys.queries", 5, QUERIES),
            ("parts.0.keys.values", 6, VALUES),
        ],
    );
    other.read_terms(&file, &base("1")).unwrap();
    assert_eq!(scored(&other).0, scored(&saved).0);

    // Refused: by a model whose parts' terms are their own, and by another base's.
    let (_, read) = decode::<Backend, LowRank>(&Backend::new(), &file, &base("1")).unwrap();
    assert_matches!(
        copied().with_term_records::<LowRank>(read).map(drop),
        Err(_)
    );
    let model = looped();
    let local = records(&[
        ("parts.0.keys.queries", 1, QUERIES),
        ("parts.0.keys.values", 2, VALUES),
    ]);
    let terms = DecoderTerms::from_records(model.loaded(), local).unwrap();
    let mut whole = model.with_terms::<LowRank>(terms).unwrap();
    assert_matches!(whole.read_terms(&file, &base("1")), Err(_));
    let mut rewired = with(looped(), &written);
    assert_matches!(rewired.read_terms(&file, &base("2")), Err(_));
}

/// A term of declaration `declaration`'s, run by parts `declaration` and `declaration + 6`, on its product `slot` of `shape`.
type Frozen<'a> = (usize, &'a str, [usize; 2]);

/// Trained alone beneath the frozen term `frozen`: `parts.0.keys.values`.
const TRAINED: &str = "parts.0.keys.values";

/// The update's loss and the trained term's gradient, of the looped model with `frozen` on its declaration and the trained term,
/// whose `A` is `a` if given.
fn beneath_shared((declaration, slot, shape): Frozen<'_>, a: Option<&[f32]>) -> (f32, Vec<f32>) {
    let shared = format!("declared.{declaration}.{slot}");
    let mut terms = records(&[(&shared, 1, shape), (TRAINED, 2, VALUES)]);
    if let Some(a) = a {
        let trained = ProductKey::parse(TRAINED).unwrap();
        terms.get_mut(&trained).unwrap().0.a = Buffer::from_f32s(a);
    }
    gradient(looped().with_term_records(terms).unwrap())
}

/// The same of the copied model, the frozen term each of its two parts' own.
fn beneath_copies((declaration, slot, shape): Frozen<'_>) -> (f32, Vec<f32>) {
    let [first, second] = [declaration, declaration + 6].map(|part| format!("parts.{part}.{slot}"));
    let terms = [
        (&first[..], 1, shape),
        (&second[..], 1, shape),
        (TRAINED, 2, VALUES),
    ];
    gradient(with(copied(), &terms))
}

/// The update's loss and the trained term's gradient, `A`'s then `B`'s, of `model`.
fn gradient(model: Shared) -> (f32, Vec<f32>) {
    let config = model.config().clone();
    let gradients = trainer((model, config), &[TRAINED])
        .gradients(&update())
        .unwrap()
        .unwrap();
    let sum = &gradients.sums[&key(TRAINED)];
    (
        gradients.loss,
        sum.iter().flat_map(Buffer::to_f32s).collect(),
    )
}

#[test]
fn a_local_term_beneath_a_frozen_declarations_term_has_the_copied_models_gradient() {
    // Frozen terms that part 6's attention and part 7's feed read again above the values that train: a mixer's and a feed's.
    for frozen in [(0, "keys.queries", QUERIES), (1, "up", UP)] {
        let (_, got) = beneath_shared(frozen, None);

        // The copied model's: the same arithmetic, so the same bytes.
        assert_eq!(bits(&got), bits(&beneath_copies(frozen).1), "{}", frozen.1);

        // And `A`'s against numerical gradients.
        let start = record(2, VALUES).a.to_f32s();
        let h = 1e-2_f32;
        let numerical: Vec<f32> = (0..start.len())
            .map(|n| {
                let at = |by: f32| {
                    let mut moved = start.clone();
                    moved[n] += by;
                    f64::from(beneath_shared(frozen, Some(&moved)).0)
                };
                #[expect(clippy::cast_possible_truncation, reason = "a gradient in f32")]
                let slope = ((at(h) - at(-h)) / f64::from(2.0 * h)) as f32;
                slope
            })
            .collect();
        near(&got[..start.len()], &numerical, 1e-3, frozen.1);
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn key(product: &str) -> ParamKey {
    ParamKey::Term(ProductKey::parse(product).unwrap())
}

/// The base model's version under `revision`.
fn base(revision: &str) -> Version {
    Version {
        name: "plain_f32-looped".into(),
        revision: revision.into(),
    }
}

/// Terms of the base under `revision`.
fn adapted(revision: &str) -> Adapted {
    Adapted {
        base: base(revision),
        terms: Version {
            name: "shared".into(),
            revision: "1".into(),
        },
    }
}

/// A trainer of `model` that trains `keys`.
fn trainer<A: Trains<Backend>>(
    (model, config): (A, A::Config),
    keys: &[&str],
) -> Trainer<Backend, A, <Backend as rheon_core::Backend>::Queue, CrossEntropy, Adam> {
    let backend = Arc::new(Backend::new());
    let queue = backend.new_queue().unwrap();
    let keys = keys.iter().map(|k| key(k)).collect();
    Trainer::new(
        (backend, queue),
        (model, config),
        keys,
        (CrossEntropy, Adam::default()),
    )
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
