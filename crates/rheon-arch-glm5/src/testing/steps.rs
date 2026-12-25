//! A GLM-5 of four small layers with made-up weights, dense or 4-bit, and a fifth that guesses further ahead, built of its spec or by
//! its hand loader; and steps of either on any backend.

use std::{
    borrow::Cow,
    cell::RefCell,
    collections::BTreeMap,
    fs,
    ops::Range,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use crate::{
    AttentionKind, Checkpoint, Config, FeedForwardKind, Glm5, Glm5Ops, GlmRoute, Parts, Preset,
    State, catalog,
    spec::{self, Glm5Choices, Route},
};
use rheon_core::{
    Architecture, Backend, CacheRows, Commit, Cut, DType, Drive, Error, ExpertCatalog, ExpertKey,
    ExpertStore, Priority, ReadBack, Result, Sequence, Step, TensorDesc, TensorFile, TensorView,
    ir::{Bindings, Block, Bound, PlanCtx, Stage, StateUse, StepPlan, StepShape},
    lower::{Arch, Lower, LowerCx},
};
use rheon_decoder::{
    Landing,
    spec::{Describe, OfScoresSpec, RouteOn, RouteSpec},
};
use rheon_experts::{Keep, OnDemand, Reader, SourceReader};
use rheon_layers::{
    base::{CopyRows, load},
    moe::{
        Best, MakeRouted, MoeBlock, MoeRouter, OfScores, OnHost, Parted, RouteSteps, RunsRouted,
        Sigmoid, Swiglu,
    },
};
use rheon_quant_mlx::{Affine, AffineParams};
use rheon_states::Or;
use rheon_weights_safetensors::write;

use rheon_testing::{
    baselines::{self, Named, Naming, Read},
    values::bytes,
};

use super::{Decoded, Waiting, built};

/// An injected failure in the expert reader.
#[derive(Debug, thiserror::Error)]
pub enum ReadError {
    /// The test requested a read failure.
    #[error("read of {key:?} part {part} was refused")]
    Injected {
        /// Requested key.
        key: ExpertKey,
        /// Tensor part.
        part: usize,
    },
}

/// Lowers as the model does, and copies what each attention layer of each sequence holds before the step, in the same batch.
pub struct Copying<'a, M, B: Backend> {
    model: &'a M,
    config: &'a Config,
    backend: &'a B,
    held: RefCell<Vec<B::Buffer>>,
}

impl<M, B> Lower<B, State<B>> for Copying<'_, M, B>
where
    B: CopyRows,
    M: Architecture<B, State = State<B>>,
{
    fn owns(&self, block: &Block) -> bool {
        Arch(self.model).owns(block)
    }

    fn accepts(&self, plan: &StepPlan<B>) -> Result<()> {
        Arch(self.model).accepts(plan)
    }

    fn states(&self, block: &Block) -> Vec<StateUse> {
        Arch(self.model).states(block)
    }

    fn lower(&self, stage: &Stage, cx: &mut LowerCx<'_, B, State<B>>) -> Result<()> {
        if let Block::Attention { sublayer, .. } = stage.block {
            let config = self.config;
            let size = config.dtype.size_bytes();
            let index = config.latent.index.map_or(1, |index| index.dim);
            let mut held = self.held.borrow_mut();
            for state in cx.sequences.held(sublayer / 2)? {
                match state.inner()?.split() {
                    Or::First(own) => {
                        // The committed slot of each, of those that the buffers hold.
                        let widths = [config.delta.window(), config.delta.state()]
                            .map(|desc| desc.byte_len());
                        for (buffer, width) in own.kept.tensors.iter().zip(widths) {
                            let desc = TensorDesc::new(DType::U8, [width]);
                            let mut copy = self.backend.alloc_unset(&desc)?;
                            let slot = CacheRows {
                                buffer,
                                start: own.kept.slot,
                                rows: 1,
                            };
                            self.backend
                                .copy_rows(cx.batch, width, &[slot], &mut copy)?;
                            held.push(copy);
                        }
                    }
                    Or::Second(own) => {
                        let (latents, index_rows) = own.split();
                        let mut rows =
                            |segments: &[CacheRows<'_, B>], width: usize| -> Result<()> {
                                // Rows that a layer doesn't hold yet aren't copied.
                                let count: usize = segments.iter().map(|s| s.rows).sum();
                                if count > 0 {
                                    let desc = TensorDesc::new(DType::U8, [count * width]);
                                    let mut out = self.backend.alloc_unset(&desc)?;
                                    self.backend
                                        .copy_rows(cx.batch, width, segments, &mut out)?;
                                    held.push(out);
                                }
                                Ok(())
                            };
                        let kept: Vec<_> = latents.kept.tensor(0).collect();
                        rows(&kept, config.latent.latent * size)?;
                        let pooled: Vec<_> = index_rows.kept.pooled_of(0).collect();
                        let [keys, gates] = [0, 1].map(|tensor| index_rows.unfinished_of(tensor));
                        for segments in [keys?, gates?, pooled] {
                            rows(&segments, index * size)?;
                        }
                    }
                }
            }
        }
        Arch(self.model).lower(stage, cx)
    }
}

/// How many layers it has, without the one that guesses.
pub const LAYERS: usize = 4;
/// How many ids it has.
pub const VOCAB: usize = 37;
const HIDDEN: usize = 64;
const EXPERTS: u16 = 6;
const GROUP: usize = 32;
const PREFIX: &str = "model.language_model.";

/// `config`, guessing further ahead with its first layer that guesses.
pub fn guessing(mut config: Config) -> Config {
    config.guessing = true;
    config
}

/// The text configuration shared by the step model and its checkpoint fixtures.
pub const DOCUMENT: &str = r#"{
        "hidden_size": 64, "num_hidden_layers": 4, "vocab_size": 37, "rms_norm_eps": 1e-5,
        "layer_types": ["linear_attention", "deepseek_sparse_attention", "linear_attention", "deepseek_sparse_attention"],
        "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
        "num_attention_heads": 2, "q_lora_rank": 32, "kv_lora_rank": 32, "qk_nope_head_dim": 4, "v_head_dim": 16,
        "index_n_heads": 2, "index_head_dim": 4, "index_topk": 4, "index_kpool": 2,
        "linear_attn_config": {"num_heads": 2, "head_dim": 16, "short_conv_kernel_size": 3},
        "n_routed_experts": 6, "num_experts_per_tok": 2, "moe_intermediate_size": 32, "intermediate_size": 64,
        "n_shared_experts": 1, "routed_scaling_factor": 1.5, "swiglu_limit": 4.0, "hc_mult": 4
    }"#;

/// Delta attention and a dense layer, then both kinds of attention with experts.
pub fn config(dtype: DType) -> Config {
    let config: Config = serde_json::from_str(DOCUMENT).unwrap();
    config.with_dtype(dtype)
}

/// The same, whose checkpoint has a layer that guesses.
pub fn drafting(dtype: DType) -> Config {
    let mut config = config(dtype);
    config.drafts = vec![(AttentionKind::Latent, FeedForwardKind::Experts)];
    config
}

/// How a model's matrices are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// As they are.
    Dense,
    /// MLX's affine quantization, to 4 bits.
    FourBit,
    /// The same, but for the dense layer's up, stored as it is: its gate and up are laid out apart, the shared experts' alike.
    Mixed,
}

impl Format {
    /// The format its matrices are read in: MLX's affine one, quantized as stored.
    pub fn affine(self) -> Affine {
        let four = Some(AffineParams::new(4, GROUP).unwrap());
        let (default, overrides) = match self {
            Self::Dense => (None, BTreeMap::new()),
            Self::FourBit => (four, BTreeMap::new()),
            Self::Mixed => {
                let up = format!("{PREFIX}layers.0.mlp.up_proj");
                (four, BTreeMap::from([(up, None)]))
            }
        };
        Affine { default, overrides }
    }
}

/// Made-up numbers, the same for a name.
struct Numbers(u64);

impl Numbers {
    fn new(name: &str) -> Self {
        let mixed = name
            .bytes()
            .fold(7_u64, |all, b| all.wrapping_mul(131) + u64::from(b));
        Self(mixed)
    }

    fn next(&mut self) -> u16 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 48) as u16
    }

    /// Around zero, up to `most`.
    fn near(&mut self, most: f32) -> f32 {
        (f32::from(self.next()) / 32_768.0 - 1.0) * most
    }
}

/// Weights under the names a checkpoint has. Matrices have the type of activations, and are stored in `format`.
pub struct Made {
    dtype: DType,
    format: Format,
    tensors: Arc<TensorFile>,
}

impl Made {
    /// The model's weights, its matrices of `dtype` and stored in `format`.
    pub fn new(dtype: DType, format: Format) -> Self {
        let mut made = Writer {
            dtype,
            format: format.affine(),
            tensors: TensorFile::default(),
        };
        made.all();
        Self {
            dtype,
            format,
            tensors: Arc::new(made.tensors),
        }
    }

    /// Its tensors, under their names.
    pub fn tensors(&self) -> &TensorFile {
        &self.tensors
    }

    /// The catalog of its routed experts, for `config`, as its spec's records name them.
    pub fn catalog(&self, config: &Config) -> Arc<ExpertCatalog<Packed>> {
        assert_eq!(config.dtype, self.dtype);
        Arc::new(spec::catalog(config, &self.format.affine(), &*self.tensors).unwrap())
    }

    /// The same, as the hand loader names them.
    pub fn hand_catalog(&self, config: &Config) -> Arc<ExpertCatalog<Packed>> {
        assert_eq!(config.dtype, self.dtype);
        Arc::new(catalog(config, &self.format.affine(), &*self.tensors).unwrap())
    }

    /// A store of `slots` experts that loads them as they are asked for, as its spec's records name them.
    pub fn on_demand<B: Backend>(
        &self,
        backend: Arc<B>,
        config: &Config,
        slots: u32,
    ) -> OnDemandStore<B> {
        OnDemand::new(backend, slots, self.reader(config)).unwrap()
    }

    /// The same, as the hand loader names them.
    pub fn hand_on_demand<B: Backend>(
        &self,
        backend: Arc<B>,
        config: &Config,
        slots: u32,
    ) -> OnDemandStore<B> {
        OnDemand::new(backend, slots, self.hand_reader(config)).unwrap()
    }

    /// Writes every tensor into one checkpoint file in `dir`.
    pub fn write_to(&self, dir: &Path) {
        let views = self.tensors.tensors.iter().map(|(name, (desc, bytes))| {
            (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap())
        });
        let file = write(views, &BTreeMap::new()).unwrap();
        fs::write(dir.join("model.safetensors"), file).unwrap();
    }

    /// What reads its routed experts, from memory.
    pub fn reader(&self, config: &Config) -> Source {
        SourceReader::new(self.catalog(config), Arc::clone(&self.tensors))
    }

    /// The same, of the hand loader's catalog.
    pub fn hand_reader(&self, config: &Config) -> Source {
        SourceReader::new(self.hand_catalog(config), Arc::clone(&self.tensors))
    }

    /// A store of `slots` experts that means to keep those below a number, as its spec's records name them.
    pub fn keeping<B: Backend>(
        &self,
        backend: Arc<B>,
        config: &Config,
        below: u16,
        slots: u32,
    ) -> OnDemand<B, Source, Below> {
        OnDemand::with_rule(backend, slots, self.reader(config), Below(below)).unwrap()
    }

    /// The same, as the hand loader names them.
    pub fn hand_keeping<B: Backend>(
        &self,
        backend: Arc<B>,
        config: &Config,
        below: u16,
        slots: u32,
    ) -> OnDemand<B, Source, Below> {
        OnDemand::with_rule(backend, slots, self.hand_reader(config), Below(below)).unwrap()
    }

    /// A store whose loads fail while `fails` says so.
    pub fn failing<B: Backend>(
        &self,
        backend: Arc<B>,
        config: &Config,
        slots: u32,
        fails: Arc<AtomicBool>,
    ) -> OnDemand<B, Failing> {
        let reader = Failing(self.reader(config), fails);
        OnDemand::new(backend, slots, reader).unwrap()
    }
}

/// The model's routed experts.
pub type Packed = <Preset<Affine> as Parts>::Experts;
/// What reads them, from memory.
pub type Source = SourceReader<Packed, Arc<TensorFile>>;
/// A store that loads them as they are asked for.
pub type OnDemandStore<B> = OnDemand<B, Source>;

/// Means to keep experts below a number.
pub struct Below(u16);

impl Keep for Below {
    fn used(&mut self, _: u16, _: &[u16], _: Priority) -> bool {
        false
    }

    fn next_to_drop(&mut self, _: &[ExpertKey]) -> usize {
        0
    }

    fn stays(&self, key: ExpertKey) -> bool {
        key.expert < self.0
    }
}

/// Fails to read when it's told to.
pub struct Failing(Source, Arc<AtomicBool>);

impl Reader for Failing {
    fn size(&self) -> usize {
        self.0.size()
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        self.0.parts(key)
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        if self.1.load(Ordering::SeqCst) {
            return Err(Error::backend(ReadError::Injected { key, part }));
        }
        self.0.read(key, part)
    }
}

/// Writes a model's weights.
struct Writer {
    dtype: DType,
    format: Affine,
    tensors: TensorFile,
}

impl Writer {
    /// Values around `center`, up to `most` from it, of type `dtype`.
    fn values(&mut self, name: &str, dtype: DType, shape: &[usize], [center, most]: [f32; 2]) {
        let mut numbers = Numbers::new(name);
        let values: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|_| center + numbers.near(most))
            .collect();
        let tensor = (TensorDesc::new(dtype, shape), bytes(dtype, &values));
        self.tensors.tensors.insert(name.into(), tensor);
    }

    /// What a family keeps in `f32`.
    fn wide(&mut self, name: &str, shape: &[usize], range: [f32; 2]) {
        self.values(name, DType::F32, shape, range);
    }

    /// A matrix that is never quantized.
    fn plain(&mut self, name: &str, shape: &[usize]) {
        self.values(name, self.dtype, shape, [0.0, Self::most(shape[1])]);
    }

    /// Products of rows of about 1 are of about 1.
    fn most(cols: usize) -> f32 {
        1.7 / f32::from(u16::try_from(cols).unwrap()).sqrt()
    }

    fn matrix(&mut self, name: &str, [rows, cols]: [usize; 2]) {
        let weight = format!("{name}.weight");
        // As it is, unless the format says it is quantized.
        let said = self.format.overrides.get(name);
        if said.map_or(self.format.default, |said| *said).is_none() {
            return self.plain(&weight, &[rows, cols]);
        }
        let mut numbers = Numbers::new(name);
        let words = (0..rows * cols / 4).flat_map(|_| numbers.next().to_le_bytes());
        let tensor = (
            TensorDesc::new(DType::U32, [rows, cols / 8]),
            words.collect(),
        );
        self.tensors.tensors.insert(weight, tensor);
        let groups = [rows, cols / GROUP];
        let step = Self::most(cols) / 7.5;
        for (part, middle) in [("scales", step), ("biases", -7.5 * step)] {
            let name = format!("{name}.{part}");
            self.values(&name, self.dtype, &groups, [middle, middle.abs() / 8.0]);
        }
    }

    fn swiglu(&mut self, name: &str, inner: usize) {
        self.matrix(&format!("{name}.gate_proj"), [inner, HIDDEN]);
        self.matrix(&format!("{name}.up_proj"), [inner, HIDDEN]);
        self.matrix(&format!("{name}.down_proj"), [HIDDEN, inner]);
    }

    fn delta(&mut self, name: &str) {
        for (part, shape) in [
            ("q_proj", [32, HIDDEN]),
            ("k_proj", [32, HIDDEN]),
            ("v_proj", [32, HIDDEN]),
            ("f_a_proj", [32, HIDDEN]),
            ("f_b_proj", [32, 32]),
            ("g_a_proj", [32, HIDDEN]),
            ("g_b_proj", [32, 32]),
            ("b_proj", [2, HIDDEN]),
            ("o_proj", [HIDDEN, 32]),
        ] {
            self.matrix(&format!("{name}.{part}"), shape);
        }
        for part in ["q", "k", "v"] {
            self.wide(
                &format!("{name}.{part}_conv1d.weight"),
                &[32, 1, 3],
                [0.3, 0.6],
            );
        }
        self.wide(&format!("{name}.A_log"), &[2], [0.0, 0.5]);
        self.wide(&format!("{name}.dt_bias"), &[32], [-1.0, 1.0]);
        self.wide(&format!("{name}.o_norm.weight"), &[16], [1.0, 0.2]);
    }

    fn latent(&mut self, name: &str) {
        for (part, shape) in [
            ("q_a_proj", [32, HIDDEN]),
            ("q_b_proj", [8, 32]),
            ("kv_a_proj_with_mqa", [32, HIDDEN]),
            ("kv_b_proj", [40, 32]),
            ("o_proj", [HIDDEN, 32]),
            ("indexer.wq_b", [8, 32]),
            ("indexer.wk", [4, HIDDEN]),
            ("indexer.weights_proj", [2, HIDDEN]),
        ] {
            self.matrix(&format!("{name}.{part}"), shape);
        }
        for part in ["q_a_layernorm", "kv_a_layernorm"] {
            self.wide(&format!("{name}.{part}.weight"), &[32], [1.0, 0.2]);
        }
        let index = format!("{name}.indexer");
        self.wide(&format!("{index}.k_norm.weight"), &[4], [1.0, 0.2]);
        self.wide(&format!("{index}.k_norm.bias"), &[4], [0.0, 0.2]);
        self.wide(
            &format!("{index}.index_kpool_compress_ape"),
            &[2, 4],
            [0.0, 0.3],
        );
        self.plain(&format!("{index}.index_kpool_compress_gate"), &[4, HIDDEN]);
    }

    fn all(&mut self) {
        self.matrix(&format!("{PREFIX}embed_tokens"), [VOCAB, HIDDEN]);
        self.matrix("lm_head", [VOCAB, HIDDEN]);
        self.wide(&format!("{PREFIX}norm.weight"), &[HIDDEN], [1.0, 0.2]);
        // The layer that guesses has no hyper-connections.
        let draft = format!("{PREFIX}layers.{LAYERS}");
        for norm in ["enorm", "hnorm", "shared_head.norm"] {
            self.wide(&format!("{draft}.{norm}.weight"), &[HIDDEN], [1.0, 0.2]);
        }
        self.matrix(&format!("{draft}.eh_proj"), [HIDDEN, 2 * HIDDEN]);
        for layer in 0..=LAYERS {
            let l = format!("{PREFIX}layers.{layer}");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                self.wide(&format!("{l}.{norm}.weight"), &[HIDDEN], [1.0, 0.2]);
            }
            for part in ["attn", "ffn"].into_iter().filter(|_| layer < LAYERS) {
                let width = 4 * HIDDEN;
                let most = Self::most(width);
                self.wide(&format!("{l}.hc_{part}_fn"), &[24, width], [0.0, most]);
                self.wide(&format!("{l}.hc_{part}_base"), &[24], [0.0, 1.0]);
                self.wide(&format!("{l}.hc_{part}_scale"), &[3], [0.3, 0.2]);
            }
            let attention = format!("{l}.self_attn");
            if layer.is_multiple_of(2) && layer < LAYERS {
                self.delta(&attention);
            } else {
                self.latent(&attention);
            }
            // The layer that guesses has a dense layer too, for a model whose layer that guesses is dense.
            if layer == 0 || layer == LAYERS {
                self.swiglu(&format!("{l}.mlp"), 64);
            }
            if layer == 0 {
                continue;
            }
            self.swiglu(&format!("{l}.mlp.shared_experts"), 32);
            for expert in 0..EXPERTS {
                self.swiglu(&format!("{l}.mlp.experts.{expert}"), 32);
            }
            let gate = format!("{l}.mlp.gate");
            let experts = usize::from(EXPERTS);
            self.wide(&format!("{gate}.weight"), &[experts, HIDDEN], [0.0, 0.4]);
            let bias = format!("{gate}.e_score_correction_bias");
            self.wide(&bias, &[experts], [0.0, 0.05]);
        }
    }
}

/// Every routed expert.
pub fn experts_of(config: &Config) -> impl Iterator<Item = ExpertKey> + use<> {
    let layers = u16::try_from(config.layers.len()).unwrap();
    (1..layers).flat_map(|layer| (0..EXPERTS).map(move |expert| ExpertKey { layer, expert }))
}

/// `count` ids of the model's vocabulary that don't repeat soon: the first 24 are those the recorded guesses read.
pub fn tokens(count: usize) -> Vec<u32> {
    let tokens = (0..count).map(|i| (i * 7 + i * i + i / 5) % VOCAB);
    tokens.map(|token| u32::try_from(token).unwrap()).collect()
}

/// Steps with the layer that guesses, over `tokens` (24): a prompt in two chunks, a check that keeps part of its rows, two decoded
/// tokens, a check that keeps every row, and a decoded token after it. Each is its tokens, the rows it keeps and the token after
/// them, if known.
pub fn guessing_steps(tokens: &[u32]) -> [(&[u32], usize, Option<u32>); 7] {
    [
        (&tokens[..9], 9, None),
        (&tokens[9..20], 11, None),
        (&tokens[20..23], 2, Some(5)),
        (&[5], 1, Some(tokens[23])),
        (&tokens[23..], 1, Some(3)),
        (&[3, 9], 2, Some(11)),
        (&[11], 1, Some(4)),
    ]
}

/// A prompt of `tokens`, or one decoded.
pub const fn shape(tokens: usize) -> StepShape {
    match tokens {
        1 => StepShape::Decode { sequences: 1 },
        tokens => StepShape::Prefill { tokens },
    }
}

/// The model built of its spec on `B`, of choices `C`, its experts from store `S`.
pub type Spec<B, S = OnDemandStore<B>, C = Glm5Choices> = spec::Glm5<B, Affine, S, C>;

/// The model of the hand loader on `B`, made of parts `P`, its experts from store `S` and run from routes on the device by `D`.
pub type Hand<B, S = OnDemandStore<B>, D = OnHost, P = Preset<Affine>> = Glm5<B, P, S, D>;

/// How the hand-loaded model routes in parts, as its spec's [`Parted`] does.
pub type PartedRoute = Parted<Sigmoid, Best, OfScores>;

/// The model's own parts, but for its route, in parts: for the hand loader beside its spec of [`PartedRoute`].
#[derive(Debug)]
pub struct Apart;

impl Parts for Apart {
    type Experts = Packed;
    type Route = PartedRoute;
}

/// A backend that runs the model, its matrices four-bit, routed by either of its routes.
pub trait Runs:
    Glm5Ops<Affine> + MoeBlock<Swiglu, Affine> + MoeRouter + RouteSteps + ReadBack
{
}

impl<B: Glm5Ops<Affine> + MoeBlock<Swiglu, Affine> + MoeRouter + RouteSteps + ReadBack> Runs for B {}
/// One of the model's sequences.
pub type Seq<B> = Sequence<State<B>, B>;

/// Outputs of a step's blocks, each with its tag: an attention layer's, its sublayer.
pub type Outputs = Vec<(u16, Vec<u8>)>;

/// A model `A`, built of its spec or by hand, its settings beside it, and a queue that its steps run on.
pub struct Engine<B: Runs, A> {
    backend: Arc<B>,
    queue: B::Queue,
    config: Config,
    model: A,
}

/// What a step gives.
pub struct Ran {
    /// The head's scores.
    pub logits: Vec<u8>,
    /// Those of the guess after the step, if one is made.
    pub guess: Option<Vec<u8>>,
    /// What each sequence kept.
    pub commits: Vec<Commit>,
    /// Batches that it committed.
    pub segments: usize,
}

impl<B: Runs> Engine<B, Spec<B>> {
    /// The model built of its spec, with a store of `slots` experts.
    pub fn on_demand(backend: Arc<B>, config: Config, made: &Made, slots: u32) -> Self {
        let store = made.on_demand(Arc::clone(&backend), &config, slots);
        let model = of_spec::<Route, OnHost, _, _>(&backend, &config, made, store);
        Self::of(backend, config, model.unwrap())
    }
}

impl<B: Runs> Engine<B, Hand<B>> {
    /// The model of the hand loader, with a store of `slots` experts.
    pub fn hand_on_demand(backend: Arc<B>, config: Config, made: &Made, slots: u32) -> Self {
        let store = made.hand_on_demand(Arc::clone(&backend), &config, slots);
        let model =
            by_hand::<Preset<Affine>, _, _, _>(&backend, &config, made, store, |_, _, _| {
                Ok(OnHost)
            });
        Self::of(backend, config, model.unwrap())
    }
}

impl<B: Runs, A> Engine<B, A> {
    /// `model`, of `config`, on `backend`.
    pub fn of(backend: Arc<B>, config: Config, model: A) -> Self {
        Self {
            queue: backend.new_queue().unwrap(),
            backend,
            config,
            model,
        }
    }

    /// The model.
    pub const fn model(&self) -> &A {
        &self.model
    }

    /// Its settings.
    pub const fn config(&self) -> &Config {
        &self.config
    }

    /// The backend it runs on.
    pub fn backend(&self) -> &B {
        &self.backend
    }
}

/// [`of_spec`]'s model, with its settings beside it.
pub fn engine<R, W, B, S>(
    backend: Arc<B>,
    config: Config,
    made: &Made,
    store: S,
) -> Engine<B, Spec<B, S, Glm5Choices<R, W>>>
where
    R: Describe<Description = RouteSpec<OfScoresSpec>>
        + RouteOn<B, Params: Send + Sync, Weights: Send + Sync>,
    W: MakeRouted<B, Packed, R>,
    B: Runs,
    S: ExpertStore<B> + Send + Sync + 'static,
{
    let model = of_spec::<R, W, _, _>(&backend, &config, made, store).unwrap();
    Engine::of(backend, config, model)
}

/// [`by_hand`]'s model, with its settings beside it.
pub fn hand_engine<P, B, S, D>(
    backend: Arc<B>,
    config: Config,
    made: &Made,
    store: S,
    routed: impl FnOnce(&B, &ExpertCatalog<Packed>, &S) -> Result<D>,
) -> Engine<B, Hand<B, S, D, P>>
where
    P: Parts<Experts = Packed, Route: GlmRoute<B>>,
    B: Runs,
    S: ExpertStore<B> + Send + Sync + 'static,
    D: RunsRouted<B, Packed, P::Route>,
{
    let model = by_hand::<P, _, _, _>(&backend, &config, made, store, routed).unwrap();
    Engine::of(backend, config, model)
}

/// The model of `config` built of its spec of choices `Glm5Choices<R, W>` on `backend`, with `store`, of its own catalog; with its
/// layer that guesses if `config` turns guessing on.
pub fn of_spec<R, W, B, S>(
    backend: &Arc<B>,
    config: &Config,
    made: &Made,
    store: S,
) -> Result<Spec<B, S, Glm5Choices<R, W>>>
where
    R: Describe<Description = RouteSpec<OfScoresSpec>>
        + RouteOn<B, Params: Send + Sync, Weights: Send + Sync>,
    W: MakeRouted<B, Packed, R>,
    B: Runs,
    S: ExpertStore<B> + Send + Sync + 'static,
{
    let format = made.format.affine();
    let held = (made.catalog(config), store);
    built::<R, W, _, _, _>(Arc::clone(backend), config, (&format, &*made.tensors), held)
}

/// The model of `config` loaded by the hand loader, made of parts `P`, on `backend`, with `store`, its routed experts run as `routed`
/// gives, of the hand loader's catalog; with its layer that guesses if `config` turns guessing on.
pub fn by_hand<P, B, S, D>(
    backend: &Arc<B>,
    config: &Config,
    made: &Made,
    store: S,
    routed: impl FnOnce(&B, &ExpertCatalog<Packed>, &S) -> Result<D>,
) -> Result<Hand<B, S, D, P>>
where
    P: Parts<Experts = Packed, Route: GlmRoute<B>>,
    B: Runs,
    S: ExpertStore<B> + Send + Sync + 'static,
    D: RunsRouted<B, Packed, P::Route>,
{
    let format = made.format.affine();
    let source = Checkpoint {
        format: &format,
        tensors: &*made.tensors,
    };
    crate::load_routed(
        Arc::clone(backend),
        config.clone(),
        (source, source),
        (made.hand_catalog(config), store),
        routed,
    )
}

impl<B, A> Engine<B, A>
where
    B: Runs,
    A: Decoded<B, Config: Waiting>,
{
    /// A sequence that holds nothing yet.
    pub fn start(&self) -> Seq<B> {
        Sequence::new(self.model.empty().unwrap())
    }

    fn plan(&self, shape: StepShape) -> StepPlan<B> {
        let mut cx = PlanCtx::new(&*self.backend);
        A::plan(self.model.settings(), shape, &mut cx).unwrap()
    }

    /// Where a plan is cut, and the layers whose routes come to the host.
    pub fn cuts<P>(&self, shape: StepShape) -> (Vec<Cut>, Vec<u16>)
    where
        A: Drive<B, Landing = Landing<P>>,
    {
        let (cuts, lands) = self.model.cuts(&self.plan(shape));
        let layer = |land: &Landing<_>| match land {
            Landing::Route(route) => Some(route.layer),
            _ => None,
        };
        (cuts, lands.iter().filter_map(layer).collect())
    }

    /// The blocks of a step of `shape`, in order.
    pub fn blocks(&self, shape: StepShape) -> Vec<Block> {
        let plan = self.plan(shape);
        plan.stages().iter().map(|s| s.block.clone()).collect()
    }

    /// Runs a step of each sequence's tokens, of which it keeps the first `accepted`.
    pub fn step(
        &self,
        shape: StepShape,
        sequences: &mut [&mut Seq<B>],
        tokens: &[&[u32]],
        accepted: &[usize],
    ) -> Result<Ran> {
        let lower = (Arch(&self.model),);
        let (ran, _) =
            self.step_lowered(shape, sequences, (tokens, accepted, None), &lower, |_| None)?;
        Ok(ran)
    }

    /// A step of `tokens` for `sequence` that keeps the first `kept`, after which `next` is read; without it, a prompt chunk.
    pub fn guess(
        &self,
        sequence: &mut Seq<B>,
        tokens: &[u32],
        kept: usize,
        next: Option<u32>,
    ) -> Result<Ran> {
        let (ran, _) = self.guess_watching(sequence, (tokens, kept, next), |_| None)?;
        Ok(ran)
    }

    /// The same, and what each attention layer, the trunk's and the one that guesses, gave, by sublayer: the whole of each output,
    /// every row the layer read (the layer that guesses may read one more than the step's tokens, the row that waited).
    pub fn guess_attending(
        &self,
        sequence: &mut Seq<B>,
        tokens: &[u32],
        kept: usize,
        next: Option<u32>,
    ) -> Result<(Ran, Outputs)> {
        let attention = |block: &Block| match block {
            Block::Attention { sublayer, .. } => Some(*sublayer),
            _ => None,
        };
        self.guess_watching(sequence, (tokens, kept, next), attention)
    }

    /// [`guess`](Self::guess), and the outputs of the blocks that `watch` tags.
    fn guess_watching(
        &self,
        sequence: &mut Seq<B>,
        (tokens, kept, next): (&[u32], usize, Option<u32>),
        watch: impl Fn(&Block) -> Option<u16>,
    ) -> Result<(Ran, Outputs)> {
        let shape = match (next, tokens.len()) {
            (None, rows) => StepShape::Prefill { tokens: rows },
            (Some(_), 1) => StepShape::Decode { sequences: 1 },
            (Some(_), rows) => StepShape::Verify { draft: rows - 1 },
        };
        let after = super::successors(self.model.settings(), sequence.state(), tokens, kept, next)?;
        self.step_lowered(
            shape,
            &mut [sequence],
            (&[tokens], &[kept], Some(&after)),
            &(Arch(&self.model),),
            watch,
        )
    }

    /// A step of each sequence's tokens, of which it keeps the first `accepted`, and what each attention layer of each sequence
    /// held before it, read once it has run.
    pub fn step_copying(
        &self,
        shape: StepShape,
        sequences: &mut [&mut Seq<B>],
        tokens: &[&[u32]],
        accepted: &[usize],
    ) -> Result<(Ran, Vec<Vec<u8>>)>
    where
        B: CopyRows,
    {
        let copying = Copying {
            model: &self.model,
            config: &self.config,
            backend: &*self.backend,
            held: RefCell::default(),
        };
        let (ran, _) = self.step_lowered(
            shape,
            sequences,
            (tokens, accepted, None),
            &(&copying,),
            |_| None,
        )?;
        let held = copying.held.into_inner();
        let held = held.iter().map(|copy| self.backend.read_back(copy));
        Ok((ran, held.collect::<Result<_>>()?))
    }

    /// A step lowered by `lower`, and the outputs of the blocks that `watch` tags, kept past their last reader and read once it has
    /// run.
    fn step_lowered<W: Lower<B, State<B>>>(
        &self,
        shape: StepShape,
        sequences: &mut [&mut Seq<B>],
        (tokens, accepted, after): (&[&[u32]], &[usize], Option<&[u32]>),
        lower: &W,
        watch: impl Fn(&Block) -> Option<u16>,
    ) -> Result<(Ran, Outputs)> {
        let plan = self.plan(shape);
        let mut values = Bindings::new(&plan);
        let watched: Vec<_> = (plan.stages().iter())
            .filter_map(|stage| Some((watch(&stage.block)?, stage.outputs[0])))
            .collect();
        for &(_, value) in &watched {
            values.keep(value);
        }

        values.bind(
            plan.inputs()[0],
            Bound::Buffer(load::u32s(&*self.backend, &tokens.concat())?),
        )?;
        let input = plan
            .stages()
            .iter()
            .find(|stage| stage.block == Block::DraftInput);
        if let (Some(after), Some(input)) = (after, input.and_then(|stage| stage.inputs.get(1))) {
            let input = *input;
            values.bind(input, Bound::Buffer(load::u32s(&*self.backend, after)?))?;
        }
        let mut step = Step::new(&self.queue);
        for (sequence, tokens) in sequences.iter_mut().zip(tokens) {
            // A check's rows may be kept in part.
            if matches!(shape, StepShape::Verify { .. }) {
                step.stage_checked(sequence, tokens.len())?;
            } else {
                step.stage(sequence, tokens.len())?;
            }
        }
        let (cuts, lands) = self.model.cuts(&plan);
        let mut landed = lands.iter();
        let members: Vec<&Seq<B>> = sequences.iter().map(|s| &**s).collect();
        step.encode_segmented(
            &self.queue,
            &plan,
            lower,
            &mut values,
            &members,
            &cuts,
            |at, values| {
                let land = landed.next().expect("a boundary per route that lands");
                self.model.land(at, land, values)
            },
        )?;
        drop(members);
        let running = step.submit(&self.queue)?;
        let segments = running.completions().count();
        let commits = running.finish(sequences, accepted)?;
        let heads = plan.stages().iter().filter(|s| s.block == Block::Head);
        let read = |buffer| self.backend.read_back(buffer);
        let mut heads = heads.map(|s| values.buffer(s.outputs[0]).and_then(read));
        let ran = Ran {
            logits: heads.next().expect("the model's head")?,
            guess: heads.next().transpose()?,
            commits,
            segments,
        };

        let watched = watched
            .into_iter()
            .map(|(tag, value)| Ok((tag, values.buffer(value).and_then(read)?)));
        Ok((ran, watched.collect::<Result<_>>()?))
    }

    /// The logits of a step of one sequence, which keeps all its tokens.
    pub fn run(&self, shape: StepShape, sequence: &mut Seq<B>, tokens: &[u32]) -> Result<Vec<u8>> {
        let ran = self.step(shape, &mut [sequence], &[tokens], &[tokens.len()]);
        Ok(ran?.logits)
    }

    /// Decodes `tokens` one by one, and returns all their logits.
    pub fn decode(&self, sequence: &mut Seq<B>, tokens: &[u32]) -> Vec<u8> {
        tokens
            .iter()
            .flat_map(|token| self.run(shape(1), sequence, &[*token]).unwrap())
            .collect()
    }
}

/// A step of `tokens`, of which it keeps `kept` rows, after which `next` is read, as the model reads it: with no token after its rows,
/// a prompt (whose last row waits, where the model guesses); with one, a decoded token or a check.
pub const fn read((tokens, kept, next): (&[u32], usize, Option<u32>)) -> Read<'_> {
    Read {
        tokens,
        next,
        kept: if next.is_some() && tokens.len() > 1 {
            Some(kept)
        } else {
            None
        },
    }
}

/// Steps without the layer that guesses, over `tokens` (26): a prompt in two chunks, a check of three rows that keeps two, a decoded
/// token, a check of two rows that keeps both, and a decoded token.
pub fn plain_steps(tokens: &[u32]) -> [Read<'_>; 6] {
    let check = |tokens, kept| Read {
        tokens,
        next: None,
        kept: Some(kept),
    };
    [
        Read::of(&tokens[..9]),
        Read::of(&tokens[9..20]),
        check(&tokens[20..23], 2),
        Read::of(&tokens[22..23]),
        check(&tokens[23..25], 2),
        Read::of(&tokens[25..26]),
    ]
}

/// Names each step's logits `steps.{n}.logits`, and each state, of the trunk and of the layer that guesses, by its writer and its
/// place among the writer's uses.
pub fn naming<B: Runs, A: Decoded<B>>(model: &A) -> Naming {
    let (layout, draft) = model.layout().unwrap();
    let writers = baselines::writers(&layout, draft.as_ref());
    Naming {
        scores: "logits",
        writers: (writers.iter())
            .map(|(&state, writer)| (state, writer.by_use()))
            .collect(),
    }
}

/// What the model of `engine` keeps: after each of `steps` of one sequence, each step's logits (its guesses' after them) and what
/// each state keeps ([`baselines::steps_of`]); then, under `fork.`, after each of `forked` of a sequence restored from the first's
/// checkpoint after its first step.
pub fn kept<B: Runs, A: Decoded<B, Config: Waiting>>(
    engine: &Engine<B, A>,
    steps: &[Read<'_>],
    forked: &[Read<'_>],
) -> Named {
    let (model, b) = (engine.model(), engine.backend());
    let of = (model, model.settings());
    let naming = naming(model);

    // The sequence, its first step, and a fork of it there; then the sequence's other steps.
    let mut first = engine.start();
    let mut named = baselines::steps_of(b, of, &mut first, &steps[..1], &naming, 0);
    let mut fork = engine.start();
    fork.restore(first.checkpoint()).unwrap();
    named.extend(baselines::steps_of(
        b,
        of,
        &mut first,
        &steps[1..],
        &naming,
        1,
    ));

    // The fork's steps, after the first.
    let forked = baselines::steps_of(b, of, &mut fork, forked, &naming, 1);
    named.extend((forked.into_iter()).map(|(name, bytes)| (format!("fork.{name}"), bytes)));
    named
}
