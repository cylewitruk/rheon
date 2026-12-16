//! The kind `latent-layer`: a step of one layer of latent attention with a pooled index, as GLM-5 has, for the rows of one or more
//! sequences that each hold `history` places already.
//!
//! Inputs: `cache.safetensors`, the sequences' held caches one after another: `latents`, `[sequences · history, latent]`; the index's
//! keys and gates of each unfinished block, `keys` and `gates`, `[sequences · (history % block), dim]`; and the pooled keys of each
//! complete block, `pooled`, `[sequences · (history / block), dim]` (each left out if empty); `rows.safetensors`, [`BATCHES`] sets of
//! the step's rows, `x`, `[BATCHES · sequences · rows, hidden]`, sample `i` taking set `i % BATCHES`. The layer's weights aren't
//! inputs: the engine makes them from `seed`, the same in every build. Its output is the layer's, `out`, and what the step writes to
//! each sequence `s`'s caches: `latents.{s}`, `keys.{s}`, `gates.{s}` and, if it completes blocks, `pooled.{s}`. With the flag `times`,
//! an engine counts what one sample launched, by kernel (`launches <kernel>`), and command buffers (`batches`), and keeps the GPU's
//! times and the host's phases around them: `encode`, `queued` and `completion`.
//!
//! The checker asks for the same bytes from every engine: each output equals those of the engines checked before it on the case (the
//! run's `outputs/<case>-*` folders), and the layer's outputs are finite and not all zero. Whether the bytes are right is the business
//! of the layer's own tests.

use std::{
    fs,
    path::{Path, PathBuf},
};

use half::bf16;
use rheon_bench::{
    Error, Result,
    protocol::{Output, Verdict},
    stats::Draws,
};
use rheon_core::DType;
use serde::Deserialize;

use crate::{
    Float,
    parts::{BATCHES, Named, bytes, evens, open, save},
};

#[cfg(target_os = "macos")]
pub use metal::{Arm, RheonLatent};

/// The name of this kind.
pub const KIND: &str = "latent-layer";

/// What a case says.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// Width of a row.
    pub hidden: usize,
    /// Heads.
    pub heads: usize,
    /// Width of a head's query and key.
    pub query: usize,
    /// Width of a head's value.
    pub value: usize,
    /// Width of a latent.
    pub latent: usize,
    /// Width the query goes down to.
    pub rank: usize,
    /// The index.
    pub index: Index,
    /// How the matrices are stored.
    pub weights: Stored,
    /// Where the layer rounds.
    pub profile: Rounds,
    /// Places each sequence holds before the step.
    pub history: usize,
    /// Rows of the step of each sequence.
    pub rows: usize,
    /// Sequences of the step.
    pub sequences: usize,
    /// How the caches are held.
    pub layout: Layout,
    /// Rows of each buffer that a held cache is in, if they're in `segments`; 0 holds it in one.
    pub segment: usize,
    /// Decides all values.
    pub seed: u64,
}

/// A pooled index, which reads each row's unfinished block.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Index {
    /// Heads.
    pub heads: usize,
    /// Width of a head, and of a key.
    pub dim: usize,
    /// Places a row reads at most, in complete blocks.
    pub topk: usize,
    /// Places of a block.
    pub block: usize,
}

/// How a layer's matrices are stored: `bf16`, or all but the index's gate in MLX's affine format of 4 bits in groups of 64 with
/// `bf16` scales and biases.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Stored {
    Dense,
    Affine4,
}

/// Where a layer rounds: as the model's own code, or as the engine its runs are replayed from.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Rounds {
    Native,
    Replay,
}

/// How a sequence's caches are held: in buffers of `segment` rows each, the step's rows in a buffer of their own; or each in one
/// memory with the step's rows right behind, as Metal's growing caches are unless they move.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Layout {
    Segments,
    Adjacent,
}

impl Case {
    /// Rows of an unfinished block that each sequence holds.
    pub const fn unfinished(&self) -> usize {
        self.history % self.index.block
    }

    /// Complete blocks that each sequence holds.
    pub const fn blocks(&self) -> usize {
        self.history / self.index.block
    }

    /// Rows of the step, of all sequences.
    pub const fn total(&self) -> usize {
        self.sequences * self.rows
    }

    fn check(&self) -> Result<()> {
        let index = self.index;
        let fits = [self.hidden, self.heads, self.query, self.value, self.latent]
            .into_iter()
            .chain([self.rank, self.rows, self.sequences, index.heads, index.dim])
            .all(|n| n > 0)
            && index.block > 0
            && index.topk.is_multiple_of(index.block);
        fits.then_some(())
            .ok_or_else(|| Error::new(format!("a latent layer of {self:?}")))
    }
}

/// Makes the inputs of `case` in `folder`: rows and every held cache from -1 to 1.
pub fn generate(case: &Case, folder: &Path) -> Result<()> {
    case.check()?;
    let mut draws = Draws::new(case.seed);
    let (latent, dim) = (case.latent, case.index.dim);
    let held = [
        ("latents", case.history, latent),
        ("keys", case.unfinished(), dim),
        ("gates", case.unfinished(), dim),
        ("pooled", case.blocks(), dim),
    ];
    let cache: Vec<Named> = (held.into_iter())
        .filter(|&(_, rows, _)| rows > 0)
        .map(|(name, rows, width)| {
            let shape = [case.sequences * rows, width];
            let values = evens(&mut draws, shape[0] * width, 1.0);
            Named::new(name, DType::BF16, &shape, bytes(Float::Bf16, &values))
        })
        .collect();
    save(&folder.join("cache.safetensors"), &cache)?;

    let shape = [BATCHES * case.total(), case.hidden];
    let x = evens(&mut draws, shape[0] * shape[1], 1.0);
    save(
        &folder.join("rows.safetensors"),
        &[Named::new("x", DType::BF16, &shape, bytes(Float::Bf16, &x))],
    )
}

/// Checks the kept `outputs` of an engine: the layer's outputs finite and not all zero, and every output the same bytes as those of
/// each engine checked before it on the case.
pub fn check(outputs: &[Output]) -> Result<Verdict> {
    let mut notes = Vec::new();
    for output in outputs {
        let file = open(&output.file)?;
        let out = file
            .get("out")
            .ok_or_else(|| Error::new(format!("no out in output {}", output.id)))?;
        let values: Vec<f32> = (out.bytes().as_chunks().0.iter())
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect();
        if values.iter().any(|v| !v.is_finite()) || values.iter().all(|&v| v == 0.0) {
            notes.push(format!(
                "sample {}'s outputs aren't finite, or are all 0",
                output.id
            ));
        }
    }
    let earlier = earlier(outputs)?;
    for folder in &earlier {
        for output in outputs {
            let theirs = kept(folder, output.id);
            if fs::read(&output.file)? != fs::read(&theirs)? {
                notes.push(format!(
                    "sample {} isn't what {} has",
                    output.id,
                    theirs.display()
                ));
            }
        }
    }
    let right = notes.is_empty();
    if right {
        let others = earlier.len();
        notes.push(format!(
            "{others} engines checked before have the same bytes"
        ));
    }
    Ok(Verdict {
        right,
        distance: None,
        notes: notes.join("; "),
    })
}

/// The file an engine's folder keeps sample `id`'s output in.
fn kept(folder: &Path, id: usize) -> PathBuf {
    folder.join("kept").join(format!("{id}.output"))
}

/// The folders of the engines checked before on the case of `outputs`, which have each of its samples: beside its own,
/// `outputs/<case>-<engine>`.
fn earlier(outputs: &[Output]) -> Result<Vec<PathBuf>> {
    let Some(first) = outputs.first() else {
        return Ok(Vec::new());
    };
    let own = (first.file.parent().and_then(Path::parent))
        .ok_or_else(|| Error::new(format!("{} isn't kept", first.file.display())))?;
    let name = own.file_name().map(|n| n.to_string_lossy().into_owned());
    let case = name
        .as_deref()
        .and_then(|n| n.split_once('-'))
        .map(|(case, _)| case);
    let (Some(case), Some(all)) = (case, own.parent()) else {
        return Err(Error::new(format!("{} isn't an engine's", own.display())));
    };
    let mut found = Vec::new();
    for entry in fs::read_dir(all)? {
        let folder = entry?.path();
        let named = folder.file_name().map(|n| n.to_string_lossy().into_owned());
        let of_case = named.is_some_and(|n| n.split_once('-').is_some_and(|(c, _)| c == case));
        let has_all = (outputs.iter()).all(|output| kept(&folder, output.id).is_file());
        if of_case && folder != own && has_all {
            found.push(folder);
        }
    }
    found.sort();
    Ok(found)
}

#[cfg(target_os = "macos")]
mod metal {
    use std::{collections::BTreeMap, path::Path};

    #[cfg(feature = "parts")]
    use rheon_arch_glm5::mixers::{LatentParts, latent_by_parts};
    use rheon_arch_glm5::{Choices, Config};
    use rheon_backend_metal::{Awake, Backend, Buffer, Queue, Ran, host_time};
    use rheon_bench::{
        Engine, Error, Result, Times,
        protocol::{self, Hello, NotRun, Prepared},
        stats::Draws,
    };
    use rheon_core::{
        Backend as _, Batch as _, BufferWriter as _, CacheRows, Completion as _, DType, Dense,
        DenseMatrix, DeviceBuffer as _, Profile, QuantFormat, Queue as _, TensorDesc, TensorView,
        ir::StepShape,
    };
    use rheon_layers::{
        attn::{
            Chunk, IndexState, IndexWeights, LatentArithmetic, LatentAttention, LatentParams,
            LatentState, LatentWeights, Rounding,
        },
        base::Linear,
    };
    use rheon_quant_mlx::{Affine, AffineParams, AffineTensors};
    use serde_json::json;

    use super::{Case, KIND, Layout, Rounds, Stored};
    use crate::{
        Flags, Float,
        engine::device,
        files::told,
        parts::{BATCHES, Named, bytes, evens, open, said, save},
    };

    /// How an engine runs the layer.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Arm {
        /// The backend's one op, `LatentAttention::latent_attention`.
        Whole,
        /// GLM-5's composition of shared parts, `latent_by_parts`.
        #[cfg(feature = "parts")]
        Parts,
    }

    impl Arm {
        /// From its word: `whole`, or `parts` if built with them.
        pub fn new(word: Option<&str>) -> Result<Self> {
            match word {
                Some("whole") => Ok(Self::Whole),
                #[cfg(feature = "parts")]
                Some("parts") => Ok(Self::Parts),
                #[cfg(not(feature = "parts"))]
                Some("parts") => Err(Error::new("built without the parts")),
                other => Err(Error::new(format!("no arm {other:?}: whole or parts"))),
            }
        }

        const fn name(self) -> &'static str {
            match self {
                Self::Whole => "rheon-latent-whole",
                #[cfg(feature = "parts")]
                Self::Parts => "rheon-latent-parts",
            }
        }
    }

    /// What the backend runs the layer with in weights of format `Q`.
    #[cfg(feature = "parts")]
    trait Runs<Q: QuantFormat>: LatentAttention<Q> + LatentParts<Q> {}
    #[cfg(feature = "parts")]
    impl<Q: QuantFormat, B: LatentAttention<Q> + LatentParts<Q>> Runs<Q> for B {}
    #[cfg(not(feature = "parts"))]
    trait Runs<Q: QuantFormat>: LatentAttention<Q> {}
    #[cfg(not(feature = "parts"))]
    impl<Q: QuantFormat, B: LatentAttention<Q>> Runs<Q> for B {}

    type Matrix<Q> = <Backend as Linear<Q>>::Matrix;

    /// A cache's buffers, each with its rows.
    type Parts = Vec<(Buffer, usize)>;

    /// Sets a layer's weights' draws apart from those of its case's inputs, which have the same seed.
    const WEIGHTS: u64 = 0x5745_4947_4854_5300;

    /// A layer's weights, in either format.
    enum Weights {
        Dense(LatentWeights<Matrix<Dense>, Backend>),
        Affine(LatentWeights<Matrix<Affine>, Backend>),
    }

    /// One latent layer's step on Metal, run as the arm says.
    pub struct RheonLatent {
        arm: Arm,
        backend: Backend,
        flags: Flags,
        _awake: Option<Awake>,
        ready: Option<Ready>,
        /// What the last sample launched, if the flags ask.
        launched: BTreeMap<String, f64>,
    }

    /// What a sequence holds: its step's chunks, and its cache, each part a buffer and its rows.
    struct Held {
        chunks: Vec<Chunk>,
        latents: Parts,
        keys: Parts,
        gates: Parts,
        pooled: Parts,
    }

    /// Where a sequence's step writes: its latents, index keys and gates, and its pooled keys if it completes blocks.
    struct Next {
        latents: Buffer,
        keys: Buffer,
        gates: Buffer,
        pooled: Option<Buffer>,
    }

    struct Ready {
        params: LatentParams,
        arithmetic: LatentArithmetic,
        weights: Weights,
        held: Vec<Held>,
        next: Vec<Next>,
        sets: Vec<Buffer>,
        out: Buffer,
        /// Rows of the step, of all sequences.
        total: usize,
        queue: Queue,
    }

    impl RheonLatent {
        /// The engine of `arm`, which runs as `flags` say: `awake`, `kept` (1 GiB of freed memory kept) and `times` (what it
        /// launched counted, the GPU's times, and the host's [phases](phases) around them).
        pub fn new(arm: Arm, flags: Flags) -> Result<Self> {
            if flags.apart {
                return Err(Error::new("a latent layer's launches go together"));
            }
            let backend = Backend::new().map_err(told)?;
            if flags.kept {
                backend.keep_freed(1 << 30);
            }
            let awake = (flags.awake)
                .then(|| backend.keep_awake())
                .transpose()
                .map_err(told)?;
            Ok(Self {
                arm,
                backend,
                flags,
                _awake: awake,
                ready: None,
                launched: BTreeMap::new(),
            })
        }

        fn upload(&self, dtype: DType, shape: &[usize], bytes: &[u8]) -> Result<Buffer> {
            let view = TensorView::new(TensorDesc::new(dtype, shape), bytes).map_err(told)?;
            self.backend.upload(&view).map_err(told)
        }

        /// A sequence's held rows of one tensor, `width` wide, from `bytes`, and where the step's `step` rows go, if it has any: as
        /// `layout` holds them, in buffers of `segment` rows at most (0: one).
        fn held(
            &self,
            bytes: &[u8],
            width: usize,
            step: usize,
            (layout, segment): (Layout, usize),
        ) -> Result<(Parts, Option<Buffer>)> {
            let row = width * DType::BF16.size_bytes();
            let rows = bytes.len() / row;
            let desc = |rows| TensorDesc::new(DType::BF16, [rows, width]);
            let apart = || -> Result<Option<Buffer>> {
                let next = (step > 0).then(|| self.backend.alloc(&desc(step)));
                next.transpose().map_err(told)
            };
            // One memory with room for the step's rows, which are written right behind.
            if layout == Layout::Adjacent && rows > 0 && step > 0 {
                let mut held = (self.backend)
                    .alloc_with_room(&desc(rows), step * row)
                    .map_err(told)?;
                held.writer().write(0, bytes).map_err(told)?;
                let next = self.backend.alloc_after(&held, &desc(step)).map_err(told)?;
                let next = next.ok_or_else(|| Error::new("no room behind the held rows"))?;
                return Ok((vec![(held, rows)], Some(next)));
            }
            let segment = match layout {
                Layout::Segments if segment > 0 => segment,
                _ => rows.max(1),
            };
            let parts = (bytes.chunks(segment * row))
                .map(|part| {
                    let rows = part.len() / row;
                    Ok((self.upload(DType::BF16, &[rows, width], part)?, rows))
                })
                .collect::<Result<_>>()?;
            Ok((parts, apart()?))
        }

        fn load(&self, case: &Case, folder: &Path) -> Result<Ready> {
            let config = config(case)?;
            let params = config.latent;
            let index = params
                .index
                .ok_or_else(|| Error::new("a layer without an index"))?;
            let (shape, start) = (shape(case)?, case.history);
            let arithmetic = Choices::new(&config, shape).latent(case.rank);

            // Each sequence's held caches, its segments of the inputs' rows.
            let file = open(&folder.join("cache.safetensors"))?;
            let rows_of = |name: &str, rows: usize, width: usize, s: usize| -> Result<&[u8]> {
                if rows == 0 {
                    return Ok(&[]);
                }
                let view = file
                    .get(name)
                    .ok_or_else(|| Error::new(format!("no {name}")))?;
                let bytes = rows * width * DType::BF16.size_bytes();
                Ok(&view.bytes()[s * bytes..(s + 1) * bytes])
            };
            let (latent, dim) = (params.latent, index.dim);
            let (layout, segment) = (case.layout, case.segment);
            let completed = index.completed(start, case.rows);
            let mut held = Vec::new();
            let mut next = Vec::new();
            for s in 0..case.sequences {
                let at = |name, rows, width, step, segment| {
                    self.held(
                        rows_of(name, rows, width, s)?,
                        width,
                        step,
                        (layout, segment),
                    )
                };
                let (latents, next_latents) =
                    at("latents", case.history, latent, case.rows, segment)?;
                let (keys, next_keys) = at("keys", case.unfinished(), dim, case.rows, 0)?;
                let (gates, next_gates) = at("gates", case.unfinished(), dim, case.rows, 0)?;
                let pooled_segment = segment / index.block;
                let (pooled, next_pooled) =
                    at("pooled", case.blocks(), dim, completed, pooled_segment)?;
                held.push(Held {
                    chunks: chunks(&config, shape, start, case.rows),
                    latents,
                    keys,
                    gates,
                    pooled,
                });
                let room = || Error::new("a step of no rows");
                next.push(Next {
                    latents: next_latents.ok_or_else(room)?,
                    keys: next_keys.ok_or_else(room)?,
                    gates: next_gates.ok_or_else(room)?,
                    pooled: next_pooled,
                });
            }

            // The step's rows, a buffer for each set.
            let rows = open(&folder.join("rows.safetensors"))?;
            let x = rows.get("x").ok_or_else(|| Error::new("no x"))?;
            let set = case.total() * case.hidden * DType::BF16.size_bytes();
            let sets = (0..BATCHES)
                .map(|b| {
                    let bytes = &x.bytes()[b * set..(b + 1) * set];
                    self.upload(DType::BF16, &[case.total(), case.hidden], bytes)
                })
                .collect::<Result<_>>()?;

            let weights = match case.weights {
                Stored::Dense => Weights::Dense(made::<Dense>(self, case, |b, draws, shape| {
                    plain::<Dense>(b, draws, shape)
                })?),
                Stored::Affine4 => Weights::Affine(made::<Affine>(self, case, quantized)?),
            };
            let out = self
                .backend
                .alloc(&params.rows(case.total()))
                .map_err(told)?;
            Ok(Ready {
                params,
                arithmetic,
                weights,
                held,
                next,
                sets,
                out,
                total: case.total(),
                queue: if self.flags.timed {
                    self.backend.new_timed_queue()
                } else {
                    self.backend.new_queue()
                }
                .map_err(told)?,
            })
        }
    }

    /// GLM-5's settings, with a layer of latent attention of `case`'s sizes and profile.
    fn config(case: &Case) -> Result<Config> {
        let i = case.index;
        let document = json!({
            "hidden_size": case.hidden, "num_hidden_layers": 2, "vocab_size": 8, "rms_norm_eps": 1e-5,
            "layer_types": ["linear_attention", "indexed_attention"], "mlp_layer_types": ["dense", "sparse"],
            "num_attention_heads": case.heads, "q_lora_rank": case.rank, "kv_lora_rank": case.latent,
            "qk_nope_head_dim": case.query, "v_head_dim": case.value,
            "index_n_heads": i.heads, "index_head_dim": i.dim, "index_topk": i.topk, "index_kpool": i.block,
            "index_kpool_always_select_tail": true,
            "linear_attn_config": {"num_heads": 1, "head_dim": 8, "short_conv_kernel_size": 4},
            "n_routed_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 8,
            "intermediate_size": 8, "n_shared_experts": 1, "routed_scaling_factor": 1.0
        });
        let config: Config = serde_json::from_value(document)?;
        let profile = match case.profile {
            Rounds::Native => Profile::Native,
            Rounds::Replay => Profile::Replay,
        };
        Ok(config.with_profile(profile))
    }

    /// The model's shape of a step of `case`: a decode step of each sequence's row, or a prompt chunk of one sequence.
    fn shape(case: &Case) -> Result<StepShape> {
        match (case.sequences, case.rows) {
            (sequences, 1) => Ok(StepShape::Decode { sequences }),
            (1, tokens) => Ok(StepShape::Prefill { tokens }),
            _ => Err(Error::new("a step of several rows of several sequences")),
        }
    }

    /// The chunks of a sequence's `rows` rows from `start`, in a step of `shape`, as GLM-5's latent layer takes them: in the native
    /// profile, all round once; in replays, a prompt chunk of more than 16 rows rounds in stages, and any other row once if its index
    /// chooses its keys, else in stages.
    fn chunks(config: &Config, shape: StepShape, start: usize, rows: usize) -> Vec<Chunk> {
        let chunk = |rows, rounding| Chunk { rows, rounding };
        if config.profile == Profile::Native {
            return vec![chunk(rows, Rounding::Once)];
        }
        if matches!(shape, StepShape::Prefill { tokens } if tokens > 16) {
            return vec![chunk(rows, Rounding::Staged)];
        }
        (0..rows)
            .map(|r| {
                let sparse = config.latent.index.is_some_and(|i| start + r + 1 > i.topk);
                let rounding = if sparse {
                    Rounding::Once
                } else {
                    Rounding::Staged
                };
                chunk(1, rounding)
            })
            .collect()
    }

    /// A matrix of `shape` of made-up `bf16` values of deviation `inputs^-1/2`, in format `Q`.
    fn plain<Q: QuantFormat>(
        b: &Backend,
        draws: &mut Draws,
        [rows, cols]: [usize; 2],
    ) -> Result<Matrix<Q>>
    where
        Backend: Linear<Q>,
    {
        let values = evens(draws, rows * cols, (3.0 / cols as f32).sqrt());
        let bytes = bytes(Float::Bf16, &values);
        let view = TensorView::new(TensorDesc::new(DType::BF16, [rows, cols]), &bytes);
        let matrix = DenseMatrix::new(view.map_err(told)?).map_err(told)?;
        Linear::<Q>::matrix(b, &Q::unquantized(matrix)).map_err(told)
    }

    /// A matrix of `shape` in MLX's affine format, 4 bits in groups of 64 with `bf16` scales and biases: made-up values whose rows
    /// have a length near one.
    fn quantized(
        b: &Backend,
        draws: &mut Draws,
        [rows, cols]: [usize; 2],
    ) -> Result<Matrix<Affine>> {
        const BITS: u8 = 4;
        const GROUP: usize = 64;
        let words: Vec<u8> = (0..rows * cols / 8)
            .flat_map(|_| (draws.next() as u32).to_le_bytes())
            .collect();
        // Values are even between ±7.5 scales, whose deviation is 15/√12 scales.
        let highest = f32::from((1_u16 << BITS) - 1);
        let groups = rows * cols / GROUP;
        let scale = 12.0_f32.sqrt() / highest / (cols as f32).sqrt();
        let scales: Vec<f32> = evens(draws, groups, 0.2)
            .into_iter()
            .map(|e| scale * (1.0 + e))
            .collect();
        let biases: Vec<f32> = (scales.iter()).map(|s| -s * highest * 0.5).collect();
        let (scales, biases) = (bytes(Float::Bf16, &scales), bytes(Float::Bf16, &biases));
        let view = |dtype, shape: [usize; 2], bytes| {
            TensorView::new(TensorDesc::new(dtype, shape), bytes).map_err(told)
        };
        let tensors = AffineTensors::Quantized {
            shape: [rows, cols],
            weight: view(DType::U32, [rows, cols / 8], &words)?,
            scales: view(DType::BF16, [rows, cols / GROUP], &scales)?,
            biases: view(DType::BF16, [rows, cols / GROUP], &biases)?,
            params: AffineParams::new(BITS, GROUP).map_err(told)?,
        };
        Linear::<Affine>::matrix(b, &tensors).map_err(told)
    }

    /// The weights of `case`'s layer, from its seed: each matrix by `matrix`, but the index's gate, which is `bf16`; norms' weights
    /// near 1, the index keys' bias and its block offsets near 0.
    fn made<Q: QuantFormat>(
        engine: &RheonLatent,
        case: &Case,
        matrix: impl Fn(&Backend, &mut Draws, [usize; 2]) -> Result<Matrix<Q>>,
    ) -> Result<LatentWeights<Matrix<Q>, Backend>>
    where
        Backend: Linear<Q>,
    {
        let b = &engine.backend;
        let mut draws = Draws::new(case.seed ^ WEIGHTS);
        let mut m = |shape| matrix(b, &mut draws, shape);
        let (i, heads) = (case.index, case.heads);
        let q_a = m([case.rank, case.hidden])?;
        let q_b = m([heads * case.query, case.rank])?;
        let kv_a = m([case.latent, case.hidden])?;
        let keys = (0..heads)
            .map(|_| m([case.query, case.latent]))
            .collect::<Result<_>>()?;
        let values = (0..heads)
            .map(|_| m([case.value, case.latent]))
            .collect::<Result<_>>()?;
        let o = m([case.hidden, heads * case.value])?;
        let query = m([i.heads * i.dim, case.rank])?;
        let key = m([i.dim, case.hidden])?;
        let weight = m([i.heads, case.hidden])?;
        let gate = plain::<Q>(b, &mut draws, [i.dim, case.hidden])?;

        let mut f32s = |count: usize, around: f32, scale: f32| -> Result<Buffer> {
            let values: Vec<f32> = (evens(&mut draws, count, scale).into_iter())
                .map(|v| around + v)
                .collect();
            engine.upload(DType::F32, &[count], &bytes(Float::F32, &values))
        };
        Ok(LatentWeights {
            q_a,
            q_norm: f32s(case.rank, 1.0, 0.25)?,
            q_b,
            kv_a,
            kv_norm: f32s(case.latent, 1.0, 0.25)?,
            keys,
            values,
            o,
            index: Some(IndexWeights {
                query,
                key,
                key_norm: f32s(i.dim, 1.0, 0.25)?,
                key_bias: f32s(i.dim, 0.0, 0.1)?,
                weight,
                gate,
                offsets: f32s(i.block * i.dim, 0.0, 0.5)?,
            }),
        })
    }

    /// Each sequence's state for a step: what it holds, and where the step writes.
    fn states<'a>(held: &'a [Held], next: &'a mut [Next]) -> Vec<LatentState<'a, Backend>> {
        let rows = |parts: &'a [(Buffer, usize)]| -> Vec<CacheRows<'a, Backend>> {
            (parts.iter())
                .map(|(buffer, rows)| CacheRows {
                    buffer,
                    start: 0,
                    rows: *rows,
                })
                .collect()
        };
        (held.iter().zip(next))
            .map(|(held, next)| LatentState {
                chunks: held.chunks.clone(),
                latents: rows(&held.latents),
                next_latents: &mut next.latents,
                index: Some(IndexState {
                    keys: rows(&held.keys),
                    gates: rows(&held.gates),
                    pooled: rows(&held.pooled),
                    next_keys: &mut next.keys,
                    next_gates: &mut next.gates,
                    next_pooled: next.pooled.as_mut(),
                }),
            })
            .collect()
    }

    /// Encodes the step by `arm`.
    #[expect(clippy::too_many_arguments, reason = "the operands of a layer")]
    fn encode<Q: QuantFormat>(
        b: &Backend,
        batch: &mut rheon_backend_metal::Batch,
        arm: Arm,
        params: &LatentParams,
        weights: &LatentWeights<Matrix<Q>, Backend>,
        arithmetic: &LatentArithmetic,
        x: &Buffer,
        states: &mut [LatentState<'_, Backend>],
        out: &mut Buffer,
    ) -> rheon_core::Result<()>
    where
        Backend: Runs<Q>,
    {
        match arm {
            Arm::Whole => b.latent_attention(batch, params, weights, arithmetic, x, states, out),
            #[cfg(feature = "parts")]
            Arm::Parts => {
                latent_by_parts::<_, Q>(b, batch, params, weights, arithmetic, x, states, out)
            }
        }
    }

    impl Engine for RheonLatent {
        fn hello(&self) -> Hello {
            Hello {
                name: self.arm.name().into(),
                versions: [("rheon".into(), env!("CARGO_PKG_VERSION").to_owned())].into(),
                device: "Metal".into(),
            }
        }

        fn prepare(&mut self, case: &protocol::Case) -> Result<Prepared, NotRun> {
            let not = |why: String| NotRun { why };
            if case.kind != KIND {
                return Err(not(format!("this engine runs {KIND}, not {}", case.kind)));
            }
            let folder = case.inputs.clone().ok_or_else(|| not("no inputs".into()))?;
            let said: Case = said(case).map_err(|e| not(e.to_string()))?;
            // The case before's buffers go first.
            self.ready = None;
            self.launched.clear();
            let ready = self.load(&said, &folder).map_err(|e| not(e.to_string()))?;
            let chunks: Vec<String> = (ready.held.iter())
                .map(|held| format!("{:?}", held.chunks))
                .collect();
            let what = json!({
                "arm": self.arm.name(),
                "weights": format!("{:?}", said.weights),
                "layout": format!("{:?}", said.layout),
                "launches_counted": self.flags.timed,
                "arithmetic": format!("{:?}", ready.arithmetic),
                "chunks": chunks,
                "awake": self.flags.awake,
                "freed_memory_kept": self.flags.kept,
                "language": "Rust",
            });
            self.ready = Some(ready);
            Ok(Prepared { what })
        }

        fn sample(&mut self, id: usize, times: &mut Times) -> Result<()> {
            let (b, arm) = (&self.backend, self.arm);
            let ready = self.ready.as_mut().ok_or_else(|| Error::new("not ready"))?;
            let Ready {
                params,
                arithmetic,
                weights,
                held,
                next,
                sets,
                out,
                queue,
                ..
            } = ready;
            let x = &sets[id % BATCHES];
            let mut states = states(held, next);
            let started = host_time();
            let mut batch = queue.batch();
            let id = batch.id();
            match weights {
                Weights::Dense(w) => encode::<Dense>(
                    b,
                    &mut batch,
                    arm,
                    params,
                    w,
                    arithmetic,
                    x,
                    &mut states,
                    out,
                ),
                Weights::Affine(w) => encode::<Affine>(
                    b,
                    &mut batch,
                    arm,
                    params,
                    w,
                    arithmetic,
                    x,
                    &mut states,
                    out,
                ),
            }
            .map_err(told)?;
            queue.commit(batch).wait_host().map_err(told)?;
            let done = host_time();

            // What it launched, by kernel, and in how many command buffers; the GPU's times, and the host's around them.
            if self.flags.timed {
                let ran = queue.take_times(id);
                times.device(device(&ran.iter().map(|r| r.gpu).collect::<Vec<_>>()));
                phases(times, started, &ran, done);
                self.launched.clear();
                self.launched.insert("batches".into(), ran.len() as f64);
                for name in ran.iter().flat_map(|r| &r.launches) {
                    *self.launched.entry(format!("launches {name}")).or_default() += 1.0;
                }
            }
            Ok(())
        }

        fn counters(&self) -> BTreeMap<String, f64> {
            self.launched.clone()
        }

        fn output(&mut self, _: usize, to: &Path) -> Result<()> {
            let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
            let shape = [ready.total, ready.params.hidden];
            let mut tensors = vec![Named::new("out", DType::BF16, &shape, ready.out.to_bytes())];
            for (s, next) in ready.next.iter().enumerate() {
                let written = [
                    ("latents", Some(&next.latents)),
                    ("keys", Some(&next.keys)),
                    ("gates", Some(&next.gates)),
                    ("pooled", next.pooled.as_ref()),
                ];
                for (name, buffer) in written {
                    if let Some(buffer) = buffer {
                        let bytes = buffer.to_bytes();
                        tensors.push(Named::new(
                            format!("{name}.{s}"),
                            DType::U8,
                            &[bytes.len()],
                            bytes,
                        ));
                    }
                }
            }
            save(to, &tensors)
        }
    }

    /// Adds a step's phases, in nanoseconds of the host's clock, if the GPU told its times: `encode`, from the start until its first
    /// command buffer is committed; `queued`, from then until the GPU starts, the queue's last work to submit it included;
    /// `completion`, from the GPU's end until the host hears of it.
    fn phases(times: &mut Times, started: f64, ran: &[Ran], done: f64) {
        let gpu: Option<Vec<[f64; 2]>> = ran.iter().map(|r| r.gpu).collect();
        let Some(gpu) = gpu.filter(|gpu| !gpu.is_empty()) else {
            return;
        };

        let committed = ran
            .iter()
            .map(|r| r.committed)
            .fold(f64::INFINITY, f64::min);
        let start = gpu
            .iter()
            .map(|[start, _]| *start)
            .fold(f64::INFINITY, f64::min);
        let end = gpu
            .iter()
            .map(|[_, end]| *end)
            .fold(f64::NEG_INFINITY, f64::max);

        let nanos = |seconds: f64| (seconds.max(0.0) * 1e9).round() as u64;
        times.add("encode", nanos(committed - started));
        times.add("queued", nanos(start - committed));
        times.add("completion", nanos(done - end));
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use rheon_bench::protocol::Output;
    use rheon_core::DType;
    use tempfile::TempDir;

    use super::{check, kept};
    use crate::{
        Float,
        parts::{Named, bytes, save},
    };

    /// Writes sample 0's output of engine `engine` on case `case`, its layer's outputs `out`; returns where.
    fn write(run: &TempDir, case: usize, engine: usize, out: &[f32]) -> Vec<Output> {
        let folder = run.path().join("outputs").join(format!("{case}-{engine}"));
        fs::create_dir_all(folder.join("kept")).unwrap();
        let file = kept(&folder, 0);
        let tensor = Named::new("out", DType::BF16, &[1, out.len()], bytes(Float::Bf16, out));
        save(&file, &[tensor]).unwrap();
        vec![Output { id: 0, file }]
    }

    #[test]
    fn engines_owe_the_bytes_of_those_checked_before_them_on_the_case() {
        let run = TempDir::new().unwrap();

        // The first engine is checked against nobody; another case's engine doesn't count.
        let first = write(&run, 3, 0, &[1.0, -2.0]);
        write(&run, 4, 0, &[5.0, 5.0]);
        assert!(check(&first).unwrap().right);

        // The same bytes pass; one value apart fails, against either.
        let same = write(&run, 3, 1, &[1.0, -2.0]);
        assert!(check(&same).unwrap().right);
        let apart = write(&run, 3, 2, &[1.0, -2.5]);
        let verdict = check(&apart).unwrap();
        assert!(!verdict.right, "{}", verdict.notes);
        assert!(verdict.notes.contains("3-0") && verdict.notes.contains("3-1"));
    }

    #[test]
    fn outputs_that_are_all_zero_or_not_finite_are_wrong() {
        let run = TempDir::new().unwrap();
        assert!(!check(&write(&run, 0, 0, &[0.0, 0.0])).unwrap().right);
        assert!(!check(&write(&run, 1, 0, &[1.0, f32::NAN])).unwrap().right);
    }
}
