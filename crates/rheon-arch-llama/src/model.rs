use std::{marker::PhantomData, sync::Arc};

use rheon_core::{
    DType, Error, HostMatrix as _, QuantFormat, Result, TensorSource,
    ir::{Effect, StateUse},
};
use rheon_decoder::{
    Decoder, Gated, GatedWeights, Layout, Loaded, Model, NoTokens, Part, Table, TableParams,
    TableWeights, Work,
};
use rheon_layers_attn::{Attend, AttendParams, Rotate, sources::All};
use rheon_layers_base::{BiasedLinear, CopyRows, Embedding, Linear, Loader, load::check_matrix};
use rheon_layers_ffn::{FeedForward, SwigluArithmetic, SwigluParams, SwigluWeights};
use rheon_layers_residual::{NormRounding, Plain, PlainParams, PlainWeights};
use rheon_mixers::{Attention, AttentionParams, AttentionWeights, Grouped, GroupedWeights, Mixer};

use crate::Config;

/// Llama's choices, with weights in format `Q`.
#[derive(Debug)]
pub struct LlamaModel<Q>(PhantomData<fn() -> Q>);

impl<Q: QuantFormat> Model for LlamaModel<Q> {
    type Config = Config;
    type Quant = Q;
    type Mixer = Attention;
    type Feed = Gated;
    type Tokens = NoTokens;
    type Shortcut = Plain;
    type Ends = Table;
    type Join = rheon_decoder::NoDraft;

    fn layout(config: &Config) -> Result<Layout> {
        config.validate()?;
        let mut layout = Layout::new();
        for layer in 0..config.layers {
            let state = u16::try_from(layer)
                .map_err(|_| Error::InvalidConfig(format!("{} layers", config.layers)))?;
            let effect = Effect::Writes;
            layout.push(Work::Mixer(StateUse { state, effect }.into()));
            layout.push(Work::Feed(()));
        }
        Ok(layout)
    }

    fn ends(config: &Config) -> &[u32] {
        &config.ends
    }
}

/// A Llama.
pub type Llama<B, Q> = Decoder<LlamaModel<Q>, B>;

type MixerOf<Q> = <LlamaModel<Q> as Model>::Mixer;
type Weights<B, Q> = <MixerOf<Q> as Mixer<B, Q>>::Weights;

/// Reads the model's weights from `source`, which uses `format` as it states. Weights keep the type that they are stored in.
/// Without a type in `config`, activations have that of the embedding, or of the last norm, if the embedding is quantized.
pub fn load<B, Q>(
    backend: Arc<B>,
    config: Config,
    format: &Q,
    source: &impl TensorSource,
) -> Result<Llama<B, Q>>
where
    B: Attend<All> + Rotate + BiasedLinear<Q> + CopyRows + Embedding<Q> + FeedForward<Q>,
    Q: QuantFormat,
{
    config.validate()?;
    let loader = Loader {
        backend: &*backend,
        format,
        source,
    };
    let c = &config;
    let dtype = match c.dtype {
        Some(dtype) => dtype,
        None => stored(source)?,
    };
    let table = Arc::new(loader.f32s(&c.frequencies.table())?);
    let attend = attend(c, dtype);
    let mut parts = Vec::new();
    for (layer, work) in LlamaModel::<Q>::layout(c)?.into_iter().enumerate() {
        let name = format!("model.layers.{}", layer / 2);
        let (norm, work) = match work {
            Work::Mixer(used) => {
                let weights = attention(&loader, c, &format!("{name}.self_attn"), &table)?;
                let params = AttentionParams {
                    hidden: c.hidden,
                    attend,
                    reading: (),
                    combine: (),
                    norms: (),
                    rotation: (),
                    shift: 0,
                };
                ("input_layernorm", Work::Mixer((used, params, weights)))
            }
            Work::Feed(()) => {
                let work = Work::Feed(feed(&loader, c, dtype, &format!("{name}.mlp"))?);
                ("post_attention_layernorm", work)
            }
            Work::Experts(..) => return Err(Error::Unsupported("a Llama with experts")),
            Work::Tokens(_) => return Err(Error::Unsupported("a Llama with parts of tokens")),
        };
        let shortcut = PlainWeights {
            norm: loader.tensor(&format!("{name}.{norm}.weight"), &[c.hidden])?,
        };
        parts.push(Part {
            work,
            shortcut: Some(shortcut),
        });
    }
    let ends = ends(&loader, c)?;
    let model = Loaded {
        states: vec![Grouped::state(&attend, None)?; c.layers],
        parts,
        shortcut: PlainParams {
            dtype,
            hidden: c.hidden,
            norm_eps: c.norm_eps,
            rounding: NormRounding::Twice,
        },
        last: loader.tensor("model.norm.weight", &[c.hidden])?,
        ends: (
            TableParams {
                dtype,
                vocab: c.vocab,
                logits: None,
            },
            ends,
        ),
        draft: None,
    };
    Decoder::new(backend, config, model)
}

const EMBEDDING: &str = "model.embed_tokens";
const HEAD: &str = "lm_head";

/// The type that a checkpoint is stored in.
fn stored(source: &impl TensorSource) -> Result<DType> {
    let dtype = |name: &str| Ok::<_, Error>(source.require(name)?.desc().dtype);
    let name = [EMBEDDING, HEAD].map(|name| format!("{name}.weight"));
    let first = name.iter().find(|name| source.tensor(name).is_some());
    match dtype(first.unwrap_or(&name[0]))? {
        dtype @ (DType::F32 | DType::F16 | DType::BF16) => Ok(dtype),
        _ => dtype("model.norm.weight"),
    }
}

/// Both ends. Tied ones are one matrix, under either name. If both are there and differ, they aren't tied, whatever the settings say.
fn ends<B: Linear<Q>, Q: QuantFormat, T: TensorSource>(
    loader: &Loader<'_, B, Q, T>,
    c: &Config,
) -> Result<TableWeights<B::Matrix>> {
    let matrix = |name: &str| loader.matrix(name, c.vocab, c.hidden).map(Arc::new);
    let there = |name: &str| loader.source.tensor(&format!("{name}.weight")).is_some();
    let only = match [EMBEDDING, HEAD].map(there) {
        _ if !c.tied => None,
        [false, true] => Some(HEAD),
        [true, true] if !equal(loader, EMBEDDING, HEAD)? => None,
        _ => Some(EMBEDDING),
    };
    if let Some(name) = only {
        let embedding = matrix(name)?;
        let head = Arc::clone(&embedding);
        return Ok(TableWeights { embedding, head });
    }
    Ok(TableWeights {
        embedding: matrix(EMBEDDING)?,
        head: matrix(HEAD)?,
    })
}

/// Whether two matrices are stored alike, byte by byte.
fn equal<B, Q: QuantFormat, T: TensorSource>(
    loader: &Loader<'_, B, Q, T>,
    a: &str,
    b: &str,
) -> Result<bool> {
    let stored = |name: &str| {
        let matrix = loader.format.matrix(loader.source, name)?;
        Ok::<_, Error>((matrix.layout(), matrix.shape()))
    };
    let ((first, shape), (second, other)) = (stored(a)?, stored(b)?);
    check_matrix(b, other, shape)?;
    if first != second {
        return Ok(false);
    }
    let parts = Q::part_names(&first, a)
        .into_iter()
        .zip(Q::part_names(&second, b));
    for (a, b) in parts {
        if loader.source.require(&a)?.bytes() != loader.source.require(&b)?.bytes() {
            return Ok(false);
        }
    }
    Ok(true)
}

fn attend(c: &Config, dtype: DType) -> AttendParams {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "rounded to f32"
    )]
    let scale = (c.head as f64).sqrt().recip() as f32;
    AttendParams {
        dtype,
        heads: c.heads,
        key_heads: c.key_heads,
        key: c.head,
        value: c.head,
        scale,
    }
}

fn attention<B, Q, T>(
    loader: &Loader<'_, B, Q, T>,
    c: &Config,
    name: &str,
    table: &Arc<B::Buffer>,
) -> Result<Weights<B, Q>>
where
    B: Attend<All> + Rotate + BiasedLinear<Q> + CopyRows,
    Q: QuantFormat,
    T: TensorSource,
{
    let product =
        |part: &str, shape| loader.product(&format!("{name}.{part}_proj"), shape, c.attention_bias);
    let keyed = [c.key_heads * c.head, c.hidden];
    Ok(AttentionWeights {
        keys: GroupedWeights {
            queries: product("q", [c.heads * c.head, c.hidden])?,
            keyed: Some([product("k", keyed)?, product("v", keyed)?]),
            output: product("o", [c.hidden, c.heads * c.head])?,
        },
        reading: (),
        combine: (),
        norms: (),
        rotation: Arc::clone(table),
    })
}

fn feed<B: Linear<Q>, Q: QuantFormat, T: TensorSource>(
    loader: &Loader<'_, B, Q, T>,
    c: &Config,
    dtype: DType,
    name: &str,
) -> Result<(SwigluParams, GatedWeights<B::Matrix, B>)> {
    let product = |part: &str, rows, cols| {
        loader.product(&format!("{name}.{part}_proj"), [rows, cols], c.feed_bias)
    };
    let weights = SwigluWeights {
        gate: product("gate", c.intermediate, c.hidden)?,
        up: product("up", c.intermediate, c.hidden)?,
        down: product("down", c.hidden, c.intermediate)?,
    };
    let params = SwigluParams {
        dtype,
        hidden: c.hidden,
        intermediate: c.intermediate,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let weights = if c.feed_bias {
        GatedWeights::Biased(weights)
    } else {
        GatedWeights::Plain(SwigluWeights {
            gate: weights.gate.matrix,
            up: weights.up.matrix,
            down: weights.down.matrix,
        })
    };
    Ok((params, weights))
}
