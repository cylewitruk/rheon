//! The made-up Qwen4s' bytes, held to those their hand loader gave: after each step, the scores of every head and what each state
//! keeps, named by the part that writes it, on the CPU and on Metal. A prompt, then decodes; with the layer that guesses, a check
//! taken whole, one kept in part, and decodes after them; its n-gram tables in memory and gathered by the host. The dense model also
//! with a made-up layer that guesses, of weights made here.

mod common;

use std::{collections::BTreeMap, sync::Arc};

use common::{Runs, Source, config, resident, source, tokens};
use rheon_arch_qwen4::{
    Config, FeedKind, LayerKind, Qwen4Dense, Qwen4Moe, load, load_dense, load_with_rows,
};
use rheon_arch_qwen35::Route;
use rheon_backend_cpu::Backend as Cpu;
use rheon_core::{
    CacheRows, DType, Dense, Drive, ReadBack, Sequence, TensorDesc, TensorFile, TensorView,
    ir::Effect,
};
use rheon_decoder::{DraftLayout, Layout, Model as _, Work};
use rheon_layers::moe::OnHost;
use rheon_states::{
    Both, Either, KeptPaired, KeptPooled, KeptRecurrent, KeptRows, Or, Paired, Pairing, Pooled,
    PooledParams, Recurrent, RecurrentParams, RowTensor, Rows, RowsParams, States,
};
use rheon_testing::{fixtures, host::HostRows, recorded::Recorded, steps, values};
use rheon_weights_safetensors::write;

#[cfg(target_os = "macos")]
use rheon_backend_metal::{Backend as MetalBackend, architecture};

/// What a Qwen4 keeps of a sequence.
type Kept<B> = States<B, Paired<Either<Recurrent, Both<Rows, Pooled>>>>;

/// A state's settings, and what it keeps, of the trunk's kind.
type InnerParams = Or<RecurrentParams, (RowsParams, PooledParams)>;
type InnerKept<B> = Or<KeptRecurrent<B>, (KeptRows<B>, KeptPooled<B>)>;

/// Named bytes, as they are recorded.
type Named = Vec<(String, Vec<u8>)>;

/// The baselines, as recorded.
fn recorded() -> Recorded {
    Recorded::new(fixtures!().path("baselines"))
}

/// The part that writes each state, by the state's number: `part.{n}` of the layout, `draft.part.{n}` of the layer that guesses', and
/// `draft.waiting`.
fn writers(layout: &Layout, draft: Option<&DraftLayout>) -> BTreeMap<u16, String> {
    let mut writers = BTreeMap::new();
    let named = |under: &str, parts: &Layout, writers: &mut BTreeMap<u16, String>| {
        for (at, work) in parts.iter().enumerate() {
            let used = match work {
                Work::Mixer(uses) => uses.states.clone(),
                Work::Tokens(used) => vec![*used],
                Work::Feed(()) | Work::Experts(..) => Vec::new(),
            };
            for used in used.iter().filter(|used| used.effect == Effect::Writes) {
                writers.insert(used.state, format!("{under}part.{at}"));
            }
        }
    };
    named("", layout, &mut writers);
    if let Some(draft) = draft {
        named("draft.", &draft.parts, &mut writers);
        writers.insert(draft.waiting, "draft.waiting".into());
    }
    writers
}

/// The bytes of `rows` of one tensor of `tensor`'s width, oldest first.
fn rows<'a, B: ReadBack + 'a>(
    backend: &B,
    tensor: RowTensor,
    rows: impl Iterator<Item = CacheRows<'a, B>>,
) -> Vec<u8> {
    let width = tensor.width * tensor.dtype.size_bytes();
    rows.flat_map(
        |CacheRows {
             buffer,
             start,
             rows,
         }| {
            backend.read_back(buffer).unwrap()[start * width..(start + rows) * width].to_vec()
        },
    )
    .collect()
}

/// What a state of the trunk's kind keeps: a recurrent state's tensors in their kept slot, or the rows of keys and values, and the
/// index's raw and pooled rows.
fn inner<B: ReadBack>(backend: &B, params: &InnerParams, kept: &InnerKept<B>) -> Named {
    match (params, kept) {
        (Or::First(params), Or::First(kept)) => (params.tensors.iter().zip(&*kept.tensors))
            .enumerate()
            .map(|(at, (desc, buffer))| {
                let len = desc.byte_len();
                let slot = &backend.read_back(buffer).unwrap()[kept.slot * len..][..len];
                (format!("recurrent.{at}"), slot.to_vec())
            })
            .collect(),
        (Or::Second((keys, index)), Or::Second((kept_keys, kept_index))) => {
            let keyed = (keys.tensors.iter().enumerate()).map(|(at, t)| {
                (
                    format!("rows.{at}"),
                    rows(backend, *t, kept_keys.tensor(at)),
                )
            });
            let raw = (index.raw().iter().enumerate()).map(|(at, t)| {
                (
                    format!("raw.{at}"),
                    rows(backend, *t, kept_index.raw_of(at)),
                )
            });
            let pooled = (index.pooled().iter().enumerate()).map(|(at, t)| {
                let kept = kept_index.pooled_of(at);
                (format!("pooled.{at}"), rows(backend, *t, kept))
            });
            keyed.chain(raw).chain(pooled).collect()
        }
        _ => panic!("a state kept as another kind"),
    }
}

/// What each state of `states` keeps, under the name of the part that writes it, as `writers` has them.
fn kept<B: ReadBack>(backend: &B, states: &Kept<B>, writers: &BTreeMap<u16, String>) -> Named {
    let mut named = Vec::new();
    for (at, params) in states.params().iter().enumerate() {
        let writer = &writers[&u16::try_from(at).unwrap()];
        let kept = states.kept(at).unwrap();
        let own = match (params, kept) {
            (Pairing::Plain(params), KeptPaired::Plain(kept)) => inner(backend, params, kept),
            (Pairing::Pairs(params), KeptPaired::Pairs { inner: kept, pairs }) => {
                let mut own = inner(backend, params, kept);
                own.push((
                    "pairs".into(),
                    u64::try_from(*pairs).unwrap().to_le_bytes().to_vec(),
                ));
                own
            }
            (Pairing::Waiting(row), KeptPaired::Waiting(waiting)) => (waiting.iter())
                .map(|buffer| {
                    let width = row.width * row.dtype.size_bytes();
                    let bytes = backend.read_back(buffer).unwrap()[..width].to_vec();
                    ("row".into(), bytes)
                })
                .collect(),
            _ => panic!("state {at} kept as another kind"),
        };
        named.extend(
            own.into_iter()
                .map(|(name, bytes)| (format!("{writer}.{name}"), bytes)),
        );
    }
    named
}

/// A step of a sequence: tokens read, the token after them if the model guesses, and, for a check, how many of its rows it keeps.
struct Read<'a> {
    tokens: &'a [u32],
    next: Option<u32>,
    kept: Option<usize>,
}

/// The bytes of `model` after each of `reads` of one sequence that starts `empty`, as a safetensors file: each step's scores of every
/// head, `steps.{n}.heads`, and what each state keeps, `steps.{n}.{writer}.{tensor}`.
fn baseline<B, A>(backend: &B, model: (&A, &Config), empty: Kept<B>, reads: &[Read<'_>]) -> Vec<u8>
where
    B: ReadBack,
    A: Drive<B, State = Kept<B>, Config = Config>,
{
    let writers = match model.1.feed {
        FeedKind::Experts { .. } => writers(
            &Qwen4Moe::<Dense>::layout(model.1).unwrap(),
            Qwen4Moe::<Dense>::draft(model.1).unwrap().as_ref(),
        ),
        FeedKind::Dense { .. } => writers(
            &Qwen4Dense::<Dense>::layout(model.1).unwrap(),
            Qwen4Dense::<Dense>::draft(model.1).unwrap().as_ref(),
        ),
    };
    let mut sequence = Sequence::new(empty);
    let mut named = Vec::new();
    for (at, read) in reads.iter().enumerate() {
        let heads = steps::step_as(
            backend,
            model,
            &mut sequence,
            read.tokens,
            read.next,
            read.kept,
        );
        let heads: Vec<u8> = heads.iter().flat_map(|v| v.to_le_bytes()).collect();
        named.push((format!("steps.{at}.heads"), heads));
        let states = kept(backend, sequence.state(), &writers);
        named.extend(
            states
                .into_iter()
                .map(|(name, bytes)| (format!("steps.{at}.{name}"), bytes)),
        );
    }
    let views = named.iter().map(|(name, bytes)| {
        let view = TensorView::new(TensorDesc::new(DType::U8, [bytes.len()]), bytes).unwrap();
        (name.as_str(), view)
    });
    write(views, &BTreeMap::new()).unwrap()
}

/// The steps of the model with experts and its layer that guesses, of the fixture's `tokens`: a prompt and two decodes; a check of
/// three taken whole, then one of which only the first is kept; two decodes after.
fn guessed(t: &[u32]) -> [Read<'_>; 7] {
    let read = |tokens, next| Read {
        tokens,
        next: Some(next),
        kept: None,
    };
    [
        read(&t[..10], t[10]),
        read(&t[10..11], t[11]),
        read(&t[11..12], t[12]),
        Read {
            tokens: &t[12..15],
            next: Some(t[15]),
            kept: Some(3),
        },
        Read {
            tokens: &REFUSED,
            next: Some(t[16]),
            kept: Some(1),
        },
        read(&t[16..17], t[17]),
        read(&t[17..18], t[18]),
    ]
}

/// A check whose first token is the fixture's sixteenth, and whose others differ from what follows it.
const REFUSED: [u32; 3] = [9, 60, 61];

/// The bytes of the model with experts and its layer that guesses on `backend`, its tables in memory, then its tables' rows gathered by
/// the host: the same.
fn moe<B: Runs<Dense>>(backend: &Arc<B>) -> Vec<u8> {
    let source = source("moe");
    let tokens = tokens(&source);
    assert_eq!(tokens[15], REFUSED[0]);
    assert_ne!(REFUSED[1..], tokens[16..18]);
    let config = common::guessing_config();

    let in_memory = {
        let (catalog, store) = resident(&**backend, &config, &source).unwrap();
        let model = load(
            Arc::clone(backend),
            &config,
            &Dense,
            &source,
            catalog,
            store,
        )
        .unwrap();
        baseline(
            &**backend,
            (&model, model.config()),
            model.state().unwrap(),
            &guessed(&tokens),
        )
    };

    let from_host = {
        let held = resident(&**backend, &config, &source).unwrap();
        let open = |names: &[String]| HostRows::of(&*source, names);
        let routed = |_: &B, _: &_, _: &_| Ok(OnHost);
        let model = load_with_rows::<_, _, _, _, Route, _>(
            Arc::clone(backend),
            &config,
            &Dense,
            &source,
            held,
            routed,
            Some(&open),
        )
        .unwrap();
        assert!(model.config().tables_from_host());
        baseline(
            &**backend,
            (&model, model.config()),
            model.state().unwrap(),
            &guessed(&tokens),
        )
    };
    assert!(
        in_memory == from_host,
        "tables from the host give other bytes"
    );
    in_memory
}

/// The bytes of the dense model on `backend`: a prompt of all but the fixture's last two tokens, then each of those decoded.
fn dense<B: Runs<Dense>>(backend: &Arc<B>) -> Vec<u8> {
    let source: Source = source("dense");
    let t = tokens(&source);
    let n = t.len();
    let config = config("dense");
    let model = load_dense(Arc::clone(backend), &config, &Dense, &source).unwrap();
    let read = |tokens| Read {
        tokens,
        next: None,
        kept: None,
    };
    let reads = [read(&t[..n - 2]), read(&t[n - 2..n - 1]), read(&t[n - 1..])];
    baseline(
        &**backend,
        (&model, model.config()),
        model.state().unwrap(),
        &reads,
    )
}

/// `count` made-up values, small, of a sequence that `seed` starts.
fn made(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            #[expect(clippy::cast_precision_loss, reason = "a fraction of a small number")]
            let unit = (state % 2001) as f32 / 1000.0 - 1.0;
            unit / 8.0
        })
        .collect()
}

/// The dense fixture's tensors, and a made-up layer that guesses: a layer shaped as its last, of indexed attention and a gated feed,
/// then the join and the last merge, as a checkpoint names them.
fn with_a_layer_that_guesses(source: &Source) -> TensorFile {
    let mut file = source.to_file().unwrap();

    // Each of the made-up tensors' values of a sequence of its own.
    let mut made_up = Vec::new();
    for name in source.names() {
        if let Some(rest) = name.strip_prefix("model.layers.3.") {
            let desc = source.get(name).unwrap().desc().clone();
            made_up.push((format!("mtp.layers.0.{rest}"), desc));
        }
    }
    let wide = 4 * 32;
    let joined = [
        ("fc_embedding", vec![32, 32]),
        ("fc_hidden", vec![32, 32]),
        ("pre_fc_norm_embedding", vec![32]),
        ("pre_fc_norm_hidden", vec![wide]),
        ("hyper_connection_mixer.hc_norm", vec![wide]),
        (
            "hyper_connection_mixer.input_mix_weight_down",
            vec![8, wide],
        ),
        ("hyper_connection_mixer.input_mix_weight_up", vec![wide, 8]),
    ];
    made_up.extend((joined.into_iter()).map(|(part, shape)| {
        (
            format!("mtp.{part}.weight"),
            TensorDesc::new(DType::BF16, shape),
        )
    }));
    for (seed, (name, desc)) in (1..).zip(made_up) {
        let bytes = values::bytes(desc.dtype, &made(seed, desc.shape.iter().product()));
        file.insert(name, desc, bytes).unwrap();
    }
    file
}

/// The bytes of the dense model with a made-up layer that guesses on `backend`, of the steps of the one with experts.
fn dense_guessed<B: Runs<Dense>>(backend: &Arc<B>) -> Vec<u8> {
    let source: Source = source("dense");
    let tokens = tokens(&source);
    assert_eq!(tokens[15], REFUSED[0]);
    assert_ne!(REFUSED[1..], tokens[16..18]);
    let mut config = config("dense");
    config.guesses = vec![Some(LayerKind::Indexed)];
    config.guessing = true;

    let file = with_a_layer_that_guesses(&source);
    let model = load_dense(Arc::clone(backend), &config, &Dense, &file).unwrap();
    baseline(
        &**backend,
        (&model, model.config()),
        model.state().unwrap(),
        &guessed(&tokens),
    )
}

#[test]
fn the_models_keep_their_bytes_on_the_cpu() {
    let cpu = Arc::new(Cpu::new());
    recorded().check_tensors("moe_cpu", &moe(&cpu));
    recorded().check_tensors("dense_cpu", &dense(&cpu));
}

#[test]
fn the_dense_model_with_a_layer_that_guesses_keeps_its_bytes_on_the_cpu() {
    let cpu = Arc::new(Cpu::new());
    recorded().check_tensors("dense_guessed_cpu", &dense_guessed(&cpu));
}

#[cfg(target_os = "macos")]
#[test]
fn the_models_keep_their_bytes_on_metal() {
    let metal = Arc::new(MetalBackend::new().unwrap());
    let gpu = architecture().unwrap();
    recorded().check_gpu_tensors(&gpu, "moe_metal", &moe(&metal));
    recorded().check_gpu_tensors(&gpu, "dense_metal", &dense(&metal));
}

#[cfg(target_os = "macos")]
#[test]
fn the_dense_model_with_a_layer_that_guesses_keeps_its_bytes_on_metal() {
    let metal = Arc::new(MetalBackend::new().unwrap());
    let gpu = architecture().unwrap();
    recorded().check_gpu_tensors(&gpu, "dense_guessed_metal", &dense_guessed(&metal));
}
