//! Terms on a made-up Qwen4's products, its layer that guesses on: at their identity, every byte of the plain model; each alone, in
//! `f32`, the model with that product's matrix merged with it; and what a model refuses of them.

use std::{
    assert_matches,
    collections::BTreeMap,
    fs,
    panic::{self, AssertUnwindSafe},
    sync::Arc,
};

use rheon_arch_qwen4::{Config, Qwen4Moe};
use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    DType, Dense, Drive, Error, Sequence, WeightArithmetic,
    ir::{Scored, StepShape},
};
use rheon_decoder::{
    DecoderTerms, GatedWeights, NGramsTerms, ScaledWeights, StreamJoinTerms, Work,
};
use rheon_layers_base::{AddAt, Linear, LowRank, LowRankRecord, TermSlot};
use rheon_layers_ffn::SwigluWeights;
use rheon_mixers::{AttentionTerms, GatedGroupedTerms, GroupedTerms, IndexedTerms, Or};
use rheon_weights_safetensors::Safetensors;
use serde_json::{Map, Value};

mod common;

use common::{Asked, Moe, Source, bits, config, fixture, guessing, moe, off, source, tokens};

type Lora = LowRankRecord<Backend>;
type Terms = DecoderTerms<Qwen4Moe<Dense>, Backend, LowRank>;
type Slot = TermSlot<Lora>;
type Feeds = ScaledWeights<GatedWeights<Matrix, Backend>, Matrix>;

const RANK: usize = 2;
const SCALE: f32 = 1.5;

/// Made-up values in `[-scale, scale]`, the same for a seed.
fn values(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    let mut state = u32::try_from(seed).unwrap().wrapping_mul(2_654_435_761) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            #[expect(clippy::cast_precision_loss, reason = "a pattern")]
            let unit = (state % 2001) as f32 / 1000.0 - 1.0;
            unit * scale
        })
        .collect()
}

/// A low-rank term's factors for a product of `shape`, `[outputs, inputs]`: `A` and `B`, `B` zero if `zero`.
fn factors([outputs, inputs]: [usize; 2], seed: usize, zero: bool) -> [Vec<f32>; 2] {
    let b = if zero {
        vec![0.0; outputs * RANK]
    } else {
        values(outputs * RANK, seed + 1, 0.5)
    };
    [values(RANK * inputs, seed, 0.5), b]
}

fn shape(matrix: &Matrix) -> [usize; 2] {
    Linear::<Dense>::shape(&Backend::new(), matrix)
}

/// A low-rank term of [`factors`] for `matrix`.
fn lora(matrix: &Matrix, seed: usize, zero: bool) -> Lora {
    let [a, b] = factors(shape(matrix), seed, zero);
    LowRankRecord {
        a: Buffer::from_f32s(&a),
        b: Buffer::from_f32s(&b),
        rank: RANK,
        scale: SCALE,
    }
}

/// The terms of `model`'s products, each from `slot`, in a fixed order: each part's (attention's queries, keys, values, output and
/// gates, its index's queries and key; a feed's gate, up, down and scale; n-grams' key and value), the head's, the join's.
fn terms<'m>(model: &'m Moe, slot: &mut impl FnMut(&'m Matrix) -> Slot) -> Terms {
    let loaded = model.loaded();
    let draft = loaded.draft.iter().flat_map(|draft| &draft.parts);
    let mut parts = Vec::new();
    for part in loaded.parts.iter().chain(draft) {
        parts.push(match &part.work {
            Work::Mixer((_, _, Or::First(_))) => Work::Mixer(None),
            Work::Mixer((_, _, Or::Second(w))) => {
                let (grouped, index) = (&w.keys.grouped, &w.reading);
                let queries = slot(&grouped.queries.matrix);
                let [keys, values] = grouped
                    .keyed
                    .as_ref()
                    .map_or([None, None], |[k, v]| [slot(&k.matrix), slot(&v.matrix)]);
                let grouped = GroupedTerms {
                    queries,
                    keys,
                    values,
                    output: slot(&grouped.output.matrix),
                };
                let keys = GatedGroupedTerms {
                    grouped,
                    gates: slot(&w.keys.gates.matrix),
                };
                let reading = IndexedTerms {
                    queries: slot(&index.queries.matrix),
                    key: slot(&index.key.matrix),
                };
                Work::Mixer(Some(Or::Second(AttentionTerms { keys, reading })))
            }
            Work::Feed((_, w)) => Work::Feed(feed(w, slot)),
            Work::Experts(layer, w) => {
                Work::Experts(*layer, w.as_ref().map(|(_, w)| feed(w, slot)))
            }
            Work::Tokens((_, _, w)) => Work::Tokens(NGramsTerms {
                key: slot(&w.key.matrix),
                value: slot(&w.value.matrix),
            }),
        });
    }
    let ends = slot(&loaded.ends.1.head);
    let join = loaded.draft.as_ref().map(|draft| StreamJoinTerms {
        embed: slot(&draft.join.1.embed),
        stream: slot(&draft.join.1.stream),
    });
    DecoderTerms { parts, ends, join }
}

fn feed<'m>(
    w: &'m Feeds,
    slot: &mut impl FnMut(&'m Matrix) -> Slot,
) -> ScaledWeights<SwigluWeights<Slot>, Slot> {
    let [gate, up, down] = match &w.feed {
        GatedWeights::Plain(m) => [&m.gate, &m.up, &m.down],
        GatedWeights::Biased(p) => [&p.gate.matrix, &p.up.matrix, &p.down.matrix],
    };
    let feed = SwigluWeights {
        gate: slot(gate),
        up: slot(up),
        down: slot(down),
    };
    ScaledWeights {
        feed,
        gate: slot(&w.gate),
    }
}

/// Every product's matrix, in the order [`terms`] visits them.
fn products(model: &Moe) -> Vec<&Matrix> {
    let mut all = Vec::new();
    terms(model, &mut |matrix| {
        all.push(matrix);
        None
    });
    all
}

/// Terms at their identity on every product of `model`.
fn identity(model: &Moe) -> Terms {
    let mut seed = 0;
    terms(model, &mut |matrix| {
        seed += 2;
        Some((lora(matrix, seed, true), AddAt::Rounded))
    })
}

/// The trunk's scores and the guesses of decoding `tokens` a token a step, then the scores of a prompt of them, each from a
/// sequence of `fresh` states.
fn read<A: Drive<Backend, Config = Config>>(
    model: &A,
    config: &Config,
    tokens: &[u32],
    fresh: impl Fn() -> A::State,
) -> Vec<f32> {
    let mut out = Vec::new();
    let mut sequence = Sequence::new(fresh());
    for at in 0..tokens.len() - 1 {
        let ran = guessing(
            (model, config),
            &mut sequence,
            &[tokens[at]],
            (StepShape::Decode { sequences: 1 }, Scored::Every, 1),
            Asked {
                next: Some((1, tokens[at + 1])),
                ..Asked::default()
            },
        );
        ran.commit.unwrap();
        out.extend(ran.scores);
        out.extend(ran.guess);
    }
    let mut whole = Sequence::new(fresh());
    let rows = tokens.len() - 1;
    let shape = StepShape::Prefill { tokens: rows };
    let ran = guessing(
        (model, config),
        &mut whole,
        &tokens[..rows],
        (shape, Scored::Every, rows),
        Asked::default(),
    );
    out.extend(ran.scores);
    out
}

/// The settings with experts, its layer that guesses on, with activations of type `t`.
fn settings(t: DType) -> Config {
    let mut config = config("moe");
    config.guessing = true;
    config.dtype = None;
    config.typed(t)
}

#[test]
fn at_their_identity_terms_leave_every_byte_of_the_plain_model() {
    let (source, config) = (source("moe"), settings(DType::BF16));
    let tokens = tokens(&source);
    let plain = moe(&source, &config);
    let want = read(&plain, &config, &tokens, || plain.state().unwrap());
    // Every kind of product: two layers of attention, a feed beside the experts of each layer, two of n-grams, the head and the join.
    assert_eq!(products(&plain).len(), 41);
    let adapted = moe(&source, &config).with_terms(identity(&plain)).unwrap();
    assert_eq!(
        bits(&read(&adapted, &config, &tokens, || adapted
            .state()
            .unwrap())),
        bits(&want)
    );
}

/// A checkpoint's tensors, to change and read again.
#[derive(Clone)]
struct Checkpoint {
    header: Map<String, Value>,
    data: Vec<u8>,
}

impl Checkpoint {
    /// The `moe` fixture, its `bf16` tensors as `f32`.
    fn f32() -> Self {
        let bytes = fs::read(fixture("moe.safetensors")).unwrap();
        let n = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).unwrap();
        let old: Map<String, Value> = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
        let stored = &bytes[8 + n..];
        let (mut header, mut data) = (Map::new(), Vec::new());
        for (name, mut entry) in old {
            if name == "__metadata__" {
                header.insert(name, entry);
                continue;
            }
            let offsets: Vec<usize> =
                serde_json::from_value(entry["data_offsets"].clone()).unwrap();
            let raw = &stored[offsets[0]..offsets[1]];
            let start = data.len();
            if entry["dtype"] == "BF16" {
                let wide = raw.as_chunks::<2>().0.iter().flat_map(|b| {
                    f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16).to_le_bytes()
                });
                data.extend(wide);
                entry["dtype"] = "F32".into();
            } else {
                data.extend(raw);
            }
            entry["data_offsets"] = serde_json::json!([start, data.len()]);
            header.insert(name, entry);
        }
        Self { header, data }
    }

    /// Where each row of its 2-D `f32` tensors is, by its values' bits.
    fn rows(&self) -> BTreeMap<Vec<u32>, Vec<(String, usize)>> {
        let mut rows: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for (name, entry) in &self.header {
            let shape: Option<[usize; 2]> = serde_json::from_value(entry["shape"].clone()).ok();
            let (Some([count, width]), true) = (shape, entry["dtype"] == "F32") else {
                continue;
            };
            let offsets: Vec<usize> =
                serde_json::from_value(entry["data_offsets"].clone()).unwrap();
            let values = self.data[offsets[0]..offsets[1]].as_chunks::<4>().0;
            for row in 0..count {
                let row_bits = values[row * width..(row + 1) * width]
                    .iter()
                    .map(|b| u32::from_le_bytes(*b))
                    .collect();
                rows.entry(row_bits).or_default().push((name.clone(), row));
            }
        }
        rows
    }

    /// Row `row` of tensor `name`, made `values`.
    fn set(&mut self, (name, row): &(String, usize), values: &[f32]) {
        let entry = &self.header[name];
        let offsets: Vec<usize> = serde_json::from_value(entry["data_offsets"].clone()).unwrap();
        let start = offsets[0] + row * values.len() * 4;
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.data[start..start + bytes.len()].copy_from_slice(&bytes);
    }

    fn source(&self) -> Source {
        let mut header = serde_json::to_vec(&self.header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        out.extend(&self.data);
        Arc::new(Safetensors::parse(out).unwrap())
    }
}

/// The rows of `matrix`'s weights.
fn weights(matrix: &Matrix) -> Vec<Vec<f32>> {
    let [outputs, _] = shape(matrix);
    (0..outputs)
        .map(|row| {
            let mut one = vec![0.0; outputs];
            one[row] = 1.0;
            matrix.transposed_sums(WeightArithmetic::Stored, &one)
        })
        .collect()
}

/// A term on one product, as the model with that product's matrix merged (`W + s · B · A`, `f32`), within the rounding of the
/// other order, and far from the plain model: so each term reaches its own product, the right way round.
#[test]
fn each_term_alone_is_the_model_with_its_matrix_merged() {
    let config = settings(DType::F32);
    let base = Checkpoint::f32();
    let source = base.source();
    let tokens = tokens(&source);
    let plain = moe(&source, &config);
    let want = read(&plain, &config, &tokens, || plain.state().unwrap());
    let rows = base.rows();
    for (k, matrix) in products(&plain).into_iter().enumerate() {
        let seed = 100 + 2 * k;
        let mut at = 0;
        let only = terms(&plain, &mut |m| {
            at += 1;
            (at == k + 1).then(|| (lora(m, seed, false), AddAt::Rounded))
        });
        let adapted = moe(&source, &config).with_terms(only).unwrap();
        let got = read(&adapted, &config, &tokens, || adapted.state().unwrap());
        // `W + s · B · A`, each row where the checkpoint keeps it.
        let [outputs, inputs] = shape(matrix);
        let [a, b] = factors([outputs, inputs], seed, false);
        let mut merged = base.clone();
        for (row, w) in weights(matrix).iter().enumerate() {
            let w_bits: Vec<u32> = w.iter().map(|v| v.to_bits()).collect();
            let [place] = &rows[&w_bits][..] else {
                panic!("product {k}'s row {row} is in {:?}", rows.get(&w_bits));
            };
            let delta = (0..inputs).map(|i| {
                let sum: f32 = (0..RANK)
                    .map(|r| b[row * RANK + r] * a[r * inputs + i])
                    .sum();
                SCALE * sum
            });
            let row_values: Vec<f32> = w.iter().zip(delta).map(|(w, d)| w + d).collect();
            merged.set(place, &row_values);
        }
        let merged = moe(&merged.source(), &config);
        let reference = read(&merged, &config, &tokens, || merged.state().unwrap());
        // Of the larger of each value and one, measured: at most 5.7e-7 from the merged model, at least 6.3e-4 from the plain one (a
        // scale's gate).
        let (near, moved) = (off(&got, &reference), off(&got, &want));
        assert!(near <= 2e-6, "product {k}: {near} from its merged model");
        assert!(moved >= 5e-4, "product {k}: {moved} from the plain model");
    }
}

#[test]
fn terms_that_dont_fit_are_refused_as_the_model_is_built() {
    let (source, config) = (source("moe"), settings(DType::BF16));
    let plain = moe(&source, &config);
    let refused = |terms: Terms| moe(&source, &config).with_terms(terms).map(|_| ());
    // A record for a product of another shape, the head's of a wider one.
    let mut terms = identity(&plain);
    let [vocab, hidden] = shape(&plain.loaded().ends.1.head);
    let [a, b] = factors([vocab + 1, hidden], 1, true);
    let wide = LowRankRecord {
        a: Buffer::from_f32s(&a),
        b: Buffer::from_f32s(&b),
        rank: RANK,
        scale: SCALE,
    };
    terms.ends = Some((wide, AddAt::Rounded));
    assert_matches!(refused(terms), Err(Error::Shape(_)));
    // A rank of zero.
    let mut terms = identity(&plain);
    terms.ends = Some((
        LowRankRecord {
            a: Buffer::from_f32s(&[]),
            b: Buffer::from_f32s(&[]),
            rank: 0,
            scale: SCALE,
        },
        AddAt::Rounded,
    ));
    assert_matches!(refused(terms), Err(Error::Shape(_)));
    // A part too few, and terms of another kind of part.
    let mut terms = identity(&plain);
    terms.parts.pop();
    assert_matches!(refused(terms), Err(Error::InvalidConfig(_)));
    let mut terms = identity(&plain);
    terms.parts[0] = Work::Feed(ScaledWeights::default());
    assert_matches!(refused(terms), Err(Error::InvalidConfig(_)));
    // The feed beside another layer's experts.
    let mut terms = identity(&plain);
    let at = (terms.parts.iter()).position(|part| matches!(part, Work::Experts(..)));
    let Work::Experts(layer, feed) = terms.parts.remove(at.unwrap()) else {
        unreachable!()
    };
    terms
        .parts
        .insert(at.unwrap(), Work::Experts(layer + 1, feed));
    assert_matches!(refused(terms), Err(Error::InvalidConfig(_)));
    // A join's for a model without a layer that guesses.
    let mut trunk = config.clone();
    trunk.guessing = false;
    let alone = moe(&source, &trunk);
    let mut terms = identity(&alone);
    terms.join = Some(StreamJoinTerms::default());
    let joined = moe(&source, &trunk).with_terms(terms).map(|_| ());
    assert_matches!(joined, Err(Error::InvalidConfig(_)));
}

#[test]
fn a_model_with_terms_refuses_sequences_of_the_model_without() {
    let (source, config) = (source("moe"), settings(DType::BF16));
    let tokens = tokens(&source);
    let plain = moe(&source, &config);
    let mut sequence = Sequence::new(plain.state().unwrap());
    let terms = identity(&plain);
    let adapted = plain.with_terms(terms).unwrap();
    let step = (StepShape::Decode { sequences: 1 }, Scored::Every, 1);
    let asked = Asked {
        next: Some((1, tokens[1])),
        ..Asked::default()
    };
    let ran = panic::catch_unwind(AssertUnwindSafe(|| {
        guessing(
            (&adapted, &config),
            &mut sequence,
            &tokens[..1],
            step,
            asked,
        )
    }));
    let message = ran.err().and_then(|why| why.downcast::<String>().ok());
    assert!(message.is_some_and(|m| m.contains("a sequence of another model")));
}

/// Each slot keeps where its term is added: added inside its product's rounding, a term gives other bytes than after it, but on the
/// products where the two round alike here (the scales' gates, of one output, and the index's queries and key, whose scores only
/// pick).
#[test]
fn each_term_is_added_where_its_slot_says() {
    let (source, config) = (source("moe"), settings(DType::BF16));
    let tokens = tokens(&source);
    let plain = moe(&source, &config);
    let alike: Vec<usize> = (0..products(&plain).len())
        .filter(|&k| {
            let added = |place| {
                let mut at = 0;
                let only = terms(&plain, &mut |m| {
                    at += 1;
                    (at == k + 1).then(|| (lora(m, 100 + 2 * k, false), place))
                });
                let adapted = moe(&source, &config).with_terms(only).unwrap();
                read(&adapted, &config, &tokens, || adapted.state().unwrap())
            };
            bits(&added(AddAt::Rounded)) == bits(&added(AddAt::Inside))
        })
        .collect();
    assert_eq!(alike, [3, 9, 15, 21, 22, 26, 32, 33]);
}
