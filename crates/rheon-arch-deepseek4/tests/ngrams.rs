//! DeepSeek-V4.1's token map, hash and n-gram part against the authors' code (`fixtures/generate.py`): a made-up tokenizer's map, the
//! multipliers numpy draws, the tables' sizes and offsets, each row's ids over a prompt and then a token at a time, and the part's
//! streams, its tables in memory or gathered by the host.

use std::sync::Arc;

use half::bf16;
use rheon_arch_deepseek4::{HashSettings, NGrams, NGramsParams, NGramsWeights, hash, token_map};
use rheon_backend_cpu::{Backend, Buffer};
use rheon_core::{
    Backend as _, Completion as _, DType, GatherRows as _, Queue as _, TableRows as _, TensorDesc,
    TensorSource, TensorView,
};
use rheon_decoder::{Tables, TokenPart};
use rheon_layers_base::{Loader, NoTerm};
use rheon_layers_embed::{KeyedGate as _, KeyedParams};
use rheon_quant_fp::{BlockFloat, ScaledRows};
use rheon_states::{Access, Held, Place, Recurrent, State as _};
use rheon_tokens::Tokens;
use rheon_weights_safetensors::Safetensors;

use common::{HIDDEN, bf16s, fixture, fixtures, format, steps_apart};
use host::HostRows;

mod common;
#[path = "../../rheon-decoder/tests/host/mod.rs"]
mod host;

const STREAMS: usize = 4;
const WIDTH: usize = 32;

/// The tensor `name`'s integers, each of `bytes` bytes.
fn ints_of(source: &impl TensorSource, name: &str, bytes: usize) -> Vec<i64> {
    let view = source.require_any(name).unwrap();
    match bytes {
        8 => (view.bytes().as_chunks::<8>().0.iter())
            .map(|&b| i64::from_le_bytes(b))
            .collect(),
        _ => (view.bytes().as_chunks::<4>().0.iter())
            .map(|&b| i64::from(i32::from_le_bytes(b)))
            .collect(),
    }
}

/// The tensor `name`'s integers: the multipliers, sizes, offsets and draws are `i64`, the rest `i32`.
fn ints(source: &impl TensorSource, name: &str) -> Vec<i64> {
    let wide = ["multipliers", "sizes", "offsets", "draws"];
    let bytes = if wide.iter().any(|w| name.starts_with(w)) {
        8
    } else {
        4
    };
    ints_of(source, name, bytes)
}

fn unsigned(values: &[i64]) -> Vec<u64> {
    values.iter().map(|&v| u64::try_from(v).unwrap()).collect()
}

fn made_up() -> Tokens {
    Tokens::from_tokenizer_json(fixtures().join("tokenizer.json")).unwrap()
}

#[test]
fn the_map_of_a_tokenizer_is_the_authors() {
    let f = fixture("ngrams.safetensors");
    let (map, count) = token_map(&made_up()).unwrap();
    assert_eq!(
        unsigned(&map.iter().map(|&m| i64::from(m)).collect::<Vec<_>>()),
        unsigned(&ints(&f, "map"))
    );
    assert_eq!(i64::from(count), ints(&f, "count")[0]);
    // " the", "the" and "THE" are one; a lone byte of a longer character keeps its own.
    let tokens = made_up();
    let id = |text: &str| {
        tokens
            .encode(text, rheon_tokens::Specials::Allowed)
            .unwrap()
    };
    let [the, bare, loud] = [" the", "the", "THE"].map(|text| id(text)[..].to_vec());
    assert_eq!((the.len(), bare.len(), loud.len()), (1, 1, 1));
    assert_eq!(map[the[0] as usize], map[bare[0] as usize]);
    assert_eq!(map[the[0] as usize], map[loud[0] as usize]);
}

#[test]
#[ignore = "needs the checkpoint's tokenizer.json, named by DEEPSEEK_V41_TOKENIZER"]
fn the_map_of_the_checkpoints_tokenizer_is_the_authors() {
    let path = std::env::var("DEEPSEEK_V41_TOKENIZER").unwrap();
    let f = fixture("real.safetensors");
    let (map, count) = token_map(&Tokens::from_tokenizer_json(path).unwrap()).unwrap();
    assert_eq!(count, 99_092);
    assert_eq!(i64::from(count), ints(&f, "count")[0]);
    let want = ints(&f, "map");
    assert_eq!(map.len(), want.len());
    let differ = map
        .iter()
        .zip(&want)
        .filter(|&(&got, &want)| i64::from(got) != want)
        .count();
    assert_eq!(differ, 0);
    let settings = HashSettings {
        n: 4,
        heads: 8,
        base: 16_000_000,
        vocabulary: u64::from(count),
    };
    let want = unsigned(&ints(&f, "multipliers"));
    for (at, layer) in [1, 14].into_iter().enumerate() {
        let got = hash(&settings, (layer, at), 0).unwrap().multipliers;
        assert_eq!(got, want[at * 4..(at + 1) * 4]);
    }
}

#[test]
fn each_layers_multipliers_are_numpys() {
    let f = fixture("numpy.safetensors");
    for vocabulary in [99_092_u64, 129_280, 3] {
        for layer in [0, 1, 14, 3] {
            let want = unsigned(&ints(&f, &format!("multipliers.{layer}.{vocabulary}")));
            let settings = HashSettings {
                n: 4,
                heads: 1,
                base: 2,
                vocabulary,
            };
            let got = hash(&settings, (layer, 0), 0).unwrap().multipliers;
            assert_eq!(got, want, "{layer} {vocabulary}");
        }
    }
}

#[test]
fn tables_take_the_primes_from_the_base_on() {
    let settings = HashSettings {
        n: 3,
        heads: 2,
        base: 48,
        vocabulary: 237,
    };
    // 47 is below the base.
    assert_eq!(hash(&settings, (1, 0), 0).unwrap().sizes, [53, 59, 61, 67]);
    let at_base = HashSettings {
        base: 53,
        ..settings
    };
    assert_eq!(hash(&at_base, (1, 0), 0).unwrap().sizes, [53, 59, 61, 67]);
}

/// The hash of n-gram layer `layer`, the `at`th, of the fixture's settings.
fn hash_of(layer: u16, at: usize, count: u32, fill: u32) -> rheon_layers_embed::NGramHash {
    let settings = HashSettings {
        n: 3,
        heads: 2,
        base: 50,
        vocabulary: u64::from(count),
    };
    hash(&settings, (layer, at), fill).unwrap()
}

#[test]
fn each_layers_hash_is_the_authors() {
    let f = fixture("ngrams.safetensors");
    let (map, count) = token_map(&made_up()).unwrap();
    let fill = map[2];
    assert_eq!(i64::from(fill), ints(&f, "fill")[0]);
    let (multipliers, sizes, offsets) = (
        ints(&f, "multipliers"),
        ints(&f, "sizes"),
        ints(&f, "offsets"),
    );
    for (at, layer) in [1, 3].into_iter().enumerate() {
        let hash = hash_of(layer, at, count, fill);
        assert_eq!(
            hash.multipliers,
            unsigned(&multipliers[at * 3..(at + 1) * 3])
        );
        assert_eq!(hash.sizes, unsigned(&sizes[at * 4..(at + 1) * 4]));
        assert_eq!(hash.offsets, unsigned(&offsets[at * 4..(at + 1) * 4]));
    }
}

/// The part before layer 1 of the fixture, its tables in memory or the host's; or, if `second`, its weights with the hash of the
/// part before layer 3.
fn part(
    f: &Safetensors<Vec<u8>>,
    (from_host, second): (bool, bool),
) -> (
    NGramsParams,
    NGramsWeights<rheon_backend_cpu::Matrix, Backend, ScaledRows<HostRows, HostRows>>,
) {
    let b = Backend::new();
    let (map, count) = token_map(&made_up()).unwrap();
    let fill = map[2];
    let rows: usize = hash_of(1, 0, count, fill)
        .sizes
        .iter()
        .map(|&s| usize::try_from(s).unwrap())
        .sum();
    let plane = |name: &str, width| {
        HostRows::new(
            DType::U8,
            width,
            f.require_any(&format!("layers.1.engram.embed.{name}"))
                .unwrap()
                .bytes()
                .to_vec(),
        )
    };
    let scaled = ScaledRows::new(plane("weight", WIDTH), plane("scale", 1)).unwrap();
    let tables = if from_host {
        Tables::FromHost(scaled)
    } else {
        let ids: Vec<u64> = (0..rows as u64).collect();
        let mut bytes = vec![0; rows * WIDTH * 2];
        scaled.gather(&ids).unwrap().finish(&mut bytes).unwrap();
        // The second hash's ids reach past the first's tables: rows of zeros there, which only its ids are read with.
        let wanted: usize = second_rows(count, fill).max(rows);
        bytes.resize(wanted * WIDTH * 2, 0);
        let source = Decoded(TensorDesc::new(DType::BF16, [wanted, WIDTH]), bytes);
        let loader = Loader {
            backend: &b,
            format: &format(),
            source: &source,
        };
        Tables::InMemory(loader.matrix("tables", wanted, WIDTH).unwrap())
    };
    let loader = Loader {
        backend: &b,
        format: &format(),
        source: f,
    };
    let wkv = loader
        .product(
            "layers.1.engram.wkv",
            [(STREAMS + 1) * HIDDEN, 4 * WIDTH],
            false,
        )
        .unwrap();
    let weight = |name: &str| {
        f.require(&format!("layers.1.engram.{name}"))
            .unwrap()
            .to_f32s()
            .unwrap()
    };
    let gate: Vec<f32> = weight("q_weight")
        .iter()
        .zip(weight("k_weight"))
        .map(|(q, k)| q * k)
        .collect();
    let map: Vec<u8> = map.iter().flat_map(|m| m.to_le_bytes()).collect();
    let hash = if second {
        hash_of(3, 1, count, fill)
    } else {
        hash_of(1, 0, count, fill)
    };
    let params = NGramsParams {
        hash,
        dtype: DType::BF16,
        streams: STREAMS,
        hidden: HIDDEN,
        width: WIDTH,
        eps: 1e-20,
    };
    let weights = NGramsWeights {
        tables,
        map: Arc::new(Buffer::from_bytes(map)),
        wkv,
        gate: Buffer::from_f32s(&gate),
    };
    (params, weights)
}

/// The rows of the second hash's tables.
fn second_rows(count: u32, fill: u32) -> usize {
    let sizes = hash_of(3, 1, count, fill).sizes;
    sizes.iter().map(|&s| usize::try_from(s).unwrap()).sum()
}

/// One decoded tensor, `tables.weight`.
struct Decoded(TensorDesc, Vec<u8>);

impl TensorSource for Decoded {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        (name == "tables.weight").then(|| TensorView::new(self.0.clone(), &self.1).unwrap())
    }
}

type Part = NGrams<ScaledRows<HostRows, HostRows>>;

/// The fixture's tokens through the part as the authors ran it: the prompt, then a token at a time. Gives each step's ids and the
/// streams out. The part is [`part`]'s.
fn steps(of: (bool, bool)) -> (Vec<u32>, Vec<f32>) {
    let f = fixture("ngrams.safetensors");
    let b = Backend::new();
    let (params, weights) = part(&f, of);
    let from_host = of.0;
    let state = params.state();
    let tokens: Vec<u32> = ints(&f, "tokens")
        .iter()
        .map(|&t| u32::try_from(t).unwrap())
        .collect();
    let x = f.require("x").unwrap().to_f32s().unwrap();
    let prompt = prompt_of(&f);
    let mut kept = Recurrent::empty(&b, &state).unwrap();
    let (mut ids, mut out) = (Vec::new(), Vec::new());
    let mut start = 0;
    for end in std::iter::once(prompt).chain(prompt + 1..=tokens.len()) {
        let at = Place {
            start,
            rows: end - start,
        };
        let mut step = Recurrent::stage(&b, &state, &kept, at).unwrap();
        let token_bytes: Vec<u8> = tokens[start..end]
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        let token_buffer = Buffer::from_bytes(token_bytes);
        let queue = b.new_queue().unwrap();
        let mut batch = queue.batch();
        let read = <Part as TokenPart<Backend, BlockFloat, Recurrent>>::ids(
            &b,
            &mut batch,
            &params,
            &weights,
            &token_buffer,
            &mut [Held {
                params: &state,
                kept: &kept,
                step: Access::Write(&mut step),
                at,
            }],
        )
        .unwrap();
        queue.commit(batch).wait_host().unwrap();
        let read_ids: Vec<u32> = read
            .to_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect();
        ids.extend(&read_ids);
        let gathered = from_host.then(|| {
            let ids_bytes: Vec<u8> = read_ids.iter().flat_map(|i| i.to_le_bytes()).collect();
            let pending = <Part as TokenPart<Backend, BlockFloat, Recurrent>>::start(
                &params, &weights, &ids_bytes,
            )
            .unwrap();
            <Part as TokenPart<Backend, BlockFloat, Recurrent>>::finish(&b, &params, pending)
                .unwrap()
        });
        let streams: Vec<u8> = x[start * STREAMS * HIDDEN..end * STREAMS * HIDDEN]
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let streams = Buffer::from_bytes(streams);
        let mut done = b
            .alloc(&TensorDesc::new(DType::BF16, [at.rows, STREAMS * HIDDEN]))
            .unwrap();
        let queue = b.new_queue().unwrap();
        let mut batch = queue.batch();
        let mut held = [Held {
            params: &state,
            kept: &kept,
            step: Access::Write(&mut step),
            at,
        }];
        <Part as TokenPart<Backend, BlockFloat, Recurrent>>::encode::<NoTerm>(
            &b,
            &mut batch,
            &params,
            (&weights, &()),
            (&token_buffer, gathered.as_ref()),
            &streams,
            &mut held,
            &mut done,
        )
        .unwrap();
        queue.commit(batch).wait_host().unwrap();
        out.extend(bf16s(&done.to_bytes()));
        kept = Recurrent::kept(&b, &state, kept, step, at, at.rows);
        start = end;
    }
    (ids, out)
}

/// The rows of the fixture's prompt: those before the tokens it ran one at a time.
fn prompt_of(f: &Safetensors<Vec<u8>>) -> usize {
    let tokens = ints(f, "tokens");
    // The prompt ends before " CAFÉ" and the end token, which were run a token at a time: the last six of the made-up tokens.
    let after = made_up()
        .encode(" CAFÉ", rheon_tokens::Specials::Allowed)
        .unwrap()
        .len()
        + 1;
    tokens.len() - after
}

#[test]
fn each_rows_ids_are_the_authors_over_a_prompt_and_a_token_at_a_time() {
    let f = fixture("ngrams.safetensors");
    let want: Vec<i64> = ints(&f, "ids");
    // The fixture's ids are both layers' side by side, four each.
    let rows = ints(&f, "tokens").len();
    let per_row = want.len() / rows;
    for (at, second) in [(0, false), (1, true)] {
        let (ids, _) = steps((false, second));
        let want: Vec<u32> = (want.chunks(per_row))
            .flat_map(|row| {
                row[at * 4..(at + 1) * 4]
                    .iter()
                    .map(|&v| u32::try_from(v).unwrap())
            })
            .collect();
        assert_eq!(ids, want, "{at}");
    }
}

#[test]
fn the_parts_streams_are_the_authors_within_a_rounding() {
    let f = fixture("ngrams.safetensors");
    let want = bf16s(f.require("out").unwrap().bytes());
    for from_host in [false, true] {
        let (_, got) = steps((from_host, false));
        assert_eq!(got.len(), want.len());
        let mut differ = 0;
        for (g, w) in got.iter().zip(&want) {
            assert!(steps_apart(*g, *w) <= 1, "{g} instead of {w}");
            differ += usize::from(g.to_bits() != w.to_bits());
        }
        assert!(
            differ * 20 <= want.len(),
            "{differ} of {} differ",
            want.len()
        );
    }
    // In memory and from the host, the same bytes.
    let bits = |from_host| {
        steps((from_host, false))
            .1
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(false), bits(true));
}

/// A stream of zeros matches its key by a product of zero, whose gate is `sigmoid(+sqrt(floor))`, not a half.
#[test]
fn a_gate_of_a_product_of_zero_takes_its_sign() {
    let b = Backend::new();
    let params = KeyedParams {
        dtype: DType::F32,
        streams: 1,
        width: 4,
        eps: 1e-20,
        floor: 1e-6,
    };
    let value = [1.0, -2.0, 3.0, 0.5];
    let keyed: Vec<f32> = [0.25, 1.0, -0.5, 2.0].into_iter().chain(value).collect();
    let mut out = Buffer::from_f32s(&[0.0; 4]);
    let queue = b.new_queue().unwrap();
    let mut batch = queue.batch();
    let (weights, keyed, streams) = (
        Buffer::from_f32s(&[1.0; 4]),
        Buffer::from_f32s(&keyed),
        Buffer::from_f32s(&[0.0; 4]),
    );
    b.keyed_gate(&mut batch, &params, &weights, &keyed, &streams, &mut out)
        .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let gate = 1.0 / (1.0 + (-(1e-6_f32.sqrt())).exp());
    let got = out.to_f32s();
    for (got, v) in got.iter().zip(value) {
        assert!(
            (got - gate * v).abs() <= f32::EPSILON * v.abs() * 4.0,
            "{got} instead of {}",
            gate * v
        );
        assert_ne!(*got, 0.5 * v);
    }
}
