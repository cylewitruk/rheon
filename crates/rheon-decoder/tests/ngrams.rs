//! Qwen4's n-gram embeddings against their authors' public code: `fixtures/generate_ngrams.py` records that. And the part in pieces
//! against the whole.

use std::{convert::Infallible, path::Path};

use rheon_backend_cpu::{Backend, Buffer, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, DenseMatrix, Queue as _, ReadBack as _, Result,
    TableRows, TensorDesc, TensorSource as _, TensorView, WeightArithmetic, ir::Effect,
};
use rheon_decoder::{NGrams, NGramsParams, NGramsTerms, NGramsWeights, Tables, TokenPart};
use rheon_layers_base::{
    Embedding, KeptTensor, Linear, NoTerm, NormParams, Product, RmsNormOnce as _,
};
use rheon_layers_embed::{GateParams, NGramHash, NGramIds as _, StreamGate as _};
use rheon_layers_residual::Streams;
use rheon_states::{Access, Held, Place, Recurrent, State as _};
use rheon_testing::host::HostRows;
use rheon_weights_safetensors::Safetensors;

const STREAMS: usize = 4;
const HIDDEN: usize = 8;
const WIDTH: usize = 2;

/// A case of the fixture, in one type.
struct Case {
    file: Safetensors<Vec<u8>>,
    key: String,
    dtype: DType,
}

impl Case {
    fn new((name, dtype): (&str, DType)) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/reference_ngrams.safetensors");
        Self {
            file: Safetensors::read(&path).unwrap(),
            key: format!("ngrams.{name}"),
            dtype,
        }
    }

    fn view(&self, name: &str) -> TensorView<'_> {
        self.file.require(&format!("{}.{name}", self.key)).unwrap()
    }

    fn floats(&self, name: &str) -> Vec<f32> {
        self.view(name).to_f32s().unwrap()
    }

    fn f32s(&self, name: &str) -> Buffer {
        Buffer::from_f32s(&self.floats(name))
    }

    fn buffer(&self, name: &str) -> Buffer {
        Buffer::from_bytes(self.view(name).bytes().to_vec())
    }

    fn matrix(&self, name: &str) -> Matrix {
        let view = self.view(name);
        Linear::<Dense>::matrix(&Backend::new(), &DenseMatrix::new(view).unwrap().into()).unwrap()
    }

    /// Little-endian integers of `N` bytes.
    fn ints<const N: usize>(&self, name: &str) -> Vec<u64> {
        let words = self.view(name).bytes().as_chunks::<N>().0.to_vec();
        let wide = |w: [u8; N]| {
            let mut all = [0; 8];
            all[..N].copy_from_slice(&w);
            u64::from_le_bytes(all)
        };
        words.into_iter().map(wide).collect()
    }

    fn rows(&self) -> usize {
        self.ints::<4>("tokens").len()
    }

    fn hash(&self) -> NGramHash {
        NGramHash {
            n: 3,
            tables: 8,
            multipliers: self.ints::<8>("multipliers"),
            sizes: self.ints::<8>("sizes"),
            offsets: self.ints::<8>("offsets"),
            fill: 5,
            stop: Some(5),
        }
    }

    fn part(&self) -> (NGramsParams, NGramsWeights<Matrix, Backend>) {
        self.part_with(Tables::InMemory(self.matrix("tables")))
    }

    /// The fixture's tables as rows that the host gathers.
    fn host_rows(&self) -> HostRows {
        HostRows::new(self.dtype, WIDTH, self.view("tables").bytes().to_vec())
    }

    /// The part, with `tables`.
    fn part_with<R>(
        &self,
        tables: Tables<Matrix, R>,
    ) -> (NGramsParams, NGramsWeights<Matrix, Backend, R>) {
        let params = NGramsParams {
            hash: self.hash(),
            dtype: self.dtype,
            streams: STREAMS,
            hidden: HIDDEN,
            width: WIDTH,
            taps: 4,
            dilation: 3,
            eps: 1e-6,
        };
        let product = |name| Product {
            matrix: self.matrix(name),
            bias: None,
        };
        let weights = NGramsWeights {
            tables,
            key: product("key_proj.weight"),
            value: product("value_proj.weight"),
            key_norm: self.f32s("key_norm"),
            stream_norm: self.f32s("stream_norm"),
            conv_norm: self.f32s("conv_norm"),
            conv: self.f32s("conv"),
        };
        (params, weights)
    }

    /// Rows `rows` of `name`, each `width` values of the case's type.
    fn part_rows(&self, name: &str, rows: std::ops::Range<usize>, width: usize) -> Buffer {
        let row = width * self.dtype.size_bytes();
        Buffer::from_bytes(self.view(name).bytes()[rows.start * row..rows.end * row].to_vec())
    }
}

/// Streams of a type, a count and a width.
#[derive(Debug)]
struct Shape(DType, usize, usize);

impl Streams for Shape {
    fn dtype(&self) -> DType {
        self.0
    }

    fn hidden(&self) -> usize {
        self.2
    }

    fn count(&self) -> usize {
        self.1
    }
}

const TYPES: [(&str, DType); 2] = [("float32", DType::F32), ("bfloat16", DType::BF16)];

/// The streams after the part, for every row, run in steps that begin at `cuts`.
fn run(case: &Case, cuts: &[usize]) -> Result<Vec<f32>> {
    run_with::<Infallible>(case, cuts, Tables::InMemory(case.matrix("tables")))
}

/// The same, with `tables`: if their rows are the host's, it reads each step's ids back, gathers their rows and binds them.
fn run_with<R: TableRows>(
    case: &Case,
    cuts: &[usize],
    tables: Tables<Matrix, R>,
) -> Result<Vec<f32>> {
    type Part<R> = NGrams<R>;
    let (params, weights) = case.part_with(tables);
    let state = params.state()?;
    let shape = Shape(case.dtype, STREAMS, HIDDEN);
    <Part<R> as TokenPart<Backend, Dense, Recurrent>>::check(
        &params,
        &weights,
        &shape,
        &state,
        Effect::Writes,
    )?;
    let b = Backend::new();
    let rows = case.rows();
    let mut kept = Recurrent::empty(&b, &state)?;
    let mut all = Vec::new();
    let ends = cuts.iter().copied().chain([rows]);
    for (start, end) in [0].into_iter().chain(cuts.iter().copied()).zip(ends) {
        let at = Place {
            start,
            rows: end - start,
        };
        let mut step = Recurrent::stage(&b, &state, &kept, at)?;
        let queue = b.new_queue()?;
        let mut out = b.alloc(&TensorDesc::new(case.dtype, [at.rows, STREAMS * HIDDEN]))?;
        let mut held = [Held {
            params: &state,
            kept: &kept,
            step: Access::Write(&mut step),
            at,
        }];
        let tokens = Buffer::from_bytes(case.view("tokens").bytes()[start * 4..end * 4].to_vec());
        let streams = case.part_rows("streams", start..end, STREAMS * HIDDEN);
        let gathered = if weights.tables.in_memory().is_some() {
            None
        } else {
            let mut batch = queue.batch();
            let ids = <Part<R> as TokenPart<Backend, Dense, Recurrent>>::ids(
                &b, &mut batch, &params, &weights, &tokens, &mut held,
            )?;
            queue.commit(batch).wait_host()?;
            let ids = b.read_back(&ids)?;
            let pending =
                <Part<R> as TokenPart<Backend, Dense, Recurrent>>::start(&params, &weights, &ids)?;
            Some(<Part<R> as TokenPart<Backend, Dense, Recurrent>>::finish(
                &b, &params, pending,
            )?)
        };
        let mut batch = queue.batch();
        <Part<R> as TokenPart<Backend, Dense, Recurrent>>::encode::<NoTerm>(
            &b,
            &mut batch,
            &params,
            (&weights, &NGramsTerms::default()),
            (&tokens, gathered.as_ref()),
            &streams,
            &mut held,
            &mut out,
        )?;
        queue.commit(batch).wait_host()?;
        all.extend(read(case.dtype, &out));
        kept = Recurrent::kept(&b, &state, kept, step, at, at.rows);
    }
    Ok(all)
}

fn read(t: DType, buffer: &Buffer) -> Vec<f32> {
    let bytes = buffer.to_bytes();
    let view = TensorView::new(TensorDesc::new(t, [bytes.len() / t.size_bytes()]), &bytes).unwrap();
    view.to_f32s().unwrap()
}

/// The step between `v`, which is normal, and the next value of type `t` above it.
fn step_of(t: DType, v: f32) -> f32 {
    let mantissa = if t == DType::BF16 { 7 } else { 23 };
    let exponent = (v.to_bits() >> 23) & 0xff;
    f32::from_bits(exponent.saturating_sub(mantissa) << 23)
}

#[test]
fn ids_are_the_authors() {
    for t in TYPES {
        let case = Case::new(t);
        let rows = case.rows();
        let hash = case.hash();
        let b = Backend::new();
        let (kept, mut next) = (
            b.alloc(&hash.history()).unwrap(),
            b.alloc(&hash.history()).unwrap(),
        );
        let mut ids = b
            .alloc(&TensorDesc::new(DType::U32, [rows, hash.ids()]))
            .unwrap();
        let queue = b.new_queue().unwrap();
        let mut batch = queue.batch();
        let mut sequences = [KeptTensor {
            start: 0,
            rows,
            kept: &kept,
            slot: 0,
            next: &mut next,
            every_row: false,
        }];
        b.ngram_ids(
            &mut batch,
            &hash,
            &case.buffer("tokens"),
            &mut sequences,
            None,
            &mut ids,
        )
        .unwrap();
        queue.commit(batch).wait_host().unwrap();
        let ours: Vec<u32> = ids
            .to_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect();
        let theirs: Vec<u32> = case
            .ints::<4>("ids")
            .into_iter()
            .map(|id| u32::try_from(id).unwrap())
            .collect();
        assert_eq!(ours, theirs, "{t:?}");
    }
}

#[test]
fn the_part_is_the_authors() {
    for t in TYPES {
        let case = Case::new(t);
        let (ours, theirs) = (run(&case, &[]).unwrap(), case.floats("out"));
        for values in [&ours, &theirs] {
            assert_eq!(values.len(), case.rows() * STREAMS * HIDDEN, "{t:?}");
            assert!(values.iter().all(|v| v.is_finite()), "{t:?}");
        }
        // Steps of `T` at each row's largest value: their gate rounds to `T` after each step, ours once.
        let steps = if t.1 == DType::BF16 { 2.0 } else { 8.0 };
        let width = STREAMS * HIDDEN;
        for (row, (a, b)) in ours
            .chunks_exact(width)
            .zip(theirs.chunks_exact(width))
            .enumerate()
        {
            let step = step_of(t.1, b.iter().fold(0.0_f32, |m, v| m.max(v.abs())));
            let far = a
                .iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(far <= steps * step, "{t:?} {row}: {a:?} {b:?}");
        }
    }
}

#[test]
fn the_part_in_pieces_is_the_whole() {
    for t in TYPES {
        let case = Case::new(t);
        let whole = run(&case, &[]).unwrap();
        let each: Vec<usize> = (1..case.rows()).collect();
        // On and beside end tokens (at 6, 7 and 12), and within the convolution's reach.
        for cuts in [&[6, 7, 8][..], &[5, 12, 13], &[2, 11, 20], &each] {
            let pieces = run(&case, cuts).unwrap();
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&pieces), bits(&whole), "{t:?} {cuts:?}");
        }
    }
}

#[test]
fn rows_the_host_gathers_give_the_bytes_of_tables_in_memory() {
    for t in TYPES {
        let case = Case::new(t);
        let each: Vec<usize> = (1..case.rows()).collect();
        for cuts in [&[][..], &[6, 7, 8], &[2, 11, 20], &each] {
            let memory = run(&case, cuts).unwrap();
            let host = run_with(&case, cuts, Tables::FromHost(case.host_rows())).unwrap();
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&host), bits(&memory), "{t:?} {cuts:?}");
        }
    }
}

#[test]
fn the_gate_is_the_authors() {
    for t in TYPES {
        let case = Case::new(t);
        let (params, weights) = case.part();
        let (dt, rows, wide) = (t.1, case.rows(), STREAMS * HIDDEN);
        let b = Backend::new();
        let queue = b.new_queue().unwrap();
        let mut batch = queue.batch();
        let alloc = |rows, width| b.alloc(&TensorDesc::new(dt, [rows, width])).unwrap();
        let ids = case
            .ints::<4>("ids")
            .into_iter()
            .map(|id| u32::try_from(id).unwrap());
        let ids: Vec<u8> = ids.flat_map(u32::to_le_bytes).collect();
        let mut embedded = alloc(rows * params.hash.ids(), WIDTH);
        let ids = Buffer::from_bytes(ids);
        let tables = weights.tables.in_memory().expect("tables in memory");
        Embedding::<Dense>::embed_written(&b, &mut batch, dt, tables, &ids, &mut embedded).unwrap();
        let mut key = alloc(rows, wide);
        let stored = WeightArithmetic::Stored;
        weights
            .key
            .encode::<Dense>(&b, &mut batch, dt, stored, &embedded, &mut key)
            .unwrap();
        let norm = NormParams {
            dtype: dt,
            width: HIDDEN,
            eps: params.eps,
        };
        let (mut keys, mut streams) = (alloc(rows, wide), alloc(rows, wide));
        b.rms_norm_once(&mut batch, &norm, Some(&weights.key_norm), &key, &mut keys)
            .unwrap();
        let x = case.buffer("streams");
        b.rms_norm_once(
            &mut batch,
            &norm,
            Some(&weights.stream_norm),
            &x,
            &mut streams,
        )
        .unwrap();
        // The gate itself, of values of one.
        let gate = GateParams {
            dtype: dt,
            streams: STREAMS,
            hidden: HIDDEN,
        };
        let mut gated = alloc(rows, wide);
        let ones = ones(dt, rows * HIDDEN);
        b.stream_gate(&mut batch, &gate, &keys, &streams, &ones, &mut gated)
            .unwrap();
        queue.commit(batch).wait_host().unwrap();
        let ours = read(dt, &gated);
        let theirs = case.floats("gate");
        assert_eq!(ours.len(), theirs.len() * HIDDEN, "{t:?}");
        // Steps of `T` at each gate: theirs rounds to `T` after each step, ours once, and sums in another order.
        let steps = if dt == DType::BF16 { 2.0 } else { 8.0 };
        for (stream, b) in ours.as_chunks::<HIDDEN>().0.iter().zip(&theirs) {
            assert!(
                stream
                    .iter()
                    .all(|a| (a - b).abs() <= steps * step_of(dt, *b)),
                "{t:?}: {stream:?} {b}"
            );
        }
    }
}

/// `n` ones of type `t`.
fn ones(t: DType, n: usize) -> Buffer {
    let one = match t {
        // `1.0` in `bf16`.
        DType::BF16 => 0x3f80_u16.to_le_bytes().to_vec(),
        _ => 1.0_f32.to_le_bytes().to_vec(),
    };
    Buffer::from_bytes(one.repeat(n))
}

#[test]
fn a_part_of_other_streams_or_weights_is_refused() {
    let case = Case::new(TYPES[0]);
    let (params, weights) = case.part();
    let state = params.state().unwrap();
    let check = |shape: &Shape, weights: &NGramsWeights<Matrix, Backend>| {
        <NGrams as TokenPart<Backend, Dense, Recurrent>>::check(
            &params,
            weights,
            shape,
            &state,
            Effect::Writes,
        )
    };
    assert!(check(&Shape(DType::F32, STREAMS, HIDDEN), &weights).is_ok());
    // As many values a row, in other streams.
    assert!(check(&Shape(DType::F32, 2, 2 * HIDDEN), &weights).is_err());
    assert!(check(&Shape(DType::BF16, STREAMS, HIDDEN), &weights).is_err());
    // A norm's weight of one stream, which would be every stream's.
    let (_, mut one) = case.part();
    one.key_norm = Buffer::from_f32s(&[1.0; HIDDEN]);
    assert!(check(&Shape(DType::F32, STREAMS, HIDDEN), &one).is_err());
    // Rows from the host of another type, or width.
    let rows = |dtype, width| {
        let (_, weights) =
            case.part_with(Tables::FromHost(HostRows::new(dtype, width, vec![0; 64])));
        <NGrams<HostRows> as TokenPart<Backend, Dense, Recurrent>>::check(
            &params,
            &weights,
            &Shape(DType::F32, STREAMS, HIDDEN),
            &state,
            Effect::Writes,
        )
    };
    assert!(rows(DType::F32, WIDTH).is_ok());
    assert!(rows(DType::BF16, WIDTH).is_err());
    assert!(rows(DType::F32, WIDTH + 1).is_err());
}
