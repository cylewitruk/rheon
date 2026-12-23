//! Matrices whose scales and biases are a palette, against the same matrices quantized: fused products, byte for byte.

#![cfg(target_os = "macos")]

use std::{
    assert_matches,
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use rheon_backend_metal::{Backend, Buffer, Matrix};
use rheon_core::{
    Backend as _, Batch as _, CombineOrder, Completion as _, DType, Error, ExpertCatalog,
    ExpertKey, ExpertStore as _, HostMatrix as _, Picks, Priority, Queue as _, RecordArithmetic,
    RouteRow, Routing, Set, TensorDesc, TensorSource, TensorView,
    WeightArithmetic::{self, Fused, Rounded, Stored},
};
use rheon_experts::{OnDemand, Resident, SourceReader};
use rheon_layers::{
    base::{BiasedLinear, Embedding, Linear, Operation, Usage, reading},
    ffn::{SwigluArithmetic, SwigluParams},
    moe::{
        MoeBlock, MoeExperts, MoeRouted, MoeRouter as _, Normalize, Own, RouterParams,
        RouterWeights, Swiglu, pick_order, request,
    },
};
use rheon_quant_mlx::{
    Affine, AffineLayout, AffineParams, AffineTensors,
    palette::{self, Palette},
};
use rheon_testing::{
    device::output_over as run,
    values::{bytes, rows_view as view, same},
};

use experts::written;

mod experts;

type Experts = Set<Swiglu, Affine, Own>;

/// Tensors in memory.
#[derive(Default)]
struct Source(HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Source {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

/// Made-up numbers.
struct Numbers(u32);

impl Numbers {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 8
    }

    /// Up to `most` from zero.
    fn near(&mut self, most: f32) -> f32 {
        (f32::from(u16::try_from(self.next() & 0xffff).unwrap()) / 32_768.0 - 1.0) * most
    }
}

impl Source {
    /// A quantized matrix of made-up values, whose groups have at most `pairs` pairs of a scale and a bias.
    fn quantized(
        &mut self,
        name: &str,
        [rows, cols]: [usize; 2],
        (params, dtype): (AffineParams, DType),
        pairs: u32,
        seed: u32,
    ) {
        let mut numbers = Numbers(seed);
        let words = rows * cols * usize::from(params.bits()) / 32;
        let weight: Vec<u8> = (0..words)
            .flat_map(|_| (numbers.next() << 8 ^ numbers.next()).to_le_bytes())
            .collect();
        let groups = rows * cols / params.group_size();
        let picked: Vec<u32> = (0..groups).map(|_| numbers.next() % pairs).collect();
        let pair = |k: u32| {
            let k = f32::from(u16::try_from(k % 4096).unwrap());
            [0.004 + k * 0.000_02, -0.03 + k * 0.000_013]
        };
        let [scales, biases] = [0, 1].map(|at| {
            let values: Vec<f32> = picked.iter().map(|&k| pair(k)[at]).collect();
            bytes(dtype, &values)
        });
        let groups = TensorDesc::new(dtype, [rows, cols / params.group_size()]);
        let tensors = [
            (
                "weight",
                TensorDesc::new(DType::U32, [rows, words / rows]),
                weight,
            ),
            ("scales", groups.clone(), scales),
            ("biases", groups, biases),
        ];
        for (part, desc, bytes) in tensors {
            self.0.insert(format!("{name}.{part}"), (desc, bytes));
        }
    }

    /// Matrix `from` again as `to`, its scales and biases a palette of `width` bits, or of the fewest.
    fn paletted(&mut self, from: &str, to: &str, width: Option<u8>) {
        let part = |part: &str| self.tensor(&format!("{from}.{part}")).unwrap();
        let (weight, scales, biases) = (part("weight"), part("scales"), part("biases"));
        let dtype = scales.desc().dtype;
        let least = Palette::new(&scales, &biases, weight.bytes().len()).unwrap();
        let width = width.unwrap_or(least.width);
        let (table, indices) = spread(&least, scales.desc().numel(), width, weight.bytes().len());
        let weight = (weight.desc().clone(), weight.bytes().to_vec());
        let palette = (Palette::palette_desc(dtype, width), table);
        let indices = (TensorDesc::new(DType::U8, [indices.len()]), indices);
        for (part, tensor) in [
            ("weight", weight),
            ("palette", palette),
            ("indices", indices),
        ] {
            self.0.insert(format!("{to}.{part}"), tensor);
        }
    }

    /// Matrix `name`, quantized or paletted, as host tensors.
    fn matrix(&self, name: &str, params: AffineParams) -> AffineTensors<'_> {
        let affine = Affine {
            default: Some(params),
            overrides: BTreeMap::new(),
        };
        rheon_core::QuantFormat::matrix(&affine, self, name, None).unwrap()
    }
}

/// The palette `least` at `width` bits, as wide or wider: its entries spread over the wider palette, which is NaN elsewhere, so that
/// every bit of an index counts. And the indices of `groups` groups of a matrix whose weight takes `weight` bytes.
fn spread(least: &Palette, groups: usize, width: u8, weight: usize) -> (Vec<u8>, Vec<u8>) {
    if width == least.width {
        return (least.palette.clone(), least.indices.clone());
    }
    assert!(width > least.width);
    let entry = least.palette.len() >> least.width;
    let mask = (1_usize << width) - 1;
    let place = |at: usize| at.wrapping_mul(0x9E37_79B1) & mask;
    let mut table = vec![0xff; entry << width];
    for (at, pair) in least.palette.chunks(entry).enumerate() {
        table[place(at) * entry..][..entry].copy_from_slice(pair);
    }
    let read = |group: usize| {
        palette::index(
            &least.indices,
            group * usize::from(least.width),
            least.width,
        )
    };
    let mut indices = palette::pack((0..groups).map(|g| place(read(g))), groups, width).unwrap();
    indices.resize(
        palette::indices_len(groups, width, weight, table.len()).unwrap(),
        0,
    );
    (table, indices)
}

fn matrix(backend: &Backend, tensors: &AffineTensors<'_>) -> Matrix {
    Linear::<Affine>::matrix(backend, tensors).unwrap()
}

/// A forward product of the rows `x` of type `dtype`, with `arithmetic`.
fn forward(
    backend: &Backend,
    matrix: &Matrix,
    dtype: DType,
    arithmetic: WeightArithmetic,
    x: &[u8],
) -> rheon_core::Result<Vec<u8>> {
    let [outputs, inputs] = matrix.shape();
    let rows = x.len() / dtype.size_bytes() / inputs;
    let x = backend.upload(&view(dtype, rows, x))?;
    let mut out = backend.alloc(&TensorDesc::new(dtype, [rows, outputs]))?;
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    Linear::<Affine>::matmul(backend, &mut batch, dtype, arithmetic, matrix, &x, &mut out)?;
    queue.commit(batch).wait_host()?;
    Ok(out.to_bytes())
}

/// Every path of the fused products of rows, with indices of many widths that start anywhere in a byte.
#[test]
fn fused_rows_read_palettes_as_quantized_matrices() {
    let backend = Backend::new().unwrap();
    // Whether the tile is fast: 4 bits, inputs of 256s, outputs of 8s.
    for (bits, group, shape, dtype, widths) in [
        (4, 64, [24, 512], DType::BF16, &[Some(13), Some(25)][..]),
        (4, 32, [16, 768], DType::F32, &[][..]),
        (4, 64, [9, 256], DType::BF16, &[Some(11), Some(25)][..]),
        (8, 32, [40, 256], DType::BF16, &[][..]),
        (2, 64, [8, 256], DType::F32, &[][..]),
        (4, 64, [8, 64], DType::BF16, &[][..]),
        (3, 64, [24, 512], DType::BF16, &[Some(13)][..]),
        (5, 32, [9, 96], DType::F32, &[][..]),
        (6, 128, [8, 256], DType::BF16, &[Some(11)][..]),
    ] {
        let params = AffineParams::new(bits, group).unwrap();
        let mut source = Source::default();
        for (at, pairs) in [1, 5, 300].into_iter().enumerate() {
            let seed = u32::try_from(at + shape[0]).unwrap();
            source.quantized(&format!("q{pairs}"), shape, (params, dtype), pairs, seed);
            source.paletted(&format!("q{pairs}"), &format!("p{pairs}"), None);
        }
        for (at, width) in widths.iter().enumerate() {
            source.paletted("q300", &format!("w{at}"), *width);
        }
        let mut numbers = Numbers(91);
        let most = 9;
        let x: Vec<f32> = (0..most * shape[1]).map(|_| numbers.near(1.5)).collect();
        let x = bytes(dtype, &x);
        let width = shape[1] * dtype.size_bytes();
        let names = [("q1", "p1"), ("q5", "p5"), ("q300", "p300")];
        let wider = ["w0", "w1"]
            .into_iter()
            .take(widths.len())
            .map(|w| ("q300", w));
        for (plain, paletted) in names.into_iter().chain(wider) {
            let (want, got) = (
                source.matrix(plain, params),
                source.matrix(paletted, params),
            );
            let name = format!("{bits} bits, {shape:?}, {dtype:?}, {paletted}");
            assert_matches!(got, AffineTensors::Paletted { .. }, "{name}");
            let (want, got) = (matrix(&backend, &want), matrix(&backend, &got));
            for rows in [1, 3, 4, 5, 9] {
                let x = &x[..rows * width];
                let [want, got] =
                    [&want, &got].map(|m| forward(&backend, m, dtype, Fused, x).unwrap());
                same(&format!("{name}, {rows} rows"), &got, &want, dtype);
            }
        }
        // Rows of a matrix, whose first index may start in the middle of a byte.
        let (plain, paletted) = (source.matrix("q300", params), source.matrix("p300", params));
        for range in [1..shape[0], 3..shape[0] - 1, 0..1] {
            let name = format!("{bits} bits, {shape:?}, {dtype:?}, rows {range:?}");
            let want = matrix(&backend, &plain.rows(range.clone()).unwrap());
            let got = paletted.rows(range).unwrap();
            let AffineTensors::Paletted { offset, .. } = got else {
                panic!("{name}")
            };
            let got = matrix(&backend, &got);
            for rows in [1, 6] {
                let x = &x[..rows * width];
                let [want, got] =
                    [&want, &got].map(|m| forward(&backend, m, dtype, Fused, x).unwrap());
                same(
                    &format!("{name}, from bit {offset}, {rows} rows"),
                    &got,
                    &want,
                    dtype,
                );
            }
        }
    }
}

/// Every width of index, in both kinds of tile, read in place and decoded, with as many entries used as the width takes, up to those the
/// matrix has.
#[test]
fn fused_rows_read_palettes_of_every_width() {
    let backend = Backend::new().unwrap();
    let params = AffineParams::new(4, 64).unwrap();
    // Fast, and not: 192 groups and 36.
    for shape in [[24, 512], [9, 256]] {
        let mut source = Source::default();
        let mut bases = Vec::new();
        for (seed, pairs) in (1..).zip([1, 2, 5, 300]) {
            let name = format!("q{pairs}");
            source.quantized(&name, shape, (params, DType::BF16), pairs, seed);
            let least = source.matrix(&name, params);
            let AffineTensors::Quantized {
                weight,
                scales,
                biases,
                ..
            } = least
            else {
                unreachable!()
            };
            let width = Palette::new(&scales, &biases, weight.bytes().len())
                .unwrap()
                .width;
            bases.push((width, name));
        }
        let mut numbers = Numbers(23);
        let x: Vec<f32> = (0..5 * shape[1]).map(|_| numbers.near(1.5)).collect();
        let x = bytes(DType::BF16, &x);
        let row = shape[1] * 2;
        for width in 0..=palette::MAX_WIDTH {
            // The base with the most entries that fit.
            let (_, base) = bases
                .iter()
                .filter(|(least, _)| *least <= width)
                .max()
                .unwrap();
            source.paletted(base, "w", Some(width));
            let (plain, paletted) = (source.matrix(base, params), source.matrix("w", params));
            let name = format!("{shape:?}, {width} bits from {base}");
            let AffineTensors::Paletted { ref palette, .. } = paletted else {
                panic!("{name}")
            };
            assert_eq!(palette.desc().shape, [1 << width, 2], "{name}");
            let (want, got) = (matrix(&backend, &plain), matrix(&backend, &paletted));
            // Read in place, and decoded: staged whole, a column at a time, or not at all.
            for (rows, arithmetic) in [1, 4, 5]
                .into_iter()
                .flat_map(|r| [(r, Fused), (r, Stored)])
            {
                let x = &x[..rows * row];
                let [want, got] = [&want, &got]
                    .map(|m| forward(&backend, m, DType::BF16, arithmetic, x).unwrap());
                let name = format!("{name}, {rows} rows, {arithmetic:?}");
                same(&name, &got, &want, DType::BF16);
            }
            source.0.retain(|tensor, _| !tensor.starts_with("w."));
        }
    }
}

/// Host tensors whose palette or indices would let a kernel read outside them.
#[test]
fn paletted_host_tensors_that_do_not_fit_are_refused() {
    let backend = Backend::new().unwrap();
    let params = AffineParams::new(4, 64).unwrap();
    let mut source = Source::default();
    // 32 groups of 9 pairs at most: 4 bits each, 16 bytes, then 4 of padding.
    source.quantized("q", [8, 256], (params, DType::BF16), 9, 3);
    source.paletted("q", "p", Some(4));
    let get = |part: &str| source.0[&format!("p.{part}")].clone();
    let ((weight_desc, weight), (_, palette), (_, indices)) =
        (get("weight"), get("palette"), get("indices"));
    assert_eq!((palette.len(), indices.len()), (16 * 4, 20));
    let weight = TensorView::new(weight_desc, &weight).unwrap();
    let tensor = |dtype, shape: &[usize], bytes| {
        TensorView::new(TensorDesc::new(dtype, shape), bytes).unwrap()
    };
    let matrix = |palette: TensorView<'_>, indices: TensorView<'_>, offset| {
        let tensors = AffineTensors::Paletted {
            shape: [8, 256],
            weight: weight.clone(),
            palette,
            indices,
            offset,
            params,
        };
        Linear::<Affine>::matrix(&backend, &tensors)
    };
    let palette_of = |shape: &[usize], len: usize| tensor(DType::BF16, shape, &palette[..len]);
    let indices_of = |shape: &[usize], len: usize| tensor(DType::U8, shape, &indices[..len]);
    let fits = matrix(palette_of(&[16, 2], 64), indices_of(&[20], 20), 0);
    fits.unwrap();
    // The last index read from the byte it starts in, from any bit of the first.
    matrix(palette_of(&[16, 2], 64), indices_of(&[19], 19), 0).unwrap();
    matrix(palette_of(&[16, 2], 64), indices_of(&[20], 20), 11).unwrap();
    for (what, palette, indices, offset) in [
        (
            "a palette of three dimensions",
            palette_of(&[16, 2, 1], 64),
            indices_of(&[20], 20),
            0,
        ),
        (
            "an empty one",
            palette_of(&[16, 2, 0], 0),
            indices_of(&[20], 20),
            0,
        ),
        (
            "one of other than 2^width entries",
            palette_of(&[15, 2], 60),
            indices_of(&[20], 20),
            0,
        ),
        (
            "one of other than pairs",
            palette_of(&[8, 4], 64),
            indices_of(&[20], 20),
            0,
        ),
        (
            "indices of two dimensions",
            palette_of(&[16, 2], 64),
            indices_of(&[1, 20], 20),
            0,
        ),
        (
            "indices too short",
            palette_of(&[16, 2], 64),
            indices_of(&[18], 18),
            0,
        ),
        (
            "indices too short from their offset",
            palette_of(&[16, 2], 64),
            indices_of(&[20], 20),
            12,
        ),
    ] {
        let got = matrix(palette, indices, offset);
        assert_matches!(got, Err(Error::Mismatch(_)), "{what}");
    }
}

/// A product of the rows `x` of type `dtype` with `matrix`, recorded by `record` on a timed queue: its outputs, and the kernels it
/// launched.
fn product(
    backend: &Backend,
    (dtype, rows, outputs): (DType, usize, usize),
    record: impl FnOnce(&mut rheon_backend_metal::Batch, &mut Buffer) -> rheon_core::Result<()>,
) -> (Vec<u8>, Vec<&'static str>) {
    let queue = backend.new_timed_queue().unwrap();
    let mut out = backend
        .alloc(&TensorDesc::new(dtype, [rows, outputs]))
        .unwrap();
    let mut batch = queue.batch();
    let id = batch.id();
    record(&mut batch, &mut out).unwrap();
    queue.commit(batch).wait_host().unwrap();
    let ran = queue.take_times(id);
    let launches = ran.into_iter().flat_map(|ran| ran.launches).collect();
    (out.to_bytes(), launches)
}

/// A matrix's parameters, shape and activations' type, its tensors, and rows of inputs for products with it.
type Case = (AffineParams, [usize; 2], DType, Source, Vec<u8>);

/// A matrix of each kind of tile, quantized as `q` and paletted as `p` and, 13 bits wide, `w`.
fn cases() -> Vec<Case> {
    [
        // Fast, and rounded products split.
        (4, 64, [24, 512], DType::BF16),
        // A partial tile.
        (4, 64, [9, 256], DType::BF16),
        // `qmv_quad`, which reads scales past the rows.
        (4, 64, [40, 64], DType::BF16),
        (8, 32, [65, 128], DType::BF16),
        (4, 32, [16, 768], DType::F32),
        (2, 64, [8, 256], DType::F32),
        // Widths whose values cross bytes: fast, and not.
        (3, 64, [24, 512], DType::BF16),
        (5, 32, [9, 160], DType::BF16),
        (6, 64, [8, 256], DType::F32),
    ]
    .into_iter()
    .map(|(bits, group, shape, dtype)| {
        let params = AffineParams::new(bits, group).unwrap();
        let mut source = Source::default();
        source.quantized("q", shape, (params, dtype), 300, 7);
        source.paletted("q", "p", None);
        source.paletted("q", "w", Some(13));
        let mut numbers = Numbers(41);
        let x: Vec<f32> = (0..40 * shape[0].max(shape[1]))
            .map(|_| numbers.near(1.5))
            .collect();
        (params, shape, dtype, source, bytes(dtype, &x))
    })
    .collect()
}

/// Each product of a paletted matrix from host tensors, against the same matrix plain: forward, transposed and biased with each kind of
/// weights, `f32` and `bf16` where they're read, one row and several, partial tiles, rounded products whole and split, and kernels that
/// read past the rows. Fused forward products read the palette; all others decode it first.
#[test]
fn every_product_of_a_paletted_matrix_is_the_plain_ones() {
    let backend = Backend::new().unwrap();
    for (params, shape @ [outputs, inputs], dtype, source, x) in cases() {
        let mut numbers = Numbers(43);
        let bias: Vec<f32> = (0..outputs).map(|_| numbers.near(0.5)).collect();
        let bias = backend
            .upload(&view(DType::F32, 1, &bytes(DType::F32, &bias)))
            .unwrap();
        let arithmetics: &[WeightArithmetic] = if dtype == DType::BF16 {
            &[Stored, Rounded, Fused]
        } else {
            &[Stored, Fused]
        };
        let plain = matrix(&backend, &source.matrix("q", params));
        for paletted in ["p", "w"] {
            let tensors = source.matrix(paletted, params);
            assert_matches!(tensors, AffineTensors::Paletted { .. });
            let got = matrix(&backend, &tensors);
            for (rows, &arithmetic) in [1, 3, 4, 9, 40]
                .into_iter()
                .flat_map(|rows| arithmetics.iter().map(move |a| (rows, a)))
            {
                let name = format!(
                    "{params:?}, {shape:?}, {dtype:?}, {paletted}, {rows} rows, {arithmetic:?}"
                );
                let run = |matrix: &Matrix, transposed: bool, biased: bool| {
                    let (width, outs) = if transposed {
                        (outputs, inputs)
                    } else {
                        (inputs, outputs)
                    };
                    let x = &x[..rows * width * dtype.size_bytes()];
                    let x = backend.upload(&view(dtype, rows, x)).unwrap();
                    product(&backend, (dtype, rows, outs), |batch, out| {
                        match (transposed, biased) {
                            (false, false) => Linear::<Affine>::matmul(
                                &backend, batch, dtype, arithmetic, matrix, &x, out,
                            ),
                            (true, _) => Linear::<Affine>::matmul_transposed(
                                &backend, batch, dtype, arithmetic, matrix, &x, out,
                            ),
                            (false, true) => BiasedLinear::<Affine>::matmul_biased(
                                &backend, batch, dtype, arithmetic, matrix, &bias, &x, out,
                            ),
                        }
                    })
                };
                for (transposed, biased) in [(false, false), (true, false), (false, true)] {
                    let (want, plain_launches) = run(&plain, transposed, biased);
                    let (got, launches) = run(&got, transposed, biased);
                    let name = format!("{name}, transposed {transposed}, biased {biased}");
                    same(&name, &got, &want, dtype);
                    // Read in place by fused products of rows, else decoded first and then as plain.
                    if arithmetic == Fused && !transposed && !biased {
                        assert_eq!(launches, plain_launches, "{name}");
                        assert!(
                            launches.iter().all(|l| l.starts_with("fused_rows")),
                            "{name}"
                        );
                    } else {
                        assert!(launches[0].starts_with("decode_palette"), "{name}");
                        assert_eq!(launches[1..], plain_launches, "{name}");
                    }
                }
            }
        }
    }
}

/// Rows of a paletted matrix, whose first index starts mid-byte, decoded first, and embeddings of its rows, which read the palette, against
/// the plain matrix's.
#[test]
fn rows_and_embeddings_of_a_paletted_matrix_are_the_plain_ones() {
    let backend = Backend::new().unwrap();
    for (params, shape @ [outputs, inputs], dtype, source, x) in cases() {
        let plain = source.matrix("q", params);
        for paletted in ["p", "w"] {
            let tensors = source.matrix(paletted, params);
            for range in [1..outputs, 3..outputs - 1] {
                let plain = matrix(&backend, &plain.rows(range.clone()).unwrap());
                let got = matrix(&backend, &tensors.rows(range.clone()).unwrap());
                let x = backend
                    .upload(&view(dtype, 3, &x[..3 * inputs * dtype.size_bytes()]))
                    .unwrap();
                let [(want, _), (got, launches)] = [&plain, &got].map(|m| {
                    product(&backend, (dtype, 3, range.len()), |batch, out| {
                        Linear::<Affine>::matmul(&backend, batch, dtype, Stored, m, &x, out)
                    })
                });
                let name = format!("{shape:?}, {paletted}, rows {range:?}");
                same(&name, &got, &want, dtype);
                assert!(launches[0].starts_with("decode_palette"), "{name}");
            }
            // The first, the last and a middle row.
            let tokens = [0_u32, u32::try_from(outputs - 1).unwrap(), 5];
            let tokens: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
            let tokens = backend.upload(&view(DType::U32, 3, &tokens)).unwrap();
            let [plain, got] = [&plain, &tensors].map(|tensors| matrix(&backend, tensors));
            for out in [DType::F32, DType::BF16] {
                let [(want, _), (got, launches)] = [&plain, &got].map(|m| {
                    product(&backend, (out, 3, inputs), |batch, buffer| {
                        Embedding::<Affine>::embed(&backend, batch, out, m, &tokens, buffer)
                    })
                });
                let name = format!("{shape:?}, {paletted}, embedded as {out:?}");
                same(&name, &got, &want, out);
                assert_eq!(launches, ["embed_affine"], "{name}");
            }
        }
    }
}

/// Experts of made-up weights, each stored as a plain matrix, or with a palette of some width: in a catalog of them all as they
/// are stored, and in one of them all plain.
struct Fixture {
    params: SwigluParams,
    source: Arc<Source>,
    plain: Arc<ExpertCatalog<Experts>>,
    stored: Arc<ExpertCatalog<Experts>>,
}

/// How each expert is stored: plain, or paletted with indices of a width, or of the fewest bits.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Plain,
    Paletted(Option<u8>),
    /// Paletted, its down matrix with indices of a width, the others of the fewest bits.
    Wide(u8),
    /// Paletted with indices of the fewest bits, its scales of a type rather than the activations'.
    Scaled(DType),
}

use Kind::{Paletted, Plain, Scaled, Wide};

impl Fixture {
    /// Experts of `kinds`, whose matrices have at most `pairs` of a scale and a bias each.
    fn new(params: SwigluParams, affine: AffineParams, kinds: &[(Kind, u32)]) -> Self {
        let mut source = Source::default();
        let (hidden, inner) = (params.hidden, params.intermediate);
        let matrices = [
            ("gate", [inner, hidden]),
            ("up", [inner, hidden]),
            ("down", [hidden, inner]),
        ];
        for (expert, &(kind, pairs)) in kinds.iter().enumerate() {
            for (at, (part, shape)) in matrices.into_iter().enumerate() {
                let plain = format!("e{expert}.{part}");
                let seed = u32::try_from(expert * 3 + at).unwrap();
                let scales = match kind {
                    Scaled(scales) => scales,
                    _ => params.dtype,
                };
                source.quantized(&plain, shape, (affine, scales), pairs, seed);
                let width = match kind {
                    Plain => continue,
                    Paletted(width) => width,
                    Wide(width) => (part == "down").then_some(width),
                    Scaled(_) => None,
                };
                source.paletted(&plain, &format!("p{expert}.{part}"), width);
            }
        }
        let names = |stored: bool| -> Vec<Vec<String>> {
            let name = |expert: usize, kind| match (kind, stored) {
                (Paletted(_) | Wide(_) | Scaled(_), true) => format!("p{expert}"),
                _ => format!("e{expert}"),
            };
            (kinds.iter().enumerate())
                .map(|(expert, &(kind, _))| {
                    matrices
                        .map(|(part, _)| format!("{}.{part}", name(expert, kind)))
                        .into()
                })
                .collect()
        };
        let format = Affine {
            default: Some(affine),
            overrides: BTreeMap::new(),
        };
        let catalog = |stored| {
            let mut catalog = ExpertCatalog::<Experts>::default();
            catalog
                .add(&format, &source, 0, params, &names(stored))
                .unwrap();
            Arc::new(catalog)
        };
        let (plain, stored) = (catalog(false), catalog(true));
        Self {
            params,
            source: Arc::new(source),
            plain,
            stored,
        }
    }

    /// A slot for each expert.
    fn slots(&self) -> u32 {
        u32::try_from(self.plain.layer(0).unwrap().count()).unwrap()
    }

    fn reader(&self, catalog: &Arc<ExpertCatalog<Experts>>) -> SourceReader<Experts, Arc<Source>> {
        SourceReader::new(Arc::clone(catalog), Arc::clone(&self.source))
    }

    /// `rows` rows of made-up inputs.
    fn inputs(&self, rows: usize) -> Vec<u8> {
        let mut numbers = Numbers(5);
        let values: Vec<f32> = (0..rows * self.params.hidden)
            .map(|_| numbers.near(1.2))
            .collect();
        bytes(self.params.dtype, &values)
    }

    /// The outputs of every pick of `route`, by row and then place, with experts as `catalog` has them, run picked.
    fn picked(
        &self,
        backend: &Backend,
        catalog: &Arc<ExpertCatalog<Experts>>,
        arithmetic: WeightArithmetic,
        route: &Routing,
    ) -> rheon_core::Result<Vec<u8>> {
        let store = OnDemand::new(
            Arc::new(backend.clone()),
            self.slots(),
            self.reader(catalog),
        )?;
        let rows = route.rows.len();
        let x = backend.upload(&view(self.params.dtype, rows, &self.inputs(rows)))?;
        let experts = request(&store, 0, &Picks::all(route), Priority::Demand)?;
        let order = pick_order(&experts);
        let params = &self.params;
        let queue = backend.new_queue()?;
        let mut out = backend.alloc(&params.rows(order.len()))?;
        let mut batch = queue.batch();
        MoeExperts::<Swiglu, Affine>::moe_experts(
            backend,
            &mut batch,
            params,
            catalog.layer(0)?,
            &RecordArithmetic::from([arithmetic; 3]),
            &x,
            experts,
            &mut out,
        )?;
        queue.commit(batch).wait_host()?;
        let width = params.hidden * params.dtype.size_bytes();
        let got = out.to_bytes();
        let mut rows: Vec<_> = order.iter().zip(got.chunks(width)).collect();
        rows.sort_by_key(|(pick, _)| **pick);
        Ok(rows.into_iter().flat_map(|(_, row)| row.to_vec()).collect())
    }

    /// A list of the experts of `ids` as `catalog` has them, which are loaded.
    fn list(
        &self,
        backend: &Backend,
        catalog: &Arc<ExpertCatalog<Experts>>,
        ids: &[u16],
    ) -> (Resident<Backend>, Arc<List>) {
        let keys = ids.iter().map(|&expert| ExpertKey { layer: 0, expert });
        let store = Resident::load(backend, &self.reader(catalog), keys).unwrap();
        let layer = catalog.layer(0).unwrap();
        let list = MoeRouted::<Swiglu, Affine>::list(
            backend,
            &self.params,
            layer,
            layer.count(),
            store.stay(0).unwrap(),
            None,
        );
        (store, Arc::new(list.unwrap()))
    }

    fn router(&self, top: usize, order: CombineOrder) -> RouterParams {
        RouterParams {
            dtype: self.params.dtype,
            hidden: self.params.hidden,
            experts: self.plain.layer(0).unwrap().count(),
            top,
            normalize: Normalize::Several,
            scale: 1.0,
            order,
        }
    }

    /// The combined outputs of `route`, whose picks the GPU finds in `list`.
    fn routed(
        &self,
        backend: &Backend,
        list: &Arc<List>,
        arithmetic: WeightArithmetic,
        (route, order): (&Routing, CombineOrder),
    ) -> rheon_core::Result<Vec<u8>> {
        let rows = route.rows.len();
        let router = self.router(route.rows[0].ids.len(), order);
        let picks = written(backend, route);
        let x = backend.upload(&view(self.params.dtype, rows, &self.inputs(rows)))?;
        let queue = backend.new_queue()?;
        let mut out = backend.alloc(&self.params.rows(rows))?;
        let mut batch = queue.batch();
        MoeRouted::<Swiglu, Affine>::moe_routed(
            backend,
            &mut batch,
            &self.params,
            list,
            &RecordArithmetic::from([arithmetic; 3]),
            &router,
            &picks,
            &x,
            &mut out,
        )?;
        queue.commit(batch).wait_host()?;
        Ok(out.to_bytes())
    }

    /// The same with the experts of `catalog`, read from the host, which has `route`.
    fn on_host(
        &self,
        backend: &Backend,
        catalog: &Arc<ExpertCatalog<Experts>>,
        route: &Routing,
    ) -> Vec<u8> {
        let rows = route.rows.len();
        let store = OnDemand::new(
            Arc::new(backend.clone()),
            self.slots(),
            self.reader(catalog),
        );
        let store = store.unwrap();
        let x = backend
            .upload(&view(self.params.dtype, rows, &self.inputs(rows)))
            .unwrap();
        run(backend, &self.params.rows(rows), 0xee, |batch, out| {
            let experts = request(&store, 0, &Picks::all(route), Priority::Demand)?;
            MoeBlock::<Swiglu, Affine>::moe_block(
                backend,
                batch,
                &self.params,
                catalog.layer(0)?,
                &RecordArithmetic::from([Fused; 3]),
                &x,
                route,
                experts,
                out,
            )
        })
    }
}

type List = <Backend as MoeRouted<Swiglu, Affine>>::List;

/// A route of one pick per row, of experts `ids`.
fn one_each(ids: &[u16]) -> Routing {
    let row = |&id: &u16| RouteRow {
        ids: vec![id],
        weights: vec![1.0],
    };
    Routing {
        rows: ids.iter().map(row).collect(),
        ..Routing::default()
    }
}

/// Rows of three picks of `experts`, some of an expert twice, the lowest seldom.
fn three_each(rows: usize, experts: usize, order: CombineOrder) -> Routing {
    let row = |at: usize| {
        let ids =
            [at * 7 + 3, at * 5 + 1, at / 3 + 2].map(|id| u16::try_from(id % experts).unwrap());
        let weights = [3, 5, 7].map(|by| f32::from(u16::try_from((at * by + 1) % 11).unwrap()));
        RouteRow {
            ids: ids.into(),
            weights: weights.map(|w| (w - 4.0) / 3.0).into(),
        }
    };
    Routing {
        rows: (0..rows).map(row).collect(),
        order,
    }
}

fn swiglu(dtype: DType, hidden: usize, intermediate: usize) -> SwigluParams {
    SwigluParams {
        dtype,
        hidden,
        intermediate,
        clamp: Some(3.0),
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    }
}

/// The two kinds of tile: fast, with 4 bits, inputs of 256s and outputs of 8s; and not, also at a width whose values cross bytes.
fn shapes() -> [(SwigluParams, AffineParams); 3] {
    [
        (
            swiglu(DType::BF16, 256, 256),
            AffineParams::new(4, 64).unwrap(),
        ),
        (
            swiglu(DType::BF16, 64, 96),
            AffineParams::new(8, 32).unwrap(),
        ),
        (
            swiglu(DType::BF16, 64, 96),
            AffineParams::new(6, 32).unwrap(),
        ),
    ]
}

/// Plain experts and paletted ones of several widths, side by side, so that one launch has both, and widths differ in one.
const KINDS: [(Kind, u32); 6] = [
    (Plain, 300),
    (Paletted(None), 300),
    (Paletted(None), 1),
    (Paletted(Some(17)), 40),
    (Plain, 1),
    (Paletted(None), 5),
];

/// Picks of an expert in one launch: as many as each takes, in groups of four rows and alone; with each kind of weights, the stored
/// and rounded ones decoded first.
#[test]
fn picked_experts_of_either_kind_and_any_width_are_as_quantized_ones() {
    let backend = Backend::new().unwrap();
    let counts = [1, 4, 5, 9, 2, 6];
    let ids: Vec<u16> = (0..)
        .zip(counts)
        .flat_map(|(id, count)| [id].repeat(count))
        .collect();
    let mut shuffled = ids.clone();
    shuffled.rotate_left(7);
    shuffled.swap(2, 20);
    for (params, affine) in shapes() {
        let fixture = Fixture::new(params, affine, &KINDS);
        // One row, two rows of one expert, and many rows of experts named again and again.
        for ids in [&ids, &shuffled, &vec![3], &vec![5, 5]] {
            let route = one_each(ids);
            for arithmetic in [Fused, Stored, Rounded] {
                let want = fixture
                    .picked(&backend, &fixture.plain, arithmetic, &route)
                    .unwrap();
                let got = fixture
                    .picked(&backend, &fixture.stored, arithmetic, &route)
                    .unwrap();
                let name = format!("{params:?}, {ids:?}, {arithmetic:?}");
                same(&name, &got, &want, params.dtype);
            }
        }
    }
}

/// A route on the GPU, `order_route` included, with experts of tables of either kind; an expert of id 0 seldom.
#[test]
fn routed_experts_of_either_kind_are_as_quantized_ones() {
    let backend = Backend::new().unwrap();
    for (params, affine) in shapes() {
        let all_paletted = KINDS.map(|(kind, pairs)| {
            (
                if let Plain = kind {
                    Paletted(None)
                } else {
                    kind
                },
                pairs,
            )
        });
        let fixture = Fixture::new(params, affine, &all_paletted);
        let ids: Vec<u16> = (0..6).collect();
        let (_plain_store, plain) = fixture.list(&backend, &fixture.plain, &ids);
        let (_stored_store, paletted) = fixture.list(&backend, &fixture.stored, &ids);
        let fused = RecordArithmetic::from([Fused; 3]);
        assert!(MoeRouted::<Swiglu, Affine>::takes(
            &backend, &paletted, &fused
        ));
        for rows in [1, 5, 13] {
            for order in [CombineOrder::ExpertId, CombineOrder::Pick] {
                let route = three_each(rows, ids.len(), order);
                let want = fixture
                    .routed(&backend, &plain, Fused, (&route, order))
                    .unwrap();
                let got = fixture
                    .routed(&backend, &paletted, Fused, (&route, order))
                    .unwrap();
                same(
                    &format!("{params:?}, {rows} rows, {order:?}"),
                    &got,
                    &want,
                    params.dtype,
                );
                assert_eq!(want, fixture.on_host(&backend, &fixture.plain, &route));
            }
        }
        // Stored weights, decoded first for the experts picked; rounded ones aren't taken, as for plain experts.
        let stored = RecordArithmetic::from([Stored; 3]);
        assert!(MoeRouted::<Swiglu, Affine>::takes(
            &backend, &paletted, &stored
        ));
        for rows in [1, 2, 13] {
            let route = three_each(rows, ids.len(), CombineOrder::ExpertId);
            let order = (&route, CombineOrder::ExpertId);
            let want = fixture.routed(&backend, &plain, Stored, order).unwrap();
            let got = fixture.routed(&backend, &paletted, Stored, order).unwrap();
            same(
                &format!("{params:?}, {rows} rows, stored"),
                &got,
                &want,
                params.dtype,
            );
        }
        let rounded = RecordArithmetic::from([Rounded; 3]);
        for list in [&plain, &paletted] {
            assert!(!MoeRouted::<Swiglu, Affine>::takes(
                &backend, list, &rounded
            ));
            let route = three_each(3, ids.len(), CombineOrder::Pick);
            let got = fixture.routed(&backend, list, Rounded, (&route, CombineOrder::Pick));
            assert_matches!(got, Err(Error::Unsupported(_)));
        }
    }
}

/// Experts are checked as the experts a call serves are stored: picks of one that is read run beside one that isn't, and picks of that
/// one fail.
#[test]
fn only_the_experts_picked_are_checked() {
    let backend = Backend::new().unwrap();
    let (params, affine) = shapes()[1];
    let kinds = [(Paletted(None), 5), (Scaled(DType::F32), 5), (Plain, 5)];
    let fixture = Fixture::new(params, affine, &kinds);
    for arithmetic in [Stored, Rounded] {
        let picked = |catalog, ids: &[u16]| {
            let route = one_each(ids);
            fixture.picked(&backend, catalog, arithmetic, &route)
        };
        // Picks of plain experts with these weights, if this GPU reads them.
        let scales = params.dtype;
        let plain = AffineLayout::Quantized {
            params: affine,
            scales,
        };
        let usage = Usage::new(Operation::Gathered, params.dtype, arithmetic);
        if reading(&backend, usage, &plain).is_ok() {
            let want = picked(&fixture.plain, &[0, 2, 0]).unwrap();
            let got = picked(&fixture.stored, &[0, 2, 0]).unwrap();
            same(&format!("{arithmetic:?}"), &got, &want, params.dtype);
        } else {
            let got = picked(&fixture.stored, &[0, 2, 0]);
            assert_matches!(got, Err(Error::Unsupported(_)), "{arithmetic:?}");
        }
        for ids in [&[1][..], &[0, 1, 2]] {
            let got = picked(&fixture.stored, ids);
            assert_matches!(got, Err(Error::Unsupported(_)), "{arithmetic:?}, {ids:?}");
        }
    }
}

/// A layer whose experts are of both kinds: the GPU routes, and the host reads the picks and runs them.
#[test]
fn a_layer_of_both_kinds_runs_its_picks_from_the_host() {
    let backend = Backend::new().unwrap();
    for (params, affine) in shapes() {
        let fixture = Fixture::new(params, affine, &KINDS);
        let (_store, list) = fixture.list(&backend, &fixture.stored, &[0, 1, 2, 3, 4, 5]);
        let fused = RecordArithmetic::from([Fused; 3]);
        assert!(!MoeRouted::<Swiglu, Affine>::takes(&backend, &list, &fused));
        let route = three_each(1, 6, CombineOrder::Pick);
        let got = fixture.routed(&backend, &list, Fused, (&route, CombineOrder::Pick));
        assert_matches!(got, Err(Error::Unsupported(_)));
        // Picks that the GPU makes.
        let rows = 11;
        let router = fixture.router(3, CombineOrder::ExpertId);
        let mut numbers = Numbers(17);
        let matrix: Vec<f32> = (0..6 * params.hidden).map(|_| numbers.near(1.0)).collect();
        let weights = RouterWeights {
            matrix: backend
                .upload(&view(DType::F32, 6, &bytes(DType::F32, &matrix)))
                .unwrap(),
            bias: backend.upload(&view(DType::F32, 1, &[0; 24])).unwrap(),
        };
        let x = backend
            .upload(&view(params.dtype, rows, &fixture.inputs(rows)))
            .unwrap();
        let picks = run(&backend, &router.route(rows), 0, |batch, out| {
            backend.route(batch, &router, &weights, &x, out)
        });
        let picks = backend
            .upload(&TensorView::new(router.route(rows), &picks).unwrap())
            .unwrap();
        let route = backend.read_route(&router, &picks).unwrap();
        let mut seen: Vec<_> = route.rows.iter().flat_map(|row| row.ids.clone()).collect();
        seen.sort_unstable();
        seen.dedup();
        assert!(seen.len() > 3, "{seen:?}");
        let want = fixture.on_host(&backend, &fixture.plain, &route);
        let got = fixture.on_host(&backend, &fixture.stored, &route);
        same(&format!("{params:?}"), &got, &want, params.dtype);
    }
}

/// A pick of an expert that isn't listed fails its batch, as with plain tables, and what comes after works: read in place, and decoded.
#[test]
fn picks_of_paletted_experts_that_are_not_listed_fail_their_batch() {
    for arithmetic in [Fused, Stored] {
        unlisted_picks_fail(arithmetic);
    }
}

fn unlisted_picks_fail(arithmetic: WeightArithmetic) {
    let backend = Backend::new().unwrap();
    let (params, affine) = shapes()[1];
    let fixture = Fixture::new(params, affine, &[(Paletted(None), 300); 4]);
    let (_store, list) = fixture.list(&backend, &fixture.stored, &[0, 1, 3]);
    let queue = backend.new_queue().unwrap();
    let x = backend
        .upload(&view(params.dtype, 3, &fixture.inputs(3)))
        .unwrap();
    let commit = |ids: [[u16; 2]; 3]| {
        let route = Routing {
            rows: ids
                .iter()
                .map(|ids| RouteRow {
                    ids: ids.to_vec(),
                    weights: vec![1.0, 0.5],
                })
                .collect(),
            ..Routing::default()
        };
        let picks = written(&backend, &route);
        let mut out = backend.alloc(&params.rows(3)).unwrap();
        let mut batch = queue.batch();
        let router = fixture.router(2, CombineOrder::ExpertId);
        MoeRouted::<Swiglu, Affine>::moe_routed(
            &backend,
            &mut batch,
            &params,
            &list,
            &RecordArithmetic::from([arithmetic; 3]),
            &router,
            &picks,
            &x,
            &mut out,
        )
        .unwrap();
        (queue.commit(batch), out)
    };
    let good = [[0, 1], [3, 3], [1, 0]];
    let (done, want) = commit(good);
    done.wait_host().unwrap();
    for at in 0..3 {
        let mut ids = good;
        ids[at][at % 2] = 2;
        let (failed, _out) = commit(ids);
        let (done, out) = commit(good);
        assert_matches!(
            failed.wait_host(),
            Err(Error::Upstream(_)),
            "{arithmetic:?}"
        );
        done.wait_host().unwrap();
        assert_eq!(out.to_bytes(), want.to_bytes(), "{arithmetic:?}");
    }
}

/// Experts with indices of 25 bits (a down matrix) and of 21 (every matrix), picked and through a route on the GPU.
#[test]
fn wide_experts_are_picked_and_routed_as_quantized_ones() {
    let backend = Backend::new().unwrap();
    let kinds = [
        (Paletted(None), 300),
        (Wide(palette::MAX_WIDTH), 300),
        (Paletted(None), 5),
        (Paletted(Some(21)), 40),
    ];
    let counts = [2, 5, 1, 4];
    let ids: Vec<u16> = (0..)
        .zip(counts)
        .flat_map(|(id, count)| [id].repeat(count))
        .collect();
    for (params, affine) in shapes() {
        let fixture = Fixture::new(params, affine, &kinds);
        let widths = [1, 3].map(|expert| {
            let layout = fixture
                .stored
                .layout(ExpertKey { layer: 0, expert })
                .unwrap();
            layout
                .matrices()
                .iter()
                .map(|m| m.layout)
                .collect::<Vec<_>>()
        });
        assert_matches!(widths[0][2], AffineLayout::Paletted { width: 25, .. });
        for layout in &widths[1] {
            assert_matches!(layout, AffineLayout::Paletted { width: 21, .. });
        }
        let route = one_each(&ids);
        let want = fixture.picked(&backend, &fixture.plain, Fused, &route);
        let got = fixture.picked(&backend, &fixture.stored, Fused, &route);
        same(
            &format!("{params:?}, picked"),
            &got.unwrap(),
            &want.unwrap(),
            params.dtype,
        );
        let all = [0, 1, 2, 3];
        let (_plain_store, plain) = fixture.list(&backend, &fixture.plain, &all);
        let (_stored_store, paletted) = fixture.list(&backend, &fixture.stored, &all);
        for order in [CombineOrder::ExpertId, CombineOrder::Pick] {
            let route = three_each(7, all.len(), order);
            let want = fixture
                .routed(&backend, &plain, Fused, (&route, order))
                .unwrap();
            let got = fixture
                .routed(&backend, &paletted, Fused, (&route, order))
                .unwrap();
            same(
                &format!("{params:?}, routed, {order:?}"),
                &got,
                &want,
                params.dtype,
            );
        }
    }
}

/// Each matrix of experts of either kind alone, as `moe_experts` launches it, for picks in groups of four and alone.
#[test]
fn matrix_products_of_either_kind_are_as_quantized_ones() {
    let backend = Backend::new().unwrap();
    let counts = [1, 4, 5, 9, 2, 6];
    let ids: Vec<u16> = (0..)
        .zip(counts)
        .flat_map(|(id, count)| [id].repeat(count))
        .collect();
    let route = one_each(&ids);
    for (params, affine) in shapes() {
        let fixture = Fixture::new(params, affine, &KINDS);
        let total = ids.len();
        for (matrix, inputs, outputs) in [
            (0, params.hidden, params.intermediate),
            (1, params.hidden, params.intermediate),
            (2, params.intermediate, params.hidden),
        ] {
            let mut numbers = Numbers(u32::try_from(matrix).unwrap() + 3);
            let x: Vec<f32> = (0..total * inputs).map(|_| numbers.near(1.0)).collect();
            let x = backend
                .upload(&view(params.dtype, total, &bytes(params.dtype, &x)))
                .unwrap();
            let [want, got] = [&fixture.plain, &fixture.stored].map(|catalog| {
                let store = OnDemand::new(
                    Arc::new(backend.clone()),
                    fixture.slots(),
                    fixture.reader(catalog),
                );
                let store = store.unwrap();
                run(
                    &backend,
                    &TensorDesc::new(params.dtype, [total, outputs]),
                    0xee,
                    |batch, out| {
                        let experts = request(&store, 0, &Picks::all(&route), Priority::Demand)?;
                        let records = catalog.layer(0)?;
                        backend.experts_matrix_product(
                            batch,
                            params.dtype,
                            Fused,
                            records,
                            experts,
                            matrix,
                            &x,
                            out,
                        )
                    },
                )
            });
            same(
                &format!("{params:?}, matrix {matrix}"),
                &got,
                &want,
                params.dtype,
            );
            assert!(want.iter().any(|&b| b != 0xee));
        }
    }
}
