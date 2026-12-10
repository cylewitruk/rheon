//! Matrices whose scales and biases are a palette, decoded first, against the same matrices quantized: from host tensors and from
//! experts' records, byte for byte; and beside escaped experts, decoded in the same call.

use std::{collections::BTreeMap, sync::Arc};

use rheon_core::{
    Backend, CombineOrder, Completion as _, DType, DenseLayout, ExpertCatalog, Picks, Priority,
    Queue as _, ReadBack, RecordArithmetic, RecordLayout, RouteRow, Routing, Set, TensorDesc,
    TensorSource, TensorView, WeightArithmetic, escape, named,
};
use rheon_experts::{MemoryReader, OnDemand, SourceReader};
use rheon_layers_base::{BiasedLinear, Embedding, Linear};
use rheon_layers_ffn::{SwigluArithmetic, SwigluParams};
use rheon_layers_moe::{MoeBlock, Own, Swiglu, request, swiglu_shapes};
use rheon_quant_mlx::{Affine, AffineLayout, AffineParams, AffineTensors, palette::Palette};
use values::{bytes, pattern};

mod values;

type Cuda = rheon_backend_cuda::Backend;

trait Families:
    Backend
    + ReadBack
    + Linear<Affine>
    + BiasedLinear<Affine>
    + Embedding<Affine>
    + MoeBlock<Swiglu, Affine>
{
}

impl<B> Families for B where
    B: Backend
        + ReadBack
        + Linear<Affine>
        + BiasedLinear<Affine>
        + Embedding<Affine>
        + MoeBlock<Swiglu, Affine>
{
}

/// A `[rows, cols]` matrix at `bits` in groups of `group`, with scales of type `scales` of at most `pairs` pairs: its weight, scales and
/// biases, and its palette and indices.
struct Host {
    shape: [usize; 2],
    params: AffineParams,
    scales_type: DType,
    weight: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
    palette: Palette,
}

impl Host {
    fn new(
        [rows, cols]: [usize; 2],
        (bits, group): (u8, usize),
        scales: DType,
        (pairs, seed): (usize, u32),
    ) -> Self {
        let params = AffineParams::new(bits, group).unwrap();
        let weight: Vec<u8> = pattern(rows * cols * usize::from(bits) / 32, seed)
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let groups = rows * cols / group;
        let values = pattern(pairs * 2, seed + 1);
        let pick = |at: usize, by: usize| values[(at * by + 1) % pairs * 2 + by % 2] * 0.05;
        let scales_bytes = bytes(scales, &(0..groups).map(|g| pick(g, 7)).collect::<Vec<_>>());
        let biases = bytes(
            scales,
            &(0..groups).map(|g| pick(g, 13)).collect::<Vec<_>>(),
        );
        let desc = TensorDesc::new(scales, [rows, cols / group]);
        let palette = Palette::new(
            &TensorView::new(desc.clone(), &scales_bytes).unwrap(),
            &TensorView::new(desc, &biases).unwrap(),
            weight.len(),
        )
        .unwrap();
        Self {
            shape: [rows, cols],
            params,
            scales_type: scales,
            weight,
            scales: scales_bytes,
            biases,
            palette,
        }
    }

    fn weight(&self) -> TensorView<'_> {
        let [rows, cols] = self.shape;
        let words = cols * usize::from(self.params.bits()) / 32;
        TensorView::new(TensorDesc::new(DType::U32, [rows, words]), &self.weight).unwrap()
    }

    /// The matrix, quantized, or with its palette.
    fn tensors(&self, paletted: bool) -> AffineTensors<'_> {
        let [rows, cols] = self.shape;
        if paletted {
            let palette = Palette::palette_desc(self.scales_type, self.palette.width);
            let indices = TensorDesc::new(DType::U8, [self.palette.indices.len()]);
            return AffineTensors::Paletted {
                shape: self.shape,
                weight: self.weight(),
                palette: TensorView::new(palette, &self.palette.palette).unwrap(),
                indices: TensorView::new(indices, &self.palette.indices).unwrap(),
                offset: 0,
                params: self.params,
            };
        }
        let groups = TensorDesc::new(self.scales_type, [rows, cols / self.params.group_size()]);
        AffineTensors::Quantized {
            shape: self.shape,
            weight: self.weight(),
            scales: TensorView::new(groups.clone(), &self.scales).unwrap(),
            biases: TensorView::new(groups, &self.biases).unwrap(),
            params: self.params,
        }
    }
}

fn upload<B: Backend>(backend: &B, dtype: DType, values: &[f32]) -> B::Buffer {
    let bytes = bytes(dtype, values);
    backend
        .upload(&TensorView::new(TensorDesc::new(dtype, [values.len()]), &bytes).unwrap())
        .unwrap()
}

/// A product of 3 rows with `matrix`: plain, transposed, with a bias, or embeddings of 4 rows.
fn product<B: Families>(
    backend: &B,
    tensors: &AffineTensors<'_>,
    dtype: DType,
    arithmetic: WeightArithmetic,
    kind: u8,
) -> Vec<u8> {
    use rheon_core::HostMatrix as _;
    let [rows_of, cols] = tensors.shape();
    let matrix = Linear::<Affine>::matrix(backend, tensors).unwrap();
    let rows = 3;
    let (from, to) = match kind {
        1 => (rows_of, cols),
        3 => (0, cols),
        _ => (cols, rows_of),
    };
    let x = upload(backend, dtype, &pattern(rows * from, 11));
    let bias = upload(backend, DType::F32, &pattern(rows_of, 13));
    let tokens: Vec<u8> = [1_u32, 0, 2, 1]
        .iter()
        .flat_map(|t| t.to_le_bytes())
        .collect();
    let tokens = backend
        .upload(&TensorView::new(TensorDesc::new(DType::U32, [4]), &tokens).unwrap())
        .unwrap();
    let outputs = if kind == 3 { 4 * cols } else { rows * to };
    let mut out = backend.alloc(&TensorDesc::new(dtype, [outputs])).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    match kind {
        0 => Linear::<Affine>::matmul(
            backend, &mut batch, dtype, arithmetic, &matrix, &x, &mut out,
        ),
        1 => Linear::<Affine>::matmul_transposed(
            backend, &mut batch, dtype, arithmetic, &matrix, &x, &mut out,
        ),
        2 => BiasedLinear::<Affine>::matmul_biased(
            backend, &mut batch, dtype, arithmetic, &matrix, &bias, &x, &mut out,
        ),
        _ => Embedding::<Affine>::embed(backend, &mut batch, dtype, &matrix, &tokens, &mut out),
    }
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    backend.read_back(&out).unwrap()
}

/// Every product and embedding of paletted host tensors, and of rows of them that start mid-byte, equals the quantized matrix's.
fn host_tensors_on<B: Families>(backend: &B) {
    use rheon_core::HostMatrix as _;
    for (bits, group) in [(2, 32), (4, 64), (8, 128)] {
        for scales in [DType::F32, DType::BF16, DType::F16] {
            for pairs in [1, 5, 40] {
                let host = Host::new([6, 256], (bits, group), scales, (pairs, 3));
                for dtype in [DType::F32, DType::BF16] {
                    let rounded = scales == DType::BF16 && dtype == DType::BF16;
                    let arithmetics: &[_] = if rounded {
                        &[WeightArithmetic::Stored, WeightArithmetic::Rounded]
                    } else {
                        &[WeightArithmetic::Stored]
                    };
                    for &arithmetic in arithmetics {
                        for kind in 0..4 {
                            let what = format!(
                                "{bits} bits, {group}, {scales:?} scales, {pairs} pairs, {dtype:?}, {arithmetic:?}, {kind}"
                            );
                            let [want, got] = [false, true].map(|paletted| {
                                product(backend, &host.tensors(paletted), dtype, arithmetic, kind)
                            });
                            assert_eq!(got, want, "{what}");
                        }
                    }
                    for range in [1..6, 3..5] {
                        let [want, got] = [false, true].map(|paletted| {
                            let rows = host.tensors(paletted).rows(range.clone()).unwrap();
                            product(backend, &rows, dtype, WeightArithmetic::Stored, 0)
                        });
                        assert_eq!(got, want, "rows {range:?}");
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn paletted_host_tensors_are_the_quantized_ones() {
    host_tensors_on(&Cuda::new().unwrap());
}

/// Experts of 64 inside, 4 bits in groups of 32, of made-up values, their matrices quantized, or paletted: a store of them, and their
/// records' layout.
fn store<B: Families>(
    backend: &Arc<B>,
    params: &SwigluParams,
    paletted: bool,
) -> (OnDemand<B, MemoryReader>, RecordLayout<AffineLayout>) {
    let mut records = Vec::new();
    let mut layout = None;
    for expert in 0..4_u16 {
        let mut matrices = Vec::new();
        let mut parts: Vec<Vec<u8>> = Vec::new();
        for (shape, at) in swiglu_shapes(params).into_iter().zip(0..) {
            let seed = u32::from(expert) * 3 + at;
            let host = Host::new(
                shape,
                (4, 32),
                params.dtype,
                (5 + 9 * usize::try_from(at).unwrap(), seed),
            );
            matrices.push((
                shape[0],
                shape[1],
                rheon_core::HostMatrix::layout(&host.tensors(paletted)),
            ));
            if paletted {
                parts.extend([host.weight, host.palette.palette, host.palette.indices]);
            } else {
                parts.extend([host.weight, host.scales, host.biases]);
            }
        }
        let held = RecordLayout::new(matrices).unwrap();
        records.push((expert, held.pack(parts.iter().map(Vec::as_slice)).unwrap()));
        assert!(layout.as_ref().is_none_or(|layout| *layout == held));
        layout = Some(held);
    }
    let layout = layout.unwrap();
    let mut reader = MemoryReader::new();
    reader.add(0, &layout, records).unwrap();
    (
        OnDemand::new(Arc::clone(backend), 4, reader).unwrap(),
        layout,
    )
}

/// The experts block's outputs for a route, with the experts of [`store`].
fn block<B: Families>(
    backend: &Arc<B>,
    params: &SwigluParams,
    arithmetic: WeightArithmetic,
    paletted: bool,
) -> Vec<u8> {
    let (store, records) = store(backend, params, paletted);
    let row = |ids: &[u16]| RouteRow {
        ids: ids.to_vec(),
        weights: vec![0.5; ids.len()],
    };
    let route = Routing {
        rows: vec![row(&[1, 2]), row(&[3]), row(&[0, 3, 1])],
        order: CombineOrder::ExpertId,
    };
    let x = upload(&**backend, params.dtype, &pattern(3 * params.hidden, 17));
    let mut out = backend.alloc(&params.rows(3)).unwrap();
    let experts = request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    MoeBlock::<Swiglu, Affine>::moe_block(
        &**backend,
        &mut batch,
        params,
        &records,
        &RecordArithmetic::from([arithmetic; 3]),
        &x,
        &route,
        experts,
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    backend.read_back(&out).unwrap()
}

/// Paletted experts, read from their records and decoded, give the quantized experts' bytes.
fn records_on<B: Families>(backend: &Arc<B>) {
    for dtype in [DType::F32, DType::BF16] {
        let params = SwigluParams {
            dtype,
            hidden: 64,
            intermediate: 64,
            clamp: Some(7.0),
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        };
        let mut arithmetics = vec![WeightArithmetic::Stored];
        if dtype == DType::BF16 {
            arithmetics.push(WeightArithmetic::Rounded);
        }
        for arithmetic in arithmetics {
            let [want, got] =
                [false, true].map(|paletted| block(backend, &params, arithmetic, paletted));
            assert_eq!(got, want, "{dtype:?}, {arithmetic:?}");
        }
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn paletted_experts_are_the_quantized_ones() {
    records_on(&Arc::new(Cuda::new().unwrap()));
}

/// Tensors in memory.
#[derive(Default)]
struct Source(BTreeMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Source {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

impl Source {
    /// Matrix `name` of `host`, quantized, or paletted.
    fn add(&mut self, name: &str, host: &Host, paletted: bool) {
        let tensors = host.tensors(paletted);
        let parts: Vec<(&str, TensorView<'_>)> = match &tensors {
            AffineTensors::Quantized {
                weight,
                scales,
                biases,
                ..
            } => vec![
                ("weight", weight.clone()),
                ("scales", scales.clone()),
                ("biases", biases.clone()),
            ],
            AffineTensors::Paletted {
                weight,
                palette,
                indices,
                ..
            } => vec![
                ("weight", weight.clone()),
                ("palette", palette.clone()),
                ("indices", indices.clone()),
            ],
            AffineTensors::Dense(_) => unreachable!("quantized"),
        };
        for (part, view) in parts {
            let tensor = (view.desc().clone(), view.bytes().to_vec());
            self.0.insert(format!("{name}.{part}"), tensor);
        }
    }
}

type Experts = Set<Swiglu, Affine, Own>;

/// The experts block's outputs for a route over four experts, two with `f32` scales and two with `bf16`, quantized or paletted, all in
/// one call.
fn mixed<B: Families>(backend: &Arc<B>, paletted: bool) -> Vec<u8> {
    let rows = [&[0, 1][..], &[3, 2], &[2, 1]];
    let stored = (DType::F32, WeightArithmetic::Stored);
    mixed_block(backend, paletted, stored, &rows).unwrap()
}

/// The experts block's outputs for a route of a pick of each of `rows`, over the experts of [`mixed`], on activations of a type and
/// with weights of an arithmetic.
fn mixed_block<B: Families>(
    backend: &Arc<B>,
    paletted: bool,
    (dtype, arithmetic): (DType, WeightArithmetic),
    rows: &[&[u16]],
) -> rheon_core::Result<Vec<u8>> {
    let params = SwigluParams {
        dtype,
        hidden: 64,
        intermediate: 64,
        clamp: Some(7.0),
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let mut source = Source::default();
    let mut names = Vec::new();
    for expert in 0..4_u16 {
        let scales = if expert % 2 == 0 {
            DType::F32
        } else {
            DType::BF16
        };
        let mut matrices = Vec::new();
        for ((shape, matrix), at) in swiglu_shapes(&params)
            .into_iter()
            .zip(["gate", "up", "down"])
            .zip(0_u8..)
        {
            let seed = u32::from(expert) * 3 + u32::from(at);
            let host = Host::new(shape, (4, 32), scales, (5 + 9 * usize::from(at), seed));
            let name = format!("e{expert}.{matrix}");
            source.add(&name, &host, paletted);
            matrices.push(name);
        }
        names.push(matrices);
    }
    let format = Affine {
        default: Some(AffineParams::new(4, 32)?),
        overrides: BTreeMap::new(),
    };
    let mut catalog = ExpertCatalog::<Experts>::default();
    catalog.add(&format, &source, 0, params, &names)?;
    let catalog = Arc::new(catalog);
    let reader = SourceReader::new(Arc::clone(&catalog), Arc::new(source));
    let store = OnDemand::new(Arc::clone(backend), 4, reader)?;
    let row = |ids: &[u16]| RouteRow {
        ids: ids.to_vec(),
        weights: vec![0.5; ids.len()],
    };
    let route = Routing {
        rows: rows.iter().map(|ids| row(ids)).collect(),
        order: CombineOrder::ExpertId,
    };
    let count = rows.len();
    let x = upload(
        &**backend,
        params.dtype,
        &pattern(count * params.hidden, 17),
    );
    let mut out = backend.alloc(&params.rows(count))?;
    let experts = request(&store, 0, &Picks::all(&route), Priority::Demand)?;
    let queue = backend.new_queue()?;
    let mut batch = queue.batch();
    MoeBlock::<Swiglu, Affine>::moe_block(
        &**backend,
        &mut batch,
        &params,
        catalog.layer(0)?,
        &RecordArithmetic::from([arithmetic; 3]),
        &x,
        &route,
        experts,
        &mut out,
    )?;
    queue.commit(batch).wait_host()?;
    backend.read_back(&out)
}

/// Experts whose scales are of two types, decoded in one call, give the quantized experts' bytes.
fn mixed_on<B: Families>(backend: &Arc<B>) {
    assert_eq!(mixed(backend, true), mixed(backend, false));
}

#[test]
#[ignore = "needs a CUDA device"]
fn paletted_experts_of_two_scale_types_in_one_call_are_the_quantized_ones() {
    mixed_on(&Arc::new(Cuda::new().unwrap()));
}

/// The experts block's outputs for a route over four experts 128 wide, in one call: quantized, paletted or quantized, `bf16` escaped
/// or plain, and `bf16` plain; `encoded` says which of the two in the middle.
fn kinds_block<B: Families>(backend: &Arc<B>, encoded: bool) -> Vec<u8> {
    let params = SwigluParams {
        dtype: DType::F32,
        hidden: 128,
        intermediate: 128,
        clamp: None,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    };
    let mut source = Source::default();
    let mut names = Vec::new();
    for expert in 0..4_u16 {
        let mut matrices = Vec::new();
        for ((shape, matrix), at) in swiglu_shapes(&params)
            .into_iter()
            .zip(["gate", "up", "down"])
            .zip(0_u8..)
        {
            let seed = u32::from(expert) * 3 + u32::from(at);
            let name = format!("e{expert}.{matrix}");
            if expert < 2 {
                let host = Host::new(shape, (4, 32), DType::BF16, (5, seed));
                source.add(&name, &host, encoded && expert == 1);
            } else {
                let values = bytes(DType::BF16, &pattern(shape[0] * shape[1], seed));
                let plain = DenseLayout::Plain(DType::BF16);
                let (layout, parts) = if encoded && expert == 2 {
                    let view =
                        TensorView::new(TensorDesc::new(DType::BF16, shape), &values).unwrap();
                    escape(&plain, shape, &[view]).unwrap().unwrap()
                } else {
                    (plain, vec![values])
                };
                let layout = AffineLayout::Dense(layout);
                for (name, desc, bytes) in named::<Affine>(&name, &layout, shape, parts).unwrap() {
                    source.0.insert(name, (desc, bytes));
                }
            }
            matrices.push(name);
        }
        names.push(matrices);
    }
    // The dense experts' matrices are unquantized.
    let dense = names[2..].iter().flatten().map(|name| (name.clone(), None));
    let format = Affine {
        default: Some(AffineParams::new(4, 32).unwrap()),
        overrides: dense.collect(),
    };
    let mut catalog = ExpertCatalog::<Experts>::default();
    catalog.add(&format, &source, 0, params, &names).unwrap();
    let catalog = Arc::new(catalog);
    let reader = SourceReader::new(Arc::clone(&catalog), Arc::new(source));
    let store = OnDemand::new(Arc::clone(backend), 4, reader).unwrap();
    let row = |ids: &[u16]| RouteRow {
        ids: ids.to_vec(),
        weights: vec![0.5; ids.len()],
    };
    let route = Routing {
        rows: vec![row(&[2, 1]), row(&[0, 3]), row(&[1, 2, 3])],
        order: CombineOrder::ExpertId,
    };
    let x = upload(&**backend, params.dtype, &pattern(3 * params.hidden, 17));
    let mut out = backend.alloc(&params.rows(3)).unwrap();
    let experts = request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    MoeBlock::<Swiglu, Affine>::moe_block(
        &**backend,
        &mut batch,
        &params,
        catalog.layer(0).unwrap(),
        &RecordArithmetic::default(),
        &x,
        &route,
        experts,
        &mut out,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    backend.read_back(&out).unwrap()
}

/// Paletted and escaped experts decoded in one call, beside quantized and plain ones, give the bytes of all four read as stored.
fn kinds_on<B: Families>(backend: &Arc<B>) {
    assert_eq!(kinds_block(backend, true), kinds_block(backend, false));
}

#[test]
#[ignore = "needs a CUDA device"]
fn paletted_and_escaped_experts_in_one_call_are_the_plain_ones() {
    kinds_on(&Arc::new(Cuda::new().unwrap()));
}

/// Only the experts picked are checked: rounded weights of the experts with `bf16` scales run, as quantized ones, beside experts with
/// `f32` scales, and picks of those fail.
fn picked_on<B: Families>(backend: &Arc<B>) {
    let rounded = (DType::BF16, WeightArithmetic::Rounded);
    let bf16 = [&[1][..], &[3, 1]];
    let [want, got] = [false, true].map(|paletted| mixed_block(backend, paletted, rounded, &bf16));
    assert_eq!(got.unwrap(), want.unwrap());
    for rows in [[&[0][..]], [&[1, 2]]] {
        let got = mixed_block(backend, true, rounded, &rows);
        assert!(got.is_err(), "{rows:?}");
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn only_the_experts_picked_are_checked() {
    picked_on(&Arc::new(Cuda::new().unwrap()));
}
