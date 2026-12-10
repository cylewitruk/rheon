//! Escaped `bf16` matrices, decoded first, against the same matrices plain: from host tensors and from experts' records, byte for
//! byte.

use std::{collections::HashMap, sync::Arc};

use rheon_core::{
    Backend, Completion as _, DType, Dense, DenseLayout, DenseTensors, ExpertCatalog, Picks,
    Priority, Queue as _, ReadBack, RecordArithmetic, RouteRow, Routing, Set, TensorDesc,
    TensorSource, TensorView, escape, named,
};
use rheon_experts::{OnDemand, SourceReader};
use rheon_layers_base::{BiasedLinear, Embedding, Linear};
use rheon_layers_ffn::{SwigluArithmetic, SwigluParams};
use rheon_layers_moe::{MoeBlock, Own, Swiglu, request};
use values::{bytes, pattern};

mod values;

type Cuda = rheon_backend_cuda::Backend;

trait Families:
    Backend
    + ReadBack
    + Linear<Dense>
    + BiasedLinear<Dense>
    + Embedding<Dense>
    + MoeBlock<Swiglu, Dense>
{
}

impl<B> Families for B where
    B: Backend
        + ReadBack
        + Linear<Dense>
        + BiasedLinear<Dense>
        + Embedding<Dense>
        + MoeBlock<Swiglu, Dense>
{
}

/// Values of a `bf16` matrix that escape: of every sign and size, some far smaller still.
fn escaping(count: usize, seed: u32) -> Vec<u8> {
    let values: Vec<f32> = (pattern(count, seed).into_iter().enumerate())
        .map(|(at, v)| {
            if at % 11 == 4 {
                v * 2.0_f32.powi(-30 - i32::try_from(at % 9).unwrap())
            } else {
                v
            }
        })
        .collect();
    bytes(DType::BF16, &values)
}

/// Named tensors in memory.
#[derive(Clone, Default)]
struct Source(HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Source {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

impl Source {
    /// Matrix `name` of `shape` holding `values`, escaped if `escaped`; how many escapes it has.
    fn matrix(&mut self, name: &str, shape: [usize; 2], values: Vec<u8>, escaped: bool) -> usize {
        let plain = DenseLayout::Plain(DType::BF16);
        let (layout, parts) = if escaped {
            let view = TensorView::new(TensorDesc::new(DType::BF16, shape), &values).unwrap();
            escape(&plain, shape, &[view]).unwrap().unwrap()
        } else {
            (plain, vec![values])
        };
        for (name, desc, bytes) in named::<Dense>(name, &layout, shape, parts).unwrap() {
            self.0.insert(name, (desc, bytes));
        }
        match layout {
            DenseLayout::Escaped { escapes } => escapes,
            DenseLayout::Plain(_) => 0,
        }
    }

    fn tensors(&self, name: &str) -> DenseTensors<'_> {
        rheon_core::QuantFormat::matrix(&Dense, self, name).unwrap()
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
    tensors: &DenseTensors<'_>,
    dtype: DType,
    kind: u8,
) -> Vec<u8> {
    use rheon_core::HostMatrix as _;
    let [rows_of, cols] = tensors.shape();
    let matrix = Linear::<Dense>::matrix(backend, tensors).unwrap();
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
    let stored = rheon_core::WeightArithmetic::Stored;
    match kind {
        0 => Linear::<Dense>::matmul(backend, &mut batch, dtype, stored, &matrix, &x, &mut out),
        1 => Linear::<Dense>::matmul_transposed(
            backend, &mut batch, dtype, stored, &matrix, &x, &mut out,
        ),
        2 => BiasedLinear::<Dense>::matmul_biased(
            backend, &mut batch, dtype, stored, &matrix, &bias, &x, &mut out,
        ),
        _ => Embedding::<Dense>::embed(backend, &mut batch, dtype, &matrix, &tokens, &mut out),
    }
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    backend.read_back(&out).unwrap()
}

/// Every product and embedding of escaped host tensors equals the plain matrix's.
fn host_tensors_on<B: Families>(backend: &B) {
    for shape in [[6, 128], [5, 384]] {
        let values = escaping(shape[0] * shape[1], 3);
        let mut source = Source::default();
        source.matrix("p", shape, values.clone(), false);
        assert!(source.matrix("e", shape, values, true) > 0);
        for dtype in [DType::F32, DType::BF16] {
            for kind in 0..4 {
                let [want, got] =
                    ["p", "e"].map(|name| product(backend, &source.tensors(name), dtype, kind));
                assert_eq!(got, want, "{shape:?}, {dtype:?}, {kind}");
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn escaped_host_tensors_are_the_plain_ones() {
    host_tensors_on(&Cuda::new().unwrap());
}

type Experts = Set<Swiglu, Dense, Own>;

/// The experts block's outputs for a route of three rows, its four experts of `matrices`, each matrix `name` of `source` its
/// expert's `[gate, up, down]`.
fn block<B: Families>(
    backend: &Arc<B>,
    params: &SwigluParams,
    source: &Source,
    matrices: &[[String; 3]],
) -> Vec<u8> {
    let names: Vec<Vec<String>> = matrices.iter().map(|m| m.to_vec()).collect();
    let mut catalog = ExpertCatalog::<Experts>::default();
    catalog.add(&Dense, source, 0, *params, &names).unwrap();
    let catalog = Arc::new(catalog);
    let reader = SourceReader::new(Arc::clone(&catalog), source.clone());
    let store = OnDemand::new(Arc::clone(backend), 4, reader).unwrap();
    let row = |ids: &[u16]| RouteRow {
        ids: ids.to_vec(),
        weights: vec![0.5; ids.len()],
    };
    let route = Routing {
        rows: vec![row(&[1, 2]), row(&[3]), row(&[0, 3, 1])],
        ..Routing::default()
    };
    let x = upload(&**backend, params.dtype, &pattern(3 * params.hidden, 17));
    let mut out = backend.alloc(&params.rows(3)).unwrap();
    let experts = request(&store, 0, &Picks::all(&route), Priority::Demand).unwrap();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    MoeBlock::<Swiglu, Dense>::moe_block(
        &**backend,
        &mut batch,
        params,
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

/// Experts of `bf16` matrices 128 and 256 wide: each matrix plain as `p…` and escaped as `e…`; and the names of each expert's, every
/// one escaped, none, or the odd experts' alone.
fn experts(params: &SwigluParams) -> (Source, [Vec<[String; 3]>; 3]) {
    let mut source = Source::default();
    let shapes = rheon_layers_moe::swiglu_shapes(params);
    for expert in 0..4_u32 {
        for (part, shape) in ["gate", "up", "down"].into_iter().zip(shapes) {
            let values = escaping(
                shape[0] * shape[1],
                expert * 3 + u32::try_from(part.len()).unwrap(),
            );
            source.matrix(&format!("p{expert}.{part}"), shape, values.clone(), false);
            assert!(source.matrix(&format!("e{expert}.{part}"), shape, values, true) > 0);
        }
    }
    let names = |escaped: fn(u32) -> bool| -> Vec<[String; 3]> {
        (0..4)
            .map(|e| {
                ["gate", "up", "down"]
                    .map(|p| format!("{}{e}.{p}", if escaped(e) { "e" } else { "p" }))
            })
            .collect()
    };
    (
        source,
        [names(|_| false), names(|_| true), names(|e| e % 2 == 1)],
    )
}

/// Escaped experts, read from their records and decoded, give the plain experts' bytes, alone and beside plain ones in one call.
fn records_on<B: Families>(backend: &Arc<B>) {
    for dtype in [DType::F32, DType::BF16] {
        let params = SwigluParams {
            dtype,
            hidden: 128,
            intermediate: 256,
            clamp: Some(7.0),
            stacked: false,
            arithmetic: SwigluArithmetic::DEFAULT,
        };
        let (source, [plain, escaped, mixed]) = experts(&params);
        let want = block(backend, &params, &source, &plain);
        assert_eq!(
            block(backend, &params, &source, &escaped),
            want,
            "{dtype:?}, escaped"
        );
        assert_eq!(
            block(backend, &params, &source, &mixed),
            want,
            "{dtype:?}, mixed"
        );
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn escaped_experts_are_the_plain_ones() {
    records_on(&Arc::new(Cuda::new().unwrap()));
}
