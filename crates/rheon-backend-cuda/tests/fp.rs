//! Products with matrices of small floats, products with `f32` outputs and grouped products, against the CPU backend's bytes.

use std::assert_matches;

use encodings::{BF16_MAX, model_encodings};
use rheon_core::{
    Backend, BlockEncoding, DType, Dense, DenseMatrix, Error, HostMatrix as _, Layout as _,
    ReadBack, Result, TensorDesc, TensorView, WeightArithmetic,
};
use rheon_layers_base::{BiasedLinear, Embedding, GroupedLinear, Linear};
use rheon_quant_fp::{BlockFloat, BlockLayout, BlockTensors};
use rheon_testing::{
    device::{output, upload},
    values::{bytes, group_of, pattern, within_steps as same},
};

mod encodings;

type Cpu = rheon_backend_cpu::Backend;
type Cuda = rheon_backend_cuda::Backend;

/// The backend checked against the CPU.
type Device = Cuda;

fn device() -> Device {
    Device::new().unwrap()
}

trait Families:
    Backend
    + ReadBack
    + Linear<BlockFloat>
    + GroupedLinear<BlockFloat>
    + Linear<Dense>
    + GroupedLinear<Dense>
{
}

impl<B> Families for B where
    B: Backend
        + ReadBack
        + Linear<BlockFloat>
        + GroupedLinear<BlockFloat>
        + Linear<Dense>
        + GroupedLinear<Dense>
{
}

const TYPES: [DType; 2] = [DType::F32, DType::BF16];

/// A matrix of small floats on the host: its layout, shape and parts' bytes.
struct Host {
    layout: BlockLayout,
    shape: [usize; 2],
    codes: Vec<u8>,
    scales: Vec<u8>,
}

impl Host {
    /// `[rows, cols]` E4M3 values, codes of no number among its first `nan_rows` rows, and a scale for each block of `block`, scales
    /// of 2^-10 to 2^0.
    fn fp8(
        shape @ [rows, cols]: [usize; 2],
        block: [usize; 2],
        inputs: BlockEncoding,
        (seed, nan_rows): (usize, usize),
    ) -> Self {
        let codes = (0..rows * cols)
            .map(|i| {
                let code = u8::try_from((i * 37 + i / 7 + seed * 11) % 256).unwrap();
                if i / cols >= nan_rows && code & 0x7f == 0x7f {
                    code ^ 1
                } else {
                    code
                }
            })
            .collect();
        let scales = Self::scales(rows.div_ceil(block[0]) * (cols / block[1]), seed);
        let layout = BlockLayout::Fp8 {
            block,
            offset: 0,
            inputs: Some(inputs),
        };
        Self {
            layout,
            shape,
            codes,
            scales,
        }
    }

    /// `[rows, cols]` E2M1 values, two to a byte, and a scale for each run of `block` of a row.
    fn fp4(
        shape @ [rows, cols]: [usize; 2],
        block: usize,
        inputs: BlockEncoding,
        seed: usize,
    ) -> Self {
        let codes = (0..rows * cols / 2)
            .map(|i| u8::try_from((i * 53 + i / 5 + seed * 29) % 256).unwrap())
            .collect();
        Self {
            layout: BlockLayout::Fp4 {
                block,
                inputs: Some(inputs),
            },
            shape,
            codes,
            scales: Self::scales(rows * cols / block, seed),
        }
    }

    fn scales(count: usize, seed: usize) -> Vec<u8> {
        (0..count)
            .map(|i| 117 + u8::try_from((i * 5 + seed * 3) % 11).unwrap())
            .collect()
    }

    fn tensors(&self) -> BlockTensors<'_> {
        let [rows, cols] = self.shape;
        let parts = self.layout.parts(rows, cols).unwrap();
        let views = [&self.codes, &self.scales]
            .into_iter()
            .zip(parts)
            .map(|(bytes, desc)| TensorView::new(desc, bytes).unwrap())
            .collect::<Vec<_>>();
        BlockTensors::new(self.layout, self.shape, &views).unwrap()
    }
}

/// `T(x · Wᵀ)` of rows `x` of `dtype`.
fn product<B: Families>(
    backend: &B,
    dtype: DType,
    tensors: &BlockTensors<'_>,
    x: &[f32],
) -> Vec<u8> {
    let matrix = Linear::<BlockFloat>::matrix(backend, tensors).unwrap();
    let [outputs, cols] = tensors.shape();
    let input = upload(backend, dtype, x);
    let rows = x.len() / cols;
    output(
        backend,
        &TensorDesc::new(dtype, [rows, outputs]),
        |batch, out| {
            Linear::<BlockFloat>::matmul(
                backend,
                batch,
                dtype,
                WeightArithmetic::Stored,
                &matrix,
                &input,
                out,
            )
        },
    )
    .unwrap()
}

/// `rows` rows of `cols` inputs: ordinary values, but row 1's blocks of 32 each with an edge: the largest `bf16` of both signs, an
/// infinity, a NaN, zeros of both signs, subnormals beside 3072.
fn inputs(rows: usize, cols: usize, seed: u32) -> Vec<f32> {
    let mut x = pattern(rows * cols, seed);
    if rows > 1 {
        let edges: [&[f32]; 5] = [
            &[BF16_MAX, -BF16_MAX],
            &[f32::INFINITY],
            &[f32::NAN],
            &[0.0; 32],
            &[f32::from_bits(1), -f32::from_bits(0x0040_0000), 3072.0],
        ];
        for (block, edge) in x[cols..2 * cols]
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(edges)
        {
            block[..edge.len()].copy_from_slice(edge);
            if edge.len() == 32 {
                block[3] = -0.0;
            }
        }
    }
    x
}

#[test]
#[ignore = "needs a CUDA device"]
fn products_are_the_cpus_bytes() {
    let (device, cpu) = (device(), Cpu::new());
    let [fp8, fp4, entries] = model_encodings();
    let shared = Host::fp8([40, 192], [32, 32], fp8, (1, 0));
    let cases = [
        (
            "FP8 a scale a row's block",
            Host::fp8([37, 192], [1, 32], fp8, (2, 0)),
        ),
        (
            "FP8 with codes of no number",
            Host::fp8([11, 96], [1, 32], fp8, (3, 3)),
        ),
        ("FP8 of rows that share scales", shared),
        ("FP4", Host::fp4([37, 192], 32, fp8, 4)),
        (
            "FP4 in blocks of 48 beside inputs' of 32",
            Host::fp4([5, 192], 48, fp8, 5),
        ),
        ("FP4 of E2M1 inputs", Host::fp4([9, 192], 32, fp4, 6)),
        (
            "FP4 of the entries' inputs",
            Host::fp4([9, 192], 32, entries, 7),
        ),
    ];
    // And rows of a matrix whose rows share scales, from inside a block: their scales from their own first row's.
    let slice = cases[2].1.tensors().rows(5..38).unwrap();
    let all = cases
        .iter()
        .map(|(name, host)| (*name, host.tensors()))
        .chain([("FP8 rows 5 to 38", slice)]);
    for (name, tensors) in all {
        let cols = tensors.shape()[1];
        for rows in 1..=9 {
            let x = inputs(rows, cols, u32::try_from(rows).unwrap());
            for dtype in TYPES {
                let want = product(&cpu, dtype, &tensors, &x);
                assert!(want.iter().any(|b| *b != 0), "{name}: zeros");
                let got = product(&device, dtype, &tensors, &x);
                same(
                    dtype,
                    &got,
                    &want,
                    0,
                    &format!("{name}, {rows} rows, {dtype:?}"),
                );
            }
        }
    }
}

/// Products of the checkpoint's 5,120 inputs to few outputs, FP8 in blocks of 32 by 32 and of 128 by 128, and FP4: the CPU's bytes,
/// and each row of a batch the same alone.
#[test]
#[ignore = "needs a CUDA device"]
fn a_row_of_the_checkpoints_width_is_the_same_alone_and_batched() {
    let (device, cpu) = (device(), Cpu::new());
    let [fp8, ..] = model_encodings();
    let (outputs, cols, rows) = (3, 5120, 5);
    let hosts = [
        (
            "FP8 in blocks of 32",
            Host::fp8([outputs, cols], [32, 32], fp8, (8, 0)),
        ),
        (
            "FP8 in blocks of 128",
            Host::fp8([outputs, cols], [128, 128], fp8, (8, 0)),
        ),
        ("FP4", Host::fp4([outputs, cols], 32, fp8, 9)),
    ];
    let x = inputs(rows, cols, 17);
    for (name, host) in &hosts {
        let tensors = host.tensors();
        for dtype in TYPES {
            let name = format!("{name}, {dtype:?}");
            let want = product(&cpu, dtype, &tensors, &x);
            assert!(want.iter().any(|b| *b != 0), "{name}: zeros");
            let all = product(&device, dtype, &tensors, &x);
            same(dtype, &all, &want, 0, &name);
            let width = outputs * dtype.size_bytes();
            for (row, x) in x.chunks(cols).enumerate() {
                let alone = product(&device, dtype, &tensors, x);
                assert_eq!(alone, all[row * width..][..width], "{name}, row {row}");
            }
        }
    }
}

/// The dense matrix of `values`, `[outputs, inputs]`, of type `w`.
fn dense<B: Families>(
    backend: &B,
    w: DType,
    values: &[f32],
    shape: [usize; 2],
) -> <B as Linear<Dense>>::Matrix {
    let bytes = bytes(w, values);
    let view = TensorView::new(TensorDesc::new(w, shape), &bytes).unwrap();
    Linear::<Dense>::matrix(backend, &DenseMatrix::new(view).unwrap().into()).unwrap()
}

fn wide<B: Families>(
    backend: &B,
    [w, t]: [DType; 2],
    weights: &[f32],
    shape @ [outputs, inputs]: [usize; 2],
    x: &[f32],
) -> Vec<u8> {
    let matrix = dense(backend, w, weights, shape);
    let rows = x.len() / inputs;
    let x = upload(backend, t, x);
    output(
        backend,
        &TensorDesc::new(DType::F32, [rows, outputs]),
        |batch, out| {
            Linear::<Dense>::matmul_wide(
                backend,
                batch,
                t,
                WeightArithmetic::Stored,
                &matrix,
                &x,
                out,
            )
        },
    )
    .unwrap()
}

#[test]
#[ignore = "needs a CUDA device"]
fn wide_products_are_the_cpus_f32_bits() {
    let (device, cpu) = (device(), Cpu::new());
    for types in [
        [DType::BF16, DType::BF16],
        [DType::F32, DType::F32],
        [DType::F32, DType::BF16],
        [DType::BF16, DType::F32],
    ] {
        for shape @ [outputs, inputs] in [[37, 300], [3, 2050]] {
            let weights = pattern(outputs * inputs, 3);
            for rows in [1, 3, 9] {
                let x = pattern(rows * inputs, 7);
                let want = wide(&cpu, types, &weights, shape, &x);
                assert!(want.iter().any(|b| *b != 0), "zeros");
                let got = wide(&device, types, &weights, shape, &x);
                same(
                    DType::F32,
                    &got,
                    &want,
                    0,
                    &format!("{types:?}, {shape:?}, {rows} rows"),
                );
            }
        }
    }
}

/// The matrices of `hosts`.
fn blocks_of<B: Families>(backend: &B, hosts: &[Host]) -> Vec<<B as Linear<BlockFloat>>::Matrix> {
    (hosts.iter())
        .map(|h| Linear::<BlockFloat>::matrix(backend, &h.tensors()).unwrap())
        .collect()
}

/// The products of `x`'s groups, `[rows, groups, inputs]`, with `matrices`, one a group, of format `Q`.
fn grouped<B: Families + GroupedLinear<Q>, Q: rheon_core::QuantFormat>(
    backend: &B,
    dtype: DType,
    matrices: &[<B as Linear<Q>>::Matrix],
    x: &[f32],
    [rows, outputs]: [usize; 2],
) -> Vec<u8> {
    let input = upload(backend, dtype, x);
    let desc = TensorDesc::new(dtype, [rows, matrices.len() * outputs]);
    output(backend, &desc, |batch, out| {
        GroupedLinear::<Q>::matmul_grouped(
            backend,
            batch,
            dtype,
            WeightArithmetic::Stored,
            matrices,
            &input,
            out,
        )
    })
    .unwrap()
}

/// Groups of rows that take turns, `[rows, groups, inputs]`, with FP8 matrices of distinct scales and dense ones: each group's rows
/// the bytes of its own matrix's product, and the CPU's.
#[test]
#[ignore = "needs a CUDA device"]
fn grouped_products_are_each_groups_own() {
    let (device, cpu) = (device(), Cpu::new());
    let (groups, [outputs, cols]) = (3, [37, 96]);
    let [fp8, ..] = model_encodings();
    let hosts: Vec<Host> = (0..groups)
        .map(|g| Host::fp8([outputs, cols], [1, 32], fp8, (10 + g, 0)))
        .collect();
    assert_ne!(hosts[0].scales, hosts[1].scales);
    let weights: Vec<Vec<f32>> = (0..groups)
        .map(|g| pattern(outputs * cols, 20 + u32::try_from(g).unwrap()))
        .collect();
    let (device_blocks, cpu_blocks) = (blocks_of(&device, &hosts), blocks_of(&cpu, &hosts));
    let device_dense: Vec<_> = (weights.iter())
        .map(|w| dense(&device, DType::BF16, w, [outputs, cols]))
        .collect();
    let cpu_dense: Vec<_> = (weights.iter())
        .map(|w| dense(&cpu, DType::BF16, w, [outputs, cols]))
        .collect();
    for dtype in TYPES {
        for rows in [1, 4, 9] {
            let x = pattern(rows * groups * cols, 13);
            let (width, name) = (
                outputs * dtype.size_bytes(),
                format!("{dtype:?}, {rows} rows"),
            );
            let got = grouped::<_, BlockFloat>(&device, dtype, &device_blocks, &x, [rows, outputs]);
            let want = grouped::<_, BlockFloat>(&cpu, dtype, &cpu_blocks, &x, [rows, outputs]);
            same(dtype, &got, &want, 0, &format!("{name}, small floats"));
            for (group, host) in hosts.iter().enumerate() {
                let own = product(
                    &device,
                    dtype,
                    &host.tensors(),
                    &group_of(&x, cols, groups, group),
                );
                assert_eq!(
                    group_of(&got, width, groups, group),
                    own,
                    "{name}, small floats' group {group}"
                );
            }
            let got = grouped::<_, Dense>(&device, dtype, &device_dense, &x, [rows, outputs]);
            let want = grouped::<_, Dense>(&cpu, dtype, &cpu_dense, &x, [rows, outputs]);
            same(dtype, &got, &want, 0, &format!("{name}, dense"));
            for (group, matrix) in device_dense.iter().enumerate() {
                let own = upload(&device, dtype, &group_of(&x, cols, groups, group));
                let own = output(
                    &device,
                    &TensorDesc::new(dtype, [rows, outputs]),
                    |batch, out| {
                        Linear::<Dense>::matmul(
                            &device,
                            batch,
                            dtype,
                            WeightArithmetic::Stored,
                            matrix,
                            &own,
                            out,
                        )
                    },
                )
                .unwrap();
                assert_eq!(
                    group_of(&got, width, groups, group),
                    own,
                    "{name}, dense group {group}"
                );
            }
        }
    }
}

/// Products of small floats that CUDA doesn't compute, as Metal doesn't: transposed, of rounded weights, with a bias, as
/// embeddings; and products with `f32` outputs of them.
#[test]
#[ignore = "needs a CUDA device"]
fn products_that_arent_computed_are_refused() {
    let cuda = Cuda::new().unwrap();
    let [fp8, ..] = model_encodings();
    let host = Host::fp8([8, 64], [1, 32], fp8, (1, 0));
    let matrix = Linear::<BlockFloat>::matrix(&cuda, &host.tensors()).unwrap();
    let x = upload(&cuda, DType::BF16, &pattern(64, 1));
    let y = upload(&cuda, DType::BF16, &pattern(8, 2));
    let bias = upload(&cuda, DType::F32, &pattern(8, 3));
    let tokens = cuda
        .upload(&TensorView::new(TensorDesc::new(DType::U32, [1]), &[0; 4]).unwrap())
        .unwrap();
    let stored = WeightArithmetic::Stored;
    let refused = |got: Result<Vec<u8>>, what: &str| {
        assert_matches!(got, Err(Error::Unsupported(_)), "{what}");
    };
    let desc = |n: usize| TensorDesc::new(DType::BF16, [n]);
    refused(
        output(&cuda, &desc(64), |batch, out| {
            Linear::<BlockFloat>::matmul_transposed(
                &cuda,
                batch,
                DType::BF16,
                stored,
                &matrix,
                &y,
                out,
            )
        }),
        "transposed",
    );
    refused(
        output(&cuda, &desc(8), |batch, out| {
            Linear::<BlockFloat>::matmul(
                &cuda,
                batch,
                DType::BF16,
                WeightArithmetic::Rounded,
                &matrix,
                &x,
                out,
            )
        }),
        "rounded",
    );
    refused(
        output(&cuda, &desc(8), |batch, out| {
            BiasedLinear::<BlockFloat>::matmul_biased(
                &cuda,
                batch,
                DType::BF16,
                stored,
                &matrix,
                &bias,
                &x,
                out,
            )
        }),
        "biased",
    );
    refused(
        output(&cuda, &desc(64), |batch, out| {
            Embedding::<BlockFloat>::embed(&cuda, batch, DType::BF16, &matrix, &tokens, out)
        }),
        "embedded",
    );
    refused(
        output(&cuda, &TensorDesc::new(DType::F32, [8]), |batch, out| {
            Linear::<BlockFloat>::matmul_wide(&cuda, batch, DType::BF16, stored, &matrix, &x, out)
        }),
        "wide",
    );
}

/// Routed FP4 experts, from their records, gathered: near the CPU's, within two `bf16` steps, as SwiGLU's `exp` is the device's.
#[cfg(feature = "moe")]
mod experts {
    use std::sync::Arc;

    use rheon_core::{
        Backend, Completion as _, DType, Picks, Priority, Queue as _, ReadBack, RecordArithmetic,
        RecordLayout, RouteRow, Routing, TensorDesc, TensorView, WeightArithmetic,
    };
    use rheon_experts::{MemoryReader, OnDemand};
    use rheon_layers_ffn::{PickWeight, SwigluArithmetic, SwigluParams, SwigluRounding};
    use rheon_layers_moe::{MoeExperts, Swiglu, pick_order, request, swiglu_shapes};
    use rheon_quant_fp::{BlockFloat, BlockLayout};

    use super::{Cpu, device, model_encodings, same};

    const EXPERTS: u16 = 8;
    const ROWS: usize = 40;

    fn params(arithmetic: SwigluArithmetic) -> SwigluParams {
        SwigluParams {
            dtype: DType::BF16,
            hidden: 64,
            intermediate: 96,
            clamp: None,
            stacked: false,
            arithmetic,
        }
    }

    /// FP4 matrices with a scale per 32 inputs, whose products round their input to E4M3 in blocks of 32.
    fn layout() -> RecordLayout<BlockLayout> {
        let [inputs, ..] = model_encodings();
        let layout = BlockLayout::Fp4 {
            block: 32,
            inputs: Some(inputs),
        };
        RecordLayout::new(
            swiglu_shapes(&params(SwigluArithmetic::DEFAULT))
                .map(|[rows, cols]| (rows, cols, layout)),
        )
        .unwrap()
    }

    /// An expert's record: every code, scales of 2^-3 to 2^2.
    fn record(layout: &RecordLayout<BlockLayout>, expert: u16) -> Vec<u8> {
        let seed = usize::from(expert);
        let tensors: Vec<Vec<u8>> = (layout.parts())
            .enumerate()
            .map(|(part, desc)| {
                (0..desc.desc.numel())
                    .map(|i| {
                        let byte =
                            u8::try_from((i * 37 + i / 11 + seed * 101 + part * 7) % 256).unwrap();
                        if part % 2 == 0 { byte } else { 124 + byte % 6 }
                    })
                    .collect()
            })
            .collect();
        layout.pack(tensors.iter().map(Vec::as_slice)).unwrap()
    }

    /// The output of every pick of `route`, in pick order, of experts of `arithmetic`.
    fn outputs<B>(backend: &B, route: &Routing, arithmetic: SwigluArithmetic) -> Vec<u8>
    where
        B: Backend + ReadBack + MoeExperts<Swiglu, BlockFloat> + Clone,
    {
        let (layout, params) = (layout(), params(arithmetic));
        let mut reader = MemoryReader::new();
        reader
            .add(0, &layout, (0..EXPERTS).map(|id| (id, record(&layout, id))))
            .unwrap();
        let store = OnDemand::new(Arc::new(backend.clone()), u32::from(EXPERTS), reader).unwrap();
        let values = super::pattern(ROWS * params.hidden, 9);
        let bytes = super::bytes(DType::BF16, &values);
        let x = backend
            .upload(
                &TensorView::new(TensorDesc::new(DType::BF16, [ROWS, params.hidden]), &bytes)
                    .unwrap(),
            )
            .unwrap();
        let experts = request(&store, 0, &Picks::all(route), Priority::Demand).unwrap();
        let picks = pick_order(&experts).len();
        let mut out = backend.alloc(&params.rows(picks)).unwrap();
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        backend
            .moe_experts(
                &mut batch,
                &params,
                &layout,
                &RecordArithmetic::from([WeightArithmetic::Stored; 3]),
                &x,
                experts,
                &mut out,
            )
            .unwrap();
        queue.commit(batch).wait_host().unwrap();
        backend.read_back(&out).unwrap()
    }

    /// `picks` picks a row, of experts that each row starts at another, of unequal weights.
    fn route(picks: usize) -> Routing {
        let rows = (0..ROWS).map(|row| {
            let ids: Vec<u16> = (0..picks)
                .map(|k| u16::try_from((row * 3 + k) % usize::from(EXPERTS)).unwrap())
                .collect();
            let weights = (0..picks)
                .map(|k| [0.25, 1.5, 0.625, 3.0, 0.125][(row + k) % 5])
                .collect();
            RouteRow { weights, ids }
        });
        Routing {
            rows: rows.collect(),
            ..Routing::default()
        }
    }

    /// Near the CPU's: within the two `bf16` steps that the device's `exp` in SwiGLU carries through the down product.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gathered_fp4_experts_are_the_cpus() {
        let (device, cpu) = (device(), Cpu::new());
        for picks in [1, 6] {
            let route = route(picks);
            let default = SwigluArithmetic::DEFAULT;
            let want = outputs(&cpu, &route, default);
            assert!(want.iter().any(|b| *b != 0), "{picks} picks: zeros");
            same(
                DType::BF16,
                &outputs(&device, &route, default),
                &want,
                2,
                &format!("{picks} picks"),
            );
        }
    }

    /// Routed FP4 experts that weigh each pick's activation by its unequal weight, rounding once or twice: near the CPU's, within the
    /// two `bf16` steps that the device's `exp` in SwiGLU carries through the down product.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn fp4_experts_that_weigh_their_picks_agree_with_the_cpus() {
        let (device, cpu) = (device(), Cpu::new());
        for rounding in [SwigluRounding::Twice, SwigluRounding::Once] {
            let arithmetic = SwigluArithmetic {
                rounding,
                weight: PickWeight::Activation,
            };
            for picks in [1, 6] {
                let route = route(picks);
                let name = format!("{rounding:?}, {picks} picks");
                let want = outputs(&cpu, &route, arithmetic);
                assert!(want.iter().any(|b| *b != 0), "{name}: zeros");
                let got = outputs(&device, &route, arithmetic);
                same(DType::BF16, &got, &want, 2, &name);
            }
        }
    }
}
