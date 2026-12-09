//! Residual streams, plain and hyper-connections, against the CPU backend; and rows that don't depend on the others, on the device.

use rheon_core::{Backend, Completion as _, DType, Queue as _, ReadBack, ir::Mix};
use rheon_layers_residual::{
    HyperArithmetic, HyperConnections, HyperParams, HyperWeights, NormRounding, Plain, PlainParams,
    PlainWeights, Residual, Streams as _,
};
use values::{function_limit, pattern, same};

mod layers;
mod values;

use layers::{noise, read, upload, values as made_up};

type Cpu = rheon_backend_cpu::Backend;
type Cuda = rheon_backend_cuda::Backend;

const DTYPES: [DType; 2] = [DType::F32, DType::BF16];

trait Residuals: Residual<Plain> + Residual<HyperConnections> + ReadBack {}

impl<B: Residual<Plain> + Residual<HyperConnections> + ReadBack> Residuals for B {}

fn hyper(dtype: DType, rounds: usize) -> HyperParams {
    HyperParams {
        dtype,
        hidden: 10,
        streams: 4,
        norm_eps: 1e-6,
        mix_eps: 1e-6,
        rounds,
        arithmetic: HyperArithmetic::DEFAULT,
    }
}

fn hyper_weights<B: Backend>(backend: &B, p: &HyperParams) -> HyperWeights<B> {
    let f32s = |len: usize, seed: usize, scale: f32| {
        upload(backend, DType::F32, &made_up(len, seed, scale))
    };
    HyperWeights {
        norm: f32s(p.hidden, 7, 120.0),
        mix: f32s(p.mixes() * p.streams * p.hidden, 11, 300.0),
        base: f32s(p.mixes(), 13, 200.0),
        scale: f32s(3, 17, 60.0),
    }
}

/// What a sublayer's mix and write-back are: the input, the write-back weights, the stream-mixing matrices and the streams after it.
const PARTS: [(&str, bool); 4] = [
    ("input", true),
    ("post", false),
    ("comb", false),
    ("streams", true),
];

/// Starts the streams of `rows` rows, then runs two sublayers whose outputs are made up between their enter and exit, so that the
/// second's streams differ, and merges: each sublayer's [`PARTS`], then the merged rows.
fn hyper_layer<B: Residuals>(backend: &B, p: &HyperParams, rows: usize) -> Vec<Vec<u8>> {
    let w = hyper_weights(backend, p);
    let size = p.dtype.size_bytes();
    let x = upload(backend, p.dtype, &pattern(rows * p.hidden, 3));
    let streams = || noise(backend, rows * p.streams * p.hidden * size);
    let mut all = [streams(), streams(), streams()];
    let mut merged = noise(backend, rows * p.hidden * size);
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let mut kept = Vec::new();
    Residual::<HyperConnections>::start(backend, &mut batch, p, &x, &mut all[0]).unwrap();
    for (layer, seed) in [(0, 5), (1, 9)] {
        let output = upload(backend, p.dtype, &pattern(rows * p.hidden, seed));
        let mut input = noise(backend, rows * p.hidden * size);
        let (before, after) = all.split_at_mut(layer + 1);
        let mix = Residual::<HyperConnections>::enter(
            backend,
            &mut batch,
            p,
            &w,
            &before[layer],
            None,
            &mut input,
        )
        .unwrap();
        Residual::<HyperConnections>::exit(
            backend,
            &mut batch,
            p,
            &before[layer],
            &output,
            &mix,
            &mut after[0],
        )
        .unwrap();
        let Mix::Buffers(mix) = mix else {
            panic!("a hyper-connection keeps its mix")
        };
        kept.push((input, mix));
    }
    Residual::<HyperConnections>::merge(
        backend,
        &mut batch,
        p,
        &w.norm,
        &all[2],
        None,
        &mut merged,
    )
    .unwrap();
    queue.commit(batch).wait_host().unwrap();
    let mut out = Vec::new();
    for ((input, mix), streams) in kept.iter().zip(&all[1..]) {
        out.extend([
            read(backend, input),
            read(backend, &mix[0]),
            read(backend, &mix[1]),
            read(backend, streams),
        ]);
    }
    out.push(read(backend, &merged));
    out
}

#[test]
#[ignore = "needs a CUDA device"]
fn hyper_connections_agree_with_the_cpus() {
    let (cuda, cpu) = (Cuda::new().unwrap(), Cpu::new());
    for dtype in DTYPES {
        for rounds in [0, 1, 3, 20] {
            let p = hyper(dtype, rounds);
            let (got, want) = (hyper_layer(&cuda, &p, 5), hyper_layer(&cpu, &p, 5));
            let parts = PARTS.iter().chain(&PARTS).chain(&[("merged", true)]);
            for (at, ((part, activations), (got, want))) in
                parts.zip(got.iter().zip(&want)).enumerate()
            {
                // `exp` in each sigmoid and softmax is the device's own, and a mix that moves a step moves what it weighs.
                let (kind, limit) = if *activations {
                    (dtype, 4 * function_limit(dtype))
                } else {
                    (DType::F32, 4 * function_limit(DType::F32))
                };
                same(
                    kind,
                    got,
                    want,
                    limit,
                    &format!("{dtype:?}, {rounds} rounds, {part} {at}"),
                );
            }
        }
    }
}

/// A row's bytes are the same alone as among others.
#[test]
#[ignore = "needs a CUDA device"]
fn a_row_does_not_depend_on_the_others() {
    let cuda = Cuda::new().unwrap();
    for dtype in DTYPES {
        let p = hyper(dtype, 3);
        let all = hyper_layer(&cuda, &p, 5);
        let one = hyper_layer(&cuda, &p, 1);
        for (all, one) in all.iter().zip(&one) {
            assert_eq!(all[..one.len()], one[..], "{dtype:?}");
        }
    }
}

fn plain_layer<B: Residuals>(backend: &B, p: &PlainParams, rows: usize) -> [Vec<u8>; 3] {
    let size = p.dtype.size_bytes();
    let w = PlainWeights {
        norm: upload(backend, DType::F32, &made_up(p.hidden, 7, 120.0)),
    };
    let x = upload(backend, p.dtype, &pattern(rows * p.hidden, 3));
    let output = upload(backend, p.dtype, &pattern(rows * p.hidden, 5));
    let [mut streams, mut next, mut input, mut merged] =
        [(); 4].map(|()| noise(backend, rows * p.hidden * size));
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    Residual::<Plain>::start(backend, &mut batch, p, &x, &mut streams).unwrap();
    let mix =
        Residual::<Plain>::enter(backend, &mut batch, p, &w, &streams, None, &mut input).unwrap();
    let Mix::Unit = mix else {
        panic!("a plain residual keeps no mix")
    };
    Residual::<Plain>::exit(backend, &mut batch, p, &streams, &output, &mix, &mut next).unwrap();
    Residual::<Plain>::merge(backend, &mut batch, p, &w.norm, &next, None, &mut merged).unwrap();
    queue.commit(batch).wait_host().unwrap();
    [&input, &next, &merged].map(|b| read(backend, b))
}

/// A copy, a norm and a sum: the CPU's bytes.
#[test]
#[ignore = "needs a CUDA device"]
fn plain_residuals_equal_the_cpus() {
    let (cuda, cpu) = (Cuda::new().unwrap(), Cpu::new());
    for dtype in DTYPES {
        for rounding in [NormRounding::Twice, NormRounding::Once] {
            let p = PlainParams {
                dtype,
                hidden: 37,
                norm_eps: 1e-5,
                rounding,
            };
            assert_eq!(p.count(), 1);
            let (got, want) = (plain_layer(&cuda, &p, 4), plain_layer(&cpu, &p, 4));
            for (got, want) in got.iter().zip(&want) {
                same(dtype, got, want, 0, &format!("{dtype:?}, {rounding:?}"));
            }
        }
    }
}

/// An exit then an enter, fused or not, give the same bytes.
#[test]
#[ignore = "needs a CUDA device"]
fn a_step_is_an_exit_then_an_enter() {
    let cuda = Cuda::new().unwrap();
    let p = hyper(DType::BF16, 3);
    let (rows, size) = (3, p.dtype.size_bytes());
    let w = hyper_weights(&cuda, &p);
    let x = upload(&cuda, p.dtype, &pattern(rows * p.hidden, 3));
    let output = upload(&cuda, p.dtype, &pattern(rows * p.hidden, 5));
    let run = |fused: bool| {
        let [mut streams, mut next] =
            [(); 2].map(|()| noise(&cuda, rows * p.streams * p.hidden * size));
        let [mut input, mut again] = [(); 2].map(|()| noise(&cuda, rows * p.hidden * size));
        let queue = cuda.new_queue().unwrap();
        let mut batch = queue.batch();
        Residual::<HyperConnections>::start(&cuda, &mut batch, &p, &x, &mut streams).unwrap();
        let mix = Residual::<HyperConnections>::enter(
            &cuda, &mut batch, &p, &w, &streams, None, &mut input,
        )
        .unwrap();
        if fused {
            Residual::<HyperConnections>::step(
                &cuda, &mut batch, &p, &w, &streams, &output, &mix, &mut next, &mut again,
            )
            .unwrap();
        } else {
            Residual::<HyperConnections>::exit(
                &cuda, &mut batch, &p, &streams, &output, &mix, &mut next,
            )
            .unwrap();
            Residual::<HyperConnections>::enter(&cuda, &mut batch, &p, &w, &next, None, &mut again)
                .unwrap();
        }
        queue.commit(batch).wait_host().unwrap();
        [read(&cuda, &next), read(&cuda, &again)]
    };
    assert_eq!(run(true), run(false));
}
