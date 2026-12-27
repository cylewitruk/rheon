//! Gradient and optimizer calls through the public device traits, compared to the CPU.
use std::{assert_matches, num::NonZeroUsize, ops::Range};

use rheon_core::{
    Backend, CacheRows, DType, Dense, Error, ReadBack, TensorDesc, WeightArithmetic, ir::Mix,
};
use rheon_layers::{
    attn::{
        AttendBack, AttendGradients, AttendParams, Channels, Combining, KeyedGradients, KeyedRows,
        Pairs, RotateBack, RotateParams, ScoreStep, Sources, Span, Weighting, sources::Window,
    },
    base::{
        AdamParams, AdamStep, AddGradient, Binary, Contribution, ElementwiseBack, LinearBack,
        LinearGrad, LowRankBack, LowRankOuts, LowRankStacked, NormParams, RmsNormBack,
        RmsNormOnceBack, TokenStatsBack, Unary, load,
    },
    ffn::{SwigluArithmetic, SwigluBack, SwigluParams, SwigluRounding},
    residual::{NormRounding, Plain, PlainParams, PlainWeights, ResidualBack},
};

use super::Pair;
use crate::{
    device,
    values::{self, TYPES, near, pattern},
};

/// Run the same gradient fixtures on either device or the CPU stand-in.
#[macro_export]
macro_rules! backward_ops {
    ($pair:expr $(, #[$attr:meta])* $(,)?) => {
        $crate::tests_on! {
            [$(#[$attr])*] $pair, [$crate::ops::backward]:
            products_fold_in_order,
            adam_steps_both_moments,
            token_statistics_and_gradients,
            low_rank_backward_and_saved_h,
            attention_and_rotations,
            layers_and_activations,
            rms_gradient_uses_forward_inverse,
            swiglu_up_gradient_uses_forward_factor,
            attention_replays_cancelling_distance_bias,
            plain_residual_gradients,
        }
    };
}

/// Matrix gradients continue across calls. Inputs use the forward type and gradients stay wide.
pub fn products_fold_in_order<D, C>(p: &Pair<D, C>)
where
    D: ReadBack + LinearBack<Dense> + LinearGrad + AddGradient,
    C: ReadBack + LinearBack<Dense> + LinearGrad + AddGradient,
{
    for t in TYPES {
        for stored in TYPES {
            for arithmetic in [
                WeightArithmetic::Stored,
                WeightArithmetic::Fused,
                WeightArithmetic::Rounded,
            ] {
                let got = products(&p.device, t, stored, arithmetic);
                let want = products(&p.cpu, t, stored, arithmetic);
                assert_eq!(values::bits(&got), values::bits(&want));
            }
        }
    }
}

/// Run an uneven projection, accumulating into nonzero input and weight gradients.
fn products<B: ReadBack + LinearBack<Dense> + LinearGrad + AddGradient>(
    b: &B,
    t: DType,
    stored: DType,
    arithmetic: WeightArithmetic,
) -> Vec<f32> {
    let (inputs, outputs) = (37, 19);
    let w = device::matrix(b, stored, [outputs, inputs], &pattern(inputs * outputs, 1));
    let mut dx = device::upload(b, DType::F32, &pattern(7 * inputs, 5));
    let mut fold = b.fold(outputs, inputs).unwrap();
    let dw = device::run(b, |batch| {
        for rows in [3, 7] {
            let x = device::upload(b, t, &pattern(rows * inputs, 2));
            let dy = device::upload(b, DType::F32, &pattern(rows * outputs, 3));
            b.linear_grad(batch, t, &x, &dy, &mut fold)?;
            if rows == 7 {
                b.linear_back(batch, t, arithmetic, &w, &dy, Contribution::added(&mut dx))?;
                let extra = device::upload(b, DType::F32, &pattern(7 * inputs, 4));
                b.add_gradient(batch, &extra, &mut dx)?;
            }
        }
        b.finish(batch, fold)
    })
    .unwrap();
    [dx, dw]
        .iter()
        .flat_map(|v| device::read(b, DType::F32, v))
        .collect()
}

/// Check both interpolation branches, updated moments and parameter order.
pub fn adam_steps_both_moments<D: ReadBack + AdamStep, C: ReadBack + AdamStep>(p: &Pair<D, C>) {
    for beta in [0.9, 0.3] {
        near(&step(&p.device, beta), &step(&p.cpu, beta), 1e-6, "Adam");
    }
}

/// A step with initialized moments and a partial last threadgroup.
fn step<B: ReadBack + AdamStep>(b: &B, beta: f64) -> Vec<f32> {
    let n = 259;
    let inputs = [1, 2, 3, 4].map(|i| {
        let mut x = pattern(n, i);
        if i == 4 {
            for v in &mut x {
                *v = v.abs();
            }
        }
        device::upload(b, DType::F32, &x)
    });
    let mut outputs = [(); 3].map(|()| device::f32s(b, n));
    let params = AdamParams {
        rate: 0.01,
        betas: [beta, 0.99],
        eps: 1e-8,
        step: 7,
    };
    device::run(b, |batch| {
        b.adam_step(batch, &params, inputs.each_ref(), outputs.each_mut())
    })
    .unwrap();
    outputs
        .iter()
        .flat_map(|v| device::read(b, DType::F32, v))
        .collect()
}

/// A bounded input avoids saturating the attention softmax.
fn input<B: Backend>(b: &B, t: DType, n: usize, seed: usize) -> B::Buffer {
    device::upload(b, t, &values::around(n, seed, 0.75))
}

/// Forward statistics and both gradient seeds, including invalid targets.
pub fn token_statistics_and_gradients<
    D: ReadBack + TokenStatsBack,
    C: ReadBack + TokenStatsBack,
>(
    pair: &Pair<D, C>,
) {
    for t in TYPES {
        near(
            &stats(&pair.device, t),
            &stats(&pair.cpu, t),
            2e-6,
            "token statistics",
        );
    }
    masked_stats(&pair.device);
    masked_stats(&pair.cpu);
}

/// A masked row contributes positive zero even when the logits are nonfinite.
fn masked_stats<B: ReadBack + TokenStatsBack>(b: &B) {
    let logits = device::upload(b, DType::F32, &[f32::NAN, f32::INFINITY]);
    let ids = load::u32s(b, &[0]).unwrap();
    let seeds = device::upload(b, DType::F32, &[-0.0, 0.0]);
    let mut dx = device::upload(b, DType::F32, &[-0.0, -0.0]);
    device::run(b, |batch| {
        b.token_stats_back(
            batch,
            DType::F32,
            2,
            [&logits, &ids],
            &seeds,
            Contribution::added(&mut dx),
        )
    })
    .unwrap();
    assert_eq!(device::read_bytes(b, &dx), [0; 8]);
}

/// Check log probability and log sum on unequal rows.
fn stats<B: ReadBack + TokenStatsBack>(b: &B, t: DType) -> Vec<f32> {
    let width = 1031;
    let x = input(b, t, 3 * width, 12);
    let ids = load::u32s(b, &[0, 1030, 7]).unwrap();
    let dy = device::upload(b, DType::F32, &[0.0, 0.0, -0.5, 0.0, 0.25, 0.375]);
    let mut s = device::f32s(b, 6);
    let mut dx = input(b, DType::F32, 3 * width, 9);
    device::run(b, |batch| {
        b.token_stats(batch, t, width, [&x, &ids], &mut s)?;
        b.token_stats_back(
            batch,
            t,
            width,
            [&x, &ids],
            &dy,
            Contribution::added(&mut dx),
        )
    })
    .unwrap();

    let bad = load::u32s(b, &[0, 1031, 7]).unwrap();
    assert_matches!(
        device::run(b, |batch| b.token_stats(
            batch,
            t,
            width,
            [&x, &bad],
            &mut s
        ))
        .unwrap_err()
        .primary(),
        Error::Mismatch(_)
    );
    assert_matches!(
        device::run(b, |batch| b.token_stats_back(
            batch,
            t,
            width,
            [&x, &bad],
            &dy,
            Contribution::added(&mut dx)
        ))
        .unwrap_err()
        .primary(),
        Error::Mismatch(_)
    );
    [s, dx]
        .iter()
        .flat_map(|v| device::read(b, DType::F32, v))
        .collect()
}

/// Reusing or recomputing h gives the same folds and input gradients.
pub fn low_rank_backward_and_saved_h<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + LowRankBack + LowRankStacked,
    C: ReadBack + LowRankBack + LowRankStacked,
{
    for t in TYPES {
        near(&rank(&pair.device, t), &rank(&pair.cpu, t), 1e-6, "adapter");
    }
}

/// Mixed ranks on one input. Also exercise the frozen adapter's input-only gradient.
#[expect(
    clippy::many_single_char_names,
    reason = "tensor names in the equations"
)]
fn rank<B: ReadBack + LowRankBack + LowRankStacked>(b: &B, t: DType) -> Vec<f32> {
    let x = input(b, t, 5 * 17, 1);
    let a = input(b, DType::F32, 3 * 17, 2);
    let a2 = input(b, DType::F32, 17, 3);
    let w = input(b, DType::F32, 11 * 3, 4);
    let dy = input(b, DType::F32, 5 * 11, 5);
    let [
        mut h,
        mut other,
        mut remade,
        mut g,
        mut dh,
        mut dx,
        mut frozen,
        mut y,
        mut plain,
    ] = [15, 5, 15, 55, 15, 85, 85, 55, 55].map(|n| device::f32s(b, n));
    let [mut first, mut second, mut third] = [5, 15, 5].map(|n| device::f32s(b, n));
    let settings = (3, 0.67);
    device::run(b, |batch| {
        b.low_rank_down(
            batch,
            t,
            &x,
            &[(&a, 3), (&a2, 1)],
            &mut [&mut h, &mut other],
        )?;
        b.low_rank_down(
            batch,
            t,
            &x,
            &[(&a2, 1), (&a, 3), (&a2, 1)],
            &mut [&mut first, &mut second, &mut third],
        )?;
        b.low_rank_up(batch, &h, &w, settings, &mut y)?;
        b.low_rank(batch, t, &x, [&a, &w], settings, &mut plain)?;
        b.low_rank_back(
            batch,
            t,
            [&x, &dy],
            [&a, &w],
            settings,
            LowRankOuts {
                h: Some(&mut remade),
                folds: Some([&mut g, &mut dh]),
                dx: Some(Contribution::written(&mut dx)),
            },
        )?;
        b.low_rank_back(
            batch,
            t,
            [&x, &dy],
            [&a, &w],
            settings,
            LowRankOuts {
                h: None,
                folds: None,
                dx: Some(Contribution::written(&mut frozen)),
            },
        )
    })
    .unwrap();
    for (left, right) in [
        (&first, &other),
        (&second, &h),
        (&third, &other),
        (&h, &remade),
        (&dx, &frozen),
        (&y, &plain),
    ] {
        assert_eq!(device::read_bytes(b, left), device::read_bytes(b, right));
    }
    [h, other, g, dh, dx, y]
        .iter()
        .flat_map(|v| device::read(b, DType::F32, v))
        .collect()
}

/// Test split cache spans, separate sequences, grouped heads, score steps and sinks.
pub fn attention_and_rotations<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + AttendBack<ReadCase> + RotateBack,
    C: ReadBack + AttendBack<ReadCase> + RotateBack,
{
    for t in TYPES {
        for case in [
            ReadCase::Split,
            ReadCase::Blocks,
            ReadCase::Budget,
            ReadCase::Dense,
            ReadCase::Gaps,
            ReadCase::Offset,
            ReadCase::Plain,
            ReadCase::Empty,
        ] {
            let actual = attention(&pair.device, t, case, None);
            let expected = attention(&pair.cpu, t, case, None);
            near(&actual, &expected, 2e-5, "attention");

            if case == ReadCase::Dense {
                // An identity score step forces the tiled reduction with the same arithmetic.
                let tiled = attention(&pair.device, t, case, Some(Unary::Copy));
                assert_eq!(actual.len(), tiled.len());
                for (i, (a, b)) in actual.iter().zip(tiled).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "dense attention {t:?} at {i}");
                }
            }
        }
    }
}

/// Cache layouts and score paths exercised by the shared attention fixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadCase {
    /// Nonadjacent spans, steps and sink.
    Split,
    /// Two complete dot blocks and a short tail, with shared keys across both boundaries.
    Blocks,
    /// One extra key crosses the dot budget. The second sequence also needs grouped carries.
    Budget,
    /// Plain causal reads split across row blocks, then across uneven head groups.
    Dense,
    /// A zero-row sequence followed by empty rows and repeated, disjoint reads.
    Gaps,
    /// The same number of equal scores as Gaps, in one range for normalization.
    Packed,
    /// A long contiguous cache beginning at a nonzero offset.
    Offset,
    /// One key head shared by all query heads, without score steps or a sink.
    Plain,
    /// A window of zero.
    Empty,
}

impl Sources for ReadCase {
    type Params = Self;

    fn reads(case: &Self, place: usize, out: &mut Vec<Range<usize>>) {
        match case {
            Self::Gaps | Self::Packed if place < 5 || place.is_multiple_of(2) => {}
            // Visit the newest keys first and count the last one twice.
            Self::Gaps => {
                out.extend([place - 1..place + 1, place - 5..place - 3, place..place + 1]);
            }
            _ => Window::reads(&case.shape().1, place, out),
        }
    }

    fn window(case: &Self) -> Option<NonZeroUsize> {
        Window::window(&case.shape().1)
    }

    fn read_the_step(case: &Self) -> bool {
        Window::read_the_step(&case.shape().1)
    }
}

impl ReadCase {
    /// Start from nonzero gradients, either replacing or adding to each sequence.
    fn additions(self) -> [bool; 2] {
        match self {
            Self::Plain | Self::Gaps => [false, false],
            Self::Blocks | Self::Budget => [false, true],
            _ => [true, true],
        }
    }

    /// Retained length, window, key heads and query rows per sequence.
    fn shape(self) -> (usize, usize, usize, [usize; 2]) {
        match self {
            Self::Split => (7, 5, 2, [2, 3]),
            Self::Blocks => (139, 7, 2, [65, 131]),
            // Three blocks per group put the middle carry at a nonzero key offset.
            Self::Budget => (12000, 4370, 5, [24, 139]),
            Self::Dense => (4371, 4371, 5, [65, 32]),
            Self::Gaps => (9, 6, 2, [0, 4]),
            Self::Packed => (9, 5, 2, [0, 4]),
            Self::Offset => (1031, 1029, 4, [2, 3]),
            Self::Plain => (9, 7, 1, [2, 3]),
            Self::Empty => (7, 0, 1, [2, 3]),
        }
    }

    /// Cache spans for either keys or values.
    fn parts<B: Backend>(
        self,
        buffer: &B::Buffer,
        start: usize,
        held: usize,
    ) -> Vec<CacheRows<'_, B>> {
        match self {
            ReadCase::Split => vec![
                CacheRows {
                    buffer,
                    start: 0,
                    rows: 4,
                },
                CacheRows {
                    buffer,
                    start: 5,
                    rows: held - 4,
                },
            ],
            ReadCase::Offset | ReadCase::Dense => vec![CacheRows {
                buffer,
                start,
                rows: held,
            }],
            _ => vec![CacheRows {
                buffer,
                start: 0,
                rows: held,
            }],
        }
    }

    /// Score operations, including the backend-specific sigmoid replay.
    fn combining<'a, B: Backend>(
        self,
        sink: &'a B::Buffer,
        slopes: &'a B::Buffer,
    ) -> Combining<'a, B> {
        let steps = match self {
            ReadCase::Split | ReadCase::Blocks => vec![
                ScoreStep::Each(Unary::Tanh),
                ScoreStep::Distance(slopes),
                ScoreStep::Offset(sink),
                ScoreStep::Each(Unary::Clamp {
                    low: Some(-0.8),
                    high: Some(0.9),
                }),
            ],
            ReadCase::Budget => vec![ScoreStep::Offset(sink), ScoreStep::Distance(slopes)],
            ReadCase::Offset => vec![
                ScoreStep::Each(Unary::Scale(0.7)),
                ScoreStep::Each(Unary::Relu),
                ScoreStep::Each(Unary::Silu),
                ScoreStep::Each(Unary::Sigmoid),
            ],
            _ => vec![],
        };
        Combining {
            steps,
            sink: matches!(self, ReadCase::Split).then_some(sink),
            weighting: Weighting::Wide,
        }
    }
}

/// Rotation applied to the query gradient from every read case.
fn rotation_params(dtype: DType, heads: usize) -> RotateParams {
    RotateParams {
        dtype,
        dim: 10,
        rotated: 8,
        channels: Channels::Last,
        pairs: Pairs::Adjacent,
        heads,
        stride: 2,
    }
}

/// A read with uneven channels that crosses both the leaf and run boundaries.
#[expect(
    clippy::many_single_char_names,
    reason = "tensor names in the equations"
)]
fn attention<B: ReadBack + AttendBack<ReadCase> + RotateBack>(
    b: &B,
    t: DType,
    case: ReadCase,
    extra: Option<Unary>,
) -> Vec<f32> {
    let (held, _, key_heads, lengths) = case.shape();
    let p = AttendParams {
        dtype: t,
        heads: if key_heads == 5 { 10 } else { 4 },
        key_heads,
        key: 10,
        value: 9,
        scale: 0.4,
    };
    let k = input(b, t, (held + 2) * key_heads * p.key, 7);
    let v = input(b, t, (held + 2) * key_heads * p.value, 8);
    let rows = lengths.iter().sum();
    let queries = rows * p.heads * p.key;
    let outputs = rows * p.heads * p.value;
    let first = if case == ReadCase::Dense { 0 } else { 13 };
    let seq = lengths.map(|rows| KeyedRows {
        start: held + first - rows,
        first,
        rows,
        keys: case.parts::<B>(&k, 1, held),
        values: case.parts::<B>(&v, 2, held),
    });
    // Metal forward accepts one range. With zero queries, five keys in one
    // range give exactly the same maximum and sum as five visits across three ranges.
    let (q, forward) = if case == ReadCase::Gaps {
        (device::upload(b, t, &vec![0.0; queries]), ReadCase::Packed)
    } else {
        (input(b, t, queries, 11), case)
    };
    let dy = input(b, DType::F32, outputs, 3);
    let sink = input(b, DType::F32, p.heads, 2);
    let slopes = [
        0.0005, -0.0004, 0.0001, 0.0, -0.0002, 0.0003, -0.0001, 0.0002, 0.0004, -0.0003,
    ];
    let slopes = device::upload(b, DType::F32, &slopes[..p.heads]);
    let mut c = case.combining::<B>(&sink, &slopes);
    c.steps.extend(extra.map(ScoreStep::Each));

    let mut norm = b.alloc(&b.norms(&p, rows)).unwrap();
    let mut y = b.alloc(&TensorDesc::new(t, [outputs])).unwrap();
    let mut plain = b.alloc(&TensorDesc::new(t, [outputs])).unwrap();
    let mut dq = input(b, DType::F32, queries, 2);
    let mut kv =
        [(); 2].map(|()| [p.key, p.value].map(|d| input(b, DType::F32, held * key_heads * d, 7)));
    let mut only_values = [(); 2].map(|()| input(b, DType::F32, held * key_heads * p.value, 7));
    let mut rotated = input(b, DType::F32, queries, 1);
    let freq = input(b, DType::F32, 4, 8);
    let rotation = rotation_params(t, p.heads);
    let spans = [(3, lengths[0]), (9, lengths[1])].map(|(start, rows)| Span { start, rows });
    device::run(b, |batch| {
        b.attend(batch, &p, &forward, &c, &q, &seq, &mut plain)?;
        b.attend_normalized(batch, &p, &forward, &c, &q, &seq, &mut y, &mut norm)?;
        let adds = case.additions();
        let sequences = kv
            .iter_mut()
            .zip(adds)
            .map(|([k, v], add)| KeyedGradients {
                keys: Some(Contribution { out: k, add }),
                values: Some(Contribution { out: v, add }),
            })
            .collect();
        let g = AttendGradients {
            queries: Some(Contribution {
                out: &mut dq,
                add: matches!(case, ReadCase::Split | ReadCase::Blocks | ReadCase::Dense),
            }),
            sequences,
        };
        b.attend_back(batch, &p, &case, &c, [&q, &norm], &seq, &dy, g)?;
        let values = AttendGradients {
            queries: None,
            sequences: only_values
                .iter_mut()
                .zip(adds)
                .map(|(out, add)| KeyedGradients {
                    keys: None,
                    values: Some(Contribution { out, add }),
                })
                .collect(),
        };
        b.attend_back(batch, &p, &case, &c, [&q, &norm], &seq, &dy, values)?;

        b.rotate_back(
            batch,
            &rotation,
            &freq,
            &spans,
            &dq,
            Contribution::added(&mut rotated),
        )
    })
    .unwrap();
    assert_eq!(device::read_bytes(b, &plain), device::read_bytes(b, &y));
    for ([_, all], only) in kv.iter().zip(&only_values) {
        assert_eq!(device::read_bytes(b, all), device::read_bytes(b, only));
    }
    [dq, rotated]
        .iter()
        .chain(kv.iter().flatten())
        .flat_map(|v| device::read(b, DType::F32, v))
        .collect()
}

/// Rows that read the first cache position, including at a distance.
pub struct FirstKey;

impl Sources for FirstKey {
    type Params = ();

    fn reads((): &(), _: usize, out: &mut Vec<Range<usize>>) {
        out.push(0..1);
    }

    fn window((): &()) -> Option<NonZeroUsize> {
        None
    }

    fn read_the_step((): &()) -> bool {
        false
    }
}

/// A single visible key's value receives the whole gradient when score bias nearly cancels its dot.
pub fn attention_replays_cancelling_distance_bias<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + AttendBack<FirstKey>,
    C: ReadBack + AttendBack<FirstKey>,
{
    fn check<B: ReadBack + AttendBack<FirstKey>>(backend: &B) {
        let params = AttendParams {
            dtype: DType::F32,
            heads: 1,
            key_heads: 1,
            key: 1,
            value: 1,
            scale: 1.,
        };
        let query = device::upload(backend, DType::F32, &[1.0]);
        let key = device::upload(backend, DType::F32, &[-50_331_656.0]);
        let value = device::upload(backend, DType::F32, &[3.0]);
        let slope = device::upload(backend, DType::F32, &[16_777_218.0]);
        let dy = device::upload(backend, DType::F32, &[0.5]);
        let span = |buffer| CacheRows {
            buffer,
            start: 0,
            rows: 1,
        };
        let sequences = [KeyedRows {
            start: 3,
            rows: 1,
            first: 0,
            keys: vec![span(&key)],
            values: vec![span(&value)],
        }];
        let combining = Combining {
            steps: vec![ScoreStep::Distance(&slope)],
            sink: None,
            weighting: Weighting::Wide,
        };
        let mut out = device::f32s(backend, 1);
        let mut dv = device::f32s(backend, 1);
        let mut norms = backend.alloc(&backend.norms(&params, 1)).unwrap();
        device::run(backend, |batch| {
            backend.attend_normalized(
                batch,
                &params,
                &(),
                &combining,
                &query,
                &sequences,
                &mut out,
                &mut norms,
            )?;
            let gradients = AttendGradients {
                queries: None,
                sequences: vec![KeyedGradients {
                    keys: None,
                    values: Some(Contribution::written(&mut dv)),
                }],
            };
            backend.attend_back(
                batch,
                &params,
                &(),
                &combining,
                [&query, &norms],
                &sequences,
                &dy,
                gradients,
            )
        })
        .unwrap();
        assert_eq!(
            device::read_bytes(backend, &out),
            device::read_bytes(backend, &value)
        );
        assert_eq!(
            device::read_bytes(backend, &dv),
            device::read_bytes(backend, &dy)
        );
    }
    check(&pair.device);
    check(&pair.cpu);
}

/// A zero input at the only seeded column removes the inner term from the RMS gradient.
pub fn rms_gradient_uses_forward_inverse<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + RmsNormBack + RmsNormOnceBack,
    C: ReadBack + RmsNormBack + RmsNormOnceBack,
{
    fn check<B: ReadBack + RmsNormBack + RmsNormOnceBack>(b: &B) {
        for width in [4096, 4097] {
            let p = NormParams {
                dtype: DType::F32,
                width,
                eps: 1e-5,
            };
            let mut values = vec![1.0; width];
            values[0] = 4096.0;
            values[1] = 0.0;
            let x = device::upload(b, DType::F32, &values);
            let weight = device::upload(b, DType::F32, &vec![1.0; width]);
            let mut seed = vec![0.0; width];
            seed[1] = 1.0;
            let dy = device::upload(b, DType::F32, &seed);
            let mut y = device::f32s(b, width);
            let mut dx = device::f32s(b, width);

            for (once, weight) in [(false, Some(&weight)), (true, Some(&weight)), (true, None)] {
                device::run(b, |batch| {
                    if once {
                        b.rms_norm_once(batch, &p, weight, &x, &mut y)?;
                        b.rms_norm_once_back(
                            batch,
                            &p,
                            weight,
                            &x,
                            &dy,
                            Contribution::written(&mut dx),
                        )
                    } else {
                        let weight = weight.unwrap();
                        b.rms_norm(batch, &p, weight, &x, &mut y)?;
                        b.rms_norm_back(batch, &p, weight, &x, &dy, Contribution::written(&mut dx))
                    }
                })
                .unwrap();
                let inverse = device::read(b, DType::F32, &y)[2];
                let derivative = device::read(b, DType::F32, &dx)[1];
                assert_eq!(
                    derivative.to_bits(),
                    inverse.to_bits(),
                    "width {width}, once {once}"
                );
            }
        }
    }
    check(&pair.device);
    check(&pair.cpu);
}

/// Unit up activations and seeds expose the exact SiLU factor used for the up gradient.
pub fn swiglu_up_gradient_uses_forward_factor<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + SwigluBack,
    C: ReadBack + SwigluBack,
{
    fn check<B: ReadBack + SwigluBack>(b: &B) {
        let gates = [-3.0, -1.0, -0.1, 0.1, 1.0, 3.0];
        let gate = device::upload(b, DType::F32, &gates);
        let seed = device::upload(b, DType::F32, &[1.0; 6]);
        for rounding in [SwigluRounding::Once, SwigluRounding::Twice] {
            let mut p = SwigluParams {
                dtype: DType::F32,
                hidden: 1,
                intermediate: gates.len(),
                clamp: None,
                stacked: false,
                arithmetic: SwigluArithmetic::DEFAULT,
            };
            p.arithmetic.rounding = rounding;
            let mut out = device::f32s(b, gates.len());
            let mut dgate = device::f32s(b, gates.len());
            let mut dup = device::f32s(b, gates.len());
            device::run(b, |batch| {
                b.swiglu(batch, &p, &gate, &seed, &mut out)?;
                b.swiglu_back(
                    batch,
                    &p,
                    [&gate, &seed],
                    &seed,
                    [
                        Contribution::written(&mut dgate),
                        Contribution::written(&mut dup),
                    ],
                )
            })
            .unwrap();
            assert_eq!(device::read_bytes(b, &dup), device::read_bytes(b, &out));
        }
    }
    check(&pair.device);
    check(&pair.cpu);
}

/// Gradients of activations, scaling, normalizations and gated feed projections.
pub fn layers_and_activations<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + ElementwiseBack + SwigluBack + RmsNormBack + RmsNormOnceBack,
    C: ReadBack + ElementwiseBack + SwigluBack + RmsNormBack + RmsNormOnceBack,
{
    for t in TYPES {
        near(
            &layers(&pair.device, t),
            &layers(&pair.cpu, t),
            1e-5,
            "layers",
        );
    }
}

/// Record into nonzero destinations and exercise both SwiGLU roundings.
#[expect(
    clippy::many_single_char_names,
    reason = "tensor names in the equations"
)]
fn layers<B: ReadBack + ElementwiseBack + SwigluBack + RmsNormBack + RmsNormOnceBack>(
    b: &B,
    t: DType,
) -> Vec<f32> {
    let p = NormParams {
        dtype: t,
        width: 33,
        eps: 1e-5,
    };
    let n = 33 * 6;
    let x = input(b, t, n, 4);
    let z = input(b, t, n, 2);
    let s = input(b, t, 6, 8);
    let w = input(b, DType::F32, 33, 12);
    let grouped = input(b, DType::F32, 66, 11);
    let dy = input(b, DType::F32, n, 3);
    let mut da = input(b, DType::F32, n, 5);
    let mut db = input(b, DType::F32, n, 6);
    let mut ds = device::f32s(b, 6);
    device::run(b, |batch| {
        b.rms_norm_back(batch, &p, &w, &x, &dy, Contribution::written(&mut da))?;
        for weight in [None, Some(&grouped)] {
            b.rms_norm_once_back(batch, &p, weight, &x, &dy, Contribution::added(&mut db))?;
        }
        for op in [
            Unary::Copy,
            Unary::Offset(0.5),
            Unary::Scale(0.61),
            Unary::Square,
            Unary::Sigmoid,
            Unary::Tanh,
            Unary::Silu,
            Unary::Relu,
            Unary::Clamp {
                low: Some(-0.5),
                high: Some(0.25),
            },
        ] {
            b.unary_back(batch, t, op, &x, &dy, Contribution::added(&mut da))?;
        }
        for op in [Binary::Add, Binary::Multiply] {
            b.binary_back(
                batch,
                t,
                op,
                [&x, &z],
                &dy,
                [
                    Some(Contribution::added(&mut da)),
                    Some(Contribution::added(&mut db)),
                ],
            )?;
        }
        b.scale_rows_back(
            batch,
            t,
            33,
            [&s, &x],
            &dy,
            [
                Some(Contribution::added(&mut da)),
                Some(Contribution::written(&mut ds)),
            ],
        )?;
        for clamp in [None, Some(0.5)] {
            for rounding in [SwigluRounding::Once, SwigluRounding::Twice] {
                let arithmetic = SwigluArithmetic {
                    rounding,
                    ..SwigluArithmetic::DEFAULT
                };
                let params = SwigluParams {
                    dtype: t,
                    hidden: 17,
                    intermediate: 33,
                    clamp,
                    stacked: false,
                    arithmetic,
                };
                b.swiglu_back(
                    batch,
                    &params,
                    [&x, &z],
                    &dy,
                    [Contribution::added(&mut da), Contribution::added(&mut db)],
                )?;
            }
        }
        Ok(())
    })
    .unwrap();
    [da, db, ds]
        .iter()
        .flat_map(|v| device::read(b, DType::F32, v))
        .collect()
}

/// The plain residual splits and joins contributions, including an absent input branch.
pub fn plain_residual_gradients<D, C>(pair: &Pair<D, C>)
where
    D: ReadBack + ResidualBack<Plain>,
    C: ReadBack + ResidualBack<Plain>,
{
    for dtype in TYPES {
        for rounding in [NormRounding::Once, NormRounding::Twice] {
            near(
                &residual(&pair.device, dtype, rounding),
                &residual(&pair.cpu, dtype, rounding),
                1e-5,
                "plain residual",
            );
        }
    }
}

/// Check the identity branch, an unused branch and a normalized branch.
fn residual<B: ReadBack + ResidualBack<Plain>>(
    backend: &B,
    dtype: DType,
    rounding: NormRounding,
) -> Vec<f32> {
    let params = PlainParams {
        dtype,
        hidden: 13,
        norm_eps: 1e-5,
        rounding,
    };
    let weights = PlainWeights {
        norm: input(backend, DType::F32, 13, 9),
    };
    let streams = input(backend, dtype, 39, 2);
    let seed = input(backend, DType::F32, 39, 7);
    let [mut branch, mut skip, mut unused, mut dx] =
        [1, 2, 3, 4].map(|n| input(backend, DType::F32, 39, n));

    device::run(backend, |batch| {
        let mix = backend.exit_back(
            batch,
            &params,
            [None, None],
            &Mix::Unit,
            &seed,
            [
                Some(Contribution::added(&mut skip)),
                Some(Contribution::written(&mut branch)),
            ],
        )?;
        backend.enter_back(
            batch,
            &params,
            &weights,
            &streams,
            None,
            Some(&mix),
            Contribution::written(&mut unused),
        )?;
        backend.enter_back(
            batch,
            &params,
            &weights,
            &streams,
            Some(&branch),
            None,
            Contribution::added(&mut skip),
        )?;
        backend.start_back(batch, &params, &skip, Contribution::written(&mut dx))
    })
    .unwrap();

    [unused, dx]
        .iter()
        .flat_map(|v| device::read(backend, DType::F32, v))
        .collect()
}
