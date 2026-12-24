//! Backward families against the gradients of `torch`'s autograd and numerical ones, in `f32`.

mod common;

use std::{assert_matches, iter};

use common::{bits, buffer, f32s, matrix, near, numerical, read, run, values, within};
use rheon_backend_cpu::{Backend, Batch, Buffer, Matrix};
use rheon_core::{
    Backend as _, Completion as _, DType, Dense, Error, Queue as _, Result, WeightArithmetic,
    ir::Mix,
};
use rheon_layers::{
    base::{
        AddGradient as _, Binary, Contribution, Elementwise as _, ElementwiseBack as _, GradOrder,
        Linear, LinearBack, LinearGrad, NormParams, RmsNorm as _, RmsNormBack as _,
        RmsNormOnce as _, RmsNormOnceBack as _, Running, TokenStats as _, TokenStatsBack as _,
        Unary,
    },
    ffn::{
        FeedForward, FeedForwardBack, SwigluActivation as _, SwigluArithmetic, SwigluBack as _,
        SwigluParams, SwigluWeights,
    },
    residual::{NormRounding, Plain, PlainParams, PlainWeights, Residual, ResidualBack as _},
};

const F32: DType = DType::F32;
const EPS: f32 = 1e-5;

/// Tensor `name` of the fixture, as `f32`s.
fn fixture(name: &str) -> Vec<f32> {
    common::fixture("reference_backward", name)
}

/// A product's input gradient.
fn linear_back(m: &Matrix, dy: &[f32], cols: usize) -> Vec<f32> {
    let mut dx = f32s(dy.len() / m.rows() * cols);
    run(|b, batch| {
        LinearBack::<Dense>::linear_back(
            b,
            batch,
            F32,
            WeightArithmetic::Stored,
            m,
            &buffer(F32, dy),
            Contribution::written(&mut dx),
        )
    });
    read(F32, &dx)
}

/// A matrix's gradient, folded over `calls`, each a number of rows, in order.
fn linear_grad<O: GradOrder>(
    x: &[f32],
    dy: &[f32],
    [outputs, inputs]: [usize; 2],
    calls: &[usize],
) -> Vec<f32>
where
    Backend: LinearGrad<O>,
{
    let sum = run(|b, batch| {
        let mut fold = LinearGrad::<O>::fold(b, outputs, inputs)?;
        let mut at = 0;
        for &rows in calls {
            let (x, dy) = (
                &x[at * inputs..][..rows * inputs],
                &dy[at * outputs..][..rows * outputs],
            );
            LinearGrad::<O>::linear_grad(
                b,
                batch,
                F32,
                &buffer(F32, x),
                &buffer(F32, dy),
                &mut fold,
            )?;
            at += rows;
        }
        LinearGrad::<O>::finish(b, batch, fold)
    });
    read(F32, &sum)
}

/// `params` of an RMS norm `width` wide.
const fn norm(width: usize) -> NormParams {
    NormParams {
        dtype: F32,
        width,
        eps: EPS,
    }
}

/// The input gradient of an RMS norm, rounding twice with one weight row, or once with any.
fn rms_norm_back(
    weight: Option<&[f32]>,
    once: bool,
    x: &[f32],
    dy: &[f32],
    width: usize,
) -> Vec<f32> {
    let mut dx = f32s(x.len());
    run(|b, batch| {
        let (x, dy, dx) = (
            buffer(F32, x),
            buffer(F32, dy),
            Contribution::written(&mut dx),
        );
        let weight = weight.map(|w| buffer(F32, w));
        if once {
            b.rms_norm_once_back(batch, &norm(width), weight.as_ref(), &x, &dy, dx)
        } else {
            b.rms_norm_back(batch, &norm(width), weight.as_ref().unwrap(), &x, &dy, dx)
        }
    });
    read(F32, &dx)
}

const UNARY: [(&str, Unary); 8] = [
    ("silu", Unary::Silu),
    ("sigmoid", Unary::Sigmoid),
    ("relu", Unary::Relu),
    ("square", Unary::Square),
    ("tanh", Unary::Tanh),
    ("scale", Unary::Scale(1.5)),
    ("offset", Unary::Offset(0.25)),
    (
        "clamp",
        Unary::Clamp {
            low: Some(-0.5),
            high: Some(0.75),
        },
    ),
];

fn unary_back(op: Unary, x: &[f32], dy: &[f32]) -> Vec<f32> {
    let mut dx = f32s(x.len());
    run(|b, batch| {
        b.unary_back(
            batch,
            F32,
            op,
            &buffer(F32, x),
            &buffer(F32, dy),
            Contribution::written(&mut dx),
        )
    });
    read(F32, &dx)
}

/// A function of two inputs.
#[derive(Clone, Copy)]
enum Two {
    Binary(Binary),
    /// Rows `width` wide, scaled: the inputs are the scales, then the rows.
    ScaleRows(usize),
}

/// Both gradients of `f`, in the order of its inputs.
fn two_back(f: Two, [a, b]: [&[f32]; 2], dy: &[f32]) -> [Vec<f32>; 2] {
    let (mut da, mut db) = (f32s(a.len()), f32s(b.len()));
    run(|backend, batch| {
        let (inputs, dy) = ([&buffer(F32, a), &buffer(F32, b)], buffer(F32, dy));
        let [da, db] = [
            Contribution::written(&mut da),
            Contribution::written(&mut db),
        ];
        match f {
            Two::Binary(op) => {
                backend.binary_back(batch, F32, op, inputs, &dy, [Some(da), Some(db)])
            }
            Two::ScaleRows(width) => {
                backend.scale_rows_back(batch, F32, width, inputs, &dy, [Some(db), Some(da)])
            }
        }
    });
    [read(F32, &da), read(F32, &db)]
}

fn swiglu_params(intermediate: usize, clamp: Option<f32>) -> SwigluParams {
    SwigluParams {
        dtype: F32,
        hidden: 1,
        intermediate,
        clamp,
        stacked: false,
        arithmetic: SwigluArithmetic::DEFAULT,
    }
}

fn swiglu_back(params: &SwigluParams, gate: &[f32], up: &[f32], dy: &[f32]) -> [Vec<f32>; 2] {
    let (mut dgate, mut dup) = (f32s(gate.len()), f32s(up.len()));
    run(|b, batch| {
        let written = [
            Contribution::written(&mut dgate),
            Contribution::written(&mut dup),
        ];
        b.swiglu_back(
            batch,
            params,
            [&buffer(F32, gate), &buffer(F32, up)],
            &buffer(F32, dy),
            written,
        )
    });
    [read(F32, &dgate), read(F32, &dup)]
}

/// A feed-forward layer `hidden` wide, of `weights` (gate, up, down), and its parameters.
fn feed(weights: [&[f32]; 3], hidden: usize) -> (SwigluParams, SwigluWeights<Matrix>) {
    let intermediate = weights[0].len() / hidden;
    let params = SwigluParams {
        hidden,
        ..swiglu_params(intermediate, None)
    };
    let weights = SwigluWeights {
        gate: matrix(intermediate, hidden, weights[0]),
        up: matrix(intermediate, hidden, weights[1]),
        down: matrix(hidden, intermediate, weights[2]),
    };
    (params, weights)
}

fn feed_forward_back(
    (params, weights): &(SwigluParams, SwigluWeights<Matrix>),
    x: &[f32],
    dy: &[f32],
    add_to: Option<&[f32]>,
) -> Vec<f32> {
    let mut dx = buffer(F32, add_to.unwrap_or(&vec![0.0; x.len()]));
    run(|b, batch| {
        let dx = if add_to.is_some() {
            Contribution::added(&mut dx)
        } else {
            Contribution::written(&mut dx)
        };
        FeedForwardBack::<Dense>::feed_forward_back(
            b,
            batch,
            params,
            weights,
            &SwigluWeights::default(),
            &buffer(F32, x),
            &buffer(F32, dy),
            dx,
        )
    });
    read(F32, &dx)
}

/// Autograd's gradients and ours differ only in the order of their sums. Measured at most 1.8e-6 of the larger of a value and one,
/// for the feed-forward layer's three products.
const AUTOGRAD: f32 = 1e-5;

#[test]
fn each_family_agrees_with_autograd() {
    for (n, [rows, inputs, outputs]) in [[3, 5, 4], [7, 16, 9]].into_iter().enumerate() {
        let get = |name: &str| fixture(&format!("linear.{n}.{name}"));
        let m = matrix(outputs, inputs, &get("w"));
        near(
            &linear_back(&m, &get("dy"), inputs),
            &get("dx"),
            AUTOGRAD,
            "linear dx",
        );
        let grad = linear_grad::<Running>(&get("x"), &get("dy"), [outputs, inputs], &[rows]);
        near(&grad, &get("dw"), AUTOGRAD, "linear dw");
    }
    for (n, width) in [8, 33].into_iter().enumerate() {
        let get = |name: &str| fixture(&format!("rms_norm.{n}.{name}"));
        let w = get("weight");
        for once in [false, true] {
            let dx = rms_norm_back(Some(&w), once, &get("x"), &get("dy"), width);
            near(
                &dx,
                &get("dx"),
                AUTOGRAD,
                &format!("rms_norm {n}, once {once}"),
            );
        }
    }
    let get = |name: &str| fixture(&format!("rms_norm_groups.{name}"));
    let dx = rms_norm_back(Some(&get("weight")), true, &get("x"), &get("dy"), 6);
    near(&dx, &get("dx"), AUTOGRAD, "grouped rms_norm");
    for (name, op) in UNARY {
        let get = |part: &str| fixture(&format!("unary.{name}.{part}"));
        near(
            &unary_back(op, &get("x"), &get("dy")),
            &get("dx"),
            AUTOGRAD,
            name,
        );
    }
    let get = |name: &str| fixture(&format!("multiply.{name}"));
    let [da, db] = two_back(
        Two::Binary(Binary::Multiply),
        [&get("a"), &get("b")],
        &get("dy"),
    );
    near(&da, &get("da"), AUTOGRAD, "multiply da");
    near(&db, &get("db"), AUTOGRAD, "multiply db");
    let get = |name: &str| fixture(&format!("scale_rows.{name}"));
    let [dscales, dx] = two_back(Two::ScaleRows(4), [&get("scales"), &get("x")], &get("dy"));
    near(&dx, &get("dx"), AUTOGRAD, "scale_rows dx");
    near(&dscales, &get("dscales"), AUTOGRAD, "scale_rows dscales");
    for (case, clamp) in [("swiglu", None), ("swiglu_clamped", Some(0.5))] {
        let get = |name: &str| fixture(&format!("{case}.{name}"));
        let [dgate, dup] = swiglu_back(
            &swiglu_params(6, clamp),
            &get("gate"),
            &get("up"),
            &get("dy"),
        );
        near(&dgate, &get("dgate"), AUTOGRAD, &format!("{case} dgate"));
        near(&dup, &get("dup"), AUTOGRAD, &format!("{case} dup"));
    }
    let get = |name: &str| fixture(&format!("feed_forward.{name}"));
    let layer = feed([&get("gate"), &get("up"), &get("down")], 8);
    near(
        &feed_forward_back(&layer, &get("x"), &get("dy"), None),
        &get("dx"),
        AUTOGRAD,
        "feed_forward",
    );
}

/// Central differences of `f32` forwards. Measured at most 9.5e-5 of the larger of a gradient and one, for the widest product.
const NUMERICAL: f32 = 1e-3;
const STEP: f32 = 1e-2;

/// Runs `forward` and returns its `f32` output of `len` values.
fn forward(
    len: usize,
    encode: impl FnOnce(&Backend, &mut Batch, &mut Buffer) -> Result<()>,
) -> Vec<f32> {
    let mut out = f32s(len);
    run(|b, batch| encode(b, batch, &mut out));
    read(F32, &out)
}

#[test]
fn products_agree_with_numerical_gradients_at_several_shapes() {
    for [rows, inputs, outputs] in [[1, 3, 2], [4, 7, 5], [3, 16, 11]] {
        let (w, x, dy) = (
            values(F32, outputs * inputs, 1),
            values(F32, rows * inputs, 2),
            values(F32, rows * outputs, 3),
        );
        let m = matrix(outputs, inputs, &w);
        let product = |x: &[f32]| {
            forward(rows * outputs, |b, batch, out| {
                Linear::<Dense>::matmul(
                    b,
                    batch,
                    F32,
                    WeightArithmetic::Stored,
                    &m,
                    &buffer(F32, x),
                    out,
                )
            })
        };
        let case = format!("linear {rows}×{inputs}→{outputs}");
        near(
            &linear_back(&m, &dy, inputs),
            &numerical(&product, &x, &dy, STEP),
            NUMERICAL,
            &case,
        );
        let by_weight = |w: &[f32]| {
            let m = matrix(outputs, inputs, w);
            forward(rows * outputs, |b, batch, out| {
                Linear::<Dense>::matmul(
                    b,
                    batch,
                    F32,
                    WeightArithmetic::Stored,
                    &m,
                    &buffer(F32, &x),
                    out,
                )
            })
        };
        let grad = linear_grad::<Running>(&x, &dy, [outputs, inputs], &[rows]);
        near(
            &grad,
            &numerical(&by_weight, &w, &dy, STEP),
            NUMERICAL,
            &format!("{case}, weights"),
        );
    }
}

#[test]
fn norms_agree_with_numerical_gradients_at_several_shapes() {
    for [rows, width, groups] in [[1, 4, 1], [3, 9, 1], [4, 6, 2]] {
        let (x, dy, w) = (
            values(F32, rows * width, 4),
            values(F32, rows * width, 5),
            values(F32, groups * width, 6),
        );
        let once = |x: &[f32]| {
            forward(x.len(), |b, batch, out| {
                b.rms_norm_once(
                    batch,
                    &norm(width),
                    Some(&buffer(F32, &w)),
                    &buffer(F32, x),
                    out,
                )
            })
        };
        let case = format!("rms_norm {rows}×{width}, {groups} groups");
        let want = numerical(&once, &x, &dy, STEP);
        near(
            &rms_norm_back(Some(&w), true, &x, &dy, width),
            &want,
            NUMERICAL,
            &case,
        );
        if groups == 1 {
            let twice = |x: &[f32]| {
                forward(x.len(), |b, batch, out| {
                    b.rms_norm(batch, &norm(width), &buffer(F32, &w), &buffer(F32, x), out)
                })
            };
            let want = numerical(&twice, &x, &dy, STEP);
            near(
                &rms_norm_back(Some(&w), false, &x, &dy, width),
                &want,
                NUMERICAL,
                &case,
            );
            // The bound tells a plausible wrong gradient: one without the mean's term, `r · w⊙dy`.
            let rows = x.chunks(width).zip(dy.chunks(width));
            let wrong = rows.flat_map(|(x, dy)| {
                #[expect(clippy::cast_precision_loss, reason = "a few values")]
                let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
                let r = (mean + EPS).sqrt().recip();
                dy.iter().zip(&w).map(move |(dy, w)| r * w * dy)
            });
            let caught = wrong.zip(&want).any(|(g, &w)| !within(g, w, NUMERICAL));
            assert!(caught, "{case}: the bound lets a wrong gradient through");
        }
    }
}

#[test]
fn elementwise_functions_agree_with_numerical_gradients() {
    // Away from where a function bends, so that a step doesn't cross it.
    let (x, dy) = (values(F32, 24, 7), values(F32, 24, 8));
    let smooth = |v: &f32| [0.0, -0.5, 0.75].iter().all(|k| (v - k).abs() > 2.0 * STEP);
    let x: Vec<f32> = x.into_iter().filter(smooth).collect();
    let dy = &dy[..x.len()];
    for (name, op) in UNARY {
        let f = |x: &[f32]| {
            forward(x.len(), |b, batch, out| {
                b.unary(batch, F32, op, &buffer(F32, x), out)
            })
        };
        near(
            &unary_back(op, &x, dy),
            &numerical(&f, &x, dy, STEP),
            NUMERICAL,
            name,
        );
    }
    let (a, b, dy) = (values(F32, 10, 9), values(F32, 10, 10), values(F32, 10, 11));
    for op in [Binary::Add, Binary::Multiply] {
        let [da, db] = two_back(Two::Binary(op), [&a, &b], &dy);
        let by_a = |a: &[f32]| {
            forward(10, |bk, batch, out| {
                bk.binary(batch, F32, op, &buffer(F32, a), &buffer(F32, &b), out)
            })
        };
        let by_b = |b: &[f32]| {
            forward(10, |bk, batch, out| {
                bk.binary(batch, F32, op, &buffer(F32, &a), &buffer(F32, b), out)
            })
        };
        near(
            &da,
            &numerical(&by_a, &a, &dy, STEP),
            NUMERICAL,
            &format!("{op:?} a"),
        );
        near(
            &db,
            &numerical(&by_b, &b, &dy, STEP),
            NUMERICAL,
            &format!("{op:?} b"),
        );
    }
    let (scales, x, dy) = (values(F32, 3, 12), values(F32, 12, 13), values(F32, 12, 14));
    let [dscales, dx] = two_back(Two::ScaleRows(4), [&scales, &x], &dy);
    let by_x = |x: &[f32]| {
        forward(12, |b, batch, out| {
            b.scale_rows(batch, F32, 4, &buffer(F32, &scales), &buffer(F32, x), out)
        })
    };
    let by_scales = |s: &[f32]| {
        forward(12, |b, batch, out| {
            b.scale_rows(batch, F32, 4, &buffer(F32, s), &buffer(F32, &x), out)
        })
    };
    near(
        &dx,
        &numerical(&by_x, &x, &dy, STEP),
        NUMERICAL,
        "scale_rows x",
    );
    near(
        &dscales,
        &numerical(&by_scales, &scales, &dy, STEP),
        NUMERICAL,
        "scale_rows scales",
    );
}

#[test]
fn feed_forward_layers_agree_with_numerical_gradients_at_several_shapes() {
    for clamp in [None, Some(0.9)] {
        let (gate, up, dy) = (
            values(F32, 12, 15),
            values(F32, 12, 16),
            values(F32, 12, 17),
        );
        let kinks = |v: &f32| clamp.is_none_or(|limit: f32| (v.abs() - limit).abs() > 2.0 * STEP);
        let (gate, up): (Vec<f32>, Vec<f32>) = gate
            .into_iter()
            .zip(up)
            .filter(|(g, u)| kinks(g) && kinks(u))
            .unzip();
        let (dy, params) = (&dy[..gate.len()], swiglu_params(gate.len(), clamp));
        let [dgate, dup] = swiglu_back(&params, &gate, &up, dy);
        let by_gate = |g: &[f32]| {
            forward(g.len(), |b, batch, out| {
                b.swiglu(batch, &params, &buffer(F32, g), &buffer(F32, &up), out)
            })
        };
        let by_up = |u: &[f32]| {
            forward(u.len(), |b, batch, out| {
                b.swiglu(batch, &params, &buffer(F32, &gate), &buffer(F32, u), out)
            })
        };
        near(
            &dgate,
            &numerical(&by_gate, &gate, dy, STEP),
            NUMERICAL,
            &format!("swiglu gate, {clamp:?}"),
        );
        near(
            &dup,
            &numerical(&by_up, &up, dy, STEP),
            NUMERICAL,
            &format!("swiglu up, {clamp:?}"),
        );
    }
    for [rows, hidden, intermediate] in [[1, 4, 6], [3, 8, 5]] {
        let weights = [
            values(F32, intermediate * hidden, 18),
            values(F32, intermediate * hidden, 19),
            values(F32, hidden * intermediate, 20),
        ];
        let small: Vec<Vec<f32>> = weights
            .iter()
            .map(|w| w.iter().map(|v| v / 4.0).collect())
            .collect();
        let layer = feed([&small[0], &small[1], &small[2]], hidden);
        let (x, dy) = (
            values(F32, rows * hidden, 21),
            values(F32, rows * hidden, 22),
        );
        let f = |x: &[f32]| {
            forward(x.len(), |b, batch, out| {
                FeedForward::<Dense>::feed_forward(
                    b,
                    batch,
                    &layer.0,
                    &layer.1,
                    &SwigluWeights::default(),
                    &buffer(F32, x),
                    out,
                )
            })
        };
        let want = numerical(&f, &x, &dy, STEP);
        near(
            &feed_forward_back(&layer, &x, &dy, None),
            &want,
            NUMERICAL,
            &format!("feed_forward {rows}×{hidden}×{intermediate}"),
        );
    }
}

/// Encodes a family's backward, its gradient where it is given.
type Encode<'a> = &'a dyn Fn(&Backend, &mut Batch, Contribution<'_, Backend>) -> Result<()>;

#[test]
fn an_added_contribution_gives_the_bytes_of_a_sum_of_two() {
    // A gradient another reader wrote first.
    let (width, rows) = (6, 3);
    let earlier = values(F32, rows * width, 30);
    let (x, dy, w) = (
        values(F32, rows * width, 31),
        values(F32, rows * width, 32),
        values(F32, width, 33),
    );
    // What was there before a contribution `part`: every other value cancels it exactly.
    let before = |part: &[f32]| -> Vec<f32> {
        let cancels = part.iter().zip(&earlier).enumerate();
        cancels
            .map(|(n, (p, e))| if n % 2 == 0 { -p } else { *e })
            .collect()
    };
    // Each value what was there plus the contribution, once, in `f32`.
    let sum = |before: &[f32], part: &[f32]| -> Vec<f32> {
        before.iter().zip(part).map(|(b, p)| b + p).collect()
    };
    // Each family's contribution added in place, and added by `AddGradient`, against that sum.
    let added = |name: &str, encode: Encode<'_>| {
        let mut apart = f32s(earlier.len());
        run(|b, batch| encode(b, batch, Contribution::written(&mut apart)));
        let part = read(F32, &apart);
        let (first, want) = (before(&part), sum(&before(&part), &part));
        let (mut onto, mut summed) = (buffer(F32, &first), buffer(F32, &first));
        run(|b, batch| encode(b, batch, Contribution::added(&mut onto)));
        run(|b, batch| b.add_gradient(batch, &apart, &mut summed));
        assert_eq!(bits(&read(F32, &onto)), bits(&want), "{name}, in place");
        assert_eq!(bits(&read(F32, &summed)), bits(&want), "{name}, summed");
    };
    let m = matrix(
        width,
        width,
        &w.iter()
            .cycle()
            .take(width * width)
            .copied()
            .collect::<Vec<_>>(),
    );
    let cases: [(&str, Encode<'_>); 4] = [
        ("linear", &|b, batch, dx| {
            LinearBack::<Dense>::linear_back(
                b,
                batch,
                F32,
                WeightArithmetic::Stored,
                &m,
                &buffer(F32, &dy),
                dx,
            )
        }),
        ("rms_norm", &|b, batch, dx| {
            b.rms_norm_back(
                batch,
                &norm(width),
                &buffer(F32, &w),
                &buffer(F32, &x),
                &buffer(F32, &dy),
                dx,
            )
        }),
        ("unary", &|b, batch, dx| {
            b.unary_back(
                batch,
                F32,
                Unary::Silu,
                &buffer(F32, &x),
                &buffer(F32, &dy),
                dx,
            )
        }),
        ("multiply", &|b, batch, dx| {
            b.binary_back(
                batch,
                F32,
                Binary::Multiply,
                [&buffer(F32, &x), &buffer(F32, &w.repeat(rows))],
                &buffer(F32, &dy),
                [Some(dx), None],
            )
        }),
    ];
    for (name, encode) in cases {
        added(name, encode);
    }
    let weights: Vec<Vec<f32>> = (0..3).map(|n| values(F32, width * 4, 34 + n)).collect();
    let layer = feed([&weights[0], &weights[1], &weights[2]], width);
    let part = feed_forward_back(&layer, &x, &dy, None);
    let got = feed_forward_back(&layer, &x, &dy, Some(&before(&part)));
    assert_eq!(
        bits(&got),
        bits(&sum(&before(&part), &part)),
        "feed_forward"
    );
}

#[test]
fn a_fold_goes_on_across_calls_in_row_order() {
    let ([outputs, inputs], rows) = ([5, 7], 9);
    let (x, dy) = (
        values(F32, rows * inputs, 40),
        values(F32, rows * outputs, 41),
    );
    let whole = linear_grad::<Running>(&x, &dy, [outputs, inputs], &[rows]);
    for calls in [[1, 8], [4, 5], [8, 1]] {
        let split = linear_grad::<Running>(&x, &dy, [outputs, inputs], &calls);
        assert_eq!(bits(&split), bits(&whole), "{calls:?}");
    }
}

/// A second form of [`LinearGrad`], for the shape of its contract: a running sum per fixed block of `BLOCK` rows from a sequence's
/// first, its partial the blocks one after another, `[blocks, outputs, inputs]`, which the record's owner adds last first, as it adds a
/// sequence's chunks. So chunks whose lengths are multiples of a block give the same bytes. Computed on the host when encoded, from
/// inputs already written.
struct Blocks;

impl GradOrder for Blocks {}

const BLOCK: usize = 4;

struct BlockFold {
    outputs: usize,
    inputs: usize,
    /// Rows folded so far.
    rows: usize,
    /// Finished blocks, then the one in progress.
    blocks: Vec<f32>,
}

impl BlockFold {
    fn block(&mut self) -> &mut [f32] {
        let size = self.outputs * self.inputs;
        if self.rows.is_multiple_of(BLOCK) {
            self.blocks.extend(iter::repeat_n(0.0, size));
        }
        let at = self.blocks.len() - size;
        &mut self.blocks[at..]
    }
}

impl LinearGrad<Blocks> for Backend {
    type Fold = BlockFold;

    fn fold(&self, outputs: usize, inputs: usize) -> Result<BlockFold> {
        Ok(BlockFold {
            outputs,
            inputs,
            rows: 0,
            blocks: Vec::new(),
        })
    }

    fn sizes(&self, fold: &BlockFold) -> [usize; 2] {
        [fold.outputs, fold.inputs]
    }

    fn linear_grad(
        &self,
        _: &mut Batch,
        _: DType,
        x: &Buffer,
        dy: &Buffer,
        fold: &mut BlockFold,
    ) -> Result<()> {
        let (x, dy) = (read(F32, x), read(F32, dy));
        let (inputs, outputs) = (fold.inputs, fold.outputs);
        for (x, dy) in x.chunks_exact(inputs).zip(dy.chunks_exact(outputs)) {
            for (row, dy) in fold.block().chunks_exact_mut(inputs).zip(dy) {
                for (w, x) in row.iter_mut().zip(x) {
                    *w += dy * x;
                }
            }
            fold.rows += 1;
        }
        Ok(())
    }

    fn finish(&self, _: &mut Batch, fold: BlockFold) -> Result<Buffer> {
        Ok(Buffer::from_f32s(&fold.blocks))
    }
}

#[test]
fn a_form_of_fixed_blocks_of_rows_gives_the_same_bytes_for_two_chunk_lengths() {
    let ([outputs, inputs], rows) = ([3, 5], 16);
    let (x, dy) = (
        values(F32, rows * inputs, 50),
        values(F32, rows * outputs, 51),
    );
    // A sequence's chunks last first, and each one's blocks last first, as a record's owner adds them.
    let by_chunks = |chunk: usize| {
        let mut sum = vec![0.0_f32; outputs * inputs];
        for at in (0..rows).step_by(chunk).rev() {
            let (x, dy) = (
                &x[at * inputs..][..chunk * inputs],
                &dy[at * outputs..][..chunk * outputs],
            );
            let partial = linear_grad::<Blocks>(x, dy, [outputs, inputs], &[chunk]);
            for block in partial.chunks_exact(outputs * inputs).rev() {
                for (s, p) in sum.iter_mut().zip(block) {
                    *s += p;
                }
            }
        }
        sum
    };
    assert_eq!(bits(&by_chunks(4)), bits(&by_chunks(8)));
    near(
        &by_chunks(4),
        &linear_grad::<Running>(&x, &dy, [outputs, inputs], &[rows]),
        1e-5,
        "blocks",
    );
}

#[test]
fn a_swiglus_up_gradient_is_what_the_forward_multiplied_it_by() {
    // `T(silu(1))` in `bf16` is 0.73046875; unrounded, it is 0.7310586.
    let params = SwigluParams {
        dtype: DType::BF16,
        ..swiglu_params(1, None)
    };
    let (mut dgate, mut dup) = (f32s(1), f32s(1));
    run(|b, batch| {
        let inputs = [&buffer(DType::BF16, &[1.0]), &buffer(DType::BF16, &[0.5])];
        let written = [
            Contribution::written(&mut dgate),
            Contribution::written(&mut dup),
        ];
        b.swiglu_back(batch, &params, inputs, &buffer(F32, &[1.0]), written)
    });
    assert_eq!(read(F32, &dup), [0.730_468_75]);
}

#[test]
fn shapes_are_checked_when_encoded() {
    let backend = Backend::new();
    let mut batch = backend.new_queue().unwrap().batch();
    // Five bytes aren't `f32`s.
    let (x, dy, mut dx) = (Buffer::from_bytes(vec![0; 5]), f32s(1), f32s(1));
    let unary = backend.unary_back(
        &mut batch,
        F32,
        Unary::Silu,
        &x,
        &dy,
        Contribution::written(&mut dx),
    );
    assert_matches!(unary, Err(Error::Mismatch(_)));
    assert_matches!(
        LinearGrad::<Running>::fold(&backend, 0, 3),
        Err(Error::Mismatch(_))
    );
    assert_matches!(
        LinearGrad::<Running>::fold(&backend, 3, 0),
        Err(Error::Mismatch(_))
    );
}

#[test]
fn a_clamp_without_limits_passes_every_gradient_as_a_copy_does() {
    let (x, dy) = ([f32::NAN, -0.0, 2.0], [0.5, -1.5, 3.0]);
    let open = Unary::Clamp {
        low: None,
        high: None,
    };
    assert_eq!(
        bits(&unary_back(open, &x, &dy)),
        bits(&unary_back(Unary::Copy, &x, &dy))
    );
    // One limit stops `NaN`'s, as the reference's does.
    let low = Unary::Clamp {
        low: Some(-1.0),
        high: None,
    };
    assert_eq!(unary_back(low, &x, &dy), [0.0, -1.5, 3.0]);
}

fn plain(width: usize, rounding: NormRounding) -> PlainParams {
    PlainParams {
        dtype: F32,
        hidden: width,
        norm_eps: EPS,
        rounding,
    }
}

/// The gradient of a plain residual's streams from its sublayer's input's, through `enter`.
fn enter_back(params: &PlainParams, norm: &[f32], streams: &[f32], dinput: &[f32]) -> Vec<f32> {
    let mut dstreams = f32s(streams.len());
    run(|b, batch| {
        let weights = PlainWeights::<Backend> {
            norm: buffer(F32, norm),
        };
        let (streams, dinput) = (buffer(F32, streams), buffer(F32, dinput));
        b.enter_back(
            batch,
            params,
            &weights,
            &streams,
            Some(&dinput),
            None,
            Contribution::written(&mut dstreams),
        )
    });
    read(F32, &dstreams)
}

#[test]
fn a_plain_residuals_steps_agree_with_autograd_and_numerical_gradients() {
    for (n, width) in [8, 33].into_iter().enumerate() {
        let get = |name: &str| fixture(&format!("rms_norm.{n}.{name}"));
        for rounding in [NormRounding::Twice, NormRounding::Once] {
            let params = plain(width, rounding);
            let got = enter_back(&params, &get("weight"), &get("x"), &get("dy"));
            near(
                &got,
                &get("dx"),
                AUTOGRAD,
                &format!("enter {n}, {rounding:?}"),
            );
            let entered = |x: &[f32]| {
                forward(x.len(), |b, batch, out| {
                    let weights = PlainWeights::<Backend> {
                        norm: buffer(F32, &get("weight")),
                    };
                    Residual::<Plain>::enter(
                        b,
                        batch,
                        &params,
                        &weights,
                        &buffer(F32, x),
                        None,
                        out,
                    )
                    .map(drop)
                })
            };
            let want = numerical(&entered, &get("x"), &get("dy"), STEP);
            near(
                &got,
                &want,
                NUMERICAL,
                &format!("enter {n}, {rounding:?}, numerical"),
            );
            // The last norm is the same step.
            let mut merged = f32s(got.len());
            run(|b, batch| {
                let (norm, x, dy) = (
                    buffer(F32, &get("weight")),
                    buffer(F32, &get("x")),
                    buffer(F32, &get("dy")),
                );
                b.merge_back(
                    batch,
                    &params,
                    &norm,
                    &x,
                    &dy,
                    Contribution::written(&mut merged),
                )
            });
            assert_eq!(
                bits(&read(F32, &merged)),
                bits(&got),
                "merge {n}, {rounding:?}"
            );
        }
    }
    // The next streams are the streams plus the output, and the first are the rows: each passes its gradient on.
    let params = plain(4, NormRounding::Twice);
    let dnext = values(F32, 8, 82);
    let (mut dstreams, mut doutput, mut dx) = (f32s(8), f32s(8), f32s(8));
    let mix = run(|b, batch| {
        // A plain residual's backward reads neither of the forward's operands.
        let saved = [None, None];
        let gradients = [
            Some(Contribution::written(&mut dstreams)),
            Some(Contribution::written(&mut doutput)),
        ];
        let mix = b.exit_back(
            batch,
            &params,
            saved,
            &Mix::Unit,
            &buffer(F32, &dnext),
            gradients,
        )?;
        b.start_back(
            batch,
            &params,
            &buffer(F32, &dnext),
            Contribution::written(&mut dx),
        )?;
        Ok(mix)
    });
    assert_matches!(mix, Mix::Unit);
    for gradient in [&dstreams, &doutput, &dx] {
        assert_eq!(bits(&read(F32, gradient)), bits(&dnext));
    }
}

/// A `u32` buffer of `targets`.
fn targets(targets: &[u32]) -> Buffer {
    Buffer::from_bytes(targets.iter().flat_map(|t| t.to_le_bytes()).collect())
}

fn token_stats(scores: &[f32], ids: &[u32], width: usize) -> Vec<f32> {
    forward(ids.len() * 2, |b, batch, out| {
        b.token_stats(
            batch,
            F32,
            width,
            [&buffer(F32, scores), &targets(ids)],
            out,
        )
    })
}

fn token_stats_back(scores: &[f32], ids: &[u32], width: usize, dstats: &[f32]) -> Vec<f32> {
    let mut dscores = f32s(scores.len());
    run(|b, batch| {
        let saved = [&buffer(F32, scores), &targets(ids)];
        b.token_stats_back(
            batch,
            F32,
            width,
            saved,
            &buffer(F32, dstats),
            Contribution::written(&mut dscores),
        )
    });
    read(F32, &dscores)
}

#[test]
fn token_statistics_agree_with_autograd_and_numerical_gradients() {
    let width = 11;
    let scores = fixture("token_stats.scores");
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "small whole numbers"
    )]
    let ids: Vec<u32> = fixture("token_stats.targets")
        .iter()
        .map(|&t| t as u32)
        .collect();
    near(
        &token_stats(&scores, &ids, width),
        &fixture("token_stats.stats"),
        AUTOGRAD,
        "statistics",
    );
    let dy = fixture("token_stats.dy");
    let got = token_stats_back(&scores, &ids, width, &dy);
    near(&got, &fixture("token_stats.dscores"), AUTOGRAD, "autograd");
    let f = |scores: &[f32]| token_stats(scores, &ids, width);
    near(
        &got,
        &numerical(&f, &scores, &dy, STEP),
        NUMERICAL,
        "numerical",
    );
    // Mean cross-entropy seeds each row's `log p` with `-1/N`, and its `log Σ` with nothing: the reference's gradient, sign and all.
    #[expect(clippy::cast_precision_loss, reason = "a few rows")]
    let seed = -1.0 / ids.len() as f32;
    let seeds: Vec<f32> = ids.iter().flat_map(|_| [seed, 0.0]).collect();
    let got = token_stats_back(&scores, &ids, width, &seeds);
    near(
        &got,
        &fixture("cross_entropy.dscores"),
        AUTOGRAD,
        "cross-entropy",
    );
}

#[test]
fn token_statistics_agree_with_numerical_gradients_at_several_shapes() {
    // Rows' targets, each row as wide as `width`: the first and last ids among them.
    for (width, ids) in [
        (1, vec![0]),
        (2, vec![1, 0, 1]),
        (5, vec![4, 0, 2, 2]),
        (33, vec![0, 32, 17, 5, 31, 8, 20]),
    ] {
        let scores = values(F32, ids.len() * width, 7);
        let dy = values(F32, ids.len() * 2, 8);
        let f = |scores: &[f32]| token_stats(scores, &ids, width);
        near(
            &token_stats_back(&scores, &ids, width, &dy),
            &numerical(&f, &scores, &dy, STEP),
            NUMERICAL,
            &format!("{} rows of {width}", ids.len()),
        );
    }
}

#[test]
fn a_target_out_of_range_fails_the_batch() {
    let backend = Backend::new();
    let queue = backend.new_queue().unwrap();
    let mut batch = queue.batch();
    let mut stats = f32s(2);
    let scores = buffer(F32, &[0.5, 1.5, -1.0]);
    backend
        .token_stats(&mut batch, F32, 3, [&scores, &targets(&[3])], &mut stats)
        .unwrap();
    assert_matches!(queue.commit(batch).wait_host(), Err(_));
}

#[test]
fn a_streams_gradient_without_its_inputs_is_zero() {
    let params = plain(4, NormRounding::Once);
    let (streams, earlier) = (values(F32, 8, 83), values(F32, 8, 84));
    let enter = |dstreams: &mut Buffer, add: bool| {
        run(|b, batch| {
            let weights = PlainWeights::<Backend> {
                norm: buffer(F32, &values(F32, 4, 85)),
            };
            let out = if add {
                Contribution::added(dstreams)
            } else {
                Contribution::written(dstreams)
            };
            b.enter_back(
                batch,
                &params,
                &weights,
                &buffer(F32, &streams),
                None,
                None,
                out,
            )
        });
    };
    let (mut written, mut added) = (buffer(F32, &earlier), buffer(F32, &earlier));
    enter(&mut written, false);
    enter(&mut added, true);
    assert_eq!(read(F32, &written), [0.0; 8]);
    assert_eq!(bits(&read(F32, &added)), bits(&earlier));
}

#[test]
fn token_statistics_are_those_of_scores_shifted_by_any_amount() {
    // Two equal scores, however large: each is half the weight.
    let (scores, ids) = ([1e20, 1e20], [0]);
    let stats = token_stats(&scores, &ids, 2);
    assert_eq!(stats[0], -std::f32::consts::LN_2);
    assert_eq!(
        token_stats_back(&scores, &ids, 2, &[-1.0, 0.0]),
        [-0.5, 0.5]
    );
    assert_eq!(token_stats_back(&scores, &ids, 2, &[0.0, 1.0]), [0.5, 0.5]);
}

#[test]
fn an_infinite_largest_score_is_its_rows_log_sum() {
    for (scores, log_sum) in [
        ([f32::NEG_INFINITY; 2], f32::NEG_INFINITY),
        ([f32::INFINITY, 0.0], f32::INFINITY),
    ] {
        let stats = token_stats(&scores, &[1], 2);
        assert_eq!(stats[1], log_sum, "{scores:?}");
    }
    // A `NaN` stays one.
    assert!(token_stats(&[f32::NAN, f32::INFINITY], &[1], 2)[1].is_nan());
}

#[test]
fn each_statistics_seed_gives_its_own_part() {
    // One token: `log p` is constant and `log Σ` is the score, whatever `log p`'s seed.
    assert_eq!(
        token_stats_back(&[0.75], &[0], 1, &[2.0_f32.powi(54), 1.0]),
        [1.0]
    );
    // An infinite score: `log Σ`'s seed alone gives what the reference's `logsumexp` gives.
    let got = token_stats_back(&[f32::INFINITY, 0.0], &[1], 2, &[0.0, 1.0]);
    assert!(got[0].is_nan() && got[1] == 0.0, "{got:?}");
    // Mean cross-entropy's seed on the same row: `NaN`s, as `F.cross_entropy`'s gradient is.
    let got = token_stats_back(&[f32::INFINITY, 0.0], &[1], 2, &[-1.0, 0.0]);
    assert!(got.iter().all(|g| g.is_nan()), "{got:?}");
}
