//! Feed-forward layers whose rows are each their own: a row's bytes are the same alone as among others, through every kernel a
//! backend picks for the layer's products, apart and stacked, with terms and without, on values whose sums round otherwise when
//! added in another order.

use rheon_core::{DType, Dense, ReadBack, Result};
use rheon_layers::{
    base::{AddAt, AddTerm, LowRank, LowRankProduct, LowRankRecord},
    ffn::{
        ExactFeedForward, FeedForward, SwigluArithmetic, SwigluParams, SwigluRounding, SwigluTerms,
        SwigluWeights,
    },
};

use crate::{
    device::{self, low_rank, output_over, shaped},
    values::{self, TYPES},
};

/// Rows of a call.
const ROWS: usize = 17;

/// The calls the rows are cut into: each alone, and cuts across the backends' thresholds of rows (on Metal, tiles of up to 8 from 3
/// rows) whole and partial, and each count of rows up to 8.
const CUTS: [&[usize]; 5] = [&[1; ROWS], &[2, 3, 8, 4], &[9, 8], &[5, 12], &[6, 4, 7]];

/// `[hidden, intermediate]`, each apart and stacked: sizes whose products take different kernels on Metal, few inputs or many, one
/// output a thread or four, and partial blocks of inputs.
const SIZES: [[usize; 2]; 6] = [
    [24, 40],
    [3, 100],
    [1040, 40],
    [200, 2100],
    [24, 3],
    [80, 3],
];

/// The fills of a whole call's output and of a cut's, unlike, so that bytes a call leaves unwritten show.
const FILLS: [u8; 2] = [0x5a, 0xa5];

/// A layer's made-up values: its rows, and its products' weights, each `[outputs, inputs]`.
struct Layer {
    x: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

/// Where a layer's sums are reversed.
#[derive(Clone, Copy, Debug)]
enum Along {
    /// The gate's and the up's, over the hidden width.
    Hidden,
    /// The down's, over the intermediate width.
    Intermediate,
}

impl Layer {
    /// A layer of `[hidden, inner]`, its values and weights independently made.
    fn new([hidden, inner]: [usize; 2]) -> Self {
        Self {
            x: values::pattern(ROWS * hidden, 1),
            gate: weights([inner, hidden], 2),
            up: weights([inner, hidden], 3),
            down: weights([hidden, inner], 4),
        }
    }

    /// The same layer, its sums along `along` added in reverse: each row's values reversed with the weights that take them.
    fn reversed(&self, [hidden, inner]: [usize; 2], along: Along) -> Self {
        match along {
            Along::Hidden => Self {
                x: each_reversed(&self.x, hidden),
                gate: each_reversed(&self.gate, hidden),
                up: each_reversed(&self.up, hidden),
                down: self.down.clone(),
            },
            Along::Intermediate => Self {
                x: self.x.clone(),
                gate: rows_reversed(&self.gate, hidden),
                up: rows_reversed(&self.up, hidden),
                down: each_reversed(&self.down, inner),
            },
        }
    }

    /// Its weights, as matrices of `params`' type.
    fn matrices<B: FeedForward<Dense>>(
        &self,
        backend: &B,
        params: &SwigluParams,
    ) -> SwigluWeights<B::Matrix> {
        let (t, hidden, inner) = (params.dtype, params.hidden, params.intermediate);
        SwigluWeights {
            gate: device::matrix(backend, t, [inner, hidden], &self.gate),
            up: device::matrix(backend, t, [inner, hidden], &self.up),
            down: device::matrix(backend, t, [hidden, inner], &self.down),
        }
    }
}

/// Weights `[outputs, inputs]` of every sign and size, from `seed`, scaled so that a product of a layer's rows is about one: the
/// activation's inputs sit where SiLU bends, and nothing needs a limit.
fn weights([outputs, inputs]: [usize; 2], seed: u32) -> Vec<f32> {
    let scale = 0.03 / f32::from(u16::try_from(inputs).unwrap()).sqrt();
    let made = values::pattern(outputs * inputs, seed);
    made.into_iter().map(|v| v * scale).collect()
}

/// Each row of `width` of `values` reversed.
fn each_reversed(values: &[f32], width: usize) -> Vec<f32> {
    let rows = values.chunks(width);
    rows.flat_map(|row| row.iter().rev()).copied().collect()
}

/// The rows of `width` of `values` in reverse order.
fn rows_reversed(values: &[f32], width: usize) -> Vec<f32> {
    let rows = values.chunks(width).rev();
    rows.flatten().copied().collect()
}

/// A layer's settings: `rounding` and `stacked` vary from case to case; no limit, so that every value takes part.
const fn params(
    dtype: DType,
    [hidden, intermediate]: [usize; 2],
    stacked: bool,
    rounding: SwigluRounding,
) -> SwigluParams {
    SwigluParams {
        dtype,
        hidden,
        intermediate,
        clamp: None,
        stacked,
        arithmetic: SwigluArithmetic {
            rounding,
            ..SwigluArithmetic::DEFAULT
        },
    }
}

/// The bytes of `feed` on the rows `x` of `params`, a call of each of `calls` rows in turn, each into an output that starts as `fill`.
fn fed<B: ReadBack>(
    backend: &B,
    params: &SwigluParams,
    x: &[f32],
    (calls, fill): (&[usize], u8),
    feed: &impl Fn(&mut B::Batch, &B::Buffer, &mut B::Buffer) -> Result<()>,
) -> Vec<u8> {
    let width = params.hidden;
    let mut all = Vec::new();
    let mut at = 0;
    for &rows in calls {
        let rows_of = &x[at * width..(at + rows) * width];
        let input = shaped(backend, params.dtype, &[rows, width], rows_of);
        let out = output_over(backend, &params.rows(rows), fill, |batch, out| {
            feed(batch, &input, out)
        });
        all.extend(out);
        at += rows;
    }
    all
}

/// Asserts that `feed` gives the rows `x` of `params` the bytes alone and in cuts that it gives them in one call, and gives that
/// call's bytes.
fn same_alone<B: ReadBack>(
    backend: &B,
    params: &SwigluParams,
    x: &[f32],
    feed: impl Fn(&mut B::Batch, &B::Buffer, &mut B::Buffer) -> Result<()>,
    case: &str,
) -> Vec<u8> {
    let whole = fed(backend, params, x, (&[ROWS], FILLS[0]), &feed);
    for calls in CUTS {
        let cut = fed(backend, params, x, (calls, FILLS[1]), &feed);
        values::same(
            &format!("{case}, calls of {calls:?}"),
            &cut,
            &whole,
            params.dtype,
        );
    }
    whole
}

/// Each case: a type, a size, apart or stacked, and a rounding, which alternates so that each size and each layout take both.
fn cases(sizes: &[[usize; 2]]) -> Vec<(SwigluParams, [usize; 2], String)> {
    let mut cases = Vec::new();
    for (i, t) in TYPES.into_iter().enumerate() {
        for (j, &size) in sizes.iter().enumerate() {
            for (k, stacked) in [false, true].into_iter().enumerate() {
                let rounding = if (i + j + k) % 2 == 0 {
                    SwigluRounding::Twice
                } else {
                    SwigluRounding::Once
                };
                let case = format!("{t:?}, {size:?}, stacked {stacked}, {rounding:?}");
                cases.push((params(t, size, stacked, rounding), size, case));
            }
        }
    }
    cases
}

/// A layer gives a row its bytes alone, in every case. In `f32`, the same layer with its sums reversed, over either width, gives other
/// bytes in every case: these values tell those orders apart, a check of the inputs, not proof that every reordering would show. (A
/// `bf16` output rounds most such changes away.)
pub fn a_rows_feed_is_the_same_alone_and_among_others<B: ExactFeedForward<Dense> + ReadBack>(
    backend: &B,
) {
    check_feeds(backend);
}

/// Run the same whole and cut comparisons while qualifying a backend for exact feeds.
pub fn check_feeds<B: FeedForward<Dense> + ReadBack>(backend: &B) {
    for (params, size, case) in cases(&SIZES) {
        let layer = Layer::new(size);
        let bytes_of = |layer: &Layer, case: &str| {
            let weights = layer.matrices(backend, &params);
            let arithmetic = SwigluWeights::default();
            same_alone(
                backend,
                &params,
                &layer.x,
                |batch, x, out| backend.feed_forward(batch, &params, &weights, &arithmetic, x, out),
                case,
            )
        };
        let whole = bytes_of(&layer, &case);
        if params.dtype != DType::F32 {
            continue;
        }
        for along in [Along::Hidden, Along::Intermediate] {
            let reversed = layer.reversed(size, along);
            let other = bytes_of(&reversed, &format!("{case}, reversed along {along:?}"));
            assert!(
                other != whole,
                "{case}: reversed along {along:?}, the same bytes"
            );
        }
    }
}

/// A layer with low-rank terms gives a row its bytes alone: with a term on each product alone, which changes its bytes, and on all
/// three.
pub fn a_rows_feed_with_terms_is_the_same_alone_and_among_others<
    B: ExactFeedForward<Dense> + LowRankProduct + AddTerm + ReadBack,
>(
    backend: &B,
) {
    let sizes = [[24, 40], [1040, 40]];
    for (params, size, case) in cases(&sizes) {
        let layer = Layer::new(size);
        let weights = layer.matrices(backend, &params);
        let arithmetic = SwigluWeights::default();
        let [hidden, inner] = size;
        let records = [
            term(backend, [inner, hidden], 5),
            term(backend, [inner, hidden], 6),
            term(backend, [hidden, inner], 7),
        ];
        let slot = |n: usize| Some((&records[n], AddAt::Rounded));
        let plain = SwigluWeights::default();
        let each = [
            (
                "gate",
                SwigluWeights {
                    gate: slot(0),
                    ..plain
                },
            ),
            (
                "up",
                SwigluWeights {
                    up: slot(1),
                    ..plain
                },
            ),
            (
                "down",
                SwigluWeights {
                    down: slot(2),
                    ..plain
                },
            ),
        ];
        let all = SwigluWeights {
            gate: slot(0),
            up: slot(1),
            down: slot(2),
        };
        let fed_with = |terms: &SwigluTerms<'_, LowRankRecord<B>>, case: &str| {
            same_alone(
                backend,
                &params,
                &layer.x,
                |batch, x, out| {
                    backend.feed_forward_with::<LowRank>(
                        batch,
                        &params,
                        &weights,
                        &arithmetic,
                        terms,
                        x,
                        out,
                    )
                },
                case,
            )
        };
        let without = fed_with(&plain, &format!("{case}, no terms"));
        for (name, terms) in &each {
            let with = fed_with(terms, &format!("{case}, a term on {name}"));
            assert!(
                with != without,
                "{case}: the term on {name} changes nothing"
            );
        }
        fed_with(&all, &format!("{case}, terms on all"));
    }
}

/// A low-rank term of rank 2 for a product `[outputs, inputs]`, from `seed`, about a tenth of the product.
fn term<B: LowRankProduct>(
    backend: &B,
    [outputs, inputs]: [usize; 2],
    seed: u16,
) -> LowRankRecord<B> {
    let rank = 2;
    let a = weights([rank, inputs], seed.into());
    let b = values::around(outputs * rank, seed.into(), 0.1);
    low_rank(backend, &a, &b, rank, 1.0)
}
