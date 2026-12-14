//! A product split over a group's ranks, each on a thread, against one rank's.

mod common;

use std::{
    ops::Range,
    thread,
    time::{Duration, Instant},
};

use common::{TYPES, bits, buffer, matrix};
use rheon_backend_cpu::Backend;
use rheon_core::{DType, Dense, Result, TensorDesc, WeightArithmetic::Stored};
use rheon_layers::base::Linear;
use rheon_testing::{
    device,
    values::{floats, pattern, same},
};
use rheon_transport::{
    Group as _,
    inproc::{Member, group},
};

/// Rows of `x`.
const ROWS: usize = 4;
/// The matrix's shape.
const OUTPUTS: usize = 23;
const INPUTS: usize = 61;

/// What a value may be off the exact one by, as a share of its `Σ|x·w|`, before it is rounded to its type: the most that rounding
/// each of `INPUTS` products and the sums after it to `f32` can do, in whatever order they are added.
#[expect(clippy::cast_precision_loss, reason = "both are small")]
const SUM_LIMIT: f64 = (INPUTS + 1) as f64 / (1 << 24) as f64;

/// What rounding to `dtype` may add, as a share of the value: half a step.
fn rounding(dtype: DType) -> f64 {
    if dtype == DType::BF16 {
        2_f64.powi(-8)
    } else {
        0.0
    }
}

/// A product's rows and matrix, as values that `dtype` holds.
struct Product {
    dtype: DType,
    x: Vec<f32>,
    weight: Vec<f32>,
}

impl Product {
    fn new(dtype: DType) -> Self {
        let values = |n, seed| common::rounded(dtype, &pattern(n, seed));
        Self {
            dtype,
            x: values(ROWS * INPUTS, 1),
            weight: values(OUTPUTS * INPUTS, 2),
        }
    }

    /// The product of columns `inputs` of `x` and the matrix's part of rows `outputs` and those columns: its bytes as `dtype`, or
    /// not rounded, as `f32`.
    fn part(&self, outputs: Range<usize>, inputs: Range<usize>, wide: bool) -> Vec<u8> {
        let columns = |values: &[f32]| -> Vec<f32> {
            let rows = values.as_chunks::<INPUTS>().0.iter();
            rows.flat_map(|row| &row[inputs.clone()]).copied().collect()
        };
        let weight = columns(&self.weight[outputs.start * INPUTS..outputs.end * INPUTS]);
        let matrix = matrix(outputs.len(), inputs.len(), &weight);
        let x = buffer(self.dtype, &columns(&self.x));
        let backend = Backend::new();
        let dtype = if wide { DType::F32 } else { self.dtype };
        let out = TensorDesc::new(dtype, [ROWS, outputs.len()]);
        device::output(&backend, &out, |batch, out| {
            let encode = if wide {
                Linear::<Dense>::matmul_wide
            } else {
                Linear::<Dense>::matmul
            };
            encode(&backend, batch, self.dtype, Stored, &matrix, &x, out)
        })
        .unwrap()
    }

    /// One rank's product.
    fn whole(&self) -> Vec<u8> {
        self.part(0..OUTPUTS, 0..INPUTS, false)
    }

    /// Checks each value of `got` against the product in `f64`.
    #[track_caller]
    fn assert_within_limit(&self, got: &[f32], what: &str) {
        assert_eq!(got.len(), ROWS * OUTPUTS, "{what}");
        let wants = (self.x.as_chunks::<INPUTS>().0.iter()).flat_map(|x| {
            self.weight
                .as_chunks::<INPUTS>()
                .0
                .iter()
                .map(move |w| (x, w))
        });
        for (at, (&got, (x, w))) in got.iter().zip(wants).enumerate() {
            let terms = x.iter().zip(w).map(|(&x, &w)| f64::from(x) * f64::from(w));
            let (exact, size) = terms.fold((0.0, 0.0), |(sum, size), v| (sum + v, size + v.abs()));
            let sum = SUM_LIMIT * size;
            let limit = sum + rounding(self.dtype) * (exact.abs() + sum);
            // Near zero, what a product too small for `f32` loses.
            let limit = limit + f64::from(f32::MIN_POSITIVE);
            let apart = (f64::from(got) - exact).abs();
            assert!(apart <= limit, "{what}, value {at}: {got}, not {exact}");
        }
    }
}

/// The share of rank `rank` of `shares`.
fn share(shares: [usize; 3], rank: usize) -> Range<usize> {
    let start = shares[..rank].iter().sum();
    start..start + shares[rank]
}

/// Runs `work` for each of three ranks, on a thread of its own, and gives what each returned.
fn each<V: Send>(work: impl Fn(Member) -> Result<V> + Sync) -> Vec<V> {
    thread::scope(|scope| {
        let ends = group(3).into_iter();
        let threads: Vec<_> = ends.map(|end| scope.spawn(|| work(end))).collect();
        (threads.into_iter())
            .map(|t| t.join().unwrap().unwrap())
            .collect()
    })
}

/// A deadline that no test gets to.
fn later() -> Instant {
    Instant::now() + Duration::from_secs(60)
}

#[test]
fn a_product_split_by_rows_is_one_ranks() {
    let shares = [4, 17, 2];
    assert_eq!(shares.iter().sum::<usize>(), OUTPUTS);
    for dtype in TYPES {
        let product = Product::new(dtype);
        let row = |values: usize| values * dtype.size_bytes();
        let got = each(|end| {
            let part = product.part(share(shares, end.rank()), 0..INPUTS, false);
            let lengths = shares.map(|share| ROWS * row(share));
            let ticket = end.submit(1, &part, &lengths, later())?;
            let mut parts = vec![0; ROWS * row(OUTPUTS)];
            end.wait(ticket, &mut parts, later())?;
            // Each rank's values of every row, put in place.
            let mut out = vec![0; parts.len()];
            for rank in 0..end.ranks() {
                let Range { start, end } = share(shares, rank);
                let part = &parts[ROWS * row(start)..ROWS * row(end)];
                let rows = out.chunks_exact_mut(row(OUTPUTS));
                for (to, from) in rows.zip(part.chunks_exact(row(end - start))) {
                    to[row(start)..row(end)].copy_from_slice(from);
                }
            }
            Ok(out)
        });
        let want = product.whole();
        for (rank, got) in got.iter().enumerate() {
            same(&format!("{dtype:?}, rank {rank}"), got, &want, dtype);
        }
    }
}

#[test]
fn a_product_split_by_columns_is_within_its_limit_and_the_same_each_time() {
    let shares = [13, 5, 43];
    assert_eq!(shares.iter().sum::<usize>(), INPUTS);
    for dtype in TYPES {
        let product = Product::new(dtype);
        let sums = || {
            each(|end| {
                let part = product.part(0..OUTPUTS, share(shares, end.rank()), true);
                let ticket = end.submit_sum(1, &floats(DType::F32, &part), later())?;
                let mut out = vec![0.0; ROWS * OUTPUTS];
                end.wait_sum(ticket, dtype, &mut out, later())?;
                Ok(out)
            })
        };
        let first = sums().remove(0);
        product.assert_within_limit(&first, &format!("{dtype:?}, three ranks"));
        let whole = floats(dtype, &product.whole());
        product.assert_within_limit(&whole, &format!("{dtype:?}, one rank"));
        for _ in 0..8 {
            for (rank, got) in sums().iter().enumerate() {
                assert_eq!(bits(got), bits(&first), "{dtype:?}, rank {rank}");
            }
        }
    }
}
