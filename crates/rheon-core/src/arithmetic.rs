//! How operations calculate, where more than one way is right.

use crate::records::Experts;

/// The dot product of `row` and `x` in `f32`. Terms are added one after another, starting from `-0.0`, without fused multiply-add.
///
/// # Panics
///
/// If `row` is shorter than `x`.
pub fn dot(row: &[f32], x: &[f32]) -> f32 {
    row[..x.len()]
        .iter()
        .zip(x)
        .map(|(value, x)| value * x)
        .sum()
}

/// The number of rows that [`dots`] processes at a time.
pub const TOGETHER: usize = 8;

/// The number of columns that [`dot_each`] reads from every row at a time.
const COLUMNS: usize = 4;

/// The [`dot`] product of each row with `x`, bitwise identical to calling [`dot`] on each row, except for NaN payloads, which Rust
/// doesn't specify.
///
/// A single sum with a fixed order can't be vectorized. Advancing `N` sums in parallel can, without changing the order within any
/// of them.
///
/// # Panics
///
/// If a row is shorter than `x`.
pub fn dot_each<const N: usize>(rows: [&[f32]; N], x: &[f32]) -> [f32; N] {
    let (blocks, rest) = x.as_chunks::<COLUMNS>();
    let rows_blocks = rows.map(|row| &row[..x.len()].as_chunks::<COLUMNS>().0[..blocks.len()]);
    let mut sums = [-0.0_f32; N];

    for (at, x) in blocks.iter().enumerate() {
        // Transpose the block, so that each vector addition below adds one term to every sum.
        let mut columns = [[0.0_f32; N]; COLUMNS];
        for r in 0..N {
            let block = &rows_blocks[r][at];
            for c in 0..COLUMNS {
                columns[c][r] = block[c];
            }
        }

        for c in 0..COLUMNS {
            for r in 0..N {
                sums[r] += columns[c][r] * x[c];
            }
        }
    }

    for (at, x) in (x.len() - rest.len()..).zip(rest) {
        for (sum, row) in sums.iter_mut().zip(rows) {
            *sum += row[at] * x;
        }
    }
    sums
}

/// The [`dot`] product of each row with `x`, for any number of rows.
///
/// # Panics
///
/// If a row is shorter than `x`.
pub fn dots<'a>(rows: impl IntoIterator<Item = &'a [f32]>, x: &[f32]) -> Vec<f32> {
    let mut sums = Vec::new();
    dots_into(rows, x, &mut sums);
    sums
}

/// Appends the results of [`dots`] to `sums`.
///
/// # Panics
///
/// If a row is shorter than `x`.
pub fn dots_into<'a>(rows: impl IntoIterator<Item = &'a [f32]>, x: &[f32], sums: &mut Vec<f32>) {
    let rows = rows.into_iter();
    sums.reserve(rows.size_hint().0);

    let (mut batch, mut held) = ([&[][..]; TOGETHER], 0);
    for row in rows {
        batch[held] = row;
        held += 1;
        if held == TOGETHER {
            sums.extend(dot_each(batch, x));
            held = 0;
        }
    }

    let (fours, ones) = batch[..held].as_chunks::<4>();
    sums.extend(fours.iter().flat_map(|&rows| dot_each(rows, x)));
    // Transposing doesn't pay for a single row.
    sums.extend(ones.iter().map(|row| dot(row, x)));
}

/// Like [`dots`], for the rows `0..count` that `row` creates on demand. At most [`TOGETHER`] rows are in memory at a time.
///
/// # Panics
///
/// If a row is shorter than `x`.
pub fn dots_of(count: usize, row: impl Fn(usize) -> Vec<f32>, x: &[f32]) -> Vec<f32> {
    let mut sums = Vec::with_capacity(count);
    for first in (0..count).step_by(TOGETHER) {
        let made: Vec<Vec<f32>> = (first..count).take(TOGETHER).map(&row).collect();
        dots_into(made.iter().map(Vec::as_slice), x, &mut sums);
    }
    sums
}

/// Where layers round, when a model's code leaves a choice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Profile {
    /// As the engine that runs are replayed from.
    #[default]
    Replay,
    /// rheon's own: as seldom as the model's code, or less. A row rounds by what it reads itself, never by the rows it shares a
    /// step with. Which layers and paths keep that promise is shown by their tests.
    Native,
}

/// Which weights a product with a quantized matrix uses. With an unquantized matrix, both give the same product.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WeightArithmetic {
    /// The weights as they are stored: scale times value plus bias, not rounded.
    #[default]
    Stored,
    /// Each weight rounded to the product's type before it is used.
    Rounded,
    /// The weights as they are stored, in a product whose terms are added in an order that a backend chooses by the matrix alone. So many
    /// rows at once are no different from each alone, and the backend may share what they have in common. Not a replay's: another engine's
    /// product of one row has an order of its own. A transposed product is the [stored](Self::Stored) one.
    Fused,
}

/// A choice for each matrix of a record, in the record's order. A matrix without one is
/// [`Stored`](WeightArithmetic::Stored).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct RecordArithmetic(Vec<WeightArithmetic>);

impl RecordArithmetic {
    /// The choice for matrix `matrix` of the record.
    pub fn at(&self, matrix: usize) -> WeightArithmetic {
        self.0.get(matrix).copied().unwrap_or_default()
    }

    /// Each matrix's choice, up to the last that isn't [`WeightArithmetic::Stored`].
    pub fn choices(&self) -> &[WeightArithmetic] {
        &self.0
    }
}

/// The weights that a model's routed experts of type `X` run with, as its configuration plans its steps, whatever the backend: an
/// architecture's configuration states it. A rank can check the experts it holds before it builds a model.
pub trait ExpertArithmetic<X: Experts> {
    /// Every choice for the matrices of a record of layer `layer` that a step the model plans may make, its layers that guess
    /// included, each once.
    fn expert_arithmetic(&self, layer: u16) -> Vec<RecordArithmetic>;
}

impl From<Vec<WeightArithmetic>> for RecordArithmetic {
    fn from(mut choices: Vec<WeightArithmetic>) -> Self {
        while choices.last() == Some(&WeightArithmetic::Stored) {
            choices.pop();
        }
        Self(choices)
    }
}

impl<const N: usize> From<[WeightArithmetic; N]> for RecordArithmetic {
    fn from(choices: [WeightArithmetic; N]) -> Self {
        let mut choices = Vec::from(choices);
        // So that equal choices compare equal, however they were written.
        while choices.last() == Some(&WeightArithmetic::Stored) {
            choices.pop();
        }
        Self(choices)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        RecordArithmetic,
        WeightArithmetic::{Rounded, Stored},
        dots, dots_of,
    };

    /// The expected dot product, written as a plain loop.
    fn alone(row: &[f32], x: &[f32]) -> f32 {
        let mut sum = -0.0_f32;
        for (value, x) in row.iter().zip(x) {
            sum += value * x;
        }
        sum
    }

    /// Values with different magnitudes and signs, so that adding them in another order changes the result.
    fn mixed(count: usize) -> Vec<f32> {
        (0..count)
            .map(|i| (f32::from(u8::try_from(i * 37 % 97).unwrap()) / 29.0 - 1.6).powi(3))
            .collect()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn rows_multiplied_together_have_the_bits_each_has_alone() {
        for (count, width) in (0..=21).flat_map(|rows| [1, 3, 4, 7, 64, 101].map(|w| (rows, w))) {
            let (values, x) = (mixed(count * width), mixed(width + 5)[5..].to_vec());
            let want: Vec<f32> = (values.chunks_exact(width))
                .map(|row| alone(row, &x))
                .collect();

            let together = dots(values.chunks_exact(width), &x);
            let made = dots_of(count, |row| values[row * width..][..width].to_vec(), &x);

            assert_eq!(bits(&together), bits(&want), "{count} rows of {width}");
            assert_eq!(bits(&made), bits(&want), "{count} rows of {width}, made");
        }
    }

    #[test]
    fn sums_of_nothing_but_negative_zeros_stay_negative() {
        let zeros = [[-0.0_f32; 5]; 9];
        let sums = dots(zeros.iter().map(<[f32; 5]>::as_slice), &[1.0; 5]);
        assert_eq!(bits(&sums), [(-0.0_f32).to_bits(); 9]);
    }

    #[test]
    fn a_matrix_without_a_choice_is_stored() {
        let record = RecordArithmetic::from([Stored, Rounded]);
        assert_eq!([0, 1, 2].map(|m| record.at(m)), [Stored, Rounded, Stored]);
        assert_eq!(
            RecordArithmetic::from([Stored; 3]),
            RecordArithmetic::default()
        );
        assert_eq!(RecordArithmetic::from([Stored, Rounded, Stored]), record);
    }
}
