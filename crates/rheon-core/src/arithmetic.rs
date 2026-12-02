//! Which weights a product uses.

/// Which weights a product with a quantized matrix uses. With an unquantized matrix, both give the same product.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WeightArithmetic {
    /// The weights as they are stored: scale times value plus bias, not rounded.
    #[default]
    Stored,
    /// Each weight rounded to the product's type before it is used.
    Rounded,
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
    };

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
