//! How operations calculate, where more than one way is right.

use crate::records::Experts;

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
