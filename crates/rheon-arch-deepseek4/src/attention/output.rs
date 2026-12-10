//! A layer's output from its heads' values: a product of each group of heads by its own rows of `wo_a`, then `wo_b`.

use rheon_core::{Backend, CacheRows, DType, QuantFormat, Result, TensorDesc, WeightArithmetic};
use rheon_layers_base::{BiasedLinear, CopyRows, Product};

/// The sizes of a grouped output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputParams {
    /// Activation type, `T`.
    pub dtype: DType,
    /// Groups of heads.
    pub groups: usize,
    /// Width of a group's values.
    pub width: usize,
    /// Width of a group's product.
    pub rank: usize,
    /// Width of the output.
    pub hidden: usize,
}

/// What makes a grouped output.
pub struct OutputWeights<M, B: Backend> {
    /// Each group's rows of `wo_a`, `[rank, width]`.
    pub wo_a: Vec<Product<M, B>>,
    /// `[hidden, groups · rank]`.
    pub wo_b: Product<M, B>,
}

/// Encodes `out`, the output of `rows` rows of heads' values `values` (`[rows, groups · width]`): of each group, its values times its
/// rows of `wo_a`, the groups' products side by side, times `wo_b`.
pub fn output<B: BiasedLinear<Q> + CopyRows, Q: QuantFormat>(
    b: &B,
    batch: &mut B::Batch,
    params: &OutputParams,
    weights: &OutputWeights<B::Matrix, B>,
    values: &B::Buffer,
    rows: usize,
    out: &mut B::Buffer,
) -> Result<()> {
    let (t, stored, size) = (
        params.dtype,
        WeightArithmetic::Stored,
        params.dtype.size_bytes(),
    );
    // A row of a group: row `r · groups + g` of the values as rows `width` wide.
    let row_of = |buffer, start| CacheRows {
        buffer,
        start,
        rows: 1,
    };
    let mut products = Vec::with_capacity(params.groups);
    for (group, wo_a) in weights.wo_a.iter().enumerate() {
        let picked: Vec<_> = (0..rows)
            .map(|row| row_of(values, row * params.groups + group))
            .collect();
        let mut own = b.alloc_unset(&TensorDesc::new(t, [rows, params.width]))?;
        b.copy_rows(batch, params.width * size, &picked, &mut own)?;
        let mut product = b.alloc_unset(&TensorDesc::new(t, [rows, params.rank]))?;
        wo_a.encode::<Q>(b, batch, t, stored, &own, &mut product)?;
        products.push(product);
    }
    let beside: Vec<_> = (0..rows)
        .flat_map(|row| products.iter().map(move |product| row_of(product, row)))
        .collect();
    let mut joined = b.alloc_unset(&TensorDesc::new(t, [rows, params.groups * params.rank]))?;
    b.copy_rows(batch, params.rank * size, &beside, &mut joined)?;
    weights.wo_b.encode::<Q>(b, batch, t, stored, &joined, out)
}
