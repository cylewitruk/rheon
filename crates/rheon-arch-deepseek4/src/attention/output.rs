//! A layer's output from its heads' values: a product of each group of heads by its own rows of `wo_a`, then `wo_b`.

use rheon_core::{Backend, CacheRows, DType, QuantFormat, Result, TensorDesc, WeightArithmetic};
use rheon_layers::base::{BiasedLinear, CopyRows, GroupedLinear, Product};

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
    pub wo_a: Groups<M, B>,
    /// `[hidden, groups · rank]`.
    pub wo_b: Product<M, B>,
}

/// Each group's product: by one grouped product where none adds a bias, else one by one.
pub enum Groups<M, B: Backend> {
    /// Each group's matrix.
    Grouped(Vec<M>),
    /// Each group's product, some with a bias.
    Apart(Vec<Product<M, B>>),
}

impl<M, B: Backend> Groups<M, B> {
    /// The groups of `products`.
    pub fn new(products: Vec<Product<M, B>>) -> Self {
        if products.iter().any(|product| product.bias.is_some()) {
            Self::Apart(products)
        } else {
            Self::Grouped(products.into_iter().map(|product| product.matrix).collect())
        }
    }

    /// How many groups there are.
    pub fn len(&self) -> usize {
        match self {
            Self::Grouped(matrices) => matrices.len(),
            Self::Apart(products) => products.len(),
        }
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Encodes `out`, the output of `rows` rows of heads' values `values` (`[rows, groups · width]`): of each group, its values times its
/// rows of `wo_a`, the groups' products side by side, times `wo_b`.
pub fn output<B: BiasedLinear<Q> + GroupedLinear<Q> + CopyRows, Q: QuantFormat>(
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
    let mut joined = b.alloc_unset(&TensorDesc::new(t, [rows, params.groups * params.rank]))?;
    let products = match &weights.wo_a {
        Groups::Grouped(matrices) => {
            b.matmul_grouped(batch, t, stored, matrices, values, &mut joined)?;
            return weights.wo_b.encode::<Q>(b, batch, t, stored, &joined, out);
        }
        Groups::Apart(products) => products,
    };
    // A row of a group: row `r · groups + g` of the values as rows `width` wide.
    let row_of = |buffer, start| CacheRows {
        buffer,
        start,
        rows: 1,
    };
    let mut own_products = Vec::with_capacity(params.groups);
    for (group, wo_a) in products.iter().enumerate() {
        let picked: Vec<_> = (0..rows)
            .map(|row| row_of(values, row * params.groups + group))
            .collect();
        let mut own = b.alloc_unset(&TensorDesc::new(t, [rows, params.width]))?;
        b.copy_rows(batch, params.width * size, &picked, &mut own)?;
        let mut product = b.alloc_unset(&TensorDesc::new(t, [rows, params.rank]))?;
        wo_a.encode::<Q>(b, batch, t, stored, &own, &mut product)?;
        own_products.push(product);
    }
    let beside: Vec<_> = (0..rows)
        .flat_map(|row| own_products.iter().map(move |product| row_of(product, row)))
        .collect();
    b.copy_rows(batch, params.rank * size, &beside, &mut joined)?;
    weights.wo_b.encode::<Q>(b, batch, t, stored, &joined, out)
}
