//! Matrices, embeddings and norms.

use std::sync::Arc;

use rheon_core::{
    DType, Dense, DenseMatrix, Error, HostMatrix as _, Result, TensorDesc,
    backend::DeviceBuffer as _,
};
use rheon_layers_base::{Add, Embedding, ExactLinear, Linear, NormParams, RmsNorm};

use crate::{
    Backend, Batch, Buffer, Command,
    element::{Element, decode},
    math::{dot, rms_norm},
};

/// A matrix of `f32`, row-major.
#[derive(Clone, Debug)]
pub struct Matrix {
    values: Arc<[f32]>,
    rows: usize,
    cols: usize,
}

impl Matrix {
    /// `T(x · matrixᵀ)` for one row.
    pub fn product(&self, t: Element, x: &[f32]) -> Vec<f32> {
        self.values
            .chunks_exact(self.cols)
            .map(|row| t.round(dot(row, x)))
            .collect()
    }

    /// `T(x · matrix)` for one row.
    pub fn transposed_product(&self, t: Element, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.cols];
        for (x, row) in x.iter().zip(self.values.chunks_exact(self.cols)) {
            for (o, w) in out.iter_mut().zip(row) {
                *o += x * w;
            }
        }
        out.iter().map(|&v| t.round(v)).collect()
    }

    /// Outputs.
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Checks that the matrix is `[rows, cols]`.
    pub fn check(&self, rows: usize, cols: usize) -> Result<()> {
        if [self.rows, self.cols] == [rows, cols] {
            Ok(())
        } else {
            Err(Error::Shape(format!(
                "a [{}, {}] matrix where [{rows}, {cols}] is needed",
                self.rows, self.cols
            )))
        }
    }
}

pub enum Op {
    Product {
        t: Element,
        transposed: bool,
        matrix: Matrix,
        x: Buffer,
        out: Buffer,
    },
    Embed {
        t: Element,
        matrix: Matrix,
        tokens: Buffer,
        out: Buffer,
    },
    Add {
        t: Element,
        a: Buffer,
        b: Buffer,
        out: Buffer,
    },
    RmsNorm {
        t: Element,
        params: NormParams,
        weight: Buffer,
        x: Buffer,
        out: Buffer,
    },
}

impl Op {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Product {
                t,
                transposed,
                matrix,
                x,
                out,
            } => {
                let width = if transposed { matrix.rows } else { matrix.cols };
                let values: Vec<f32> = t
                    .read(&x)
                    .chunks_exact(width)
                    .flat_map(|x| {
                        if transposed {
                            matrix.transposed_product(t, x)
                        } else {
                            matrix.product(t, x)
                        }
                    })
                    .collect();
                t.write(&out, &values)
            }
            Self::Embed {
                t,
                matrix,
                tokens,
                out,
            } => {
                let mut values = Vec::new();
                for token in decode(&tokens.lock(), u32::from_le_bytes) {
                    let row = matrix
                        .values
                        .chunks_exact(matrix.cols)
                        .nth(token as usize)
                        .ok_or_else(|| Error::Shape(format!("token {token} of {}", matrix.rows)))?;
                    values.extend_from_slice(row);
                }
                t.write(&out, &values)
            }
            Self::Add { t, a, b, out } => {
                let values: Vec<f32> = t
                    .read(&a)
                    .iter()
                    .zip(t.read(&b))
                    .map(|(a, b)| a + b)
                    .collect();
                t.write(&out, &values)
            }
            Self::RmsNorm {
                t,
                params,
                weight,
                x,
                out,
            } => {
                let weight = weight.to_f32s();
                let values: Vec<f32> = t
                    .read(&x)
                    .chunks_exact(params.width)
                    .flat_map(|x| rms_norm(t, x, &weight, params.eps))
                    .collect();
                t.write(&out, &values)
            }
        }
    }
}

impl Linear<Dense> for Backend {
    type Matrix = Matrix;

    fn matrix(&self, tensors: &DenseMatrix<'_>) -> Result<Matrix> {
        let [rows, cols] = tensors.shape();
        if rows == 0 || cols == 0 {
            return Err(Error::Shape(format!("an empty [{rows}, {cols}] matrix")));
        }
        Ok(Matrix {
            values: tensors.view().to_f32s()?.into(),
            rows,
            cols,
        })
    }

    fn matmul(
        &self,
        batch: &mut Batch,
        dtype: DType,
        matrix: &Matrix,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        product(batch, dtype, false, matrix, x, out)
    }

    fn matmul_transposed(
        &self,
        batch: &mut Batch,
        dtype: DType,
        matrix: &Matrix,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        product(batch, dtype, true, matrix, x, out)
    }
}

fn product(
    batch: &mut Batch,
    dtype: DType,
    transposed: bool,
    matrix: &Matrix,
    x: &Buffer,
    out: &mut Buffer,
) -> Result<()> {
    let t = Element::new(dtype)?;
    let (from, to) = if transposed {
        (matrix.rows, matrix.cols)
    } else {
        (matrix.cols, matrix.rows)
    };
    let rows = t.rows(x, from)?;
    TensorDesc::new(dtype, [rows, to]).check_bytes(out.byte_len())?;
    batch.run(Command::Base(Op::Product {
        t,
        transposed,
        matrix: matrix.clone(),
        x: x.alias(),
        out: out.alias(),
    }));
    Ok(())
}

/// Every row is computed on its own, in a fixed order.
impl ExactLinear<Dense> for Backend {}

impl Embedding<Dense> for Backend {
    fn embed(
        &self,
        batch: &mut Batch,
        dtype: DType,
        matrix: &Matrix,
        tokens: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let rows = Element::F32.rows(tokens, 1)?;
        TensorDesc::new(dtype, [rows, matrix.cols]).check_bytes(out.byte_len())?;
        batch.run(Command::Base(Op::Embed {
            t,
            matrix: matrix.clone(),
            tokens: tokens.alias(),
            out: out.alias(),
        }));
        Ok(())
    }
}

impl Add for Backend {
    fn add(
        &self,
        batch: &mut Batch,
        dtype: DType,
        a: &Buffer,
        b: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let len = TensorDesc::new(dtype, [t.rows(a, 1)?]);
        len.check_bytes(b.byte_len())?;
        len.check_bytes(out.byte_len())?;
        batch.run(Command::Base(Op::Add {
            t,
            a: a.alias(),
            b: b.alias(),
            out: out.alias(),
        }));
        Ok(())
    }
}

impl RmsNorm for Backend {
    fn rms_norm(
        &self,
        batch: &mut Batch,
        params: &NormParams,
        weight: &Buffer,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(params.dtype)?;
        let rows = t.rows(x, params.width)?;
        params.rows(rows).check_bytes(out.byte_len())?;
        TensorDesc::new(DType::F32, [params.width]).check_bytes(weight.byte_len())?;
        batch.run(Command::Base(Op::RmsNorm {
            t,
            params: *params,
            weight: weight.alias(),
            x: x.alias(),
            out: out.alias(),
        }));
        Ok(())
    }
}
