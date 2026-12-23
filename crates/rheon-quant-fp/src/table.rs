//! Tables of rows in small floats with block scales, gathered from two tables of their bytes.

use half::bf16;
use rheon_core::{DType, Error, GatherRows, Minifloat, Result, TableRows};

/// Value and scale tables of a block-scaled gather.
#[derive(Debug, thiserror::Error)]
pub enum TableError {
    /// Values and scales do not form corresponding blocks.
    #[error("{rows} rows of {width} {value_type:?} beside {scale_rows} of {blocks} {scale_type:?}")]
    Rows {
        /// Number of rows.
        rows: u64,
        /// Row width.
        width: usize,
        /// Value element type.
        value_type: DType,
        /// Rows of scales.
        scale_rows: u64,
        /// Blocks per row.
        blocks: usize,
        /// Scale element type.
        scale_type: DType,
    },
    /// The output must hold one BF16 value per cell.
    #[error("{bytes} bytes for {rows} rows of {width} bf16")]
    Destination {
        /// Byte count.
        bytes: usize,
        /// Number of rows.
        rows: usize,
        /// Row width.
        width: usize,
    },
}

/// A table whose rows are E4M3 values, `values`, each block of a row times an E8M0 scale, `scales`: both tables of bytes, `[rows,
/// width]` and `[rows, width / block]`, gathered in the same order of ids. Its rows are `bf16`, each value its code's times its
/// block's scale, rounded.
#[derive(Debug)]
pub struct ScaledRows<V, S> {
    values: V,
    scales: S,
    width: usize,
    block: usize,
}

impl<V: TableRows, S: TableRows> ScaledRows<V, S> {
    /// The table of `values` and `scales`. Fails unless both are of bytes, of as many rows, and a row's values are whole blocks of
    /// its scales.
    pub fn new(values: V, scales: S) -> Result<Self> {
        let ((value_type, width), (scale_type, blocks)) = (values.values(), scales.values());
        let block = width
            .checked_div(blocks)
            .filter(|&block| block * blocks == width && block > 0);
        match block {
            Some(block)
                if (value_type, scale_type) == (DType::U8, DType::U8)
                    && values.rows() == scales.rows() =>
            {
                Ok(Self {
                    values,
                    scales,
                    width,
                    block,
                })
            }
            _ => Err(Error::mismatch(TableError::Rows {
                rows: values.rows(),
                width,
                value_type,
                scale_rows: scales.rows(),
                blocks,
                scale_type,
            })),
        }
    }
}

impl<V: TableRows, S: TableRows> TableRows for ScaledRows<V, S> {
    type Gather = ScaledGather<V::Gather, S::Gather>;

    fn rows(&self) -> u64 {
        self.values.rows()
    }

    fn values(&self) -> (DType, usize) {
        (DType::BF16, self.width)
    }

    fn gather(&self, ids: &[u64]) -> Result<Self::Gather> {
        Ok(ScaledGather {
            values: self.values.gather(ids)?,
            scales: self.scales.gather(ids)?,
            rows: ids.len(),
            width: self.width,
            block: self.block,
        })
    }
}

/// Both planes' rows being gathered.
#[derive(Debug)]
pub struct ScaledGather<V, S> {
    values: V,
    scales: S,
    rows: usize,
    width: usize,
    block: usize,
}

impl<V: GatherRows, S: GatherRows> GatherRows for ScaledGather<V, S> {
    fn finish(self, out: &mut [u8]) -> Result<()> {
        let (mut values, mut scales) = (
            vec![0; self.rows * self.width],
            vec![0; self.rows * self.width / self.block],
        );
        // Both are waited for, whichever fails first.
        let (got_values, got_scales) = (
            self.values.finish(&mut values),
            self.scales.finish(&mut scales),
        );
        got_values?;
        got_scales?;
        if out.len() != self.rows * self.width * 2 {
            return Err(Error::mismatch(TableError::Destination {
                bytes: out.len(),
                rows: self.rows,
                width: self.width,
            }));
        }
        let scales = scales
            .iter()
            .flat_map(|&code| std::iter::repeat_n(Minifloat::E8M0.decode(code), self.block));
        for ((to, &code), scale) in out
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(&values)
            .zip(scales)
        {
            *to = bf16::from_f32(Minifloat::E4M3.decode(code) * scale).to_le_bytes();
        }
        Ok(())
    }
}
