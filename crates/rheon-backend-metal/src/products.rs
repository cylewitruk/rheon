//! A diagnostic: one matrix of experts' records alone, as experts' products launch it. It is the only way to compare a record's matrix
//! through the records' own path (picked launches, lane groups, the tables of addresses); a product with a host matrix launches
//! others.

use rheon_core::{
    Batch as _, DType, DeviceBuffer as _, Error, ExpertKey, Records, Result, TensorDesc,
    WeightArithmetic,
};
use rheon_layers::{
    base::{Operation, Usage},
    moe::ExpertRows,
};

use crate::{
    Backend, Batch, Buffer,
    base::{self, Stored, view},
};

/// An expert record cannot supply the selected matrix.
#[derive(Debug, thiserror::Error)]
pub enum RecordError {
    /// The record has no such matrix.
    #[error("no matrix {matrix} in record {key:?}")]
    Missing {
        /// Matrix index.
        matrix: usize,
        /// Requested key.
        key: ExpertKey,
    },
    /// Expert matrices must agree in size.
    #[error("matrix {matrix} of {key:?} has dimensions {actual:?}, expected {expected:?}")]
    Shape {
        /// Matrix index.
        matrix: usize,
        /// Requested key.
        key: ExpertKey,
        /// Observed value.
        actual: [usize; 2],
        /// Required value.
        expected: [usize; 2],
    },
}

impl Backend {
    /// Encodes `out = T(x · Mᵀ)` for the rows of each expert's picks, where `M` is matrix `matrix` of the expert's record and `x`
    /// holds a row per pick in [`pick_order`](rheon_layers::moe::pick_order): the products that [`MoeExperts::moe_experts`](rheon_layers::moe::MoeExperts::moe_experts) launches for each of an expert's matrices,
    /// alone. `T` is `dtype`. The batch waits for each expert's load and keeps the leases, which it takes, until it completes. For
    /// diagnostics, such as comparing an encoding's matrices with the plain ones; an engine runs experts' products whole.
    #[expect(clippy::too_many_arguments, reason = "the operands of a product")]
    pub fn experts_matrix_product<L: Stored>(
        &self,
        batch: &mut Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        records: &impl Records<L>,
        experts: Vec<ExpertRows<Self>>,
        matrix: usize,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut served = Vec::with_capacity(experts.len());
        let mut ends = None;
        for expert in experts.iter().filter(|e| !e.picks.is_empty()) {
            let record = records.of(expert.lease.key())?;
            let held = record.matrices().get(matrix);
            let m = held.ok_or_else(|| {
                Error::mismatch(RecordError::Missing {
                    matrix,
                    key: expert.lease.key(),
                })
            })?;
            let expected = *ends.get_or_insert([m.cols, m.rows]);
            if expected != [m.cols, m.rows] {
                return Err(Error::mismatch(RecordError::Shape {
                    matrix,
                    key: expert.lease.key(),
                    actual: [m.cols, m.rows],
                    expected,
                }));
            }
            let lease = &expert.lease.buffer().0;
            let product = m.layout.matrix([m.rows, m.cols], &m.parts, lease)?;
            served.push((product, expert.picks.len()));
        }
        let total = served.iter().map(|(_, count)| count).sum();
        let [inputs, outputs] = ends.unwrap_or_default();
        TensorDesc::new(dtype, [total, inputs]).check_bytes(x.byte_len())?;
        TensorDesc::new(dtype, [total, outputs]).check_bytes(out.byte_len())?;
        let matrices: Vec<_> = served.iter().map(|(m, n)| (m, *n)).collect();
        let rows: Vec<_> = (0..total).collect();
        batch.atomically(|batch| {
            for expert in &experts {
                batch.wait(expert.lease.loaded());
            }
            if total == 0 {
                return Ok(());
            }
            let usage = Usage::new(Operation::Gathered, dtype, arithmetic);
            let all = matrices.iter().map(|(matrix, _)| (*matrix, usage));
            let read = base::read_all(self, batch, all)?;
            let read: Vec<_> = match &read {
                Some(read) => (read.iter().zip(&matrices))
                    .map(|(m, (_, n))| (&**m, *n))
                    .collect(),
                None => matrices.clone(),
            };
            // SAFETY: `x` holds a row per pick, and those of a matrix follow each other; `out` holds one per pick.
            unsafe {
                base::gathered(
                    self,
                    batch,
                    dtype,
                    arithmetic,
                    &read,
                    (&view(x), &rows),
                    &view(out),
                    [inputs, outputs],
                )
            }
        })?;
        for expert in experts {
            batch.retain(expert.lease);
        }
        Ok(())
    }
}
