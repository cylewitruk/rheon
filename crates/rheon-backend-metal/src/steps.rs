//! A route's logits, for a route whose steps are on the host.

use rheon_core::{DType, Result, TensorDesc, backend::DeviceBuffer as _};
use rheon_layers::moe::RouteSteps;

use crate::{
    Backend, Batch, Buffer,
    base::{self, Scalar, view},
};

impl RouteSteps for Backend {
    fn logits(
        &self,
        batch: &mut Batch,
        [from, to]: [DType; 2],
        hidden: usize,
        matrix: &Buffer,
        bias: Option<&Buffer>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let types = [Scalar::F32, Scalar::new(from)?, Scalar::new(to)?];
        let rows = TensorDesc::count_rows(from, hidden, x.byte_len())?;
        let experts = TensorDesc::count_rows(DType::F32, hidden, matrix.byte_len())?;
        TensorDesc::new(to, [rows, experts]).check_bytes(out.byte_len())?;
        if let Some(bias) = bias {
            TensorDesc::new(DType::F32, [experts]).check_bytes(bias.byte_len())?;
        }
        let sizes = [hidden, experts, rows];
        // SAFETY: the sizes are checked.
        unsafe { base::summed(self, batch, types, sizes, view(matrix), bias, x, out) }
    }

    fn bytes(&self, buffer: &Buffer) -> Result<Vec<u8>> {
        Ok(buffer.to_bytes())
    }
}
