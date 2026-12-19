//! A route's logits, for a route whose steps are on the host.

use rheon_core::{DType, Result};
use rheon_layers::moe::{RouteSteps, check_logits};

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
        let [rows, experts] = check_logits::<Self>([from, to], hidden, matrix, bias, x, out)?;
        let sizes = [hidden, experts, rows];
        // SAFETY: the sizes are checked.
        unsafe { base::summed(self, batch, types, sizes, view(matrix), bias, x, out) }
    }

    fn bytes(&self, buffer: &Buffer) -> Result<Vec<u8>> {
        Ok(buffer.to_bytes())
    }
}
