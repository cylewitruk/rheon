//! Picks chosen on the GPU, as the host chooser makes them.

use std::sync::Arc;

use rheon_core::{
    Backend as _, DType, Error, Result, TensorDesc, TensorView, backend::DeviceBuffer as _,
};
use rheon_layers::base::{ChooseTokens, Choosing, kernel_chooses, kernel_counts, kernel_settings};
use rheon_sample::Chooser;

use crate::{
    Backend, Batch, Buffer,
    base::{Element, kernel, record},
    kernels::{Arg, Launch},
};

/// The requested CUDA token selection is unsupported.
#[derive(Debug, thiserror::Error)]
pub enum ChoiceError {
    /// The selected mode or score layout is unsupported.
    #[error("cannot choose from {rows} rows of {width} {dtype:?} scores with {chooser:?}")]
    Choice {
        /// Score element type.
        dtype: DType,
        /// Requested sampling settings.
        chooser: Chooser,
        /// Row width.
        width: usize,
        /// Number of rows.
        rows: usize,
    },
}

/// The most tokens the kernel keeps after top-k: its block sorts them.
const CHOSEN_MOST: u32 = 1024;

/// The kernel's threads: one block.
const THREADS: u32 = 1024;

impl ChooseTokens for Backend {
    fn chooses(&self, chooser: &Chooser, dtype: DType, width: usize) -> bool {
        kernel_chooses(chooser, CHOSEN_MOST)
            && Element::new(dtype).is_ok()
            && width > 0
            && u32::try_from(width).is_ok_and(|width| width < u32::MAX)
    }

    fn choose_tokens(
        &self,
        batch: &mut Batch,
        dtype: DType,
        width: usize,
        scores: &Buffer,
        choosing: Choosing<'_>,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let rows = TensorDesc::count_rows(dtype, width, scores.byte_len())?;
        if rows == 0 || !self.chooses(choosing.chooser, dtype, width) {
            return Err(Error::capability(ChoiceError::Choice {
                width,
                rows,
                dtype,
                chooser: choosing.chooser.clone(),
            }));
        }
        TensorDesc::new(DType::U32, [2]).check_bytes(out.byte_len())?;
        let words = |words: &[u32]| -> Result<Buffer> {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            self.upload(&TensorView::new(
                TensorDesc::new(DType::U32, [words.len()]),
                &bytes,
            )?)
        };
        let settings = words(&kernel_settings(width, rows, &choosing)?)?;
        let counts = words(&kernel_counts(&choosing))?;
        let tempered = self.alloc_unset(&TensorDesc::new(DType::F32, [width]))?;
        let name = match t {
            Element::F32 => "choose_f32",
            Element::Bf16 => "choose_bf16",
        };
        let args = vec![
            Arg::In(Arc::clone(&scores.0)),
            Arg::In(Arc::clone(&counts.0)),
            Arg::Out(Arc::clone(&tempered.0)),
            Arg::Out(Arc::clone(&out.0)),
            Arg::In(Arc::clone(&settings.0)),
        ];
        record(
            batch,
            Launch::blocks(&self.device, kernel(self, name)?, 1, THREADS, args)?,
        );
        Ok(())
    }
}
