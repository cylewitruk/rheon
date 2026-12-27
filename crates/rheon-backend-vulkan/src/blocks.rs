//! Block-scaled minifloats. A single invocation owns a whole packing block.

use crate::{
    Backend, Batch, Buffer,
    dispatch::{Kernel, activation, dispatch, read, word, write},
};
use rheon_core::{BlockEncoding, DType, Minifloat, Result, ScaleRule};
use rheon_layers::base::{RoundBlocks, check_pack_blocks, check_round_blocks};

/// Storage codes shared by the encoder and product shader.
fn mini(ty: Minifloat) -> u32 {
    match ty {
        Minifloat::E4M3 => 0,
        Minifloat::E2M1 => 1,
        Minifloat::E8M0 => 2,
    }
}

/// Input format, scale format, and rounding rule in successive bytes.
fn format(e: &BlockEncoding) -> u32 {
    mini(e.element()) | (mini(e.scale()) << 8) | (u32::from(e.rule() == ScaleRule::Nearest) << 16)
}

impl RoundBlocks for Backend {
    fn round_blocks(
        &self,
        batch: &mut Batch,
        dtype: DType,
        e: &BlockEncoding,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let count = check_round_blocks::<Self>(dtype, e, x, out)?;
        dispatch(
            self,
            batch,
            Kernel::Matrix,
            count / e.block(),
            4,
            &[write(out), read(x)],
            &[
                activation(dtype)?,
                word(e.block())?,
                format(e),
                e.floor().to_bits(),
            ],
        )
    }
    fn pack_blocks(
        &self,
        batch: &mut Batch,
        dtype: DType,
        e: &BlockEncoding,
        x: &Buffer,
        values: &mut Buffer,
        scales: &mut Buffer,
    ) -> Result<()> {
        let count = check_pack_blocks::<Self>(dtype, e, x, values, scales)?;
        dispatch(
            self,
            batch,
            Kernel::Matrix,
            count / e.block(),
            5,
            &[write(values), read(x), write(scales)],
            &[
                activation(dtype)?,
                word(e.block())?,
                format(e),
                e.floor().to_bits(),
            ],
        )
    }
}

#[cfg(feature = "quant-fp")]
mod products {
    use super::{format, mini};
    use crate::{
        Backend, Batch, Buffer, VulkanError,
        base::{Matrix, Upload},
        dispatch::{Kernel, activation, mismatch, word},
        matrix::{Descriptor, Packed, Stored},
        resident,
    };
    use rheon_core::{
        DType, Dense, DenseMatrix, DenseTensors, Error, HostMatrix as _, RecordArithmetic, Records,
        Result, WeightArithmetic, backend::Backend as _,
    };
    use rheon_layers::{
        base::{Operation, Reads, Usage},
        ffn::SwigluParams,
        moe::{ExpertRows, MoeBlock, MoeExperts, Swiglu},
    };
    use rheon_quant_fp::{BlockFloat, BlockLayout, BlockTensors};

    impl Stored for BlockLayout {
        fn packing(&self, cols: usize) -> Result<Descriptor> {
            if let Self::Dense(layout) = self {
                return layout.packing(cols);
            }
            let s = self.scaling().ok_or_else(|| mismatch("block layout"))?;
            let e = self
                .inputs()
                .ok_or_else(|| Error::capability(VulkanError::Operand("block input encoding")))?;
            e.packed(cols)?;
            Ok([
                0,
                0,
                s.offset as u64,
                3 + u64::from(mini(s.element)),
                u64::from(word(s.block)?),
                u64::from(word(s.shared)?),
                u64::from(word(e.block())?),
                u64::from(format(&e)) | (u64::from(e.floor().to_bits()) << 32),
            ])
        }
    }

    impl Upload for BlockFloat {
        fn upload_matrix(backend: &Backend, t: &BlockTensors<'_>) -> Result<Matrix> {
            let shape = t.shape();
            if let BlockLayout::Dense(_) = t.layout() {
                return Dense::upload_matrix(
                    backend,
                    &DenseTensors::from(DenseMatrix::new(t.parts()[0].clone())?),
                );
            }
            if shape.contains(&0) {
                return Err(mismatch("empty block matrix"));
            }
            backend.device.forward(Kernel::Matrix)?;
            let descriptor = t.layout().packing(shape[1])?;
            Ok(Matrix {
                shape,
                weight: backend.upload(&t.parts()[0])?,
                dtype: DType::F32,
                packed: Some(Packed::Blocks {
                    scales: backend.upload(&t.parts()[1])?,
                    descriptor,
                }),
            })
        }
    }

    impl Reads<BlockLayout> for Backend {
        fn reads(&self, u: Usage, l: &BlockLayout) -> Result<()> {
            if let BlockLayout::Dense(d) = l {
                return self.reads(u, d);
            }
            if l.inputs().is_none()
                || u.arithmetic == WeightArithmetic::Rounded
                || matches!(u.operation, Operation::Embedding | Operation::Transposed)
            {
                return Err(Error::capability(VulkanError::Arithmetic));
            }
            activation(u.dtype)?;
            self.device.forward_pipelines.require(Kernel::Matrix)?;
            Ok(())
        }
        fn key(&self) -> u32 {
            0x564B_0003 | (self.device.forward_pipelines.matrix_read_key() << 8)
        }
    }

    impl MoeExperts<Swiglu, BlockFloat> for Backend {
        fn moe_experts(
            &self,
            batch: &mut Batch,
            params: &SwigluParams,
            records: &impl Records<BlockLayout>,
            arithmetic: &RecordArithmetic,
            x: &Buffer,
            experts: Vec<ExpertRows<Self>>,
            out: &mut Buffer,
        ) -> Result<()> {
            resident::general(self, batch, params, records, arithmetic, x, experts, out)
        }
    }
    impl MoeBlock<Swiglu, BlockFloat> for Backend {}
}
