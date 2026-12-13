//! Rows rounded, or packed, in blocks of small floats.

use std::sync::Arc;

use rheon_core::{BlockEncoding, DType, Minifloat, Result, ScaleRule};
use rheon_layers::base::{RoundBlocks, check_pack_blocks, check_round_blocks};

use crate::{
    Backend, Batch, Buffer,
    base::{Element, Family, kernel, record, u64_of},
    kernels::{Arg, Launch},
};

const ROUND: Family = Family::new("round_blocks_f32", "round_blocks_bf16");
const PACK: Family = Family::new("pack_blocks_f32", "pack_blocks_bf16");

/// The kernels' number for `ty`.
pub const fn minifloat(ty: Minifloat) -> u32 {
    match ty {
        Minifloat::E4M3 => 0,
        Minifloat::E2M1 => 1,
        Minifloat::E8M0 => 2,
    }
}

/// `encoding` as the kernels take it: the element and scale types, the values a block, the scale's rule, and the floor.
fn encoding_args(encoding: &BlockEncoding) -> [Arg; 5] {
    let rule = match encoding.rule() {
        ScaleRule::PowerUp => 0,
        ScaleRule::Nearest => 1,
    };
    [
        Arg::U32(minifloat(encoding.element())),
        Arg::U32(minifloat(encoding.scale())),
        Arg::U64(u64_of(encoding.block())),
        Arg::U32(rule),
        Arg::F32(encoding.floor()),
    ]
}

/// The launch that packs `rows` rows of `cols` values of `x`, row r from value `r * stride` on, by `encoding` into `values` and
/// `scales`: a thread a block.
pub fn pack_launch(
    backend: &Backend,
    t: Element,
    encoding: &BlockEncoding,
    [x, values, scales]: [Arg; 3],
    [rows, cols, stride]: [usize; 3],
) -> Result<Launch> {
    let mut args = vec![x, values, scales];
    args.extend([rows, cols, stride].map(|n| Arg::U64(u64_of(n))));
    args.extend(encoding_args(encoding));
    Launch::over(
        &backend.device,
        kernel(backend, t.kernel(PACK))?,
        u64_of(rows * (cols / encoding.block())),
        args,
    )
}

impl RoundBlocks for Backend {
    fn round_blocks(
        &self,
        batch: &mut Batch,
        dtype: DType,
        encoding: &BlockEncoding,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let count = check_round_blocks::<Self>(dtype, encoding, x, out)?;
        let mut args = vec![
            Arg::In(Arc::clone(&x.0)),
            Arg::Out(Arc::clone(&out.0)),
            Arg::U64(u64_of(count)),
        ];
        args.extend(encoding_args(encoding));
        let launch = Launch::over(
            &self.device,
            kernel(self, t.kernel(ROUND))?,
            u64_of(count / encoding.block()),
            args,
        )?;
        record(batch, launch);
        Ok(())
    }

    fn pack_blocks(
        &self,
        batch: &mut Batch,
        dtype: DType,
        encoding: &BlockEncoding,
        x: &Buffer,
        values: &mut Buffer,
        scales: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let count = check_pack_blocks::<Self>(dtype, encoding, x, values, scales)?;
        let args = [x, values, scales].map(|buffer| Arc::clone(&buffer.0));
        let [x, values, scales] = args;
        let args = [Arg::In(x), Arg::Out(values), Arg::Out(scales)];
        record(
            batch,
            pack_launch(self, t, encoding, args, [1, count, count])?,
        );
        Ok(())
    }
}
