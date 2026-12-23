//! Independent maps of interleaved groups. Indirect buffers are also queue inputs.

use std::sync::Arc;

use rheon_core::Result;

use crate::{
    Backend, Buffer, Matrix,
    base::{Element, Family, launch_over, u64_of},
    kernels::{Arg, Launch},
    matrix::Values,
    tables::table,
};

const DENSE: Family = Family::new("dense_maps_f32", "dense_maps_bf16");

/// A single grid over every map, with no reshaping copies in either direction.
pub fn dense(
    backend: &Backend,
    t: Element,
    matrices: &[Matrix],
    [x, out]: [&Buffer; 2],
    [rows, inputs, outputs]: [usize; 3],
    transpose: bool,
) -> Result<Option<Launch>> {
    let mut words = Vec::with_capacity(matrices.len() * 2);
    let mut held = Vec::with_capacity(matrices.len());
    for matrix in matrices {
        let Values::Dense { weight, kind } = matrix.values() else {
            return Ok(None);
        };
        words.extend([weight.address(), *kind as u64]);
        held.push(weight.held());
    }
    let mut args = vec![
        Arg::In(Arc::clone(&x.0)),
        Arg::In(table(backend, &words)?.0),
        Arg::Out(Arc::clone(&out.0)),
    ];
    args.extend([rows, matrices.len(), inputs, outputs].map(|n| Arg::U64(u64_of(n))));
    args.push(Arg::U32(u32::from(transpose)));
    args.extend(held);
    launch_over(backend, t, DENSE, rows * matrices.len() * outputs, args).map(Some)
}
