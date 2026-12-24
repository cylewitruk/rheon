//! Picks chosen on the GPU, as the host chooser makes them.

use std::sync::Arc;

use objc2_metal::MTLComputePipelineState as _;
use rheon_core::{DType, Error, Result, TensorDesc, TensorView, backend::DeviceBuffer as _};
use rheon_layers::base::{ChooseTokens, Choosing, kernel_chooses, kernel_counts, kernel_settings};
use rheon_sample::Chooser;

use crate::{
    Backend, Batch, Buffer, KernelError,
    access::Use,
    base::{Launch, Scalar, copy, launch, view},
    dispatch::{Arguments, Grid},
    kernels::{Family, Kernel},
    memory::{Allocation, View},
};

/// The requested token selection is unavailable.
#[derive(Debug, thiserror::Error)]
pub enum ChoiceError {
    /// The kernel requires at least 256 threads.
    #[error("only {threads} threads available for token selection")]
    Threads {
        /// Available threads per group.
        threads: usize,
    },
    /// The requested selection or score layout is unsupported.
    #[error("cannot choose from {rows} rows of {width} scores")]
    Choice {
        /// Number of rows.
        rows: usize,
        /// Number of channels.
        width: usize,
    },
}

/// The most tokens the kernel keeps after top-k: its threadgroup sorts them.
const CHOSEN_MOST: u32 = 1024;

/// The kernel for scores of type `scalar`, and its threads, if this GPU launches it: SIMD groups of 32, and at least 256 threads in
/// a threadgroup.
fn kernel(backend: &Backend, scalar: Scalar) -> Result<(Kernel, usize)> {
    let kernel = Kernel::new(Family::Choose, "choose", &[scalar.to_string()]);
    let pipeline = backend.kernels.get(kernel.clone())?;
    if pipeline.threadExecutionWidth() != 32 {
        return Err(Error::capability(KernelError::Simd {
            actual: pipeline.threadExecutionWidth(),
        }));
    }
    let threads = pipeline.maxTotalThreadsPerThreadgroup().min(1024) / 32 * 32;
    if threads < 256 {
        return Err(Error::capability(ChoiceError::Threads { threads }));
    }
    Ok((kernel, threads))
}

impl ChooseTokens for Backend {
    fn chooses(&self, chooser: &Chooser, dtype: DType, width: usize) -> bool {
        kernel_chooses(chooser, CHOSEN_MOST)
            && width > 0
            && u32::try_from(width).is_ok_and(|width| width < u32::MAX)
            && Scalar::new(dtype).is_ok_and(|scalar| kernel(self, scalar).is_ok())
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
        let scalar = Scalar::new(dtype)?;
        let rows = TensorDesc::count_rows(dtype, width, scores.byte_len())?;
        if rows == 0 || !self.chooses(choosing.chooser, dtype, width) {
            return Err(Error::capability(ChoiceError::Choice { rows, width }));
        }
        TensorDesc::new(DType::U32, [2]).check_bytes(out.byte_len())?;
        let settings: Vec<u8> = (kernel_settings(width, rows, &choosing)?.into_iter())
            .flat_map(u32::to_ne_bytes)
            .collect();
        let pairs: Vec<u8> = (kernel_counts(&choosing).into_iter())
            .flat_map(u32::to_le_bytes)
            .collect();
        let counts = copy(
            self,
            &TensorView::new(TensorDesc::new(DType::U32, [pairs.len() / 4]), &pairs)?,
            0,
        )?;
        let tempered = Allocation::unset(self, width * 4)?;
        let (kernel, threads) = kernel(self, scalar)?;
        let launched = Launch {
            kernel,
            grid: Grid::Groups([1, 1, 1]),
            group: [threads, 1, 1],
        };
        let buffers = [
            (view(scores), Use::Read),
            (counts, Use::Read),
            (View::from(Arc::new(tempered)), Use::Write),
            (view(out), Use::Write),
        ];
        let arguments = Arguments::in_order(buffers, []).bytes(4, settings);
        // SAFETY: the group reads the last row of `scores` and the counted pairs, writes and reads `width` floats of scratch, and
        // writes the two words of `out`.
        unsafe { launch(self, batch, &launched, arguments) }
    }
}

#[cfg(test)]
mod tests {
    use rheon_core::{Backend as _, Completion as _, Queue as _};

    use super::*;

    /// Each value of `x` through `template` (one value a thread), on the GPU.
    fn each(backend: &Backend, template: &'static str, x: &[f32], outputs: usize) -> Vec<f32> {
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = backend
            .upload(&TensorView::new(TensorDesc::new(DType::F32, [x.len()]), &bytes).unwrap())
            .unwrap();
        let out = backend
            .alloc(&TensorDesc::new(DType::F32, [outputs]))
            .unwrap();
        let queue = backend.new_queue().unwrap();
        let mut batch = queue.batch();
        let launched = Launch {
            kernel: Kernel::new(Family::Choose, template, &["float".into()]),
            grid: Grid::Threads([outputs, 1, 1]),
            group: [outputs.min(256), 1, 1],
        };
        let arguments = Arguments::in_order([(view(&x), Use::Read), (view(&out), Use::Write)], []);
        // SAFETY: a thread reads its value (or pair) and writes its own.
        unsafe { launch(backend, &mut batch, &launched, arguments) }.unwrap();
        queue.commit(batch).wait_host().unwrap();
        (out.to_bytes().as_chunks::<4>().0.iter())
            .map(|word| f32::from_le_bytes(*word))
            .collect()
    }

    /// The host's result, or zero of its sign where it is subnormal, which the GPU flushes.
    fn flushed(x: f32) -> f32 {
        if x.is_subnormal() {
            0.0_f32.copysign(x)
        } else {
            x
        }
    }

    #[test]
    fn the_portable_exp_on_the_gpu_is_the_host_s() {
        let backend = Backend::new().unwrap();
        // A sweep, and the reduction's ties: x·log2(e) a half-integer.
        let mut x: Vec<f32> = (0..200_000_i32)
            .map(|i| {
                -104.5
                    + 193.5 * f32::from(u16::try_from(i % 50_000).unwrap()) / 50_000.0
                    + f32::from(i8::try_from(i / 50_000).unwrap()) * 1e-3
            })
            .collect();
        x.extend((-150..128_i16).map(|k| (f32::from(k) + 0.5) / std::f32::consts::LOG2_E));
        x.extend([
            0.0,
            -0.0,
            -87.0,
            -87.5,
            -88.0,
            -100.0,
            -103.9,
            -103.98,
            88.7,
            88.8,
            f32::NEG_INFINITY,
        ]);
        let got = each(&backend, "exp_each", &x, x.len());
        for (x, got) in x.iter().zip(got) {
            let want = flushed(rheon_sample::exp(*x));
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "exp({x}) = {got}, the host's {want}"
            );
        }
    }

    #[test]
    fn divisions_on_the_gpu_are_the_host_s() {
        let backend = Backend::new().unwrap();
        let mut seed = 0x9E37_79B9_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut pairs = Vec::new();
        for _ in 0..100_000 {
            // Numerators as differences of scores or weights, normal (a subnormal score is left to the host); divisors as
            // temperatures or sums.
            let a = f32::from_bits(0x0080_0000 + next() % 0x4280_0000)
                * if next() % 2 == 0 { -1.0 } else { 1.0 };
            let b = f32::from_bits(0x3A00_0000 + next() % 0x0900_0000);
            pairs.extend([a, b]);
        }
        pairs.extend([-1.0, 1e38, 1.0, 3.0, -0.0, 0.7, 1e-30, 1e10]);
        let got = each(&backend, "divide_each", &pairs, pairs.len() / 2);
        for (pair, got) in pairs.as_chunks::<2>().0.iter().zip(got) {
            let want = flushed(pair[0] / pair[1]);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{} / {} = {got}, the host's {want}",
                pair[0],
                pair[1]
            );
        }
    }
}
