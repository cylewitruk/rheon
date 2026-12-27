//! The local backend type owns its trait implementations. Keep their signatures together.

/// Implement the training operations backed by the shared device kernels.
#[macro_export]
macro_rules! backward {
    () => {
        mod gradients {
            use super::{Backend, Batch, Buffer};
            use rheon_core::{DType, Result};
            use rheon_layers::base::{AdamParams, AdamStep, AddGradient, Contribution, LinearGrad};

            impl LinearGrad for Backend {
                type Fold = $crate::Fold<Self>;

                fn fold(&self, outputs: usize, inputs: usize) -> Result<Self::Fold> {
                    $crate::Fold::new(self, outputs, inputs)
                }

                fn sizes(&self, fold: &Self::Fold) -> [usize; 2] {
                    fold.shape()
                }

                fn linear_grad(
                    &self,
                    batch: &mut Batch,
                    dtype: DType,
                    x: &Buffer,
                    dy: &Buffer,
                    fold: &mut Self::Fold,
                ) -> Result<()> {
                    fold.extend(self, batch, dtype, x, dy)
                }

                fn finish(&self, _: &mut Batch, fold: Self::Fold) -> Result<Buffer> {
                    Ok(fold.finish())
                }
            }

            impl AddGradient for Backend {
                fn add_gradient(
                    &self,
                    batch: &mut Batch,
                    part: &Buffer,
                    sum: &mut Buffer,
                ) -> Result<()> {
                    $crate::contribute(self, batch, part, Contribution::added(sum))
                }
            }

            impl AdamStep for Backend {
                fn adam_step(
                    &self,
                    batch: &mut Batch,
                    p: &AdamParams,
                    inputs: [&Buffer; 4],
                    next: [&mut Buffer; 3],
                ) -> Result<()> {
                    $crate::adam(self, batch, p, inputs, next)
                }
            }

            use rheon_core::{Batch as _, DeviceBuffer as _, TensorDesc, ir::Mix};
            use rheon_layers::{
                attn::{RotateBack, RotateParams, Span},
                base::{Binary, ElementwiseBack, NormParams, RmsNormBack, RmsNormOnceBack, Unary},
                ffn::{SwigluBack, SwigluParams},
                residual::{
                    Plain, PlainParams, PlainWeights, ResidualBack, Streams as _, check_unit,
                },
            };

            impl RmsNormBack for Backend {
                fn rms_norm_back(
                    &self,
                    batch: &mut Batch,
                    params: &NormParams,
                    weight: &Buffer,
                    x: &Buffer,
                    dy: &Buffer,
                    dx: Contribution<'_, Self>,
                ) -> Result<()> {
                    TensorDesc::new(DType::F32, [params.width]).check_bytes(weight.byte_len())?;
                    $crate::norm(self, batch, params, Some(weight), x, dy, dx)
                }
            }

            impl RmsNormOnceBack for Backend {
                fn rms_norm_once_back(
                    &self,
                    batch: &mut Batch,
                    params: &NormParams,
                    weight: Option<&Buffer>,
                    x: &Buffer,
                    dy: &Buffer,
                    dx: Contribution<'_, Self>,
                ) -> Result<()> {
                    $crate::norm(self, batch, params, weight, x, dy, dx)
                }
            }

            impl ElementwiseBack for Backend {
                fn unary_back(
                    &self,
                    batch: &mut Batch,
                    dtype: DType,
                    op: Unary,
                    x: &Buffer,
                    dy: &Buffer,
                    dx: Contribution<'_, Self>,
                ) -> Result<()> {
                    $crate::unary(self, batch, dtype, op, x, dy, dx)
                }

                fn binary_back(
                    &self,
                    batch: &mut Batch,
                    dtype: DType,
                    op: Binary,
                    [a, b]: [&Buffer; 2],
                    dy: &Buffer,
                    gradients: [Option<Contribution<'_, Self>>; 2],
                ) -> Result<()> {
                    $crate::binary(self, batch, dtype, op, [a, b], dy, gradients)
                }

                fn scale_rows_back(
                    &self,
                    batch: &mut Batch,
                    dtype: DType,
                    width: usize,
                    [scales, x]: [&Buffer; 2],
                    dy: &Buffer,
                    gradients: [Option<Contribution<'_, Self>>; 2],
                ) -> Result<()> {
                    $crate::scale(self, batch, dtype, width, [scales, x], dy, gradients)
                }
            }

            impl SwigluBack for Backend {
                fn swiglu_back(
                    &self,
                    batch: &mut Batch,
                    params: &SwigluParams,
                    [gate, up]: [&Buffer; 2],
                    dy: &Buffer,
                    [dgate, dup]: [Contribution<'_, Self>; 2],
                ) -> Result<()> {
                    $crate::swiglu(self, batch, params, [gate, up], dy, [dgate, dup])
                }
            }

            impl RotateBack for Backend {
                fn rotate_back(
                    &self,
                    batch: &mut Batch,
                    params: &RotateParams,
                    frequencies: &Buffer,
                    spans: &[Span],
                    dy: &Buffer,
                    dx: Contribution<'_, Self>,
                ) -> Result<()> {
                    $crate::rotate(self, batch, params, frequencies, spans, dy, dx)
                }
            }

            impl ResidualBack<Plain> for Backend {
                fn start_back(
                    &self,
                    batch: &mut Batch,
                    params: &PlainParams,
                    dstreams: &Buffer,
                    dx: Contribution<'_, Self>,
                ) -> Result<()> {
                    TensorDesc::count_rows(DType::F32, params.hidden, dstreams.byte_len())?;
                    $crate::contribute(self, batch, dstreams, dx)
                }

                fn enter_back(
                    &self,
                    batch: &mut Batch,
                    params: &PlainParams,
                    weights: &PlainWeights<Self>,
                    streams: &Buffer,
                    dinput: Option<&Buffer>,
                    dmix: Option<&Mix<Self>>,
                    dstreams: Contribution<'_, Self>,
                ) -> Result<()> {
                    dmix.map_or(Ok(()), check_unit)?;
                    if let Some(dinput) = dinput {
                        return self.merge_back(
                            batch,
                            params,
                            &weights.norm,
                            streams,
                            dinput,
                            dstreams,
                        );
                    }
                    let rows = params.stream_rows(streams)?;
                    let desc = TensorDesc::new(DType::F32, [rows, params.hidden]);
                    desc.check_bytes(dstreams.out.byte_len())?;
                    if dstreams.add {
                        return Ok(());
                    }
                    $crate::clear(self, batch, dstreams.out)
                }

                fn exit_back(
                    &self,
                    batch: &mut Batch,
                    params: &PlainParams,
                    _: [Option<&Buffer>; 2],
                    mix: &Mix<Self>,
                    dnext: &Buffer,
                    gradients: [Option<Contribution<'_, Self>>; 2],
                ) -> Result<Mix<Self>> {
                    check_unit(mix)?;
                    TensorDesc::count_rows(DType::F32, params.hidden, dnext.byte_len())?;
                    batch.atomically(|batch| {
                        for gradient in gradients.into_iter().flatten() {
                            $crate::contribute(self, batch, dnext, gradient)?;
                        }
                        Ok(Mix::Unit)
                    })
                }

                fn merge_back(
                    &self,
                    batch: &mut Batch,
                    params: &PlainParams,
                    norm: &Buffer,
                    streams: &Buffer,
                    dout: &Buffer,
                    dstreams: Contribution<'_, Self>,
                ) -> Result<()> {
                    let p = NormParams {
                        dtype: params.dtype,
                        width: params.hidden,
                        eps: params.norm_eps,
                    };
                    self.rms_norm_back(batch, &p, norm, streams, dout, dstreams)
                }
            }

            use rheon_layers::base::{
                LowRankBack, LowRankOuts, LowRankStacked, TokenStats, TokenStatsBack,
            };

            impl LowRankStacked for Backend {
                fn low_rank_down(
                    &self,
                    batch: &mut Batch,
                    dtype: DType,
                    x: &Buffer,
                    factors: &[(&Buffer, usize)],
                    outs: &mut [&mut Buffer],
                ) -> Result<()> {
                    $crate::down(self, batch, dtype, x, factors, outs)
                }

                fn low_rank_up(
                    &self,
                    batch: &mut Batch,
                    h: &Buffer,
                    b: &Buffer,
                    (rank, scale): (usize, f32),
                    out: &mut Buffer,
                ) -> Result<()> {
                    $crate::up(self, batch, h, b, (rank, scale), out)
                }
            }

            impl LowRankBack for Backend {
                fn low_rank_back(
                    &self,
                    batch: &mut Batch,
                    dtype: DType,
                    [x, dy]: [&Buffer; 2],
                    [a, b]: [&Buffer; 2],
                    (rank, scale): (usize, f32),
                    outs: LowRankOuts<'_, Self>,
                ) -> Result<()> {
                    $crate::low_rank(self, batch, dtype, [x, dy], [a, b], (rank, scale), outs)
                }
            }

            impl TokenStats for Backend {
                fn token_stats(
                    &self,
                    batch: &mut Batch,
                    dtype: DType,
                    width: usize,
                    [scores, targets]: [&Buffer; 2],
                    stats: &mut Buffer,
                ) -> Result<()> {
                    $crate::stats(
                        self,
                        batch,
                        dtype,
                        width,
                        [scores, targets],
                        None,
                        Contribution::written(stats),
                    )
                }
            }

            impl TokenStatsBack for Backend {
                fn token_stats_back(
                    &self,
                    batch: &mut Batch,
                    dtype: DType,
                    width: usize,
                    [scores, targets]: [&Buffer; 2],
                    dstats: &Buffer,
                    dscores: Contribution<'_, Self>,
                ) -> Result<()> {
                    $crate::stats(
                        self,
                        batch,
                        dtype,
                        width,
                        [scores, targets],
                        Some(dstats),
                        dscores,
                    )
                }
            }

            use rheon_layers::attn::{
                AttendBack, AttendGradients, AttendParams, Combining, KeyedRows, Sources,
            };

            impl<S: Sources> AttendBack<S> for Backend {
                fn norms(&self, p: &AttendParams, rows: usize) -> TensorDesc {
                    $crate::attention::norms::<Self>(p, rows)
                }

                fn attend_normalized(
                    &self,
                    batch: &mut Batch,
                    p: &AttendParams,
                    sources: &S::Params,
                    c: &Combining<'_, Self>,
                    q: &Buffer,
                    seq: &[KeyedRows<'_, Self>],
                    out: &mut Buffer,
                    norms: &mut Buffer,
                ) -> Result<()> {
                    batch.atomically(|batch| {
                        super::normalized::<S>(self, batch, p, sources, c, q, seq, out, Some(norms))
                    })
                }

                fn attend_back(
                    &self,
                    batch: &mut Batch,
                    p: &AttendParams,
                    sources: &S::Params,
                    c: &Combining<'_, Self>,
                    saved: [&Buffer; 2],
                    seq: &[KeyedRows<'_, Self>],
                    dy: &Buffer,
                    g: AttendGradients<'_, Self>,
                ) -> Result<()> {
                    $crate::attention::backward::<S, Self>(
                        self, batch, p, sources, c, saved, seq, dy, g,
                    )
                }
            }
        }
    };
}

/// Bind the backward product. Use the native arm until row independence is qualified.
#[macro_export]
macro_rules! linear_backward {
    ($format:ty, $linear:path) => {
        $crate::linear_backward!(native $format, $linear);
        impl rheon_layers::base::ExactLinearBack<$format> for Backend {}
    };
    (native $format:ty, $linear:path) => {
        impl rheon_layers::base::LinearBack<$format> for Backend {
            fn linear_back(
                &self,
                batch: &mut Batch,
                dtype: DType,
                arithmetic: rheon_core::WeightArithmetic,
                matrix: &Self::Matrix,
                dy: &Buffer,
                dx: rheon_layers::base::Contribution<'_, Self>,
            ) -> Result<()> {
                $linear(self, batch, dtype, arithmetic, matrix, dy, dx)
            }
        }
    };
}
