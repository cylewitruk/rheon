//! Residuals: plain streams, whose sublayers read their norm, and hyper-connections.

use std::sync::Arc;

use rheon_core::{
    DType, Error, Result, TensorDesc,
    backend::{Backend as _, Batch as _},
    ir::Mix,
};
use rheon_layers_base::{Add as _, NormParams};
use rheon_layers_residual::{
    ExactResidual, HyperConnections, HyperParams, HyperWeights, NormRounding, Plain, PlainParams,
    PlainWeights, Residual, Streams, check_enter, check_exit, check_merge, check_start,
};

use crate::{
    Backend, Batch, Buffer,
    base::{Element, Family, launch_over, record, record_norm, u64_of},
    kernels::Arg,
};

const REPEAT: Family = Family::new("repeat_f32", "repeat_bf16");
const MERGE: Family = Family::new("merge_f32", "merge_bf16");
const SPLIT: Family = Family::new("split_f32", "split_bf16");
const COLLAPSE: Family = Family::new("collapse_f32", "collapse_bf16");
const EXPAND: Family = Family::new("expand_f32", "expand_bf16");

impl Backend {
    /// Records the first streams: each of a row's is the row.
    fn repeated(
        &self,
        batch: &mut Batch,
        params: &impl Streams,
        x: &Buffer,
        streams: &Buffer,
    ) -> Result<()> {
        let t = Element::new(params.dtype())?;
        let rows = check_start(params, x, streams)?;
        let mut args = vec![Arg::In(Arc::clone(&x.0)), Arg::Out(Arc::clone(&streams.0))];
        args.extend([rows, params.count(), params.hidden()].map(|n| Arg::U64(u64_of(n))));
        record(
            batch,
            launch_over(
                self,
                t,
                REPEAT,
                rows * params.count() * params.hidden(),
                args,
            )?,
        );
        Ok(())
    }

    /// Records an RMS norm of rows `hidden` wide, rounded as `rounding` says.
    fn normed(
        &self,
        batch: &mut Batch,
        params: &impl Streams,
        (eps, rounding): (f32, NormRounding),
        norm: &Buffer,
        [x, out]: [&Buffer; 2],
    ) -> Result<()> {
        let params = NormParams {
            dtype: params.dtype(),
            width: params.hidden(),
            eps,
        };
        record_norm(
            self,
            batch,
            &params,
            Some(norm),
            [x, out],
            rounding == NormRounding::Twice,
        )
    }
}

impl Residual<Plain> for Backend {
    fn start(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        x: &Buffer,
        streams: &mut Buffer,
    ) -> Result<()> {
        self.repeated(batch, params, x, streams)
    }

    fn enter(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        weights: &PlainWeights<Self>,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        input: &mut Buffer,
    ) -> Result<Mix<Self>> {
        Residual::<Plain>::merge(self, batch, params, &weights.norm, streams, None, input)?;
        Ok(Mix::Unit)
    }

    fn exit(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        streams: &Buffer,
        output: &Buffer,
        mix: &Mix<Self>,
        next: &mut Buffer,
    ) -> Result<()> {
        let Mix::Unit = mix else {
            return Err(Error::Shape("a plain residual has no mix".into()));
        };
        check_start(params, output, streams)?;
        self.add(batch, params.dtype, streams, output, next)
    }

    fn merge(
        &self,
        batch: &mut Batch,
        params: &PlainParams,
        norm: &Buffer,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        check_merge(params, norm, streams, out)?;
        self.normed(
            batch,
            params,
            (params.norm_eps, params.rounding),
            norm,
            [streams, out],
        )
    }
}

/// Every row is computed on its own, in a fixed order.
impl ExactResidual<Plain> for Backend {}

impl Residual<HyperConnections> for Backend {
    fn start(
        &self,
        batch: &mut Batch,
        params: &HyperParams,
        x: &Buffer,
        streams: &mut Buffer,
    ) -> Result<()> {
        self.repeated(batch, params, x, streams)
    }

    fn enter(
        &self,
        batch: &mut Batch,
        params: &HyperParams,
        weights: &HyperWeights<Self>,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        input: &mut Buffer,
    ) -> Result<Mix<Self>> {
        let t = Element::new(params.dtype)?;
        params.arithmetic.check_default()?;
        let rows = check_enter(params, weights, streams, input)?;
        let (s, hidden) = (params.streams, params.hidden);
        let pre = self.alloc_unset(&TensorDesc::new(DType::F32, [rows, s]))?;
        let post = self.alloc_unset(&params.post(rows))?;
        let comb = self.alloc_unset(&params.comb(rows))?;
        let collapsed = self.alloc_unset(&params.rows(rows))?;
        batch.atomically(|batch| {
            let mut args = vec![
                Arg::In(Arc::clone(&streams.0)),
                Arg::In(Arc::clone(&weights.mix.0)),
                Arg::In(Arc::clone(&weights.base.0)),
                Arg::In(Arc::clone(&weights.scale.0)),
                Arg::Out(Arc::clone(&pre.0)),
                Arg::Out(Arc::clone(&post.0)),
                Arg::Out(Arc::clone(&comb.0)),
            ];
            args.extend([rows, s, hidden].map(|n| Arg::U64(u64_of(n))));
            args.extend([
                Arg::F32(params.norm_eps),
                Arg::F32(params.mix_eps),
                Arg::U64(u64_of(params.rounds)),
            ]);
            record(batch, launch_over(self, t, SPLIT, rows, args)?);
            let mut args = vec![
                Arg::In(Arc::clone(&streams.0)),
                Arg::In(pre.0),
                Arg::Out(Arc::clone(&collapsed.0)),
            ];
            args.extend([rows, s, hidden].map(|n| Arg::U64(u64_of(n))));
            record(batch, launch_over(self, t, COLLAPSE, rows * hidden, args)?);
            self.normed(
                batch,
                params,
                (params.norm_eps, NormRounding::Twice),
                &weights.norm,
                [&collapsed, input],
            )
        })?;
        Ok(Mix::Buffers(vec![post, comb]))
    }

    fn exit(
        &self,
        batch: &mut Batch,
        params: &HyperParams,
        streams: &Buffer,
        output: &Buffer,
        mix: &Mix<Self>,
        next: &mut Buffer,
    ) -> Result<()> {
        params.arithmetic.check_default()?;
        let t = Element::new(params.dtype)?;
        let (rows, [post, comb]) = check_exit(params, streams, output, mix, next)?;
        let (s, hidden) = (params.streams, params.hidden);
        let mut args = vec![
            Arg::In(Arc::clone(&streams.0)),
            Arg::In(Arc::clone(&output.0)),
            Arg::In(Arc::clone(&post.0)),
            Arg::In(Arc::clone(&comb.0)),
            Arg::Out(Arc::clone(&next.0)),
        ];
        args.extend([rows, s, hidden].map(|n| Arg::U64(u64_of(n))));
        record(
            batch,
            launch_over(self, t, EXPAND, rows * s * hidden, args)?,
        );
        Ok(())
    }

    fn merge(
        &self,
        batch: &mut Batch,
        params: &HyperParams,
        norm: &Buffer,
        streams: &Buffer,
        _: Option<&Mix<Self>>,
        out: &mut Buffer,
    ) -> Result<()> {
        params.arithmetic.check_default()?;
        let t = Element::new(params.dtype)?;
        let rows = check_merge(params, norm, streams, out)?;
        let merged = self.alloc_unset(&params.rows(rows))?;
        #[expect(clippy::cast_precision_loss, reason = "a handful of streams")]
        let share = 1.0 / params.streams as f32;
        batch.atomically(|batch| {
            let mut args = vec![
                Arg::In(Arc::clone(&streams.0)),
                Arg::Out(Arc::clone(&merged.0)),
            ];
            args.extend([rows, params.streams, params.hidden].map(|n| Arg::U64(u64_of(n))));
            args.push(Arg::F32(share));
            record(
                batch,
                launch_over(self, t, MERGE, rows * params.hidden, args)?,
            );
            self.normed(
                batch,
                params,
                (params.norm_eps, NormRounding::Twice),
                norm,
                [&merged, out],
            )
        })
    }
}

/// Every row is computed on its own, in a fixed order.
impl ExactResidual<HyperConnections> for Backend {}
