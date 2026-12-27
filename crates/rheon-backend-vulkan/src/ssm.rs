//! Delta attention. Each sequence reads the committed history and writes the next slots.

use crate::{
    Backend, Batch, Buffer,
    base::{self, Matrix, Upload},
    dispatch::{Kernel, activation, dispatch, native, read, word, write},
};
use rheon_core::{
    DType, Result, TensorDesc, WeightArithmetic,
    backend::{Backend as _, Batch as _},
};
use rheon_layers::{
    base::{KeptTensor, Linear},
    ssm::{
        DeltaArithmetic, DeltaAttention, DeltaParams, DeltaState, DeltaWeights, GatedDelta,
        GatedDeltaArithmetic, GatedDeltaParams, GatedDeltaWeights, OutputGate, ShortConv,
        ShortConvParams, check_delta, check_gated_delta, check_short_conv,
    },
};

/// A full step's projection. Verify its input and its height before consuming the result.
fn project(
    backend: &Backend,
    batch: &mut Batch,
    dtype: DType,
    arithmetic: WeightArithmetic,
    m: &Matrix,
    x: &Buffer,
    rows: usize,
) -> Result<Buffer> {
    let out = backend.alloc_unset(&TensorDesc::new(dtype, [rows, m.shape[0]]))?;
    base::product(
        backend,
        batch,
        dtype,
        arithmetic,
        false,
        m,
        None,
        [x, &out],
        dtype,
    )?;
    Ok(out)
}

/// The dimensions common to both delta variants.
struct Heads {
    dtype: DType,
    taps: usize,
    keys: usize,
    values: usize,
    key_dim: usize,
    value_dim: usize,
    eps: f32,
    /// Ordinary delta uses one decay per channel. Gated delta uses one per head.
    bound: Option<f32>,
    sigmoid: bool,
}

impl Heads {
    /// Mix the projected rows, compute the sequence states and normalize the gated output.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "projected operands and sequence state"
    )]
    fn run(
        &self,
        backend: &Backend,
        batch: &mut Batch,
        rows: usize,
        sequences: &mut [DeltaState<'_, Backend>],
        [query, key, value]: [&Buffer; 3],
        [gates, inputs, strengths]: [&Buffer; 3],
        [conv, decay, bias, norm]: [&Buffer; 4],
    ) -> Result<Buffer> {
        let element = activation(self.dtype)?;
        let keys = self.keys * self.key_dim;
        let values = self.values * self.value_dim;
        let channels = 2 * keys + values;
        let per_head = self.bound.is_none();
        let mix = backend.alloc_unset(&TensorDesc::new(self.dtype, [rows, channels]))?;
        let unit = backend.alloc_unset(&TensorDesc::new(DType::F32, [rows, 2, keys]))?;
        let factors = if per_head { self.values } else { keys };
        let factors_out = backend.alloc_unset(&TensorDesc::new(DType::F32, [rows, factors]))?;
        let recurrent = backend.alloc_unset(&TensorDesc::new(self.dtype, [rows, values]))?;
        let out = backend.alloc_unset(&TensorDesc::new(self.dtype, [rows, values]))?;
        let mut offset = 0;
        for state in sequences.iter() {
            dispatch(
                backend,
                batch,
                Kernel::Recurrent,
                channels,
                0,
                &[
                    write(&mix),
                    read(query),
                    read(state.window),
                    read(conv),
                    write(state.next_window),
                    read(key),
                    read(value),
                ],
                &[
                    element,
                    word(offset)?,
                    word(state.rows)?,
                    word(channels)?,
                    word(state.slot)?,
                    u32::from(state.every_row),
                    word(self.taps)?,
                    1,
                    u32::from(per_head),
                    u32::from(!per_head),
                ],
            )?;
            offset += state.rows;
        }
        let mut args = [
            element,
            word(self.keys)?,
            word(self.values)?,
            word(self.key_dim)?,
            word(self.value_dim)?,
            u32::from(per_head),
            self.bound.unwrap_or_default().to_bits(),
            0,
            0,
            0,
            0,
        ];
        dispatch(
            backend,
            batch,
            Kernel::Recurrent,
            rows * 2 * self.keys,
            1,
            &[write(&unit), read(&mix)],
            &args,
        )?;
        dispatch(
            backend,
            batch,
            Kernel::Recurrent,
            rows * factors,
            2,
            &[write(&factors_out), read(inputs), read(decay), read(bias)],
            &args,
        )?;
        offset = 0;
        for state in sequences.iter() {
            args[7..].copy_from_slice(&[
                word(offset)?,
                word(state.rows)?,
                word(state.slot)?,
                u32::from(state.every_row),
            ]);
            dispatch(
                backend,
                batch,
                Kernel::Recurrent,
                values,
                3,
                &[
                    write(&recurrent),
                    read(&mix),
                    read(&unit),
                    read(&factors_out),
                    read(strengths),
                    read(state.state),
                    write(state.next_state),
                ],
                &args,
            )?;
            offset += state.rows;
        }
        args[7] = self.eps.to_bits();
        args[8] = u32::from(self.sigmoid);
        dispatch(
            backend,
            batch,
            Kernel::Recurrent,
            rows * self.values,
            4,
            &[write(&out), read(&recurrent), read(norm), read(gates)],
            &args,
        )?;
        Ok(out)
    }
}

impl<Q: Upload> DeltaAttention<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
    #[expect(clippy::many_single_char_names, reason = "the names in the definition")]
    fn delta_attention(
        &self,
        batch: &mut Batch,
        params: &DeltaParams,
        weights: &DeltaWeights<Matrix, Self>,
        arithmetic: &DeltaArithmetic,
        x: &Buffer,
        sequences: &mut [DeltaState<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        let t = params.dtype;
        let rows = check_delta(params, weights, x, sequences, out)?;
        native(arithmetic.profile)?;
        let (p, w, a) = (params, weights, arithmetic);
        let width = p.width();
        for m in [&w.q, &w.k, &w.v] {
            m.check(width, p.hidden)?;
        }
        w.b.check(p.heads, p.hidden)?;
        w.o.check(p.hidden, width)?;
        for (low, up) in [(&w.f_a, &w.f_b), (&w.g_a, &w.g_b)] {
            low.check(low.shape[0], p.hidden)?;
            up.check(width, low.shape[0])?;
        }
        batch.atomically(|batch| {
            let q = project(self, batch, t, a.q, &w.q, x, rows)?;
            let k = project(self, batch, t, a.k, &w.k, x, rows)?;
            let v = project(self, batch, t, a.v, &w.v, x, rows)?;
            let f_a = project(self, batch, t, a.f_a, &w.f_a, x, rows)?;
            let g_a = project(self, batch, t, a.g_a, &w.g_a, x, rows)?;
            let b = project(self, batch, t, a.b, &w.b, x, rows)?;
            let decays = project(self, batch, t, a.f_b, &w.f_b, &f_a, rows)?;
            let gates = project(self, batch, t, a.g_b, &w.g_b, &g_a, rows)?;
            let heads = Heads {
                dtype: t,
                taps: p.taps,
                eps: p.norm_eps,
                keys: p.heads,
                values: p.heads,
                key_dim: p.dim,
                value_dim: p.dim,
                bound: Some(p.bound),
                sigmoid: true,
            };
            let result = heads.run(
                self,
                batch,
                rows,
                sequences,
                [&q, &k, &v],
                [&gates, &decays, &b],
                [&w.conv, &w.decay, &w.bias, &w.norm],
            )?;
            base::product(self, batch, t, a.o, false, &w.o, None, [&result, out], t)
        })
    }
}

impl<Q: Upload> GatedDelta<Q> for Backend
where
    Self: Linear<Q, Matrix = Matrix>,
{
    #[expect(clippy::many_single_char_names, reason = "the names in the definition")]
    fn gated_delta(
        &self,
        batch: &mut Batch,
        params: &GatedDeltaParams,
        weights: &GatedDeltaWeights<Matrix, Self>,
        arithmetic: &GatedDeltaArithmetic,
        x: &Buffer,
        sequences: &mut [DeltaState<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        let t = params.dtype;
        let rows = check_gated_delta(params, weights, x, sequences, out)?;
        native(arithmetic.profile)?;
        let (p, w, a) = (params, weights, arithmetic);
        for (m, height, width) in [
            (&w.qkv, p.channels(), p.hidden),
            (&w.z, p.values(), p.hidden),
            (&w.b, p.value_heads, p.hidden),
            (&w.a, p.value_heads, p.hidden),
            (&w.o, p.hidden, p.values()),
        ] {
            m.check(height, width)?;
        }
        batch.atomically(|batch| {
            let qkv = project(self, batch, t, a.qkv, &w.qkv, x, rows)?;
            let z = project(self, batch, t, a.z, &w.z, x, rows)?;
            let strengths = project(self, batch, t, a.b, &w.b, x, rows)?;
            let inputs = project(self, batch, t, a.a, &w.a, x, rows)?;
            let heads = Heads {
                dtype: t,
                taps: p.taps,
                eps: p.norm_eps,
                keys: p.key_heads,
                values: p.value_heads,
                key_dim: p.key_dim,
                value_dim: p.value_dim,
                bound: None,
                sigmoid: p.gate == OutputGate::Sigmoid,
            };
            let result = heads.run(
                self,
                batch,
                rows,
                sequences,
                [&qkv, &qkv, &qkv],
                [&z, &inputs, &strengths],
                [&w.conv, &w.decay, &w.bias, &w.norm],
            )?;
            base::product(self, batch, t, a.o, false, &w.o, None, [&result, out], t)
        })
    }
}

impl ShortConv for Backend {
    fn short_conv(
        &self,
        batch: &mut Batch,
        p: &ShortConvParams,
        weight: &Buffer,
        x: &Buffer,
        sequences: &mut [KeptTensor<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        check_short_conv::<Self>(p, weight, x, sequences, out)?;
        let t = activation(p.dtype)?;
        p.reach()?;
        batch.atomically(|batch| {
            let mut first = 0;
            for s in sequences {
                dispatch(
                    self,
                    batch,
                    Kernel::Recurrent,
                    p.channels,
                    0,
                    &[
                        write(out),
                        read(x),
                        read(s.kept),
                        read(weight),
                        write(s.next),
                    ],
                    &[
                        t,
                        word(first)?,
                        word(s.rows)?,
                        word(p.channels)?,
                        word(s.slot)?,
                        u32::from(s.every_row),
                        word(p.taps)?,
                        word(p.dilation)?,
                        2,
                        0,
                    ],
                )?;
                first += s.rows;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rheon_core::{Completion as _, Queue as _, ReadBack as _};
    use rheon_testing::device::upload;

    /// Scale small softplus results up before exponentiation so loss of
    /// relative precision cannot hide behind a decay rounded to one.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn decay_keeps_small_softplus_terms() {
        let device = Backend::new().unwrap();
        let queue = device.new_queue().unwrap();
        let x: Vec<_> = (-640i16..=640).map(|n| f32::from(n) / 32.).collect();
        let factors: Vec<_> = x.iter().map(|v| -v.min(0.)).collect();
        let values = upload(&device, DType::F32, &x);
        let decay = upload(&device, DType::F32, &factors);
        let zeros = upload(&device, DType::F32, &vec![0.; x.len()]);
        let out = device
            .alloc(&TensorDesc::new(DType::F32, [x.len()]))
            .unwrap();
        let mut batch = queue.batch();
        dispatch(
            &device,
            &mut batch,
            Kernel::Recurrent,
            x.len(),
            2,
            &[write(&out), read(&values), read(&decay), read(&zeros)],
            &[0, 0, word(x.len()).unwrap(), 0, 0, 1],
        )
        .unwrap();
        queue.commit(batch).wait_host().unwrap();
        let bytes = device.read_back(&out).unwrap();
        for ((&v, a), bits) in x.iter().zip(factors).zip(bytes.as_chunks::<4>().0) {
            let want = (-a.exp() * v.exp().ln_1p()).exp();
            let got = f32::from_le_bytes(*bits);
            assert!((got - want).abs() <= want * 2e-6, "x={v}, {want} vs {got}");
        }
    }
}
