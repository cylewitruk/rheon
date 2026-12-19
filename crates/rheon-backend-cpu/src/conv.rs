//! A short convolution of rows over their sequence.

use rheon_core::Result;
use rheon_layers::{
    base::KeptTensor,
    ssm::{ShortConv, ShortConvParams, check_short_conv},
};

use crate::{Backend, Batch, Buffer, Command, Uses, element::Element, kept::Carried, math::silu};

pub struct Op {
    t: Element,
    params: ShortConvParams,
    weight: Buffer,
    x: Buffer,
    sequences: Vec<Carried>,
    out: Buffer,
}

impl Op {
    pub fn run(self) -> Result<()> {
        let Self {
            t,
            params: p,
            weight,
            x,
            sequences,
            out,
        } = self;
        let (weight, x) = (weight.f32s(), t.read(&x));
        let reach = p.reach()?;
        let mut rows = x.chunks_exact(p.channels);
        let mut values = Vec::with_capacity(x.len());
        for s in sequences {
            // The window's rows, then the step's.
            let mut all = t.read_part(&s.kept, s.slot(reach * p.channels));
            all.extend(rows.by_ref().take(s.rows).flatten());
            for row in 0..s.rows {
                let at = reach + row;
                values.extend((0..p.channels).map(|c| {
                    let taps = weight[c * p.taps..(c + 1) * p.taps].iter().enumerate();
                    let sum: f32 = taps
                        .map(|(k, w)| {
                            w * all[(at - (p.taps - 1 - k) * p.dilation) * p.channels + c]
                        })
                        .sum();
                    t.round(silu(t.round(sum)))
                }));
            }
            let after = |k: usize| all[k * p.channels..(reach + k) * p.channels].to_vec();
            t.write(&s.next, &s.written(after))?;
        }
        t.write(&out, &values)
    }
}

impl ShortConv for Backend {
    fn short_conv(
        &self,
        batch: &mut Batch,
        params: &ShortConvParams,
        weight: &Buffer,
        x: &Buffer,
        sequences: &mut [KeptTensor<'_, Self>],
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(params.dtype)?;
        check_short_conv::<Self>(params, weight, x, sequences, out)?;
        batch.run(
            Command::Conv(Op {
                t,
                params: *params,
                weight: weight.read_by(&mut uses),
                x: x.read_by(&mut uses),
                sequences: sequences
                    .iter_mut()
                    .map(|s| Carried::new(s, &mut uses))
                    .collect(),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}
