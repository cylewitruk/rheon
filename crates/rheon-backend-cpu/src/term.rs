//! What terms run: low-rank products, and their addition to a product's output.

use rheon_core::{DType, Result, TensorDesc, backend::DeviceBuffer as _};
use rheon_layers_base::{AddTerm, LowRankBack, LowRankOuts, LowRankProduct};

use crate::{Backend, Batch, Buffer, Command, back::Out, element::Element, math::dot};

pub enum Op {
    LowRank {
        t: Element,
        /// Inputs and outputs of a row, and the rank.
        sizes: [usize; 3],
        x: Buffer,
        a: Buffer,
        b: Buffer,
        scale: f32,
        out: Buffer,
    },
    AddTerm {
        t: Element,
        term: Buffer,
        out: Buffer,
    },
    LowRankBack {
        t: Element,
        /// Inputs and outputs of a row, and the rank.
        sizes: [usize; 3],
        x: Buffer,
        dy: Buffer,
        a: Buffer,
        b: Buffer,
        scale: f32,
        /// `h`, `g` and `dh`, if asked for.
        folds: Option<[Buffer; 3]>,
        dx: Option<Out>,
    },
}

impl Op {
    pub fn run(self) -> Result<()> {
        match self {
            Self::LowRank {
                t,
                sizes: [inputs, outputs, rank],
                x,
                a,
                b,
                scale,
                out,
            } => {
                let (x, a, b) = (t.read(&x), a.to_f32s(), b.to_f32s());
                let mut values = Vec::with_capacity(x.len() / inputs * outputs);
                for x in x.chunks_exact(inputs) {
                    let low: Vec<f32> = a.chunks_exact(inputs).map(|a| dot(a, x)).collect();
                    values.extend(b.chunks_exact(rank).map(|b| dot(b, &low) * scale));
                }
                Element::F32.write(&out, &values)
            }
            Self::AddTerm { t, term, out } => {
                let term = term.to_f32s();
                let values: Vec<f32> = t
                    .read(&out)
                    .iter()
                    .zip(term)
                    // A zero is added as `-0.0`, which leaves every value's bits as they are.
                    .map(|(&v, term)| v + if term == 0.0 { -0.0 } else { term })
                    .collect();
                t.write(&out, &values)
            }
            Self::LowRankBack {
                t,
                sizes: [inputs, outputs, rank],
                x,
                dy,
                a,
                b,
                scale,
                folds,
                dx,
            } => {
                let dys = dy.to_f32s();
                let (a, b) = (a.to_f32s(), b.to_f32s());
                let rows = dys.len() / outputs;
                // `x` is read only for the factors' gradients.
                let xs = folds.as_ref().map(|_| t.read(&x));
                let mut made = folds.as_ref().map(|_| {
                    let rank_wide = || Vec::with_capacity(rows * rank);
                    [rank_wide(), Vec::with_capacity(dys.len()), rank_wide()]
                });
                let mut dxs = Vec::with_capacity(dx.as_ref().map_or(0, |_| rows * inputs));
                for (row, dy) in dys.chunks_exact(outputs).enumerate() {
                    let g: Vec<f32> = dy.iter().map(|dy| dy * scale).collect();
                    let dlow: Vec<f32> = (0..rank)
                        .map(|k| {
                            g.iter()
                                .zip(b.chunks_exact(rank))
                                .map(|(g, b)| g * b[k])
                                .sum()
                        })
                        .collect();
                    if dx.is_some() {
                        dxs.extend((0..inputs).map(|i| {
                            let terms = dlow.iter().zip(a.chunks_exact(inputs));
                            terms.map(|(dh, a)| dh * a[i]).sum::<f32>()
                        }));
                    }
                    if let (Some([lows, scaled, dlows]), Some(xs)) = (&mut made, &xs) {
                        let x = &xs[row * inputs..][..inputs];
                        lows.extend(a.chunks_exact(inputs).map(|a| dot(a, x)));
                        scaled.extend(g);
                        dlows.extend(dlow);
                    }
                }
                if let (Some(bufs), Some(made)) = (&folds, &made) {
                    for (buffer, values) in bufs.iter().zip(made) {
                        Element::F32.write(buffer, values)?;
                    }
                }
                dx.map_or(Ok(()), |dx| dx.put(dxs))
            }
        }
    }
}

impl LowRankProduct for Backend {
    fn low_rank(
        &self,
        batch: &mut Batch,
        dtype: DType,
        x: &Buffer,
        [a, b]: [&Buffer; 2],
        (rank, scale): (usize, f32),
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let inputs = Element::F32.rows(a, rank)?;
        let outputs = Element::F32.rows(b, rank)?;
        let rows = t.rows(x, inputs)?;
        TensorDesc::new(DType::F32, [rows, outputs]).check_bytes(out.byte_len())?;
        batch.run(Command::Term(Op::LowRank {
            t,
            sizes: [inputs, outputs, rank],
            x: x.alias(),
            a: a.alias(),
            b: b.alias(),
            scale,
            out: out.alias(),
        }));
        Ok(())
    }
}

impl AddTerm for Backend {
    fn add_term(
        &self,
        batch: &mut Batch,
        dtype: DType,
        term: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let values = t.rows(out, 1)?;
        TensorDesc::new(DType::F32, [values]).check_bytes(term.byte_len())?;
        batch.run(Command::Term(Op::AddTerm {
            t,
            term: term.alias(),
            out: out.alias(),
        }));
        Ok(())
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
        let t = Element::new(dtype)?;
        let inputs = Element::F32.rows(a, rank)?;
        let outputs = Element::F32.rows(b, rank)?;
        let rows = t.rows(x, inputs)?;
        let f32s = |width: usize, buffer: &Buffer| {
            TensorDesc::new(DType::F32, [rows, width]).check_bytes(buffer.byte_len())
        };
        f32s(outputs, dy)?;
        if let Some([h, g, dh]) = &outs.folds {
            f32s(rank, h)?;
            f32s(outputs, g)?;
            f32s(rank, dh)?;
        }
        if let Some(dx) = &outs.dx {
            f32s(inputs, dx.out)?;
        }
        batch.run(Command::Term(Op::LowRankBack {
            t,
            sizes: [inputs, outputs, rank],
            x: x.alias(),
            dy: dy.alias(),
            a: a.alias(),
            b: b.alias(),
            scale,
            folds: outs
                .folds
                .as_ref()
                .map(|folds| folds.each_ref().map(|b| b.alias())),
            dx: outs.dx.as_ref().map(Out::new),
        }));
        Ok(())
    }
}
