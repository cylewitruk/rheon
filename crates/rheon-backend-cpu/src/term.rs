//! What terms run: low-rank products, and their addition to a product's output.

use rheon_core::{DType, Result, TensorDesc, backend::DeviceBuffer as _};
use rheon_layers_base::{AddTerm, LowRankProduct};

use crate::{Backend, Batch, Buffer, Command, element::Element, math::dot};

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
