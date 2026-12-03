//! The steps that experts are made of.

use rheon_core::{
    Activations, DType, Error, PickId, QuantFormat, Records, Result, TensorDesc, WeightArithmetic,
    backend::DeviceBuffer as _,
};
use rheon_layers_moe::{Binary, ExpertRows, ExpertSteps, RouteSteps, Unary, check_experts};

use crate::{
    Backend, Batch, Buffer, Command, base,
    element::Element,
    math::{dot, maximum, minimum, sigmoid, silu},
    moe::Stored,
};

pub enum Op {
    Take {
        t: Element,
        width: usize,
        rows: Vec<usize>,
        x: Buffer,
        out: Buffer,
    },
    Product {
        t: Element,
        arithmetic: WeightArithmetic,
        /// Each expert's record, its matrix in it, and its rows.
        served: Vec<(Buffer, Stored, usize)>,
        x: Buffer,
        out: Buffer,
    },
    /// The matrices have one column.
    Sum {
        t: Element,
        served: Vec<(Buffer, Stored, usize)>,
        x: Buffer,
        out: Buffer,
    },
    /// The scores of a router, before they are scores.
    Logits {
        from: Element,
        to: Element,
        hidden: usize,
        matrix: Buffer,
        bias: Option<Buffer>,
        x: Buffer,
        out: Buffer,
    },
    Unary {
        t: Element,
        op: Unary,
        x: Buffer,
        out: Buffer,
    },
    Binary {
        t: Element,
        op: Binary,
        a: Buffer,
        b: Buffer,
        out: Buffer,
    },
}

impl Op {
    pub fn run(self) -> Result<()> {
        match self {
            Self::Take {
                t,
                width,
                rows,
                x,
                out,
            } => {
                let x = t.read(&x);
                let taken = rows.iter().flat_map(|row| &x[row * width..][..width]);
                t.write(&out, &taken.copied().collect::<Vec<_>>())
            }
            Self::Product {
                t,
                arithmetic,
                served,
                x,
                out,
            } => {
                let x = t.read(&x);
                let (mut rest, mut values) = (&x[..], Vec::new());
                for (record, matrix, rows) in &served {
                    let width = matrix.shape()[1];
                    let (own, after) = rest.split_at(rows * width);
                    rest = after;
                    let matrix = matrix.load(&record.lock())?;
                    for x in own.chunks_exact(width) {
                        values.extend(matrix.product(t, arithmetic, x));
                    }
                }
                t.write(&out, &values)
            }
            Self::Sum { t, served, x, out } => {
                let x = t.read(&x);
                let (mut rest, mut values) = (&x[..], Vec::new());
                for (record, vector, rows) in &served {
                    let width = vector.shape()[0];
                    let (own, after) = rest.split_at(rows * width);
                    rest = after;
                    let vector = vector.load(&record.lock())?;
                    let vector = vector.product(Element::F32, WeightArithmetic::Stored, &[1.0]);
                    for x in own.chunks_exact(width) {
                        values.extend(x.iter().zip(&vector).map(|(x, v)| x + v));
                    }
                }
                t.write(&out, &values)
            }
            Self::Logits {
                from,
                to,
                hidden,
                matrix,
                bias,
                x,
                out,
            } => {
                let (matrix, x) = (matrix.to_f32s(), from.read(&x));
                let bias = bias.map(|bias| bias.to_f32s());
                let bias = |expert: usize| bias.as_ref().map_or(0.0, |b| b[expert]);
                let mut values = Vec::new();
                for x in x.chunks_exact(hidden) {
                    let experts = matrix.chunks_exact(hidden).enumerate();
                    values.extend(experts.map(|(e, m)| dot(m, x) + bias(e)));
                }
                to.write(&out, &values)
            }
            Self::Unary { t, op, x, out } => {
                let values = t.read(&x).into_iter().map(|v| unary(t, op, v));
                t.write(&out, &values.collect::<Vec<_>>())
            }
            Self::Binary { t, op, a, b, out } => {
                let (a, b) = (t.read(&a), t.read(&b));
                let values = a.iter().zip(&b).map(|(a, b)| match op {
                    Binary::Add => a + b,
                    Binary::Multiply => a * b,
                });
                t.write(&out, &values.collect::<Vec<_>>())
            }
        }
    }
}

fn unary(t: Element, op: Unary, v: f32) -> f32 {
    match op {
        Unary::Copy => v,
        Unary::Silu => silu(v),
        Unary::Sigmoid => sigmoid(v),
        Unary::Relu => maximum(v, 0.0),
        Unary::Square => v * v,
        Unary::Scale(by) => v * by,
        Unary::Offset(by) => v + by,
        Unary::Clamp { low, high } => {
            let v = low.map_or(v, |low| maximum(v, t.round(low)));
            high.map_or(v, |high| minimum(v, t.round(high)))
        }
    }
}

/// Each expert's record, matrix `matrix` in it, and how many rows it serves, for matrices that each turn a row of `x` into one of
/// `out`. With an arithmetic, that is a product. Without, they are vectors, which are added.
fn served<Q: QuantFormat<Layout: base::Stored>>(
    t: Element,
    records: &impl Records<Q::Layout>,
    experts: &[ExpertRows<Backend>],
    matrix: usize,
    arithmetic: Option<WeightArithmetic>,
    [x, out]: [&Buffer; 2],
) -> Result<Vec<(Buffer, Stored, usize)>> {
    check_experts(records, usize::MAX, experts)?;
    let (mut inputs, mut outputs) = (0, 0);
    let vector = arithmetic.is_none();
    // Without picks, nothing is read.
    let served = experts
        .iter()
        .filter(|expert| !expert.picks.is_empty())
        .map(|expert| {
            let record = records.of(expert.lease.key())?;
            let stored = record.matrices().get(matrix);
            let stored = stored
                .ok_or_else(|| Error::Shape(format!("a record without a matrix {matrix}")))?;
            if let Some(arithmetic) = arithmetic {
                let rounds = base::Stored::rounds(&stored.layout);
                base::check_rounded(t, arithmetic, rounds)?;
            }
            let stored = Stored::new(stored);
            let ([height, width], rows) = (stored.shape(), expert.picks.len());
            if vector && width != 1 {
                return Err(Error::Shape(format!("a vector of {width} columns")));
            }
            inputs += rows * if vector { height } else { width };
            outputs += rows * height;
            Ok((expert.lease.buffer().alias(), stored, rows))
        })
        .collect::<Result<_>>()?;
    for (buffer, values) in [(x, inputs), (out, outputs)] {
        TensorDesc::new(t.dtype(), [values]).check_bytes(buffer.byte_len())?;
    }
    Ok(served)
}

fn same_size(t: Element, buffers: &[&Buffer]) -> Result<()> {
    let len = buffers[0].byte_len();
    TensorDesc::count_rows(t.dtype(), 1, len)?;
    match buffers.iter().find(|b| b.byte_len() != len) {
        None => Ok(()),
        Some(other) => Err(Error::Shape(format!(
            "{len} and {} bytes",
            other.byte_len()
        ))),
    }
}

impl<Q: QuantFormat<Layout: base::Stored>> ExpertSteps<Q> for Backend {
    fn take(
        &self,
        batch: &mut Batch,
        activations: &Activations,
        x: &Buffer,
        picks: &[PickId],
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(activations.dtype)?;
        let rows = t.rows(x, activations.width)?;
        activations.rows(picks.len()).check_bytes(out.byte_len())?;
        if let Some(pick) = picks.iter().find(|p| p.row >= rows) {
            return Err(Error::Shape(format!("{pick:?} of {rows} rows")));
        }
        batch.run(Command::Parts(Op::Take {
            t,
            width: activations.width,
            rows: picks.iter().map(|p| p.row).collect(),
            x: x.alias(),
            out: out.alias(),
        }));
        Ok(())
    }

    fn record_product(
        &self,
        batch: &mut Batch,
        dtype: DType,
        arithmetic: WeightArithmetic,
        records: &impl Records<Q::Layout>,
        experts: &[ExpertRows<Self>],
        matrix: usize,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let served = served::<Q>(t, records, experts, matrix, Some(arithmetic), [x, out])?;
        batch.run(Command::Parts(Op::Product {
            t,
            arithmetic,
            served,
            x: x.alias(),
            out: out.alias(),
        }));
        Ok(())
    }

    fn record_sum(
        &self,
        batch: &mut Batch,
        dtype: DType,
        records: &impl Records<Q::Layout>,
        experts: &[ExpertRows<Self>],
        matrix: usize,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        let served = served::<Q>(t, records, experts, matrix, None, [x, out])?;
        batch.run(Command::Parts(Op::Sum {
            t,
            served,
            x: x.alias(),
            out: out.alias(),
        }));
        Ok(())
    }

    fn unary(
        &self,
        batch: &mut Batch,
        dtype: DType,
        op: Unary,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        same_size(t, &[x, out])?;
        batch.run(Command::Parts(Op::Unary {
            t,
            op,
            x: x.alias(),
            out: out.alias(),
        }));
        Ok(())
    }

    fn binary(
        &self,
        batch: &mut Batch,
        dtype: DType,
        op: Binary,
        a: &Buffer,
        b: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let t = Element::new(dtype)?;
        same_size(t, &[a, b, out])?;
        batch.run(Command::Parts(Op::Binary {
            t,
            op,
            a: a.alias(),
            b: b.alias(),
            out: out.alias(),
        }));
        Ok(())
    }
}

impl RouteSteps for Backend {
    fn logits(
        &self,
        batch: &mut Batch,
        [from, to]: [DType; 2],
        hidden: usize,
        matrix: &Buffer,
        bias: Option<&Buffer>,
        x: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let (from, to) = (Element::new(from)?, Element::new(to)?);
        let rows = from.rows(x, hidden)?;
        let experts = Element::F32.rows(matrix, hidden)?;
        TensorDesc::new(to.dtype(), [rows, experts]).check_bytes(out.byte_len())?;
        if let Some(bias) = bias {
            TensorDesc::new(DType::F32, [experts]).check_bytes(bias.byte_len())?;
        }
        batch.run(Command::Parts(Op::Logits {
            from,
            to,
            hidden,
            matrix: matrix.alias(),
            bias: bias.map(Buffer::alias),
            x: x.alias(),
            out: out.alias(),
        }));
        Ok(())
    }

    fn bytes(&self, buffer: &Buffer) -> Result<Vec<u8>> {
        Ok(buffer.to_bytes())
    }
}
