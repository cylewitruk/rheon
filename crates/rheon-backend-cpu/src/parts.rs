//! The steps that experts are made of.

use rheon_core::{
    Activations, DType, Error, ExpertKey, PickId, QuantFormat, Records, Result, TensorDesc,
    WeightArithmetic, backend::DeviceBuffer as _,
};
use rheon_layers::moe::{
    Best, ExactExpertSteps, ExactPackedRoutes, ExpertRows, ExpertSteps, OfScores, OfScoresParams,
    PackedRoutes, PartedParams, RouteSteps, Softmax, check_experts, check_finish, check_logits,
    check_take, packed_router, parted_rows,
};

use crate::{
    Backend, Batch, Buffer, Command, Uses, base, cores, element::Element, math::dots, moe::Stored,
};

/// An expert record cannot supply a product operand.
#[derive(Debug, thiserror::Error)]
pub enum RecordProductError {
    /// The record does not have this matrix.
    #[error("no matrix {matrix} of {key:?}")]
    Matrix {
        /// Requested key.
        key: ExpertKey,
        /// Matrix index.
        matrix: usize,
    },
    /// The operand must be a vector.
    #[error("matrix {matrix} of {key:?} has {width} columns, expected one")]
    Vector {
        /// Requested key.
        key: ExpertKey,
        /// Matrix index.
        matrix: usize,
        /// Row width.
        width: usize,
    },
}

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
    /// A packed route of a softmax's best picks, weighed by their scores, from logits.
    Finish {
        params: PartedParams<OfScoresParams>,
        logits: Buffer,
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
                    let rows: Vec<_> = own.chunks_exact(width).collect();
                    values.extend(cores::flat_map(&rows, matrix.work(), |x| {
                        matrix.product(t, arithmetic, x)
                    }));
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
                let (matrix, x) = (matrix.f32s(), from.read(&x));
                let bias = bias.map(|bias| bias.f32s());
                let bias = |expert: usize| bias.as_ref().map_or(0.0, |b| b[expert]);
                let mut values = Vec::new();
                for x in x.chunks_exact(hidden) {
                    let experts = dots(matrix.chunks_exact(hidden), x);
                    values.extend(experts.iter().enumerate().map(|(e, v)| v + bias(e)));
                }
                to.write(&out, &values)
            }
            Self::Finish {
                params,
                logits,
                out,
            } => {
                let mut logits = Element::new(params.logits)?.read(&logits);
                let rows = parted_rows::<Softmax, Best, OfScores>(
                    &params,
                    (&Vec::new(), &[]),
                    &mut logits,
                    &[],
                )?;
                out.overwrite(&packed_router(&params).encode(&rows)?)
            }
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
    uses: &mut Uses,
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
            let stored = stored.ok_or_else(|| {
                Error::mismatch(RecordProductError::Matrix {
                    key: expert.lease.key(),
                    matrix,
                })
            })?;
            if let Some(arithmetic) = arithmetic {
                let rounds = base::Stored::rounds(&stored.layout);
                base::check_rounded(t, arithmetic, rounds)?;
            }
            let stored = Stored::new(stored);
            let ([height, width], rows) = (stored.shape(), expert.picks.len());
            if vector && width != 1 {
                return Err(Error::mismatch(RecordProductError::Vector {
                    key: expert.lease.key(),
                    matrix,
                    width,
                }));
            }
            inputs += rows * if vector { height } else { width };
            outputs += rows * height;
            Ok((expert.lease.buffer().read_by(uses), stored, rows))
        })
        .collect::<Result<_>>()?;
    for (buffer, values) in [(x, inputs), (out, outputs)] {
        TensorDesc::new(t.dtype(), [values]).check_bytes(buffer.byte_len())?;
    }
    Ok(served)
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
        let mut uses = Uses::default();
        let t = Element::new(activations.dtype)?;
        check_take::<Self>(activations, x, picks, out)?;
        batch.run(
            Command::Parts(Op::Take {
                t,
                width: activations.width,
                rows: picks.iter().map(|p| p.row).collect(),
                x: x.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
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
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        let served = served::<Q>(
            t,
            records,
            experts,
            matrix,
            Some(arithmetic),
            [x, out],
            &mut uses,
        )?;
        batch.run(
            Command::Parts(Op::Product {
                t,
                arithmetic,
                served,
                x: x.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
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
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        let served = served::<Q>(t, records, experts, matrix, None, [x, out], &mut uses)?;
        batch.run(
            Command::Parts(Op::Sum {
                t,
                served,
                x: x.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

/// Every row is computed on its own, in a fixed order.
impl<Q: QuantFormat<Layout: base::Stored>> ExactExpertSteps<Q> for Backend {}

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
        let mut uses = Uses::default();
        let types = [from, to];
        let (from, to) = (Element::new(from)?, Element::new(to)?);
        check_logits::<Self>(types, hidden, matrix, bias, x, out)?;
        batch.run(
            Command::Parts(Op::Logits {
                from,
                to,
                hidden,
                matrix: matrix.read_by(&mut uses),
                bias: bias.map(|b| b.read_by(&mut uses)),
                x: x.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }

    fn bytes(&self, buffer: &Buffer) -> Result<Vec<u8>> {
        Ok(buffer.to_bytes())
    }
}

/// The host's arithmetic, as `Parted` lands it.
impl PackedRoutes<Softmax, OfScores> for Backend {
    fn finish(
        &self,
        batch: &mut Batch,
        params: &PartedParams<OfScoresParams>,
        logits: &Buffer,
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        check_finish::<Self, _>(params, logits, out)?;
        batch.run(
            Command::Parts(Op::Finish {
                params: *params,
                logits: logits.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

/// Every row is routed on its own, in a fixed order.
impl ExactPackedRoutes<Softmax, OfScores> for Backend {}
