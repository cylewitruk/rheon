//! What terms run: low-rank products, and their addition to a product's output.

use std::cell::Cell;

use rheon_core::{DType, Error, Result, TensorDesc, backend::DeviceBuffer as _};
use rheon_layers::base::{AddTerm, LowRankBack, LowRankOuts, LowRankProduct, LowRankStacked};

use crate::{
    Backend, Batch, Buffer, Command, Uses,
    back::Out,
    element::Element,
    math::{dots, dots_into},
};

/// Low-rank product dimensions disagree.
#[derive(Debug, thiserror::Error)]
pub enum TermError {
    /// Each output needs one factor pair.
    #[error("{actual} low-rank factors for {expected} outputs")]
    Factors {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
}

/// The low-rank operations a thread has encoded, by kind: to show in a measurement where each `x · Aᵀ` was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LowRankCounts {
    /// Whole low-rank products, `x · Aᵀ` made inside.
    pub whole: usize,
    /// Stacked `x · Aᵀ` products, and the `A`s they took in all.
    pub down: [usize; 2],
    /// Products from a kept or stacked `h`.
    pub up: usize,
    /// Backwards that made `h` again.
    pub back_made: usize,
}

thread_local! {
    static COUNTS: Cell<LowRankCounts> = const { Cell::new(LowRankCounts { whole: 0, down: [0, 0], up: 0, back_made: 0 }) };
}

/// The low-rank operations this thread has encoded so far.
pub fn low_rank_counts() -> LowRankCounts {
    COUNTS.get()
}

/// Counts an operation this thread encodes.
fn count(f: impl FnOnce(&mut LowRankCounts)) {
    let mut counts = COUNTS.get();
    f(&mut counts);
    COUNTS.set(counts);
}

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
    LowRankDown {
        t: Element,
        inputs: usize,
        x: Buffer,
        /// Each `a` with its rank, and the `h` it makes.
        factors: Vec<(Buffer, usize, Buffer)>,
    },
    LowRankUp {
        /// Outputs of a row, and the rank.
        sizes: [usize; 2],
        h: Buffer,
        b: Buffer,
        scale: f32,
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
        /// `h`, if asked for.
        h: Option<Buffer>,
        /// `g` and `dh`, if asked for.
        folds: Option<[Buffer; 2]>,
        dx: Option<Out>,
    },
}

impl Op {
    pub fn run(self) -> Result<()> {
        match self {
            Self::LowRank {
                t,
                sizes,
                x,
                a,
                b,
                scale,
                out,
            } => low_rank(t, sizes, [&x, &a, &b], scale, &out),
            Self::LowRankDown {
                t,
                inputs,
                x,
                factors,
            } => low_rank_down(t, inputs, &x, &factors),
            Self::LowRankUp {
                sizes,
                h,
                b,
                scale,
                out,
            } => low_rank_up(sizes, [&h, &b], scale, &out),
            Self::AddTerm { t, term, out } => {
                let term = term.f32s();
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
                h,
                folds,
                dx,
            } => {
                let dys = dy.f32s();
                let (a, b) = (a.f32s(), b.f32s());
                let rows = dys.len() / outputs;
                // `x` is read only for `h`.
                let xs = h.as_ref().map(|_| t.read(&x));
                let mut lows = h.as_ref().map(|_| Vec::with_capacity(rows * rank));
                let mut made = folds.as_ref().map(|_| {
                    [
                        Vec::with_capacity(dys.len()),
                        Vec::with_capacity(rows * rank),
                    ]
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
                    if let (Some(lows), Some(xs)) = (&mut lows, &xs) {
                        let x = &xs[row * inputs..][..inputs];
                        dots_into(a.chunks_exact(inputs), x, lows);
                    }
                    if let Some([scaled, dlows]) = &mut made {
                        scaled.extend(g);
                        dlows.extend(dlow);
                    }
                }
                if let (Some(buffer), Some(values)) = (&h, &lows) {
                    Element::F32.write(buffer, values)?;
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

/// `((x · aᵀ) · bᵀ) · scale` of rows `x` of type `t`, `inputs` wide, into `out`, `outputs` wide.
fn low_rank(
    t: Element,
    [inputs, outputs, rank]: [usize; 3],
    [x, a, b]: [&Buffer; 3],
    scale: f32,
    out: &Buffer,
) -> Result<()> {
    let (x, a, b) = (t.read(x), a.f32s(), b.f32s());
    let mut values = Vec::with_capacity(x.len() / inputs * outputs);
    for x in x.chunks_exact(inputs) {
        let low = dots(a.chunks_exact(inputs), x);
        let up = dots(b.chunks_exact(rank), &low);
        values.extend(up.into_iter().map(|v| v * scale));
    }
    Element::F32.write(out, &values)
}

/// `h = x · aᵀ` of rows `x`, `inputs` wide, of type `t`, for each of `factors`' `a`, with its rank, into its `h`.
fn low_rank_down(
    t: Element,
    inputs: usize,
    x: &Buffer,
    factors: &[(Buffer, usize, Buffer)],
) -> Result<()> {
    let x = t.read(x);
    let factors: Vec<(Vec<f32>, &Buffer)> =
        (factors.iter()).map(|(a, _, h)| (a.f32s(), h)).collect();
    let mut hs: Vec<Vec<f32>> = factors.iter().map(|_| Vec::new()).collect();
    for x in x.chunks_exact(inputs) {
        for ((a, _), h) in factors.iter().zip(&mut hs) {
            dots_into(a.chunks_exact(inputs), x, h);
        }
    }
    for ((_, out), h) in factors.iter().zip(&hs) {
        Element::F32.write(out, h)?;
    }
    Ok(())
}

/// `t = (h · bᵀ) · scale` of rows `h`, `rank` wide, into `out`, `outputs` wide.
fn low_rank_up(
    [outputs, rank]: [usize; 2],
    [h, b]: [&Buffer; 2],
    scale: f32,
    out: &Buffer,
) -> Result<()> {
    let (h, b) = (h.f32s(), b.f32s());
    let mut values = Vec::with_capacity(h.len() / rank * outputs);
    for low in h.chunks_exact(rank) {
        let up = dots(b.chunks_exact(rank), low);
        values.extend(up.into_iter().map(|v| v * scale));
    }
    Element::F32.write(out, &values)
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
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        let inputs = Element::F32.rows(a, rank)?;
        let outputs = Element::F32.rows(b, rank)?;
        let rows = t.rows(x, inputs)?;
        TensorDesc::new(DType::F32, [rows, outputs]).check_bytes(out.byte_len())?;
        count(|c| c.whole += 1);
        batch.run(
            Command::Term(Op::LowRank {
                t,
                sizes: [inputs, outputs, rank],
                x: x.read_by(&mut uses),
                a: a.read_by(&mut uses),
                b: b.read_by(&mut uses),
                scale,
                out: out.written_by(&mut uses),
            }),
            uses,
        );
        Ok(())
    }
}

impl LowRankStacked for Backend {
    fn low_rank_down(
        &self,
        batch: &mut Batch,
        dtype: DType,
        x: &Buffer,
        factors: &[(&Buffer, usize)],
        outs: &mut [&mut Buffer],
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        if factors.len() != outs.len() {
            return Err(Error::mismatch(TermError::Factors {
                actual: factors.len(),
                expected: outs.len(),
            }));
        }
        let Some(&(first, rank)) = factors.first() else {
            return Ok(());
        };
        let inputs = Element::F32.rows(first, rank)?;
        let rows = t.rows(x, inputs)?;
        let mut all = Vec::with_capacity(factors.len());
        for (&(a, rank), h) in factors.iter().zip(outs.iter_mut()) {
            TensorDesc::new(DType::F32, [rank, inputs]).check_bytes(a.byte_len())?;
            TensorDesc::new(DType::F32, [rows, rank]).check_bytes(h.byte_len())?;
            all.push((a.read_by(&mut uses), rank, h.written_by(&mut uses)));
        }
        count(|c| c.down = [c.down[0] + 1, c.down[1] + all.len()]);
        batch.run(
            Command::Term(Op::LowRankDown {
                t,
                inputs,
                x: x.read_by(&mut uses),
                factors: all,
            }),
            uses,
        );
        Ok(())
    }

    fn low_rank_up(
        &self,
        batch: &mut Batch,
        h: &Buffer,
        b: &Buffer,
        (rank, scale): (usize, f32),
        out: &mut Buffer,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let outputs = Element::F32.rows(b, rank)?;
        let rows = Element::F32.rows(h, rank)?;
        TensorDesc::new(DType::F32, [rows, outputs]).check_bytes(out.byte_len())?;
        count(|c| c.up += 1);
        batch.run(
            Command::Term(Op::LowRankUp {
                sizes: [outputs, rank],
                h: h.read_by(&mut uses),
                b: b.read_by(&mut uses),
                scale,
                out: out.written_by(&mut uses),
            }),
            uses,
        );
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
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        let values = t.rows(out, 1)?;
        TensorDesc::new(DType::F32, [values]).check_bytes(term.byte_len())?;
        batch.run(
            Command::Term(Op::AddTerm {
                t,
                term: term.read_by(&mut uses),
                out: out.written_by(&mut uses),
            }),
            uses,
        );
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
        mut outs: LowRankOuts<'_, Self>,
    ) -> Result<()> {
        let mut uses = Uses::default();
        let t = Element::new(dtype)?;
        let inputs = Element::F32.rows(a, rank)?;
        let outputs = Element::F32.rows(b, rank)?;
        let rows = t.rows(x, inputs)?;
        let f32s = |width: usize, buffer: &Buffer| {
            TensorDesc::new(DType::F32, [rows, width]).check_bytes(buffer.byte_len())
        };
        f32s(outputs, dy)?;
        if let Some(h) = &outs.h {
            f32s(rank, h)?;
        }
        if let Some([g, dh]) = &outs.folds {
            f32s(outputs, g)?;
            f32s(rank, dh)?;
        }
        if let Some(dx) = &outs.dx {
            f32s(inputs, dx.out)?;
        }
        if outs.h.is_some() {
            count(|c| c.back_made += 1);
        }
        batch.run(
            Command::Term(Op::LowRankBack {
                t,
                sizes: [inputs, outputs, rank],
                x: x.read_by(&mut uses),
                dy: dy.read_by(&mut uses),
                a: a.read_by(&mut uses),
                b: b.read_by(&mut uses),
                scale,
                h: outs.h.as_mut().map(|h| h.written_by(&mut uses)),
                folds: (outs.folds.as_mut())
                    .map(|folds| folds.each_mut().map(|b| b.written_by(&mut uses))),
                dx: outs.dx.as_mut().map(|c| Out::new(c, &mut uses)),
            }),
            uses,
        );
        Ok(())
    }
}
