//! Warm BF16 projection. Inputs, uploads and readback stay outside the timed sample.

use std::{fs, path::Path};

use half::bf16;
use rheon_backend_cpu::Backend as Cpu;
use rheon_bench::{
    Engine, Times,
    protocol::{self, Hello, Output, Prepared, Verdict},
    stats::Draws,
};
use rheon_core::{
    Completion as _, DType, Dense, DenseMatrix, Queue as _, ReadBack, TensorDesc, TensorView,
    WeightArithmetic,
};
use rheon_layers::base::Linear;
use serde::Deserialize;
use serde_json::json;

use crate::{CaseError, Error, Result, RunError, parts::case_of};

/// Kind understood by the generator, checker and engine.
pub const KIND: &str = "dense-projection";

/// One matrix applied to independent rows.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// Rows in the batch.
    pub rows: usize,
    /// Width of an input row.
    pub inputs: usize,
    /// Width of an output row.
    pub outputs: usize,
    /// Seed for the weights followed by the inputs.
    pub seed: u64,
}

impl Case {
    /// Require nonempty, byte-addressable BF16 arrays.
    fn check(&self) -> Result<()> {
        for (a, b) in [
            (self.outputs, self.inputs),
            (self.rows, self.inputs),
            (self.rows, self.outputs),
        ] {
            if a == 0 || b == 0 || a > isize::MAX as usize / 2 / b {
                return Err(CaseError::Projection(Box::new(Self { ..*self })).into());
            }
        }
        Ok(())
    }
}

/// Small dyadic numbers keep the reference sums exact for the benchmark widths.
pub fn generate(case: &Case, folder: &Path) -> Result<()> {
    case.check()?;
    let mut rng = Draws::new(case.seed);
    for (name, rows) in [("weight", case.outputs), ("input", case.rows)] {
        let bytes: Vec<_> = (0..rows * case.inputs)
            .flat_map(|_| bf16::from_f32((rng.below(17) as f32 - 8.) / 8.).to_le_bytes())
            .collect();
        fs::write(folder.join(name), bytes)?;
    }
    Ok(())
}

/// Resources prepared once per case.
struct Ready<B: Linear<Dense>> {
    weight: B::Matrix,
    input: B::Buffer,
    output: B::Buffer,
    queue: B::Queue,
}

impl<B: Linear<Dense>> Ready<B> {
    /// Upload identical saved bytes on the candidate and on the reference.
    fn load(backend: &B, case: &Case, folder: &Path) -> Result<Self> {
        case.check()?;
        let desc = |rows| TensorDesc::new(DType::BF16, [rows, case.inputs]);
        let weight = fs::read(folder.join("weight"))?;
        let view = TensorView::new(desc(case.outputs), &weight)?;
        let input = fs::read(folder.join("input"))?;
        Ok(Self {
            weight: backend.matrix(&DenseMatrix::new(view)?.into())?,
            input: backend.upload(&TensorView::new(desc(case.rows), &input)?)?,
            output: backend.alloc(&TensorDesc::new(DType::BF16, [case.rows, case.outputs]))?,
            queue: backend.new_queue()?,
        })
    }

    /// One submission through host completion.
    fn project(&mut self, backend: &B) -> Result<()> {
        let mut batch = self.queue.batch();
        backend.matmul(
            &mut batch,
            DType::BF16,
            WeightArithmetic::Stored,
            &self.weight,
            &self.input,
            &mut self.output,
        )?;
        self.queue.commit(batch).wait_host()?;
        Ok(())
    }
}

/// Require every kept answer to reproduce the CPU backend's bytes.
pub fn check(case: &Case, folder: &Path, outputs: &[Output]) -> Result<Verdict> {
    let cpu = Cpu::new();
    let mut ready = Ready::load(&cpu, case, folder)?;
    ready.project(&cpu)?;
    let expected = cpu.read_back(&ready.output)?;
    let mut failures = Vec::new();
    for output in outputs {
        if fs::read(&output.file)? != expected {
            failures.push(output.id);
        }
    }
    Ok(Verdict {
        right: !outputs.is_empty() && failures.is_empty(),
        distance: None,
        notes: format!(
            "{} samples checked against CPU BF16, differing samples {failures:?}",
            outputs.len()
        ),
    })
}

/// One warm matrix with no staging or answer checks inside a sample.
pub struct Runner<B: Linear<Dense>> {
    backend: B,
    device: String,
    ready: Option<Ready<B>>,
}

impl<B: Linear<Dense>> Runner<B> {
    /// Bind the engine to a particular device and schedule.
    pub fn new(backend: B, device: String) -> Self {
        Self {
            backend,
            device,
            ready: None,
        }
    }
}

impl<B: Linear<Dense> + ReadBack> Engine for Runner<B> {
    type Error = Error;

    fn hello(&self) -> Hello {
        Hello {
            name: "rheon-projection".into(),
            device: self.device.clone(),
            versions: [("rheon".into(), env!("CARGO_PKG_VERSION").to_owned())].into(),
        }
    }

    fn prepare(&mut self, case: &protocol::Case) -> Result<Prepared> {
        let (said, folder): (Case, _) = case_of(case, KIND)?;
        self.ready = None;
        self.ready = Some(Ready::load(&self.backend, &said, folder)?);
        Ok(Prepared {
            what: json!({"dtype":"BF16","rows":said.rows,"inputs":said.inputs,"outputs":said.outputs,"resident":true,"schedule":self.device}),
        })
    }

    fn sample(&mut self, _: usize, _: &mut Times) -> Result<()> {
        self.ready
            .as_mut()
            .ok_or(RunError::NotReady)?
            .project(&self.backend)
    }

    fn output(&mut self, _: usize, to: &Path) -> Result<()> {
        let ready = self.ready.as_ref().ok_or(RunError::NotReady)?;
        Ok(fs::write(to, self.backend.read_back(&ready.output)?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::{Case, Cpu, Ready, check, generate};
    use rheon_bench::protocol::Output;
    use rheon_core::ReadBack as _;
    use std::{fs, slice};
    use tempfile::TempDir;

    /// A single changed bit in a kept output invalidates a run.
    #[test]
    fn checks_the_entire_projection() {
        let folder = TempDir::new().unwrap();
        let case = Case {
            rows: 3,
            inputs: 7,
            outputs: 5,
            seed: 4,
        };
        generate(&case, folder.path()).unwrap();
        let cpu = Cpu::new();
        let mut ready = Ready::load(&cpu, &case, folder.path()).unwrap();
        ready.project(&cpu).unwrap();
        let mut bytes = cpu.read_back(&ready.output).unwrap();
        let output = Output {
            id: 1,
            file: folder.path().join("answer"),
        };
        let verdict = || check(&case, folder.path(), slice::from_ref(&output)).unwrap();
        fs::write(&output.file, &bytes).unwrap();
        assert!(verdict().right);
        bytes[29] ^= 1;
        fs::write(&output.file, &bytes).unwrap();
        assert!(!verdict().right);
    }
}
