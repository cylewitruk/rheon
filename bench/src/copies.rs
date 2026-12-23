//! The kind `row-copies`: rows copied on a device as a step copies them, for how a backend copies rows of whole words.
//!
//! A case copies in one of two patterns: `move`, a buffer's `rows` rows into another, as a growing cache moves when its memory is
//! full; or `join`, each of `rows` rows of two buffers beside each other, a copy a row of each, as a draft's join puts a row's embedding
//! beside it. If `after_launch`, a small launch that the copies don't read comes right before them in their batch.
//!
//! Inputs: `rows.safetensors`, the rows copied: `a`, `[rows, width]` bytes, and for `join` also `b`. The output is what the copies
//! wrote, `out`. The checker makes it from the inputs and asks for every byte. With the flag `times`, an engine counts what one
//! sample launched (`launches`), its steps (`steps`) and command buffers (`batches`), and keeps the GPU's times and the host's phases
//! around them: `encode`, from the start of recording until the first command buffer is committed, `queued` and `completion`.

use std::path::Path;

use rheon_bench::{
    Error, Result,
    protocol::{Output, Verdict},
    stats::Draws,
};
use rheon_core::DType;
use serde::Deserialize;

use crate::parts::{Named, open, save};

#[cfg(target_os = "macos")]
pub use metal::RheonCopies;

/// The name of this kind.
pub const KIND: &str = "row-copies";

/// What a case says.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// How the rows are copied.
    pub pattern: Pattern,
    /// Bytes of a row.
    pub width: usize,
    /// Rows of each buffer copied.
    pub rows: usize,
    /// Whether a launch comes right before the copies.
    pub after_launch: bool,
    /// Decides all bytes.
    pub seed: u64,
}

/// How rows are copied: a buffer's rows at once into another, or each row of two buffers beside each other, a copy a row.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Pattern {
    Move,
    Join,
}

impl Case {
    /// The buffers copied from.
    const fn sources(&self) -> usize {
        match self.pattern {
            Pattern::Move => 1,
            Pattern::Join => 2,
        }
    }

    /// The copies asked for: the whole buffer at once, or each row of each buffer.
    #[cfg(target_os = "macos")]
    const fn copies(&self) -> usize {
        match self.pattern {
            Pattern::Move => 1,
            Pattern::Join => 2 * self.rows,
        }
    }

    fn check(&self) -> Result<()> {
        let fits = self.rows > 0 && self.width > 0 && self.width.is_multiple_of(2);
        fits.then_some(())
            .ok_or_else(|| Error::new(format!("row copies of {self:?}")))
    }
}

/// The names of a case's buffers copied from.
const SOURCES: [&str; 2] = ["a", "b"];

/// Makes the inputs of `case` in `folder`: bytes of its seed.
pub fn generate(case: &Case, folder: &Path) -> Result<()> {
    case.check()?;
    let mut draws = Draws::new(case.seed);
    let len = case.rows * case.width;
    let tensors: Vec<Named> = (SOURCES.iter().take(case.sources()))
        .map(|&name| {
            let bytes: Vec<u8> = (0..len.div_ceil(8))
                .flat_map(|_| draws.next().to_le_bytes())
                .take(len)
                .collect();
            Named::new(name, DType::U8, &[case.rows, case.width], bytes)
        })
        .collect();
    save(&folder.join("rows.safetensors"), &tensors)
}

/// What the copies of `case` write, from its inputs in `folder`.
fn wanted(case: &Case, folder: &Path) -> Result<Vec<u8>> {
    let file = open(&folder.join("rows.safetensors"))?;
    let get = |name: &str| {
        (file.get(name))
            .map(|view| view.bytes().to_vec())
            .ok_or_else(|| Error::new(format!("no {name}")))
    };
    let a = get(SOURCES[0])?;
    match case.pattern {
        Pattern::Move => Ok(a),
        Pattern::Join => {
            let b = get(SOURCES[1])?;
            let rows = a.chunks(case.width).zip(b.chunks(case.width));
            Ok(rows.flat_map(|(a, b)| [a, b].concat()).collect())
        }
    }
}

/// Checks the kept `outputs` of an engine on `case`: every byte that its copies owe.
pub fn check(case: &Case, folder: &Path, outputs: &[Output]) -> Result<Verdict> {
    let want = wanted(case, folder)?;
    let mut notes = Vec::new();
    for output in outputs {
        let file = open(&output.file)?;
        let got = file
            .get("out")
            .ok_or_else(|| Error::new(format!("no out in output {}", output.id)))?;
        if got.bytes() != want {
            notes.push(format!("sample {} isn't its rows' bytes", output.id));
        }
    }
    let right = notes.is_empty();
    if right {
        notes.push("every byte of every kept sample".into());
    }
    Ok(Verdict {
        right,
        distance: None,
        notes: notes.join("; "),
    })
}

#[cfg(target_os = "macos")]
mod metal {
    use std::{collections::BTreeMap, path::Path};

    use rheon_backend_metal::{Awake, Backend, Batch, Buffer, Queue, host_time};
    use rheon_bench::{
        Engine, Error, Result, Times,
        protocol::{self, Hello, NotRun, Prepared},
    };
    use rheon_core::{
        Backend as _, Batch as _, CacheRows, Completion as _, DType, Queue as _, TensorDesc,
        TensorView,
    };
    use rheon_layers::base::{CopyRows as _, NormParams, RmsNorm as _};
    use serde_json::json;

    use super::{Case, KIND, Pattern, SOURCES};
    use crate::{
        Flags,
        engine::{device, phases},
        files::told,
        flags,
        parts::{Named, open, said, save},
    };

    /// Width of the launch before the copies.
    const LAUNCHED: usize = 64;

    /// Rows copied on Metal, as `CopyRows` and `Backend::move_rows` copy them.
    pub struct RheonCopies {
        backend: Backend,
        flags: Flags,
        awake: Option<Awake>,
        ready: Option<Ready>,
        /// What the last sample launched and copied, if the flags ask.
        counted: BTreeMap<String, f64>,
    }

    struct Ready {
        case: Case,
        from: Vec<Buffer>,
        out: Buffer,
        /// The launch before the copies: a norm's weights, its row and where it goes.
        norm: [Buffer; 3],
        queue: Queue,
    }

    impl RheonCopies {
        /// The engine, which runs as `flags` say: `awake`, `kept` (1 GiB of freed memory kept) and `times` (the GPU's times and the
        /// host's phases around them noted, and launches and steps counted).
        pub fn new(flags: Flags) -> Result<Self> {
            if flags.apart {
                return Err(Error::new("copies are timed as they go together"));
            }
            let backend = Backend::new().map_err(told)?;
            if flags.kept {
                backend.keep_freed(1 << 30);
            }
            let awake = flags.keep_awake(&backend)?;
            Ok(Self {
                backend,
                flags,
                awake,
                ready: None,
                counted: BTreeMap::new(),
            })
        }

        fn upload(&self, dtype: DType, shape: &[usize], bytes: &[u8]) -> Result<Buffer> {
            let view = TensorView::new(TensorDesc::new(dtype, shape), bytes).map_err(told)?;
            self.backend.upload(&view).map_err(told)
        }

        fn load(&self, case: &Case, folder: &Path) -> Result<Ready> {
            let file = open(&folder.join("rows.safetensors"))?;
            let from = (SOURCES.iter().take(case.sources()))
                .map(|&name| {
                    let view = file
                        .get(name)
                        .ok_or_else(|| Error::new(format!("no {name}")))?;
                    self.upload(DType::U8, &[view.bytes().len()], view.bytes())
                })
                .collect::<Result<_>>()?;
            let all = case.sources() * case.rows * case.width;
            let out = (self.backend)
                .alloc(&TensorDesc::new(DType::U8, [all]))
                .map_err(told)?;
            let ones = vec![1.0_f32; LAUNCHED];
            let ones: Vec<u8> = ones.iter().flat_map(|v| v.to_le_bytes()).collect();
            let norm = [
                self.upload(DType::F32, &[LAUNCHED], &ones)?,
                self.upload(DType::F32, &[1, LAUNCHED], &ones)?,
                self.upload(DType::F32, &[1, LAUNCHED], &ones)?,
            ];
            let queue = if self.flags.timed {
                self.backend.new_timed_queue()
            } else {
                self.backend.new_queue()
            };
            Ok(Ready {
                case: case.clone(),
                from,
                out,
                norm,
                queue: queue.map_err(told)?,
            })
        }
    }

    /// Records the copies of `ready`'s case, after a launch if it says so.
    fn record(b: &Backend, batch: &mut Batch, ready: &mut Ready) -> rheon_core::Result<()> {
        let Ready {
            case,
            from,
            out,
            norm: [weight, x, normed],
            ..
        } = ready;
        if case.after_launch {
            let params = NormParams {
                dtype: DType::F32,
                width: LAUNCHED,
                eps: 1e-5,
            };
            b.rms_norm(batch, &params, weight, x, normed)?;
        }
        let rows = |buffer, start, rows| CacheRows {
            buffer,
            start,
            rows,
        };
        match case.pattern {
            Pattern::Move => b.move_rows(batch, case.width, &[rows(&from[0], 0, case.rows)], out),
            Pattern::Join => {
                let beside: Vec<_> = (0..case.rows)
                    .flat_map(|row| [rows(&from[0], row, 1), rows(&from[1], row, 1)])
                    .collect();
                b.copy_rows(batch, case.width, &beside, out)
            }
        }
    }

    impl Engine for RheonCopies {
        fn hello(&self) -> Hello {
            Hello {
                name: "rheon-copies".into(),
                versions: [("rheon".into(), env!("CARGO_PKG_VERSION").to_owned())].into(),
                device: "Metal".into(),
            }
        }

        fn prepare(&mut self, case: &protocol::Case) -> Result<Prepared, NotRun> {
            let not = |why: String| NotRun { why };
            if case.kind != KIND {
                return Err(not(format!("this engine runs {KIND}, not {}", case.kind)));
            }
            let folder = case.inputs.clone().ok_or_else(|| not("no inputs".into()))?;
            let said: Case = said(case).map_err(|e| not(e.to_string()))?;
            // The case before's buffers go first.
            self.ready = None;
            self.counted.clear();
            let ready = self.load(&said, &folder).map_err(|e| not(e.to_string()))?;
            let what = json!({
                "pattern": format!("{:?}", said.pattern),
                "copies": said.copies(),
                "bytes": said.rows * said.width * said.sources(),
                "after_launch": said.after_launch,
                "device_times": self.flags.timed,
                "awake": self.flags.awake.is_some(),
                "awake_launch_us": self.flags.awake_launch_us(),
                "freed_memory_kept": self.flags.kept,
                "language": "Rust",
            });
            self.ready = Some(ready);
            Ok(Prepared { what })
        }

        fn sample(&mut self, _: usize, times: &mut Times) -> Result<()> {
            let b = &self.backend;
            let ready = self.ready.as_mut().ok_or_else(|| Error::new("not ready"))?;
            let started = self.flags.timed.then(host_time);
            let mut batch = ready.queue.batch();
            let id = batch.id();
            record(b, &mut batch, ready).map_err(told)?;
            ready.queue.commit(batch).wait_host().map_err(told)?;
            let done = self.flags.timed.then(host_time);

            // The GPU's times and the host's phases around them, and what ran.
            if let (Some(started), Some(done)) = (started, done) {
                let ran = ready.queue.take_times(id);
                times.device(device(&ran.iter().map(|r| r.gpu).collect::<Vec<_>>()));
                phases(times, started, &ran, done);
                self.counted.clear();
                let launches = ran.iter().map(|r| r.launches.len()).sum::<usize>();
                let steps = ran.iter().map(|r| r.steps).sum::<usize>();
                self.counted.insert("batches".into(), ran.len() as f64);
                self.counted.insert("launches".into(), launches as f64);
                self.counted.insert("steps".into(), steps as f64);
            }
            Ok(())
        }

        fn counters(&self) -> BTreeMap<String, f64> {
            self.counted.clone()
        }

        fn output(&mut self, _: usize, to: &Path) -> Result<()> {
            let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
            let bytes = ready.out.to_bytes();
            save(to, &[Named::new("out", DType::U8, &[bytes.len()], bytes)])
        }

        fn end(&mut self) -> Result<()> {
            flags::end_awake(self.awake.take())
        }
    }
}

#[cfg(test)]
mod tests {
    use rheon_bench::protocol::Output;
    use tempfile::TempDir;

    use super::{Case, Pattern, check, generate, wanted};
    use crate::parts::{Named, save};
    use rheon_core::DType;

    fn case(pattern: Pattern) -> Case {
        Case {
            pattern,
            width: 4,
            rows: 3,
            after_launch: true,
            seed: 7,
        }
    }

    /// A join puts each row of `a` before the same row of `b`; a move is `a`.
    #[test]
    fn copies_owe_their_rows_in_order() {
        let inputs = TempDir::new().unwrap();
        generate(&case(Pattern::Join), inputs.path()).unwrap();
        let joined = wanted(&case(Pattern::Join), inputs.path()).unwrap();
        let moved = wanted(&case(Pattern::Move), inputs.path()).unwrap();
        assert_eq!(joined.len(), 24);
        for row in 0..3 {
            assert_eq!(joined[row * 8..row * 8 + 4], moved[row * 4..row * 4 + 4]);
        }
    }

    /// Every byte or none.
    #[test]
    fn outputs_owe_every_byte() {
        let inputs = TempDir::new().unwrap();
        let c = case(Pattern::Move);
        generate(&c, inputs.path()).unwrap();
        let want = wanted(&c, inputs.path()).unwrap();
        let output = |bytes: Vec<u8>, id| {
            let file = inputs.path().join(format!("{id}.output"));
            save(
                &file,
                &[Named::new("out", DType::U8, &[bytes.len()], bytes)],
            )
            .unwrap();
            Output { id, file }
        };
        let right = output(want.clone(), 0);
        assert!(check(&c, inputs.path(), &[right]).unwrap().right);
        let mut other = want;
        other[5] ^= 1;
        let wrong = output(other, 1);
        assert!(!check(&c, inputs.path(), &[wrong]).unwrap().right);
    }
}
