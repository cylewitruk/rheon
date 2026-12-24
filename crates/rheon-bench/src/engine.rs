//! An engine written in Rust.

use std::{
    collections::BTreeMap,
    io::{BufRead, Write},
    path::Path,
    thread,
    time::{Duration, Instant},
};

use crate::{
    ProtocolError, Result,
    protocol::{
        Case, Device, Hello, NotRun, Output, Prepared, Ran, Reply, Request, Sample, Samples,
    },
};

/// One engine. Its program calls [`serve`].
pub trait Engine {
    /// Execution failures, rendered only when replying to the driver.
    type Error: std::error::Error;

    /// Who it is.
    fn hello(&self) -> Hello;

    /// Gets ready for `case`: everything that isn't part of a sample. A refusal produces a `NotRun` reply.
    fn prepare(&mut self, case: &Case) -> Result<Prepared, Self::Error>;

    /// Gets rid of what the sample before made. Right before each sample, and not timed.
    fn clear(&mut self) {}

    /// Runs sample `id`, and returns once its result is there. All of it is timed.
    fn sample(&mut self, id: usize, times: &mut Times) -> Result<(), Self::Error>;

    /// Writes what sample `id`, the last one, made to file `to`.
    fn output(&mut self, id: usize, to: &Path) -> Result<(), Self::Error>;

    /// What was counted since it got ready.
    fn counters(&self) -> BTreeMap<String, f64> {
        BTreeMap::new()
    }

    /// Ends it at the driver's goodbye: an error, such as of work beside the samples, fails the run or check.
    fn end(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// A sample's named pieces.
#[derive(Debug, Default)]
pub struct Times {
    parts: BTreeMap<String, u64>,
    device: Device,
}

impl Times {
    /// Runs `work` as part of piece `name`. Pieces of one name are added up.
    pub fn part<T>(&mut self, name: &str, work: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let done = work();
        let spent = nanos(start.elapsed());
        match self.parts.get_mut(name) {
            Some(part) => *part += spent,
            None => drop(self.parts.insert(name.into(), spent)),
        }
        done
    }

    /// Adds `nanos` to piece `name`, which were measured elsewhere, such as on a device.
    pub fn add(&mut self, name: &str, nanos: u64) {
        *self.parts.entry(name.into()).or_default() += nanos;
    }

    /// What the device says.
    pub const fn device(&mut self, device: Device) {
        self.device = device;
    }
}

fn nanos(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX)
}

/// Runs `samples` of `engine`, with `after` each.
fn run<E: Engine>(
    engine: &mut E,
    samples: Samples,
    mut after: impl FnMut(&mut E, usize) -> Result<(), E::Error>,
) -> Result<Vec<Sample>, E::Error> {
    let mut made = Vec::with_capacity(samples.total());
    let mut ended: Option<Instant> = None;
    for id in 0..samples.total() {
        let mut times = Times::default();
        engine.clear();
        let start = Instant::now();
        engine.sample(id, &mut times)?;
        let end = Instant::now();
        made.push(Sample {
            id,
            elapsed_ns: nanos(end - start),
            gap_ns: ended.map(|ended| nanos(start - ended)),
            parts: times.parts,
            device: times.device,
        });
        ended = Some(end);
        after(engine, id)?;
        if samples.gap_us > 0 {
            thread::sleep(Duration::from_micros(samples.gap_us));
        }
    }
    Ok(made)
}

fn answer<E: Engine>(engine: &mut E, request: Request) -> Result<Reply, E::Error> {
    Ok(match request {
        Request::Hello => Reply::Hello(engine.hello()),
        Request::Prepare { case } => match engine.prepare(&case) {
            Ok(prepared) => Reply::Prepared(prepared),
            Err(error) => Reply::NotRun(NotRun {
                why: error.to_string(),
            }),
        },
        Request::Run { samples } => Reply::Ran(Ran {
            samples: run(engine, samples, |_, _| Ok(()))?,
            counters: engine.counters(),
        }),
        Request::Check { samples, keep, to } => {
            let mut outputs = Vec::new();
            run(engine, samples, |engine, id| {
                if keep.contains(&id) {
                    let file = to.join(format!("{id}.output"));
                    engine.output(id, &file)?;
                    outputs.push(Output { id, file });
                }
                Ok(())
            })?;
            Reply::Checked { outputs }
        }
        Request::Bye => {
            engine.end()?;
            Reply::Bye
        }
    })
}

/// Answers the requests of `input` on `output`, until the driver says goodbye or is gone.
pub fn serve(engine: &mut impl Engine, input: impl BufRead, mut output: impl Write) -> Result<()> {
    for line in input.lines() {
        let request: Request = serde_json::from_str(&line.map_err(ProtocolError::Read)?)
            .map_err(ProtocolError::Request)?;
        let last = request == Request::Bye;
        let reply = answer(engine, request).unwrap_or_else(|error| Reply::Failed {
            why: error.to_string(),
        });
        writeln!(
            output,
            "{}",
            serde_json::to_string(&reply).map_err(ProtocolError::Encode)?
        )
        .map_err(ProtocolError::Write)?;
        output.flush().map_err(ProtocolError::Write)?;
        if last {
            break;
        }
    }
    Ok(())
}
