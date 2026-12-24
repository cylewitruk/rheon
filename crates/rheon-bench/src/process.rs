//! Programs that the driver starts. Each has a deadline, and nothing of it is left when it ends.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    io::{BufRead as _, BufReader, Read, Write as _},
    path::Path,
    process::{Child, Command, ExitStatus, Stdio},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant},
};

use crate::{
    Error, Invocation, ProcessError, ProtocolError, Result,
    protocol::{Reply, Request},
};

/// How much of a program's error output is kept.
const KEPT: usize = 2 << 10;

/// The longest answer, in bytes. Millions of samples fit.
const LONGEST: u64 = 1 << 30;

/// The command `command`, with `env`.
pub fn command(command: &[String], env: &BTreeMap<String, String>) -> Result<Command> {
    let (program, arguments) = command.split_first().ok_or(ProcessError::Empty)?;
    let mut command = Command::new(program);
    command.args(arguments).envs(env);
    Ok(command)
}

/// How long something that was ended may take to be gone. What belongs to another user can't be ended, and isn't waited for.
const GONE: Duration = Duration::from_secs(2);

/// The families that run. `None` from when everything was stopped.
static RUNNING: Mutex<Option<BTreeSet<u32>>> = Mutex::new(Some(BTreeSet::new()));

fn running() -> MutexGuard<'static, Option<BTreeSet<u32>>> {
    RUNNING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Ends the process group of `id`, if there is one.
fn kill(id: u32) {
    #[cfg(unix)]
    drop(
        Command::new("kill")
            .args(["-KILL", "--", &format!("-{id}")])
            .stderr(Stdio::null())
            .status(),
    );
    #[cfg(not(unix))]
    let _ = id;
}

/// Ends everything that runs, and starts nothing from now on. For a program that is about to end itself.
pub fn stop() {
    let mut running = running();
    running.take().into_iter().flatten().for_each(kill);
}

/// A child, with what it started itself. It's ended when this is dropped.
pub struct Family {
    /// Child under supervision.
    child: Child,
    /// Executable retained for process errors.
    command: Arc<Invocation>,
}

impl Family {
    /// Starts `command`.
    pub fn start(command: &mut Command) -> Result<Self> {
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(command, 0);
        let invocation = Arc::new(Invocation {
            program: command.get_program().to_owned(),
            arguments: command.get_args().map(ToOwned::to_owned).collect(),
        });
        // Held, so that nothing is started while everything is ended.
        let mut running = running();
        let running = running.as_mut().ok_or(ProcessError::Stopped)?;
        let child = command.spawn().map_err(|source| ProcessError::Spawn {
            command: Arc::clone(&invocation),
            source,
        })?;
        running.insert(child.id());
        Ok(Self {
            child,
            command: invocation,
        })
    }

    /// Whether it ends within `time`, and how.
    fn ends(&mut self, time: Duration) -> Result<Option<ExitStatus>> {
        let start = Instant::now();
        loop {
            if let Some(status) = self.child.try_wait().map_err(|source| ProcessError::Wait {
                command: Arc::clone(&self.command),
                source,
            })? {
                return Ok(Some(status));
            }
            if start.elapsed() >= time {
                return Ok(None);
            }
            thread::sleep(Duration::from_millis(2));
        }
    }

    /// Wait for a successful exit and keep the native status or timeout.
    fn finish(&mut self, time: Duration, errors: &Mutex<VecDeque<u8>>) -> Result<()> {
        match self.ends(time)? {
            Some(status) if status.success() => Ok(()),
            Some(status) => Err(ProcessError::Exit {
                command: Arc::clone(&self.command),
                status,
                stderr: stderr_tail(errors),
            }
            .into()),
            None => Err(ProcessError::Timeout {
                command: Arc::clone(&self.command),
                timeout: time,
                stderr: stderr_tail(errors),
            }
            .into()),
        }
    }
}

impl Drop for Family {
    fn drop(&mut self) {
        // What has ended already can't be.
        kill(self.child.id());
        drop(self.child.kill());
        drop(self.ends(GONE));
        if let Some(running) = running().as_mut() {
            running.remove(&self.child.id());
        }
    }
}

/// Copy the tail of a program's diagnostics while it runs.
fn last_of(mut from: impl Read + Send + 'static) -> Arc<Mutex<VecDeque<u8>>> {
    let kept = Arc::new(Mutex::new(VecDeque::new()));
    let own = Arc::clone(&kept);
    thread::spawn(move || {
        let mut bytes = [0; 4096];
        while let Ok(read @ 1..) = from.read(&mut bytes) {
            let mut kept = own.lock().unwrap_or_else(PoisonError::into_inner);
            kept.extend(&bytes[..read]);
            let over = kept.len().saturating_sub(KEPT);
            kept.drain(..over);
        }
    });
    kept
}

/// What `line`, run with `arguments` after it, writes to its standard output. It has to end within `time`.
pub fn output(line: &[String], arguments: &[&Path], time: Duration) -> Result<Vec<u8>> {
    let mut command = command(line, &BTreeMap::new())?;
    command.args(arguments).stdin(Stdio::null());
    let mut family = Family::start(command.stdout(Stdio::piped()).stderr(Stdio::piped()))?;
    let mut from = family.child.stdout.take().ok_or(ProcessError::Pipes)?;
    let errors = last_of(family.child.stderr.take().ok_or(ProcessError::Pipes)?);
    let (send, said) = mpsc::channel();
    thread::spawn(move || {
        let mut bytes = Vec::new();
        let read = from.by_ref().take(LONGEST).read_to_end(&mut bytes);
        drop(send.send(read.map(|_| bytes)));
    });
    let start = Instant::now();
    let bytes = said
        .recv_timeout(time)
        .map_err(|error| match error {
            RecvTimeoutError::Timeout => ProcessError::Timeout {
                command: Arc::clone(&family.command),
                timeout: time,
                stderr: stderr_tail(&errors),
            },
            RecvTimeoutError::Disconnected => ProcessError::Reader(Arc::clone(&family.command)),
        })?
        .map_err(|source| ProcessError::Read {
            command: Arc::clone(&family.command),
            source,
        })?;
    family.finish(time.saturating_sub(start.elapsed()), &errors)?;
    Ok(bytes)
}

/// The stderr tail as data, without diagnostic punctuation.
fn stderr_tail(errors: &Mutex<VecDeque<u8>>) -> String {
    let mut errors = errors.lock().unwrap_or_else(PoisonError::into_inner);
    String::from_utf8_lossy(errors.make_contiguous())
        .trim()
        .to_owned()
}

/// An engine that runs. It is ended when this is dropped.
pub struct Running {
    family: Family,
    requests: mpsc::Sender<String>,
    replies: mpsc::Receiver<Result<String, ProtocolError>>,
    errors: Arc<Mutex<VecDeque<u8>>>,
    timeout: Duration,
}

impl Running {
    /// Starts `line`, whose every answer has to come within `timeout`.
    pub fn start(
        line: &[String],
        env: &BTreeMap<String, String>,
        timeout: Duration,
    ) -> Result<Self> {
        let mut command = command(line, env)?;
        let command = command.stdin(Stdio::piped()).stdout(Stdio::piped());
        let mut family = Family::start(command.stderr(Stdio::piped()))?;
        let mut input = family.child.stdin.take().ok_or(ProcessError::Pipes)?;
        let output = family.child.stdout.take().ok_or(ProcessError::Pipes)?;
        let errors = last_of(family.child.stderr.take().ok_or(ProcessError::Pipes)?);
        // Both on threads of their own, so that neither can hold up the driver.
        let (requests, to_write) = mpsc::channel::<String>();
        // The writer can report a failed write without keeping the reply stream open after EOF.
        let (send, replies) = mpsc::sync_channel(1);
        let send = Arc::new(send);
        let failed = Arc::downgrade(&send);
        thread::spawn(move || {
            for line in to_write {
                if let Err(source) = writeln!(input, "{line}").and_then(|()| input.flush()) {
                    if let Some(channel) = failed.upgrade() {
                        drop(channel.send(Err(ProtocolError::Write(source))));
                    }
                    break;
                }
            }
        });

        thread::spawn(move || {
            let mut output = BufReader::new(output);
            loop {
                let mut line = Vec::new();
                let read = output.by_ref().take(LONGEST).read_until(b'\n', &mut line);
                let line = match read {
                    Ok(0) => break,
                    Err(error) => Err(ProtocolError::Read(error)),
                    Ok(_) if line.ends_with(b"\n") => {
                        String::from_utf8(line).map_err(ProtocolError::Text)
                    }
                    Ok(_) => Err(ProtocolError::Unterminated),
                };
                let last = line.is_err();
                if send.send(line).is_err() || last {
                    break;
                }
            }
        });
        Ok(Self {
            family,
            requests,
            replies,
            errors,
            timeout,
        })
    }

    /// Says `request`, and returns the answer.
    pub fn ask(&mut self, request: &Request) -> Result<Reply> {
        self.exchange(request).map_err(|error| {
            // So that what it says as it ends is there.
            thread::sleep(Duration::from_millis(20));
            Error::Exchange {
                command: Arc::clone(&self.family.command),
                status: self.family.child.try_wait().ok().flatten(),
                stderr: stderr_tail(&self.errors),
                source: Box::new(error),
            }
        })
    }

    fn exchange(&mut self, request: &Request) -> Result<Reply, ProtocolError> {
        if let Ok(previous) = self.replies.try_recv() {
            previous?;
            return Err(ProtocolError::Unsolicited);
        }
        let line = serde_json::to_string(request).map_err(ProtocolError::Request)?;
        self.requests.send(line).map_err(|_| ProtocolError::Ended)?;
        let reply = self.replies.recv_timeout(self.timeout);
        let reply = reply.map_err(|error| match error {
            RecvTimeoutError::Timeout => ProtocolError::Timeout(self.timeout),
            RecvTimeoutError::Disconnected => ProtocolError::Ended,
        })??;
        match serde_json::from_str(&reply) {
            Ok(Reply::Failed { why }) => Err(ProtocolError::Failed(why)),
            Ok(reply) => Ok(reply),
            Err(error) => Err(ProtocolError::Answer(error)),
        }
    }

    /// Says goodbye, and waits for the end.
    pub fn end(mut self) -> Result<()> {
        match self.ask(&Request::Bye)? {
            Reply::Bye => {}
            other => return Err(ProtocolError::Unexpected(Box::new(other)).into()),
        }
        self.family.finish(self.timeout, &self.errors)
    }
}
