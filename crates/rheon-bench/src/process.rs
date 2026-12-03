//! Programs that the driver starts. Each has a deadline, and nothing of it is left when it ends.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    io::{BufRead as _, BufReader, Read, Write as _},
    path::Path,
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant},
};

use crate::{
    Error, Result,
    protocol::{Reply, Request},
};

/// How much of a program's error output is kept.
const KEPT: usize = 2 << 10;

/// The longest answer, in bytes. Millions of samples fit.
const LONGEST: u64 = 1 << 30;

/// The command `command`, with `env`.
pub fn command(command: &[String], env: &BTreeMap<String, String>) -> Result<Command> {
    let (program, arguments) = command
        .split_first()
        .ok_or_else(|| Error::new("an empty command"))?;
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
pub struct Family(Child);

impl Family {
    /// Starts `command`.
    pub fn start(command: &mut Command) -> Result<Self> {
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(command, 0);
        let name = command.get_program().to_string_lossy().into_owned();
        // Held, so that nothing is started while everything is ended.
        let mut running = running();
        let running = running
            .as_mut()
            .ok_or_else(|| Error::new("everything was stopped"))?;
        let child = command.spawn().map_err(|e| Error::from(e).during(name))?;
        running.insert(child.id());
        Ok(Self(child))
    }

    /// Whether it ends within `time`, and how.
    fn ends(&mut self, time: Duration) -> Result<Option<bool>> {
        let start = Instant::now();
        loop {
            if let Some(status) = self.0.try_wait()? {
                return Ok(Some(status.success()));
            }
            if start.elapsed() >= time {
                return Ok(None);
            }
            thread::sleep(Duration::from_millis(2));
        }
    }
}

impl Drop for Family {
    fn drop(&mut self) {
        // What has ended already can't be.
        kill(self.0.id());
        drop(self.0.kill());
        drop(self.ends(GONE));
        if let Some(running) = running().as_mut() {
            running.remove(&self.0.id());
        }
    }
}

/// The end of what a program writes to `from`.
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

fn missing() -> Error {
    Error::new("a program without its pipes")
}

/// What `line`, run with `arguments` after it, writes to its standard output. It has to end within `time`.
pub fn output(line: &[String], arguments: &[&Path], time: Duration) -> Result<Vec<u8>> {
    let mut command = command(line, &BTreeMap::new())?;
    command.args(arguments).stdin(Stdio::null());
    let mut family = Family::start(command.stdout(Stdio::piped()).stderr(Stdio::piped()))?;
    let mut from = family.0.stdout.take().ok_or_else(missing)?;
    let errors = last_of(family.0.stderr.take().ok_or_else(missing)?);
    let (send, said) = mpsc::channel();
    thread::spawn(move || {
        let mut bytes = Vec::new();
        let read = from.by_ref().take(LONGEST).read_to_end(&mut bytes);
        drop(send.send(read.map(|_| bytes)));
    });
    let start = Instant::now();
    let failed = |why: &str| {
        let errors = errors.lock().unwrap_or_else(PoisonError::into_inner);
        Error::new(format!("{why}{}", told(&errors))).during(line.join(" "))
    };
    let bytes = said.recv_timeout(time);
    let bytes = bytes.map_err(|_| failed("it didn't end in time"))??;
    match family.ends(time.saturating_sub(start.elapsed()))? {
        Some(true) => Ok(bytes),
        Some(false) => Err(failed("it failed")),
        None => Err(failed("it didn't end in time")),
    }
}

/// `errors` after a reason, if there are any.
fn told(errors: &VecDeque<u8>) -> String {
    let (a, b) = errors.as_slices();
    let errors = String::from_utf8_lossy(&[a, b].concat()).trim().to_owned();
    if errors.is_empty() {
        errors
    } else {
        format!(". It said: {errors}")
    }
}

/// An engine that runs. It is ended when this is dropped.
pub struct Running {
    family: Family,
    requests: mpsc::Sender<String>,
    replies: mpsc::Receiver<Result<String>>,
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
        let mut input = family.0.stdin.take().ok_or_else(missing)?;
        let output = family.0.stdout.take().ok_or_else(missing)?;
        let errors = last_of(family.0.stderr.take().ok_or_else(missing)?);
        // Both on threads of their own, so that neither can hold up the driver.
        let (requests, to_write) = mpsc::channel::<String>();
        thread::spawn(move || {
            for line in to_write {
                if writeln!(input, "{line}")
                    .and_then(|()| input.flush())
                    .is_err()
                {
                    break;
                }
            }
        });
        // One answer at a time: whoever says more has to wait.
        let (send, replies) = mpsc::sync_channel(1);
        thread::spawn(move || {
            let mut output = BufReader::new(output);
            loop {
                let mut line = Vec::new();
                let read = output.by_ref().take(LONGEST).read_until(b'\n', &mut line);
                let line = match read {
                    Ok(0) => break,
                    Err(error) => Err(error.into()),
                    Ok(_) if line.ends_with(b"\n") => {
                        String::from_utf8(line).map_err(|_| Error::new("an answer that isn't text"))
                    }
                    Ok(_) => Err(Error::new("an answer without an end")),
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
            let errors = self.errors.lock().unwrap_or_else(PoisonError::into_inner);
            Error::new(format!("{error}{}", told(&errors)))
        })
    }

    fn exchange(&mut self, request: &Request) -> Result<Reply> {
        let ended = || Error::new("the engine has ended");
        if self.replies.try_recv().is_ok() {
            return Err(Error::new("it answered what nobody asked"));
        }
        let line = serde_json::to_string(request)?;
        self.requests.send(line).map_err(|_| ended())?;
        let reply = self.replies.recv_timeout(self.timeout);
        let reply = reply.map_err(|error| match error {
            RecvTimeoutError::Timeout => Error::new("no answer in time"),
            RecvTimeoutError::Disconnected => ended(),
        })??;
        match serde_json::from_str(&reply) {
            Ok(Reply::Failed { why }) => Err(Error::new(why)),
            Ok(reply) => Ok(reply),
            Err(error) => Err(Error::from(error).during("an answer that can't be read")),
        }
    }

    /// Says goodbye, and waits for the end.
    pub fn end(mut self) -> Result<()> {
        match self.ask(&Request::Bye)? {
            Reply::Bye => {}
            other => return Err(Error::new(format!("an unexpected answer: {other:?}"))),
        }
        match self.family.ends(self.timeout)? {
            Some(true) => Ok(()),
            Some(false) => Err(Error::new("it failed as it ended")),
            None => Err(Error::new("it didn't end in time")),
        }
    }
}
