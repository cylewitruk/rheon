//! `run`: a prompt, a conversation or ids through a built engine; the reply, its reasoning and calls, its ids and a report out.
//! What can fail before the engine runs (reading the input, opening the outputs) fails before it is built.

use std::{
    collections::HashSet,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    iter,
    os::unix::fs::MetadataExt as _,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

use rheon::{
    Error,
    builder::{
        Ready, Served,
        text::{Chat, Raw},
    },
    chat::{
        Choosing, Content, Conversation, Defaults, Error as ChatError, Event, Finish, Format,
        Message, Reply, Request, generate, prepare, run_prepared,
    },
    sample::{Chooser, Limit, Mode, TokenEngine},
    timed::{Decoded, Moment, Timed},
    tokens::{Specials, Tokens},
};
use serde_json::{Value, json};

use crate::{
    CommandError, Failure, Files, Head, InputError, Io, OutputError,
    args::{Input, Run},
    conversation,
    error::Aborted,
    tok,
};

/// What a run's input asks of the text files: the path it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextPath {
    /// A prompt or a conversation, through the chat format.
    Chat,
    /// A prompt through the tokenizer alone.
    Raw,
    /// Ids, decoded as raw text if the text files are given.
    Ids {
        /// Whether they are.
        decoded: bool,
    },
}

impl Run {
    /// The path its input takes.
    pub fn path(&self) -> TextPath {
        match self.input() {
            Input::Tokens(_) => TextPath::Ids {
                decoded: self.text.is_some(),
            },
            Input::Stdin | Input::Prompt(_) if self.raw => TextPath::Raw,
            Input::Stdin | Input::Prompt(_) | Input::Conversation(_) => TextPath::Chat,
        }
    }

    /// How it chooses: its options over `choosing`, the conversation's, over the checkpoint's defaults.
    fn choosing(&self, mut choosing: Choosing) -> Choosing {
        if self.greedy {
            choosing.temperature = Some(0.0);
        }
        choosing.seed = self.seed.or(choosing.seed);
        choosing.top_k = self.top_k.or(choosing.top_k);
        choosing
    }

    /// The prompt's text.
    fn prompt(&self, io: &mut Io<'_>) -> Result<String, Failure> {
        if let Input::Prompt(path) = self.input() {
            return fs::read_to_string(path).map_err(|error| Failure::at(path, error));
        }
        let mut text = String::new();
        io.stdin.read_to_string(&mut text)?;
        Ok(text)
    }

    /// The files it writes, by their options.
    fn destinations(&self) -> Vec<(&'static str, &Path)> {
        let all = [
            ("--output", &self.output),
            ("--reasoning", &self.reasoning),
            ("--calls", &self.calls),
            ("--output-tokens", &self.output_tokens),
            ("--report", &self.report),
        ];
        (all.into_iter())
            .filter_map(|(name, path)| Some((name, path.as_deref()?)))
            .collect()
    }

    /// What the engine reads: the folders of the model, its experts and its text files (with `text`), and what the settings' `files` name.
    fn reads<'a>(&'a self, text: bool, files: &'a Files) -> Vec<&'a Path> {
        let model = &self.model;
        let text = self.text.as_ref().filter(|_| text);
        let folders = [Some(&model.dir), model.experts.as_ref(), text];
        let read = (folders.into_iter().flatten()).chain(files.read_by(self.role));
        read.map(PathBuf::as_path).collect()
    }
}

/// A file's identity: its device and inode.
type Identity = (u64, u64);

/// Opens `named`, a run's outputs, and fails unless they are files apart from each other and from `reads`, files or folders' files;
/// and `kept`, files the engine writes itself (such as the store's recording), apart from those and each other, each made if it
/// doesn't exist (and removed again if this fails). Only then are the outputs emptied (a regular file's), and kept open for the run's writes: so that no path, link or
/// spelling of one writes over a file the engine reads, or over another output.
pub fn open_outputs(
    named: &[(&'static str, &Path)],
    reads: &[&Path],
    kept: &[(&str, &Path)],
) -> Result<Opened, Failure> {
    let of = |meta: &fs::Metadata| (meta.dev(), meta.ino());
    let mut mapped = HashSet::new();
    for read in reads {
        let failed = |error: io::Error| Failure::at(read, error);
        let meta = fs::metadata(read).map_err(failed)?;
        if meta.is_file() {
            mapped.insert(of(&meta));
            continue;
        }
        for entry in fs::read_dir(read).map_err(failed)? {
            if let Ok(meta) = fs::metadata(entry.map_err(failed)?.path()) {
                mapped.insert(of(&meta));
            }
        }
    }
    let mut seen: Vec<(String, Identity)> = Vec::new();
    let mut check = |name: &str, path: &Path, at: Identity| {
        let name = name.to_owned();
        if mapped.contains(&at) {
            return Err(OutputError::Read(name, path.to_owned()));
        }
        if let Some((other, _)) = seen.iter().find(|(_, other)| *other == at) {
            return Err(OutputError::Alias(other.clone(), name, path.to_owned()));
        }
        seen.push((name, at));
        Ok(())
    };
    // Opens `path`, made new by this if it can be (and then its own to remove), else as it is; and checks it.
    let mut open = |name: &str, path: &Path, made: &mut Made| -> Result<(File, bool), Failure> {
        let failed = |error: io::Error| OutputError::Open(name.to_owned(), path.to_owned(), error);
        // A dangling link's target is made new, as the path itself would be.
        let target = dangling(path).unwrap_or_else(|| path.to_owned());
        let file = match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)
        {
            Ok(file) => {
                made.0.push(target);
                file
            }
            // An existing file, or a link to one: opened through it.
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => (OpenOptions::new())
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)
                .map_err(failed)?,
            Err(error) => return Err(failed(error).into()),
        };
        let meta = file.metadata().map_err(failed)?;
        check(name, path, (meta.dev(), meta.ino()))?;
        Ok((file, meta.is_file()))
    };
    // The outputs, then the files the engine writes, made if they don't exist so that two names of one file not made yet are seen;
    // their writers open them again. What this made is removed if it fails, so that a retry finds what was there before.
    let (mut files, mut made) = (Vec::new(), Made::default());
    for &(name, path) in named {
        match open(name, path, &mut made) {
            Ok((file, regular)) => files.push((name, file, regular)),
            Err(error) => return Err(made.undone(error)),
        }
    }
    for &(name, path) in kept {
        open(name, path, &mut made).map_err(|error| made.undone(error))?;
    }
    let mut emptied = Vec::new();
    for (name, file, regular) in files {
        if regular && let Err(error) = file.set_len(0) {
            return Err(made.undone(OutputError::Truncate(name.to_owned(), error).into()));
        }
        emptied.push((name, file));
    }
    Ok(Opened {
        files: emptied,
        made,
    })
}

/// Where `path` leads if it is a link, through any links, to a file that doesn't exist: only where the system finds it missing, so
/// that a chain of links it wouldn't follow fails as it fails.
fn dangling(path: &Path) -> Option<PathBuf> {
    match fs::metadata(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        _ => return None,
    }
    let mut at = path.to_owned();
    while fs::symlink_metadata(&at).ok()?.file_type().is_symlink() {
        let to = fs::read_link(&at).ok()?;
        at = at
            .parent()
            .map_or_else(|| to.clone(), |parent| parent.join(&to));
        if fs::symlink_metadata(&at).is_err() {
            return Some(at);
        }
    }
    None
}

/// The files [`open_outputs`] made new, which only it made.
#[derive(Debug, Default)]
pub struct Made(Vec<PathBuf>);

impl Made {
    /// Removes them, then gives back `error`, what failed.
    pub fn undone(&self, error: Failure) -> Failure {
        for path in &self.0 {
            drop(fs::remove_file(path));
        }
        error
    }
}

/// What [`open_outputs`] opened: the outputs, by name, and the files it made, to remove if what follows fails before the run.
#[derive(Debug)]
pub struct Opened {
    /// The outputs.
    pub files: Vec<(&'static str, File)>,
    /// The files it made.
    pub made: Made,
}

/// The output named `name` of `opened`, taken.
fn take(opened: &mut Vec<(&'static str, File)>, name: &str) -> Option<File> {
    let at = opened.iter().position(|(other, _)| *other == name)?;
    Some(opened.swap_remove(at).1)
}

/// A text path's view of what the builder read: the tokenizer, if any.
pub trait Spells {
    /// The tokenizer.
    fn tokens(&self) -> Option<&Tokens>;
}

impl Spells for () {
    fn tokens(&self) -> Option<&Tokens> {
        None
    }
}

impl Spells for Raw {
    fn tokens(&self) -> Option<&Tokens> {
        Some(Raw::tokens(self))
    }
}

/// Where a run's outputs go, as they come, and at its end.
struct Outputs<'a> {
    content: Box<dyn Write + 'a>,
    reasoning: Option<File>,
    calls: Box<dyn Write + 'a>,
    tokens: Option<File>,
    report: Option<File>,
    /// Whether content was written, and whether a turn's content since needs a line before it.
    wrote: bool,
    apart: bool,
    /// Every id the engine chose.
    ids: Vec<u32>,
    /// What each turn did.
    turns: Vec<Value>,
    /// The first output that failed.
    failed: Option<io::Error>,
}

impl<'a> Outputs<'a> {
    /// `run`'s outputs, opened, and the files the engine writes, in `files`, checked against them.
    fn new(
        run: &Run,
        files: &Files,
        stdout: &'a mut dyn Write,
        stderr: &'a mut dyn Write,
    ) -> Result<Self, Failure> {
        let mut opened =
            open_outputs(&run.destinations(), &run.reads(true, files), &files.kept())?.files;
        let or = |file: Option<File>, standard: &'a mut dyn Write| -> Box<dyn Write + 'a> {
            file.map_or_else(
                || Box::new(standard) as Box<dyn Write + 'a>,
                |file| Box::new(file),
            )
        };
        Ok(Self {
            content: or(take(&mut opened, "--output"), stdout),
            reasoning: take(&mut opened, "--reasoning"),
            calls: or(take(&mut opened, "--calls"), stderr),
            tokens: take(&mut opened, "--output-tokens"),
            report: take(&mut opened, "--report"),
            wrote: false,
            apart: false,
            ids: Vec::new(),
            turns: Vec::new(),
            failed: None,
        })
    }

    /// Keeps `written`'s failure, if it is the first.
    fn kept(&mut self, written: io::Result<()>) {
        if let Err(error) = written {
            self.failed.get_or_insert(error);
        }
    }

    /// Starts a later turn: its content, if any, goes on a line of its own.
    fn later_turn(&mut self) {
        self.apart = self.wrote;
    }

    /// Writes `text` as the reply's content.
    fn content(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let line = if std::mem::take(&mut self.apart) {
            "\n"
        } else {
            ""
        };
        let written = (self.content.write_all(line.as_bytes()))
            .and_then(|()| self.content.write_all(text.as_bytes()))
            .and_then(|()| self.content.flush());
        self.wrote = true;
        self.kept(written);
    }

    /// Takes a chat event: content, reasoning, and each call as a line, an unfinished or malformed one marked so.
    fn event(&mut self, event: &Event) {
        let call = match event {
            Event::Content(text) => return self.content(text),
            Event::Reasoning(text) => {
                let written = (self.reasoning.as_mut())
                    .map_or(Ok(()), |file| file.write_all(text.as_bytes()));
                return self.kept(written);
            }
            Event::Call(call) => {
                json!({"name": call.name, "arguments": call.arguments, "raw": call.raw, "problems": call.problems.iter().map(ToString::to_string).collect::<Vec<_>>()})
            }
            Event::Malformed { raw, reason } => json!({"malformed": raw, "reason": reason}),
            Event::Unfinished(raw) => json!({"unfinished": raw}),
            Event::ReasoningCut | Event::Phase(_) => return,
        };
        let written = writeln!(self.calls, "{call}").and_then(|()| self.calls.flush());
        self.kept(written);
    }

    /// Fails with the first output that did.
    fn check(&mut self) -> Result<(), Failure> {
        self.failed.take().map_or(Ok(()), |error| Err(error.into()))
    }
}

/// Why a reply ended, for a report.
fn finished(finish: Finish) -> Value {
    match finish {
        Finish::End(id) => json!({"end": id}),
        Finish::FirstCall => json!("first_call"),
        Finish::Stop => json!("stop"),
        Finish::Limit => json!("limit"),
        Finish::Cancelled => json!("cancelled"),
    }
}

/// How a run chose, for a report.
fn chosen(chooser: &Chooser) -> Value {
    let mode = match &chooser.mode {
        Mode::Greedy => json!("greedy"),
        Mode::Sampled(s) => {
            json!({"temperature": s.temperature, "top_k": s.top_k, "top_p": s.top_p, "min_p": s.min_p, "seed": s.seed})
        }
    };
    json!({
        "mode": mode, "presence_penalty": chooser.penalties.presence, "frequency_penalty": chooser.penalties.frequency,
        "choice": chooser.choice, "logprobs": chooser.logprobs, "guesses": chooser.drafts,
    })
}

/// What a turn did: its chooser, why it ended, its ids, and its times.
fn turn(
    chooser: &Chooser,
    finish: Finish,
    prompt: usize,
    reasoning: Option<usize>,
    decoded: &Decoded,
) -> Value {
    json!({
        "chooser": chosen(chooser), "finish": finished(finish), "prompt_tokens": prompt, "reused": decoded.reused,
        "read": decoded.read, "ids": decoded.ids, "reply_tokens": decoded.ids.len(), "reasoning_tokens": reasoning,
        "prompt_s": decoded.prompt_s, "rounds": decoded.rounds, "checked": decoded.checked, "right": decoded.right,
        "ms_after_8": decoded.ms_after_8, "ms_per_call_after_8": decoded.ms_per_call_after_8, "calls_ms": decoded.calls_ms,
        "calls_rounds": decoded.calls_rounds,
    })
}

/// The model's context, from its `config.json`'s `max_position_embeddings`, at the top or in `text_config`.
pub fn context_of(dir: &Path) -> Result<Option<usize>, Failure> {
    let path = dir.join("config.json");
    let bytes = fs::read(&path).map_err(|e| Failure::at(&path, e))?;
    let config: Value = serde_json::from_slice(&bytes).map_err(|e| Failure::at(&path, e))?;
    let at = |config: &Value| config["max_position_embeddings"].as_u64();
    let found = at(&config).or_else(|| at(&config["text_config"]));
    found
        .map(usize::try_from)
        .transpose()
        .map_err(|error| Failure::at(&path, InputError::Context(error)))
}

/// The most ids a reply may have: `max`, and what the context leaves after `prompt` ids; a prompt the context can't hold is refused,
/// as the chat path refuses it.
fn limit(
    max: Option<usize>,
    context: Option<usize>,
    prompt: usize,
) -> Result<Option<usize>, Failure> {
    let left = match context {
        Some(context) if prompt > context => {
            return Err(ChatError::Context { prompt, context }.into());
        }
        Some(context) => Some(context - prompt),
        None => None,
    };
    Ok(match (max, left) {
        (Some(max), Some(left)) => Some(max.min(left)),
        (max, left) => max.or(left),
    })
}

/// Reads the prompt's first id, `prompt[..1]`, before a run is timed, if `run` says so.
fn warm(run: &Run, engine: &mut impl TokenEngine, prompt: &[u32]) -> Result<(), Failure> {
    if run.warm {
        engine.read(
            prompt.get(..1).unwrap_or_default(),
            &Chooser::greedy(),
            &Limit::None,
        )?;
    }
    Ok(())
}

/// `engine`, timed, marking where decoding starts and each token in `ready`'s recording if it records.
fn timed<'e, R: Ready>(
    engine: &'e mut R::Engine,
    recording: Option<&std::sync::Arc<rheon::experts_store::Recording>>,
) -> Timed<'e, R::Engine, impl FnMut(Moment) + use<'e, R>> {
    let recording = recording.cloned();
    Timed::marked(engine, move |moment| {
        if let Some(recording) = &recording {
            recording.mark(match moment {
                Moment::Decoding => "decoding",
                Moment::Token => "token",
            });
        }
    })
}

/// The chat path: a prompt as the user's turn, or a conversation and its later turns; `--thinking` sets the format's settings, and a
/// conversation's own template arguments still reach its template as given.
pub fn chat<R, F>(
    build: impl FnOnce() -> Result<R, Failure>,
    run: &Run,
    head: &Head,
    io: &mut Io<'_>,
) -> Result<(), Failure>
where
    R: Ready<Text = Chat<F>>,
    F: Format,
{
    let (mut request, then) = if let Input::Conversation(path) = run.input() {
        let file = fs::read(path).map_err(|error| Failure::at(path, error))?;
        let document = serde_json::from_slice(&file).map_err(|error| Failure::at(path, error))?;
        conversation::read(&document).map_err(|error| Failure::at(path, error))?
    } else {
        let messages = vec![Message::User(Content::Text(run.prompt(io)?))];
        let conversation = Conversation {
            messages,
            ..Conversation::default()
        };
        let request = Request {
            conversation,
            ..Request::default()
        };
        (request, Vec::new())
    };
    request.choosing = run.choosing(request.choosing);
    request.max_tokens = run.max_tokens.or(request.max_tokens);
    request.context = context_of(&head.folder)?;
    if let Some(level) = run.thinking.as_deref() {
        let settings = &mut request.settings;
        (settings.thinking, settings.reasoning_effort) = match level {
            "off" => (Some(false), None),
            level => (None, Some(level.to_owned())),
        };
    }
    let mut out = Outputs::new(run, &head.files, io.stdout, io.stderr)?;
    let mut ready = build()?;
    let recording = ready.recording();
    let ran = (|| {
        for (n, later) in iter::once(None)
            .chain(then.into_iter().map(Some))
            .enumerate()
        {
            if let Some(later) = later {
                request.conversation.messages.extend(later);
                out.later_turn();
            }
            let (engine, text) = ready.parts();
            let prepared = prepare(text.format(), &request)?;
            if n == 0 {
                warm(run, engine, &prepared.encoded().ids)?;
            }
            let mut timed = timed::<R>(engine, recording.as_ref());
            let mut events = Vec::new();
            let mut listen = |event: Event| {
                out.event(&event);
                events.push(event);
            };
            let report = run_prepared(
                text.format(),
                &mut timed,
                &prepared,
                0,
                &AtomicBool::new(false),
                &mut listen,
            )?;
            out.check()?;
            let decoded = timed.decoded(report.reply.clone());
            let reasoning = Some(report.reasoning);
            (out.turns).push(turn(
                &report.chooser,
                report.finish,
                report.prompt.len(),
                reasoning,
                &decoded,
            ));
            out.ids.extend(&report.reply);
            let reply = Reply::from_events(events).assistant(|n| format!("call_{n}"));
            request
                .conversation
                .messages
                .push(Message::Assistant(reply));
        }
        Ok(())
    })();
    finish(ready, ran, &mut out, head)
}

/// The raw path: a prompt through the tokenizer alone, no template; the reply as the tokenizer spells it.
pub fn raw<R: Ready<Text = Raw>>(
    build: impl FnOnce() -> Result<R, Failure>,
    run: &Run,
    head: &Head,
    io: &mut Io<'_>,
) -> Result<(), Failure> {
    let prompt = run.prompt(io)?;
    let context = context_of(&head.folder)?;
    let mut out = Outputs::new(run, &head.files, io.stdout, io.stderr)?;
    let mut ready = build()?;
    let recording = ready.recording();
    let ran = (|| {
        let (engine, text) = ready.parts();
        let ids = text.tokens().encode(&prompt, Specials::Allowed)?;
        let max = limit(run.max_tokens, context, ids.len())?;
        warm(run, engine, &ids)?;
        let mut timed = timed::<R>(engine, recording.as_ref());
        let completion =
            text.complete_ids(&mut timed, ids, &run.choosing(Choosing::default()), max)?;
        out.content(&completion.text);
        out.check()?;
        let decoded = timed.decoded(completion.reply.clone());
        (out.turns).push(turn(
            &completion.chooser,
            completion.finish,
            completion.prompt.len(),
            None,
            &decoded,
        ));
        out.ids.extend(&completion.reply);
        Ok(())
    })();
    finish(ready, ran, &mut out, head)
}

/// The ids path: ids in, read as they are; the reply's ids out, decoded as raw text if the tokenizer was read. The checkpoint's
/// generation settings in `defaults` choose, unless the options say otherwise.
pub fn ids<R>(
    build: impl FnOnce() -> Result<R, Failure>,
    run: &Run,
    head: &Head,
    io: &mut Io<'_>,
    defaults: &Defaults,
) -> Result<(), Failure>
where
    R: Ready,
    R::Text: Spells,
{
    let Input::Tokens(path) = run.input() else {
        return Err(CommandError::Ids.into());
    };
    let prompt = tok::read(path)?;
    let max = limit(run.max_tokens, context_of(&head.folder)?, prompt.len())?;
    let mut out = Outputs::new(run, &head.files, io.stdout, io.stderr)?;
    let mut ready = build()?;
    let recording = ready.recording();
    let ran = (|| {
        let (engine, text) = ready.parts();
        warm(run, engine, &prompt)?;
        let chooser = defaults.resolve(&run.choosing(Choosing::default()), prompt.len(), true);
        let mut timed = timed::<R>(engine, recording.as_ref());
        let (reply, finish) = generate(&mut timed, &prompt, &chooser, max)?;
        if let Some(tokens) = text.tokens() {
            let shown = match finish {
                Finish::End(_) => &reply[..reply.len() - 1],
                _ => &reply[..],
            };
            out.content(&tokens.decode_kept(shown)?);
            out.check()?;
        }
        let decoded = timed.decoded(reply.clone());
        (out.turns).push(turn(&chooser, finish, prompt.len(), None, &decoded));
        out.ids.extend(&reply);
        Ok(())
    })();
    finish(ready, ran, &mut out, head)
}

/// Ends `ready` after a run that came to `ran`, told of its failure so that it lets the other ranks go at once: its counters, then its
/// link's once it has ended; writes the ids and the report. The run's failure first.
fn finish<R: Ready>(
    mut ready: R,
    ran: Result<(), Failure>,
    out: &mut Outputs<'_>,
    head: &Head,
) -> Result<(), Failure> {
    let rank = (ran.is_ok() && out.report.is_some()).then(|| ready.report());
    // The command retains its failure. Linked ranks only need the abort signal.
    let outcome = ran.as_ref().map(drop).map_err(|_| Error::request(Aborted));
    let (finished, link) = match ready.finish(outcome) {
        Ok(((), link)) => (Ok(()), link),
        Err(error) => (Err(error), Value::Null),
    };
    ran?;
    finished?;
    if let Some(file) = &mut out.tokens {
        file.write_all(tok::written(&out.ids).as_bytes())?;
    }
    if let (Some(file), Some(rank)) = (&mut out.report, rank) {
        let mut did = json!({"turns": out.turns, "link": link});
        // Moved in, as its answers may be many.
        did["rank"] = rank?;
        if let Some(adapter) = head.adapter.get() {
            did["device"] = adapter.clone();
        }
        let report = head.report(did);
        file.write_all((serde_json::to_string_pretty(&report)? + "\n").as_bytes())?;
    }
    Ok(())
}

/// A helper's report, opened, and the files its engine writes, in `files`, checked against it, before it serves. It reads no text
/// files.
pub fn helper_report(run: &Run, files: &Files) -> Result<Option<File>, Failure> {
    let named: Vec<_> = (run.report.as_deref())
        .map(|path| ("--report", path))
        .into_iter()
        .collect();
    let mut opened = open_outputs(&named, &run.reads(false, files), &files.kept())?.files;
    Ok(take(&mut opened, "--report"))
}

/// What a rank that served experts did, for a report.
pub fn did(served: &Served) -> Value {
    json!({
        "served": served.answered, "marks_count_us": served.marks, "layers_asked_ready_late": served.layers,
        "guessed_new": served.guessed, "read_bytes": served.read, "reads": served.reads, "requests_in_place": served.in_place,
        "room": served.room, "stays": served.stays, "link": served.link,
    })
}

/// What a helper did, written to `file`, its report, else standard error.
pub fn helped(
    served: &Served,
    file: Option<File>,
    head: &Head,
    device: Option<Value>,
    io: &mut Io<'_>,
) -> Result<(), Failure> {
    let mut rank = did(served);
    if let Some(device) = device {
        rank["device"] = device;
    }
    let report = head.report(json!({"rank": rank}));
    match file {
        Some(mut file) => {
            file.write_all((serde_json::to_string_pretty(&report)? + "\n").as_bytes())?;
        }
        None => writeln!(io.stderr, "{report}")?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{path::PathBuf, sync::Arc};

    use rheon::chat::Call;

    use super::*;
    use crate::{
        args::{Model, Role},
        hosts::Plan,
        settings::link,
    };
    use rheon::{Dense, builder::ReadyDense, cpu};
    use rheon_arch_llama::family::Llama;
    use rheon_testing::folder::Folder;

    /// A temporary file's path, removed when dropped.
    struct Temporary(PathBuf);

    impl Temporary {
        fn new(name: &str) -> Self {
            Self(std::env::temp_dir().join(format!("rheon-cli-{}-{name}", std::process::id())))
        }
    }

    impl Drop for Temporary {
        fn drop(&mut self) {
            drop(fs::remove_file(&self.0));
        }
    }

    /// A model folder of no files.
    fn model() -> Model {
        let dir = std::env::temp_dir().join(format!("rheon-cli-{}-model", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Model {
            dir,
            ..Model::default()
        }
    }

    /// A reply's events: reasoning, content, a call read, one malformed and one unfinished.
    fn events() -> Vec<Event> {
        let call = Call {
            id: None,
            name: "get_weather".into(),
            arguments: json!({"city": "Paris"}).as_object().unwrap().clone(),
            raw: vec![("city".into(), "Paris".into())],
            problems: Vec::new(),
        };
        vec![
            Event::Reasoning("Hmm.".into()),
            Event::Content("Sure.".into()),
            Event::Call(call),
            Event::Malformed {
                raw: "get_weather <".into(),
                reason: "no value".into(),
            },
            Event::Unfinished("get_wea".into()),
        ]
    }

    /// The lines that went to the calls' sink.
    const CALLS: [&str; 3] = [
        r#"{"arguments":{"city":"Paris"},"name":"get_weather","problems":[],"raw":[["city","Paris"]]}"#,
        r#"{"malformed":"get_weather <","reason":"no value"}"#,
        r#"{"unfinished":"get_wea"}"#,
    ];

    /// The calls' lines in `text`, as values.
    fn lines(text: &str) -> Vec<Value> {
        (text.lines())
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    /// [`CALLS`], as values.
    fn written_calls() -> Vec<Value> {
        CALLS
            .iter()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn calls_go_to_their_file_or_to_standard_error() {
        let (calls, reasoning) = (Temporary::new("calls"), Temporary::new("reasoning"));
        let run = Run {
            model: model(),
            calls: Some(calls.0.clone()),
            reasoning: Some(reasoning.0.clone()),
            ..Run::default()
        };
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        let mut out = Outputs::new(&run, &Files::default(), &mut stdout, &mut stderr).unwrap();
        for event in &events() {
            out.event(event);
        }
        out.check().unwrap();
        drop(out);
        assert_eq!(String::from_utf8(stdout).unwrap(), "Sure.");
        assert_eq!(stderr, b"");
        assert_eq!(
            lines(&fs::read_to_string(&calls.0).unwrap()),
            written_calls()
        );
        assert_eq!(fs::read_to_string(&reasoning.0).unwrap(), "Hmm.");

        // Without `--calls` or `--reasoning`: the calls to standard error, so none is lost; the reasoning nowhere.
        let run = Run {
            model: model(),
            ..Run::default()
        };
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        let mut out = Outputs::new(&run, &Files::default(), &mut stdout, &mut stderr).unwrap();
        for event in &events() {
            out.event(event);
        }
        drop(out);
        assert_eq!(String::from_utf8(stdout).unwrap(), "Sure.");
        assert_eq!(lines(&String::from_utf8(stderr).unwrap()), written_calls());
    }

    #[test]
    fn a_recording_over_a_models_file_or_an_output_is_refused() {
        let model = model();
        let shard = model.dir.join("model.safetensors");
        fs::write(&shard, b"weights").unwrap();
        let report = Temporary::new("report");
        let named = [("--report", report.0.as_path())];
        let refused = open_outputs(&named, &[&model.dir], &[("store.record", &shard)]).unwrap_err();
        assert!(refused.to_string().contains("store.record"), "{refused}");
        let refused =
            open_outputs(&named, &[&model.dir], &[("store.record", &report.0)]).unwrap_err();
        assert!(
            refused
                .to_string()
                .contains("--report and store.record are one file"),
            "{refused}"
        );
        assert_eq!(fs::read(&shard).unwrap(), b"weights");
        fs::remove_file(&shard).unwrap();
    }

    #[test]
    fn two_files_the_engine_writes_are_apart_even_before_they_exist() {
        let model = model();
        let both = Temporary::new("both");
        let kept = [
            ("store.record", both.0.as_path()),
            ("metal.gpu_times", both.0.as_path()),
        ];
        let refused = open_outputs(&[], &[&model.dir], &kept).unwrap_err();
        assert!(
            refused
                .to_string()
                .contains("store.record and metal.gpu_times are one file"),
            "{refused}"
        );
        // Nothing it made is left behind.
        assert!(!both.0.exists());
    }

    #[test]
    fn a_chain_of_links_longer_than_the_system_follows_is_refused() {
        let dir = std::env::temp_dir().join(format!("rheon-cli-{}-links", std::process::id()));
        drop(fs::remove_dir_all(&dir));
        fs::create_dir_all(&dir).unwrap();
        let target = dir.join("target");
        let mut next = target.clone();
        // One past the links the system follows: 32 on macOS, 40 on Linux.
        let past = if cfg!(target_os = "macos") { 33 } else { 41 };
        for n in 0..past {
            let link = dir.join(format!("link{n}"));
            std::os::unix::fs::symlink(&next, &link).unwrap();
            next = link;
        }
        assert!(open_outputs(&[("--output", &next)], &[&dir], &[]).is_err());
        assert!(!target.exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    /// No rank writes over a placement's counts, which the rank that routes needs; another, which may have the same settings, runs
    /// without them.
    #[test]
    fn a_placements_counts_are_kept_by_every_rank_and_needed_by_one() {
        let dir = Folder::new("counts");
        let counts = dir.path().join("uses.json");
        fs::write(&counts, "[]").unwrap();
        let files = Files {
            routing_reads: vec![counts.clone()],
            ..Files::default()
        };
        let run = |role| Run {
            model: model(),
            role,
            ..Run::default()
        };

        for role in [Role::Lead, Role::Helper, Role::Alone] {
            let run = run(role);
            let over = open_outputs(&[("--report", &counts)], &run.reads(true, &files), &[]);
            assert!(over.unwrap_err().to_string().contains("--report"));
            assert_eq!(fs::read(&counts).unwrap(), b"[]");
        }

        fs::remove_file(&counts).unwrap();
        let opens = |role| open_outputs(&[], &run(role).reads(true, &files), &[]).is_ok();
        assert_eq!(
            [Role::Lead, Role::Helper, Role::Alone].map(opens),
            [false, true, true]
        );
    }

    /// Both helper outputs associate the device with the serving rank only when known.
    #[test]
    fn helper_device_report() {
        let head = Head {
            family: "test",
            role: Role::Helper,
            folder: model().dir,
            settings: Value::Null,
            unread: Value::Null,
            files: Files::default(),
            link: link::Tuning::default(),
            affinity: Value::Null,
            adapter: Arc::default(),
            adapters: Vec::new(),
            plan: Plan::default(),
        };
        let served = Served {
            answered: 1,
            marks: vec![],
            layers: vec![],
            guessed: None,
            stays: false,
            read: vec![],
            reads: vec![],
            in_place: 0,
            room: [0; 2],
            link: Value::Null,
        };
        let path = Temporary::new("helper-device.json");

        for device in [None, Some(json!({"index": 1, "name": "test"}))] {
            for to_file in [false, true] {
                let mut stderr = Vec::new();
                let mut io = Io {
                    stdin: &mut &b""[..],
                    stdout: &mut Vec::new(),
                    stderr: &mut stderr,
                    stop: None,
                    listening: None,
                };
                let file = to_file.then(|| File::create(&path.0).unwrap());
                helped(&served, file, &head, device.clone(), &mut io).unwrap();

                let bytes = if to_file {
                    assert_eq!(stderr, b"");
                    fs::read(&path.0).unwrap()
                } else {
                    stderr
                };
                let report: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(report["rank"]["served"], 1);
                assert_eq!(report["rank"].get("device"), device.as_ref());
            }
        }
    }

    #[test]
    fn input_that_fails_builds_no_engine() {
        let run = Run {
            model: model(),
            input_tokens: Some(PathBuf::from("/nonexistent/in.tok")),
            ..Run::default()
        };
        let head = Head {
            family: "llama",
            role: Role::Alone,
            folder: run.model.dir.clone(),
            settings: Value::Null,
            unread: Value::Null,
            files: Files::default(),
            link: link::Tuning::default(),
            affinity: Value::Null,
            adapter: Arc::default(),
            adapters: Vec::new(),
            plan: Plan::default(),
        };
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        let mut io = Io {
            stdin: &mut &b""[..],
            stdout: &mut stdout,
            stderr: &mut stderr,
            stop: None,
            listening: None,
        };
        let mut calls = 0;
        let make = || -> Result<ReadyDense<cpu::Backend, Llama, Dense>, Failure> {
            calls += 1;
            panic!("invalid input must fail before building")
        };
        let failed = ids(make, &run, &head, &mut io, &Defaults::default()).unwrap_err();
        std::assert_matches!(failed, Failure::File { path, .. } if path.ends_with("in.tok"));
        assert_eq!(calls, 0);
    }
}
