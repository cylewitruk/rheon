//! A made-up chat format and an engine that follows a script, for testing what runs conversations without a model.
//!
//! The format's tokens are every byte, then `<think>`, `</think>`, `<call>`, `</call>` and `<end>` as specials; it encodes a
//! conversation as its debug text and ends with `<think>` as the generation prefix; a call is `name key=value …`, values JSON or
//! text. A folder holds them as a file of ranks ([`RANKS`]).
//!
//! It also has what every family's chat tests use: the shared [`conversations`], and a family's [`Fixture`] of its reference's
//! encodings of them.

#![allow(
    clippy::missing_panics_doc,
    reason = "a helper panics where its test would"
)]

use std::{
    env, fs, io,
    path::{Path, PathBuf},
    sync::{Arc, atomic::Ordering, mpsc},
};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use rheon_core::{Error as EngineError, Faults, Health, Result as EngineResult};
use rheon_sample::{Chooser, Fallback, Likely, Limit, Logprobs, Pick, Read, Reading, TokenEngine};
use rheon_tokens::{Specials, Tokens};
use serde_json::Value;

use crate::{
    Args, ArgumentError, Cause, Conversation, Defaults, DeveloperAs, Encoded, Format, Grammar,
    HeaderLimits, Headers, JsonOrText, RawCall, Reader as _, Reply, Result, Settings, Tagged, Tags,
    Template, Tool, ToolChoice, Trim, Typing as _, header_limits, special_tokens,
};

/// A recoverable execution failure in a scripted decode.
#[derive(Debug, thiserror::Error)]
#[error("a device that failed")]
pub struct DecodeFailed;

/// `<think>`.
pub const THINK: u32 = 256;
/// `</think>`.
pub const THINK_END: u32 = 257;
/// `<call>`.
pub const CALL: u32 = 258;
/// `</call>`.
pub const CALL_END: u32 = 259;
/// `<end>`.
pub const END: u32 = 260;

/// The file a folder holds the made-up tokens in.
pub const RANKS: &str = "ranks.model";

/// Writes the made-up tokens' file into `dir`: every byte's rank.
pub fn write_tokens(dir: &Path) {
    let lines: Vec<String> = (0..=255_u8)
        .map(|b| format!("{} {b}", STANDARD.encode([b])))
        .collect();
    fs::write(dir.join(RANKS), lines.join("\n")).unwrap();
}

/// The made-up tokens of the file in `dir`: every byte, and the tags after them as specials.
pub fn tokens_in(dir: &Path) -> Result<Tokens> {
    let specials = ["<think>", "</think>", "<call>", "</call>", "<end>"]
        .iter()
        .zip(256..)
        .map(|(s, id)| ((*s).to_owned(), id));
    Tokens::from_ranks(dir.join(RANKS), r"[^\s]+|\s+", specials).map_err(crate::Error::Tokens)
}

/// Every byte, and the tags after them as specials.
pub fn tokens() -> Tokens {
    let dir = env::temp_dir().join(format!(
        "rheon-chat-made-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    fs::create_dir_all(&dir).unwrap();
    write_tokens(&dir);
    let tokens = tokens_in(&dir).unwrap();
    fs::remove_dir_all(&dir).unwrap();
    tokens
}

/// `name key=value …` inside a call; values JSON, else text ([`JsonOrText`]).
#[derive(Clone)]
pub struct Simple;

/// Malformed input to the test grammar.
#[derive(Debug, thiserror::Error)]
pub enum SimpleError {
    /// The input is empty.
    #[error("no name")]
    Name,
    /// An argument lacks a separator.
    #[error("not key=value: {0}")]
    Pair(String),
}

impl Grammar for Simple {
    type ParseError = SimpleError;
    type ValueError = ArgumentError;

    fn parse(
        &self,
        tokens: &Tokens,
        ids: &[u32],
    ) -> std::result::Result<RawCall, Self::ParseError> {
        let text = tokens.decode(ids);
        let mut words = text.split_whitespace();
        let name = words.next().ok_or(SimpleError::Name)?.to_owned();
        let arguments = words
            .map(|w| {
                w.split_once('=')
                    .map(|(k, v)| (k.to_owned(), v.to_owned()))
                    .ok_or_else(|| SimpleError::Pair(w.to_owned()))
            })
            .collect::<std::result::Result<_, _>>()?;
        Ok((name, arguments))
    }

    fn convert(
        &self,
        raw: &str,
        schema: Option<&Value>,
    ) -> std::result::Result<Value, Self::ValueError> {
        JsonOrText::default().value(raw, schema)
    }
}

/// A made-up format: the messages' debug text, then `<think>` as the generation prefix; a call's header is its name and a space.
pub struct Made {
    tokens: Tokens,
    defaults: Defaults,
    whitespace: Vec<u32>,
}

/// The format's tags.
pub const TAGS: Tags = Tags {
    think: Some((THINK, THINK_END)),
    call: (CALL, CALL_END),
};

impl Made {
    /// The format, ending replies with `<end>`.
    pub fn new() -> Self {
        Self::of(tokens(), vec![END])
    }

    /// The format of the text files in `dir`: its tokens' file, ending replies where the folder's settings say, `fallback` after
    /// `generation_config.json`, or with `<end>` if they say none.
    pub fn from_folder(dir: &Path, fallback: Fallback<'_>) -> Result<Self> {
        let ends = Defaults::from_folder(dir, fallback)?.ends;
        Ok(Self::of(tokens_in(dir)?, ends.unwrap_or_else(|| vec![END])))
    }

    /// The format over `tokens`, ending replies with `ends`.
    fn of(tokens: Tokens, ends: Vec<u32>) -> Self {
        Self {
            whitespace: Headers::whitespace_ids(&tokens),
            tokens,
            defaults: Defaults {
                ends: Some(ends),
                ..Defaults::default()
            },
        }
    }
}

impl Format for Made {
    type Reader<'a> = Tagged<'a, Simple>;
    type Limits = HeaderLimits;

    fn encode(&self, conversation: &Conversation, _settings: &Settings) -> Result<Encoded> {
        let text = format!("{:?}", conversation.messages);
        let mut ids = self
            .tokens
            .encode(&text, Specials::Plain)
            .map_err(crate::Error::Tokens)?;
        let prefix = ids.len();
        ids.push(THINK);
        Ok(Encoded { ids, prefix })
    }

    fn reply<'a>(&'a self, encoded: &Encoded, tools: &'a [Tool]) -> Result<Self::Reader<'a>> {
        Ok(Tagged::new(
            &self.tokens,
            TAGS,
            Simple,
            Trim {
                reasoning: false,
                content: false,
            },
            tools,
            &encoded.ids,
        ))
    }

    fn holds(&self, _choice: &ToolChoice, _parallel: bool) -> bool {
        true
    }

    fn limits(
        &self,
        encoded: &Encoded,
        choice: &ToolChoice,
        tools: &[Tool],
        parallel: bool,
    ) -> Result<Option<HeaderLimits>> {
        header_limits(
            &TAGS,
            self.defaults.end_ids(),
            &self.whitespace,
            &encoded.ids,
            (choice, tools, parallel),
            |name| {
                Ok(vec![
                    self.tokens
                        .encode(&format!("{name} "), Specials::Plain)
                        .unwrap(),
                ])
            },
        )
    }

    fn defaults(&self) -> &Defaults {
        &self.defaults
    }

    fn tokens(&self) -> &Tokens {
        &self.tokens
    }
}

/// An engine whose model wants to write `script`: each pick is the script's next id if the limit admits it; else the call opener
/// if allowed, or an allowed set's first id; else a call's or reasoning's closer, or a space. It records every limit it was given
/// for a pick it made. Its log probabilities are made up: the `k`th pick's is `-k / 4`, and its top alternatives are the pick and the
/// ids after it, each 1 less likely than the one before, the last negative infinity. It reads a prompt in chunks, stopping between
/// them when asked, and may wait for word before each. It may fail after some picks, and may tell what each prompt it reads is.
pub struct Scripted {
    faults: Faults,
    script: Vec<u32>,
    at: usize,
    /// Every limit it was given for a pick it made.
    pub limits: Vec<Limit>,
    held: Option<Pick>,
    chunk: usize,
    gate: Option<mpsc::Receiver<()>>,
    /// Remaining picks before the next scripted execution failure.
    failing: Option<(usize, EngineError)>,
    /// After how many chunks of a prompt a read stops, as if asked to.
    stopping: Option<usize>,
    /// The ids each read says it reused and read again, as an engine with saved points says.
    reporting: (usize, usize),
    prompts: Option<mpsc::Sender<Vec<u32>>>,
}

impl Scripted {
    /// An engine whose model wants to write `script`, reading a prompt in one chunk.
    pub fn new(script: Vec<u32>) -> Self {
        Self {
            script,
            faults: Faults::default(),
            at: 0,
            limits: Vec::new(),
            held: None,
            chunk: usize::MAX,
            gate: None,
            failing: None,
            stopping: None,
            reporting: (0, 0),
            prompts: None,
        }
    }

    /// Sends each prompt it reads to `prompts`.
    #[must_use]
    pub fn telling(mut self, prompts: mpsc::Sender<Vec<u32>>) -> Self {
        self.prompts = Some(prompts);
        self
    }

    /// Fail one decode with `error` after `picks` successful picks.
    #[must_use]
    pub fn failure_after(mut self, picks: usize, error: EngineError) -> Self {
        self.failing = Some((picks, error));
        self
    }

    /// Fail one decode after `picks` successful picks.
    #[must_use]
    pub fn failing_after(self, picks: usize) -> Self {
        self.failure_after(picks, EngineError::backend(DecodeFailed))
    }

    /// Lose an upstream peer after `picks` successful picks.
    #[must_use]
    pub fn losing_after(self, picks: usize) -> Self {
        let lost = EngineError::link_lost(io::Error::other("a peer that went"));
        self.failure_after(picks, EngineError::Upstream(Arc::new(lost)))
    }

    /// Stops each read after `chunks` chunks of its prompt, as a read stops when asked to.
    #[must_use]
    pub const fn stopping_after(mut self, chunks: usize) -> Self {
        self.stopping = Some(chunks);
        self
    }

    /// Says each read reused `reused` of its prompt's ids and read `again` of the rest again, as an engine with saved points says, the
    /// rest read; it reads the same as without.
    #[must_use]
    pub const fn reporting(mut self, reused: usize, again: usize) -> Self {
        self.reporting = (reused, again);
        self
    }

    /// Reads prompts in chunks of `chunk` ids.
    #[must_use]
    pub fn reading_in(mut self, chunk: usize) -> Self {
        self.chunk = chunk.max(1);
        self
    }

    /// Reads prompts in chunks of `chunk` ids, each after a word from `gate`.
    #[must_use]
    pub fn chunked(mut self, chunk: usize, gate: mpsc::Receiver<()>) -> Self {
        self.gate = Some(gate);
        self.reading_in(chunk)
    }

    /// The pick under `limit`, with log probabilities if `chooser` asks for them.
    fn choose(&mut self, chooser: &Chooser, limit: &Limit) -> Pick {
        let k = self.at;
        let token = self.pick(limit);
        let logprobs = chooser.logprobs.map(|n| {
            #[expect(clippy::cast_precision_loss, reason = "a test's few picks")]
            let chosen = -(k as f32) / 4.0;
            let top = (0..u32::from(n))
                .map(|i| Likely {
                    token: token + i,
                    logprob: if i + 1 == u32::from(n) && n > 1 {
                        f32::NEG_INFINITY
                    } else {
                        #[expect(clippy::cast_precision_loss, reason = "a few alternatives")]
                        let less = i as f32;
                        chosen - less
                    },
                })
                .collect();
            Logprobs { chosen, top }
        });
        Pick { token, logprobs }
    }

    fn pick(&mut self, limit: &Limit) -> u32 {
        self.limits.push(limit.clone());
        let wanted = self.script.get(self.at).copied().unwrap_or(END);
        self.at += 1;
        let admitted = |id: u32| match limit {
            Limit::None => true,
            Limit::Banned(ids) => !ids.contains(&id),
            Limit::Allowed(ids) => ids.contains(&id),
            Limit::Forced(f) => *f == id,
        };
        if admitted(wanted) {
            return wanted;
        }
        // A model made to write something else: it opens a call if it may, closes what is open, or writes a space.
        match limit {
            Limit::Allowed(ids) if ids.contains(&CALL) => CALL,
            Limit::Allowed(ids) => ids[0],
            Limit::Forced(f) => *f,
            _ => [CALL_END, THINK_END, u32::from(b' ')]
                .into_iter()
                .find(|&id| admitted(id))
                .unwrap_or(u32::from(b' ')),
        }
    }
}

impl TokenEngine for Scripted {
    fn health(&self) -> &Health {
        self.faults.health()
    }

    fn read(&mut self, ids: &[u32], chooser: &Chooser, limit: &Limit) -> EngineResult<Read> {
        self.read_with(ids, chooser, limit, Reading::default())
    }

    fn read_with(
        &mut self,
        ids: &[u32],
        chooser: &Chooser,
        limit: &Limit,
        how: Reading<'_>,
    ) -> EngineResult<Read> {
        self.health().check()?;
        if let Some(prompts) = &self.prompts {
            let _ = prompts.send(ids.to_vec());
        }
        let mut read = 0;
        for (n, chunk) in ids.chunks(self.chunk).enumerate() {
            if let Some(gate) = &self.gate {
                let _ = gate.recv();
            }
            if how.stop.is_some_and(|stop| stop.load(Ordering::Relaxed)) || self.stopping == Some(n)
            {
                return Ok(Read {
                    reused: 0,
                    read,
                    again: 0,
                    stopped: true,
                });
            }
            read += chunk.len();
        }
        self.held = Some(self.choose(chooser, limit));
        // What it says it reused it didn't read, as an engine with saved points: `reused` and `read` make the prompt.
        let (reused, again) = self.reporting;
        let reused = reused.min(read);
        Ok(Read {
            reused,
            read: read - reused,
            again: again.min(read - reused),
            stopped: false,
        })
    }

    fn decode(&mut self, chooser: &Chooser, limit: &Limit) -> EngineResult<Pick> {
        self.health().check()?;
        if let Some((left, error)) = self.failing.take() {
            if left == 0 {
                return self.faults.observe(Err(error));
            }
            self.failing = Some((left - 1, error));
        }
        Ok(match self.held.take() {
            Some(held) => held,
            None => self.choose(chooser, limit),
        })
    }

    fn ends(&self) -> &[u32] {
        &[END]
    }
}

/// The conversations every family's chat tests run (`tests/fixtures/conversations.json`): `cases`, and the `tools` they name.
pub fn conversations() -> Value {
    read_json(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/conversations.json"))
}

/// The tools named `name` in [`conversations`].
pub fn tools(name: &str) -> Vec<Tool> {
    let defined = &conversations()["tools"][name];
    Conversation::from_openai(&[], defined.as_array().unwrap())
        .unwrap()
        .tools
}

/// A case of [`conversations`]: its name, its conversation and its settings.
pub type Case = (String, Conversation, Settings);

/// Each case of [`conversations`], its `settings` read by `settings`.
pub fn cases(settings: impl Fn(&Value) -> Settings) -> Vec<Case> {
    let all = conversations();
    let tools = all["tools"].as_object().unwrap();
    let cases = all["cases"].as_array().unwrap();
    cases
        .iter()
        .map(|case| {
            let tools = case["tools"]
                .as_str()
                .map_or(&[][..], |name| tools[name].as_array().unwrap());
            let conversation =
                Conversation::from_openai(case["messages"].as_array().unwrap(), tools).unwrap();
            let name = case["name"].as_str().unwrap().to_owned();
            (name, conversation, settings(&case["settings"]))
        })
        .collect()
}

/// A case's settings passed through as template arguments, as a generator that renders the template passes them.
pub fn template_args(given: &Value) -> Settings {
    Settings {
        template_args: given.as_object().cloned().unwrap_or_default(),
        ..Settings::default()
    }
}

/// The ids of a JSON list.
pub fn ids(list: &Value) -> Vec<u32> {
    let list = list.as_array().unwrap();
    list.iter()
        .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
        .collect()
}

/// The reply `ids` after `prompt`, read whole against `tools`: ended by `end` if it is the last id, else by the limit.
pub fn read_whole<F: Format>(
    format: &F,
    prompt: &[u32],
    ids: &[u32],
    tools: &[Tool],
    end: u32,
) -> Reply {
    let encoded = Encoded {
        ids: prompt.to_vec(),
        prefix: 0,
    };
    let mut reader = format.reply(&encoded, tools).unwrap();
    let (body, cause) = match ids.split_last() {
        Some((&last, body)) if last == end => (body, Cause::End(last)),
        _ => (ids, Cause::Limit),
    };

    let mut events: Vec<_> = body.iter().flat_map(|&id| reader.push(id)).collect();
    events.extend(reader.end(cause));
    Reply::from_events(events)
}

/// A family's chat fixture, `tests/fixtures/chat/` in its crate: `chat.json`, its reference's encoding of each case of
/// [`conversations`] and the checkpoint it came from; for a family that renders a template, the template and special tokens the
/// generator saved.
pub struct Fixture {
    folder: PathBuf,
    /// `chat.json`.
    pub json: Value,
}

impl Fixture {
    /// The fixture of the crate in `root`, its `CARGO_MANIFEST_DIR`.
    pub fn of(root: &str) -> Self {
        let folder = Path::new(root).join("tests/fixtures/chat");
        let json = read_json(&folder.join("chat.json"));
        Self { folder, json }
    }

    /// The checkpoint's folder in the Hugging Face cache, at the revision the fixture came from.
    pub fn checkpoint(&self) -> PathBuf {
        let repo = self.json["repo"].as_str().unwrap();
        rheon_tokens::cached(repo, self.json["revision"].as_str().unwrap())
    }

    /// The saved template, with its settings as template arguments by `args` and a developer message seen as `developer`.
    pub fn template(&self, args: Args, developer: DeveloperAs) -> Template {
        let source = fs::read_to_string(self.folder.join("chat_template.jinja")).unwrap();
        Template::new(&source, self.special_tokens(), args, developer).unwrap()
    }

    /// Checks that the saved special tokens are those transformers passes the cached checkpoint's template.
    pub fn check_special_tokens(&self) {
        let config = read_json(&self.checkpoint().join("tokenizer_config.json"));
        assert_eq!(special_tokens(&config), self.special_tokens());
    }

    fn special_tokens(&self) -> serde_json::Map<String, Value> {
        let saved = read_json(&self.folder.join("special_tokens.json"));
        saved.as_object().unwrap().clone()
    }

    /// Checks each of `cases` against the reference: `got` of its conversation and settings is the case's `key`, or fails with a
    /// message that holds the case's `error`.
    pub fn check(
        &self,
        cases: Vec<Case>,
        key: &str,
        mut got: impl FnMut(&Conversation, &Settings) -> Result<Value>,
    ) {
        for (name, conversation, settings) in cases {
            let want = &self.json["cases"][&name];
            match (
                got(&conversation, &settings),
                want.get(key),
                want.get("error"),
            ) {
                (Ok(value), Some(expected), None) => assert_eq!(&value, expected, "{name}"),
                (Err(error), None, Some(message)) => {
                    // The fixture also specifies the template's public diagnostic.
                    std::assert_matches!(&error, crate::Error::Template(_), "{name}");
                    assert!(
                        error.to_string().contains(message.as_str().unwrap()),
                        "{name}: {error}"
                    );
                }
                (got, _, _) => panic!("{name}: {got:?} against {want}"),
            }
        }
    }
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

/// The script of `text`, its tags' spellings as their tokens.
pub fn script(text: &str) -> Vec<u32> {
    tokens().encode(text, Specials::Allowed).unwrap()
}

impl Default for Made {
    fn default() -> Self {
        Self::new()
    }
}
