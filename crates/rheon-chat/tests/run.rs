//! The runner on a made-up format and an engine that follows a script: stopping, its precedence, and each tool choice (plan 29).

use std::assert_matches;

use std::{env, fs};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use rheon_chat::{
    Choosing, Conversation, Defaults, Encoded, Event, Finish, Format, Grammar, HeaderLimits,
    Headers, Reply, Request, Result, Settings, Tagged, Tags, Tool, ToolChoice, Trim, header_limits,
    run,
};
use rheon_core::Result as EngineResult;
use rheon_sample::{Chooser, Limit, Pick, Read, TokenEngine};
use rheon_tokens::{Specials, Tokens};
use serde_json::{Value, json};

const THINK: u32 = 256;
const THINK_END: u32 = 257;
const CALL: u32 = 258;
const CALL_END: u32 = 259;
const END: u32 = 260;

/// Every byte, and the tags after them as specials.
fn tokens() -> Tokens {
    let dir = env::temp_dir().join(format!(
        "rheon-chat-run-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ranks.model");
    let lines: Vec<String> = (0..=255_u8)
        .map(|b| format!("{} {b}", STANDARD.encode([b])))
        .collect();
    fs::write(&path, lines.join("\n")).unwrap();
    let specials = ["<think>", "</think>", "<call>", "</call>", "<end>"]
        .iter()
        .zip(256..)
        .map(|(s, id)| ((*s).to_owned(), id));
    let tokens = Tokens::from_ranks(&path, r"[^\s]+|\s+", specials).unwrap();
    fs::remove_dir_all(&dir).unwrap();
    tokens
}

/// `name key=value …` inside a call; values JSON.
#[derive(Clone)]
struct Simple;

impl Grammar for Simple {
    fn parse(
        &self,
        tokens: &Tokens,
        ids: &[u32],
    ) -> std::result::Result<(String, Vec<(String, String)>), String> {
        let text = tokens.decode(ids);
        let mut words = text.split_whitespace();
        let name = words.next().ok_or("no name")?.to_owned();
        let arguments = words
            .map(|w| {
                w.split_once('=')
                    .map(|(k, v)| (k.to_owned(), v.to_owned()))
                    .ok_or_else(|| format!("not key=value: {w}"))
            })
            .collect::<std::result::Result<_, _>>()?;
        Ok((name, arguments))
    }

    fn convert(&self, raw: &str, _schema: Option<&Value>) -> std::result::Result<Value, String> {
        serde_json::from_str(raw).map_err(|_| "not JSON".to_owned())
    }
}

/// A made-up format: the last user message's text, then `<think>` as the generation prefix; a call's header is its name and a space.
struct Made {
    tokens: Tokens,
    defaults: Defaults,
    whitespace: Vec<u32>,
}

const TAGS: Tags = Tags {
    think: Some((THINK, THINK_END)),
    call: (CALL, CALL_END),
};

impl Made {
    fn new() -> Self {
        let tokens = tokens();
        Self {
            whitespace: Headers::whitespace_ids(&tokens),
            tokens,
            defaults: Defaults {
                ends: vec![END],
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
            .map_err(rheon_chat::Error::Tokens)?;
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
            &[END],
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
}

/// An engine whose model wants to write `script`: each pick is the script's next id if the limit admits it; else the call opener
/// if allowed, or an allowed set's first id; else a call's or reasoning's closer, or a space. It records every limit it was given
/// for a pick it made.
struct Scripted {
    script: Vec<u32>,
    at: usize,
    limits: Vec<Limit>,
    held: Option<u32>,
}

impl Scripted {
    fn new(script: Vec<u32>) -> Self {
        Self {
            script,
            at: 0,
            limits: Vec::new(),
            held: None,
        }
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
    fn read(&mut self, ids: &[u32], _chooser: &Chooser, limit: &Limit) -> EngineResult<Read> {
        self.held = Some(self.pick(limit));
        Ok(Read {
            reused: 0,
            read: ids.len(),
            again: 0,
        })
    }

    fn decode(&mut self, _chooser: &Chooser, limit: &Limit) -> EngineResult<Pick> {
        let token = match self.held.take() {
            Some(held) => held,
            None => self.pick(limit),
        };
        Ok(Pick {
            token,
            logprobs: None,
        })
    }

    fn ends(&self) -> &[u32] {
        &[END]
    }
}

/// The script of `text`, its tags' spellings as their tokens.
fn script(text: &str) -> Vec<u32> {
    tokens().encode(text, Specials::Allowed).unwrap()
}

fn tools() -> Vec<Tool> {
    let tools = [
        json!({"type": "function", "function": {"name": "find"}}),
        json!({"type": "function", "function": {"name": "finder"}}),
    ];
    Conversation::from_openai(&[], &tools).unwrap().tools
}

fn asking(tools: Vec<Tool>, tool_choice: ToolChoice) -> Request {
    let user = json!({"role": "user", "content": "hi"});
    Request {
        conversation: Conversation {
            tools,
            ..Conversation::from_openai(&[user], &[]).unwrap()
        },
        tool_choice,
        parallel_tool_calls: true,
        // Every test is bounded, so a reply that never ends fails instead of growing.
        max_tokens: Some(BOUND),
        ..Request::default()
    }
}

/// The most ids any test's reply may have.
const BOUND: usize = 64;

/// Runs `request` against a model that wants to write `text`; the events and the report.
fn ask(request: &Request, text: &str) -> (Vec<Event>, rheon_chat::Report, Scripted) {
    let format = Made::new();
    let mut engine = Scripted::new(script(text));
    let mut events = Vec::new();
    let report = run(&format, &mut engine, request, |event| events.push(event)).unwrap();
    assert!(
        report.reply.len() < BOUND,
        "a reply that didn't end: {:?}",
        report.reply
    );
    (events, report, engine)
}

#[test]
fn a_reply_reads_reasoning_then_content_to_its_end() {
    let (events, report, _) = ask(&asking(vec![], ToolChoice::Auto), "why</think>Hello.<end>");
    let reply = Reply::from_events(events);
    assert_eq!(reply.reasoning().as_deref(), Some("why"));
    assert_eq!(reply.content().as_deref(), Some("Hello."));
    assert_eq!(report.finish, Finish::End(END));
    // Every generated id counts, the end token included; reasoning's closing token is reasoning's.
    assert_eq!(report.reply.len(), 3 + 1 + 6 + 1);
    assert_eq!(report.reasoning, 4);
    assert_eq!(
        report.chooser,
        Defaults::default().resolve(&Choosing::default(), report.prompt.len(), true)
    );
}

#[test]
fn stop_strings_cut_shown_text_across_and_inside_ids() {
    let stop = |stops: &[&str], text: &str| {
        let request = Request {
            stop: stops.iter().map(|&s| s.to_owned()).collect(),
            ..asking(vec![], ToolChoice::Auto)
        };
        let (events, report, _) = ask(&request, text);
        (Reply::from_events(events), report.finish)
    };
    let (reply, finish) = stop(&["STOP"], "</think>before STOP after<end>");
    assert_eq!(
        (reply.content().as_deref(), finish),
        (Some("before "), Finish::Stop)
    );
    // Text that could start a stop string is held, then released when it doesn't.
    let (reply, finish) = stop(&["STOP"], "</think>ST STOn end<end>");
    assert_eq!(
        (reply.content().as_deref(), finish),
        (Some("ST STOn end"), Finish::End(END))
    );
    // In reasoning too.
    let (reply, finish) = stop(&["xyz"], "abxyzcd</think>no<end>");
    assert_eq!(
        (reply.reasoning().as_deref(), reply.content(), finish),
        (Some("ab"), None, Finish::Stop)
    );
}

#[test]
fn the_limit_counts_every_id_and_cuts_a_call_short() {
    // One id a byte: `</think>`, `<call>`, `find q=1`, `</call>` are 11 ids; `<call>finder` 7 more.
    let request = Request {
        max_tokens: Some(18),
        ..asking(tools(), ToolChoice::Auto)
    };
    let (events, report, _) = ask(
        &request,
        "</think><call>find q=1</call><call>finder q=2</call><end>",
    );
    assert_eq!(report.finish, Finish::Limit);
    assert_eq!(report.reply.len(), 18);
    let reply = Reply::from_events(events);
    assert_eq!(reply.calls().count(), 1);
    assert_eq!(
        reply.parts.last(),
        Some(&Event::Unfinished("<call>finder".into()))
    );
}

#[test]
fn precedence_is_end_first_call_stop_limit() {
    // A first call closing on the limit's last id ends as a call.
    let request = Request {
        max_tokens: Some(11),
        parallel_tool_calls: false,
        ..asking(tools(), ToolChoice::Auto)
    };
    let (events, report, _) = ask(&request, "</think><call>find q=1</call>more<end>");
    assert_eq!(report.reply.len(), 11);
    assert_eq!(report.finish, Finish::FirstCall);
    assert_eq!(Reply::from_events(events).calls().count(), 1);
    // An end token on the limit's last id ends as the end.
    let request = Request {
        max_tokens: Some(4),
        ..asking(vec![], ToolChoice::Auto)
    };
    let (_, report, _) = ask(&request, "</think>ab<end>");
    assert_eq!(report.finish, Finish::End(END));
}

#[test]
fn none_bans_the_opener() {
    let (events, _, engine) = ask(
        &asking(tools(), ToolChoice::None),
        "</think><call>find q=1</call><end>",
    );
    assert!(Reply::from_events(events).calls().next().is_none());
    assert!(
        engine
            .limits
            .iter()
            .all(|limit| *limit == Limit::Banned(vec![CALL]))
    );
}

#[test]
fn required_holds_until_a_permitted_call_closes() {
    // The model wants to answer and end; it may only reason, then write whitespace or a call, to a permitted name.
    let (events, report, engine) = ask(
        &asking(tools(), ToolChoice::Required),
        "think</think>no call<end>",
    );
    let reply = Reply::from_events(events);
    let call = reply.calls().next().expect("a call");
    assert!(["find", "finder"].contains(&call.name.as_str()), "{call:?}");
    assert!(engine.limits.contains(&Limit::Banned(vec![END])));
    // After the call, the end is allowed again.
    assert_eq!(report.finish, Finish::End(END));
}

#[test]
fn a_named_function_forces_its_header() {
    let (events, _, _) = ask(
        &asking(tools(), ToolChoice::Named("finder".into())),
        "</think><call>find q=1</call><end>",
    );
    let reply = Reply::from_events(events);
    let names: Vec<&str> = reply.calls().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["finder"]);
}

#[test]
fn without_parallel_calls_the_first_call_ends_the_reply_and_only_offered_names_open() {
    let request = Request {
        parallel_tool_calls: false,
        ..asking(tools(), ToolChoice::Auto)
    };
    // An unknown name attempted first is limited to an offered one.
    let (events, report, _) = ask(
        &request,
        "</think><call>other q=1</call><call>find q=2</call><end>",
    );
    let reply = Reply::from_events(events);
    assert_eq!(reply.calls().count(), 1);
    assert!(["find", "finder"].contains(&reply.calls().next().unwrap().name.as_str()));
    assert_eq!(report.finish, Finish::FirstCall);
}

#[test]
fn choices_that_name_unoffered_tools_or_need_tools_are_refused() {
    let format = Made::new();
    let mut engine = Scripted::new(vec![END]);
    let refused =
        |request: &Request, engine: &mut Scripted| run(&format, engine, request, |_| {}).is_err();
    assert!(refused(
        &asking(tools(), ToolChoice::Named("nope".into())),
        &mut engine
    ));
    assert!(refused(&asking(vec![], ToolChoice::Required), &mut engine));
    let long = Request {
        context: Some(3),
        ..asking(vec![], ToolChoice::Auto)
    };
    assert!(refused(&long, &mut engine));
    assert!(!refused(&asking(vec![], ToolChoice::None), &mut engine));
}

#[test]
fn held_text_keeps_its_place_before_a_call_and_marks_survive_a_stop() {
    // Stop `AB`: `A`, a call, then `B` don't match across the call, and `A` comes first.
    let request = Request {
        stop: vec!["AB".into()],
        ..asking(tools(), ToolChoice::Auto)
    };
    let (events, report, _) = ask(&request, "</think>A<call>find q=1</call>B<end>");
    assert!(
        matches!(&events[..], [Event::Content(a), Event::Call(_), Event::Content(b)] if a == "A" && b == "B"),
        "{events:?}"
    );
    assert_eq!(report.finish, Finish::End(END));
    // A stop in reasoning still marks the reasoning cut.
    let request = Request {
        stop: vec!["xyz".into()],
        ..asking(vec![], ToolChoice::Auto)
    };
    let (events, report, _) = ask(&request, "abxyzcd</think>no<end>");
    assert_eq!(
        Reply::from_events(events).parts,
        [Event::Reasoning("ab".into()), Event::ReasoningCut]
    );
    assert_eq!(report.finish, Finish::Stop);
    // No budget, no token.
    let request = Request {
        max_tokens: Some(0),
        ..asking(vec![], ToolChoice::Auto)
    };
    let (events, report, _) = ask(&request, "</think>x<end>");
    assert_eq!(
        (events.len(), report.reply.len(), report.finish),
        (0, 0, Finish::Limit)
    );
}

#[test]
fn calls_open_only_in_content_and_only_with_tools_offered() {
    // No tools: the markup is text.
    let (events, report, _) = ask(
        &asking(vec![], ToolChoice::Auto),
        "</think><call>find q=1</call><end>",
    );
    let reply = Reply::from_events(events);
    assert_eq!(reply.calls().count(), 0);
    assert_eq!(reply.content().as_deref(), Some("<call>find q=1</call>"));
    assert_eq!(report.finish, Finish::End(END));
    // Inside reasoning: the markup is reasoning, and doesn't meet `required`.
    let (events, _, _) = ask(
        &asking(tools(), ToolChoice::Required),
        "<call>find q=1</call></think><call>finder q=2</call><end>",
    );
    let reply = Reply::from_events(events);
    assert_eq!(reply.reasoning().as_deref(), Some("<call>find q=1</call>"));
    assert_eq!(
        reply.calls().map(|c| c.name.as_str()).collect::<Vec<_>>(),
        ["finder"]
    );
}

#[test]
fn a_prompt_that_fills_the_context_gets_no_reply() {
    let format = Made::new();
    let probe = run(
        &format,
        &mut Scripted::new(vec![END]),
        &asking(vec![], ToolChoice::Auto),
        |_| {},
    )
    .unwrap();
    let filled = Request {
        context: Some(probe.prompt.len()),
        ..asking(vec![], ToolChoice::Auto)
    };
    let report = run(&format, &mut Scripted::new(vec![END]), &filled, |_| {}).unwrap();
    assert_eq!((report.reply.len(), report.finish), (0, Finish::Limit));
    let over = Request {
        context: Some(probe.prompt.len() - 1),
        ..asking(vec![], ToolChoice::Auto)
    };
    assert!(run(&format, &mut Scripted::new(vec![END]), &over, |_| {}).is_err());
}

#[test]
fn defaults_follow_transformers_and_refuse_malformed_settings() {
    let dir = env::temp_dir().join(format!("rheon-defaults-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let defaults = Defaults::from_folder(&dir).unwrap();
    assert_eq!(defaults.top_k, Some(50));
    fs::write(
        dir.join("generation_config.json"),
        r#"{"do_sample": true, "top_k": 0, "eos_token_id": 9}"#,
    )
    .unwrap();
    let defaults = Defaults::from_folder(&dir).unwrap();
    assert_eq!(
        (defaults.do_sample, defaults.top_k, defaults.ends.clone()),
        (true, None, vec![9])
    );
    // A request's top-k of 0 keeps every token too.
    let chooser = defaults.resolve(
        &Choosing {
            top_k: Some(0),
            temperature: Some(1.0),
            seed: Some(1),
            ..Choosing::default()
        },
        0,
        true,
    );
    assert_matches!(chooser.mode, rheon_sample::Mode::Sampled(s) if s.top_k.is_none());
    fs::write(
        dir.join("generation_config.json"),
        r#"{"do_sample": "yes"}"#,
    )
    .unwrap();
    assert!(Defaults::from_folder(&dir).is_err());
    fs::remove_dir_all(&dir).unwrap();
}
