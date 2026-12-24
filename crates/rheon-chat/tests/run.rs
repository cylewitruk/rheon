//! The runner on a made-up format and an engine that follows a script: stopping, its precedence, and each tool choice.

use std::assert_matches;

use rheon_chat::testing::{CALL, END, Made, Scripted, script};
use rheon_chat::{
    Choosing, ConfigError, Conversation, Defaults, Error, Event, Finish, Listen, Raw, Reply,
    Request, RequestError, Tool, ToolChoice, prepare, prepare_raw, run, run_prepared,
};
use rheon_sample::{Fallback, Limit, Mode, Pick};
use serde_json::json;
use std::{
    env, fs,
    sync::atomic::{AtomicBool, Ordering},
};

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
    assert_matches!(&events[..], [Event::Content(a), Event::Call(_), Event::Content(b)] if a == "A" && b == "B",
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
    assert_matches!(
        run(&format, &mut Scripted::new(vec![END]), &over, |_| {}),
        Err(Error::Context { prompt, context }) if prompt == probe.prompt.len() && context + 1 == prompt
    );
}

#[test]
fn defaults_follow_transformers_and_refuse_malformed_settings() {
    let dir = env::temp_dir().join(format!("rheon-defaults-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let defaults = Defaults::from_folder(&dir, Fallback::ConfigJson).unwrap();
    assert_eq!(defaults.top_k, Some(50));
    fs::write(
        dir.join("generation_config.json"),
        r#"{"do_sample": true, "top_k": 0, "eos_token_id": 9}"#,
    )
    .unwrap();
    let defaults = Defaults::from_folder(&dir, Fallback::ConfigJson).unwrap();
    assert_eq!(
        (defaults.do_sample, defaults.top_k, defaults.ends.clone()),
        (true, None, Some(vec![9]))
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
    assert_matches!(
        Defaults::from_folder(&dir, Fallback::ConfigJson),
        Err(Error::Config(ConfigError::Sampling { key: "do_sample", value })) if *value == "yes"
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn choices_of_one_prepared_request_share_its_seed() {
    let request = Request {
        choosing: Choosing {
            temperature: Some(1.0),
            ..Choosing::default()
        },
        ..asking(vec![], ToolChoice::Auto)
    };
    let format = Made::new();
    let prepared = prepare(&format, &request).unwrap();
    let choosers: Vec<_> = (0..2)
        .map(|choice| {
            let mut engine = Scripted::new(script("</think>a<end>"));
            run_prepared(
                &format,
                &mut engine,
                &prepared,
                choice,
                &AtomicBool::new(false),
                &mut |_| {},
            )
            .unwrap()
            .chooser
        })
        .collect();
    let seed = |mode: &Mode| match mode {
        Mode::Sampled(sampling) => sampling.seed,
        Mode::Greedy => panic!("a sampled request chose greedily"),
    };
    assert_eq!(seed(&choosers[0].mode), seed(&choosers[1].mode));
    assert_eq!((choosers[0].choice, choosers[1].choice), (0, 1));
}

#[test]
fn an_empty_allowed_set_permits_no_call_and_requires_none() {
    let empty = |required| ToolChoice::Allowed {
        names: vec![],
        required,
    };
    let (events, _, engine) = ask(
        &asking(tools(), empty(false)),
        "</think><call>find q=1</call><end>",
    );
    assert!(
        engine
            .limits
            .iter()
            .all(|limit| *limit == Limit::Banned(vec![CALL]))
    );
    assert!(!events.iter().any(|event| matches!(event, Event::Call(_))));
    let format = Made::new();
    let required = asking(tools(), empty(true));
    assert!(run(&format, &mut Scripted::new(vec![END]), &required, |_| {}).is_err());
}

/// Sets a stop flag at its first pick of visible text, and records the events after it.
struct StopsAtText<'a> {
    stop: &'a AtomicBool,
    after: Vec<Event>,
}

impl Listen for StopsAtText<'_> {
    fn event(&mut self, event: Event) {
        if self.stop.load(Ordering::Relaxed) {
            self.after.push(event);
        }
    }

    fn text(&mut self, _: &Pick) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

#[test]
fn a_run_stopped_at_its_last_pick_is_cancelled_and_releases_nothing_held() {
    // `</think>`, then `a`, the limit's last pick, held as the start of a stop string: the flag set there cancels the run before
    // its end releases `a`.
    let request = Request {
        max_tokens: Some(2),
        stop: vec!["ab".to_owned()],
        ..asking(vec![], ToolChoice::Auto)
    };
    let format = Made::new();
    let prepared = prepare(&format, &request).unwrap();
    let mut engine = Scripted::new(script("</think>a b<end>"));
    let stop = AtomicBool::new(false);
    let mut listen = StopsAtText {
        stop: &stop,
        after: Vec::new(),
    };
    let report = run_prepared(&format, &mut engine, &prepared, 0, &stop, &mut listen).unwrap();
    assert_eq!(report.finish, Finish::Cancelled);
    assert_eq!(listen.after, Vec::<Event>::new());
}

#[test]
fn a_raw_prompt_is_read_as_it_is_with_no_mark_and_its_seed_resolved() {
    let format = Made::new();
    let request = Request {
        mark_prefix: true,
        ..Request::default()
    };
    let prepared = prepare_raw(&format, &Raw::Text("a<think>".into()), &request).unwrap();
    assert_eq!(prepared.encoded().ids, script("a<think>"));
    assert_eq!(prepared.encoded().prefix, 2);
    assert!(!prepared.request().mark_prefix);
    assert!(prepared.request().choosing.seed.is_some());
    let check = |ids| prepare_raw(&format, &Raw::Ids(ids), &request).err();
    assert_matches!(
        check(Vec::new()),
        Some(Error::Request(RequestError::EmptyPrompt))
    );
    assert_matches!(
        check(vec![u32::from(b'a'), 9999]),
        Some(Error::Request(RequestError::Token(9999)))
    );
}

/// What a run tells, in order.
#[derive(Default)]
struct Told(Vec<String>);

impl Listen for Told {
    fn event(&mut self, event: Event) {
        self.0.push(format!("{event:?}"));
    }

    fn read(&mut self, report: &rheon_chat::Report) {
        self.0.push(format!("read {}", report.reused));
    }

    fn picked(&mut self) {
        self.0.push("picked".into());
    }
}

#[test]
fn a_listener_hears_the_read_then_each_id_before_what_it_releases() {
    let format = Made::new();
    let prepared = prepare(&format, &asking(vec![], ToolChoice::Auto)).unwrap();
    let told = |mut engine: Scripted| {
        let mut told = Told::default();
        let stop = AtomicBool::new(false);
        run_prepared(&format, &mut engine, &prepared, 0, &stop, &mut told).unwrap();
        told.0
    };
    let engine = || Scripted::new(script("</think>a<end>")).reporting(2, 0);
    assert_eq!(
        told(engine()),
        ["read 2", "picked", "picked", "Content(\"a\")", "picked"]
    );
    // A read stopped is told, and nothing after it.
    assert_eq!(told(engine().stopping_after(0)), ["read 0"]);
}
