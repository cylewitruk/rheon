# rheon-chat

Chat formats and the conversation runner: a conversation to a model's ids, and its reply back to content, reasoning and tool calls,
streamed. Use it to run conversations on any engine that implements `rheon_sample::TokenEngine`, or to write a family's format.

## Where it fits

- **`Format`** is the contract a family's chat format implements: `encode` a conversation, a `Reader` of one reply, whether it
  `holds` a tool choice and the `limits` each pick has under it, the checkpoint's `defaults` and its tokenizer. Each family's crate
  has one in its `chat` module: GLM-5.3-Flash and Qwen3.5 render their checkpoints' templates, Qwen4 ports its authors' encoder.
- **Shared pieces** a format uses or not: `Templated` (a checkpoint's Jinja template, rendered as transformers does, and its
  tokenizer), `Tagged` (a reader of parts bounded by token ids), `FunctionBlocks` (the grammar of calls written as `<function=NAME>`
  and `<parameter=KEY>` blocks, with settings for white space, names and repeated keys), `Typing` (an argument's text as a value:
  `BySchema` as transformers coerces it, `JsonOrText`), `HeaderLimits` (tool choice for calls that open with a header) and `json`
  (JSON and `str()` as Python writes them).
- **The runner** (`prepare`, `run`, `run_prepared`, and `prepare_raw`, `complete` for a prompt without a template) encodes a
  request, refuses what can't be served before anything runs, drives a `TokenEngine`, stops a reply and reports.

It depends on `rheon-core`, `rheon-sample` and `rheon-tokens`, and knows no family or builder. The family crates, the facade and
`rheon-serve` depend on it. [Text and serving](../../docs/design/text-and-serving.md#what-a-family-brings) owns the subject: the
contract, reading a reply, the runner and tool choice.

## How it is used

A run on the made-up format and a scripted engine of the `testing` feature, as `tests/run.rs` does it:

```rust,ignore
use serde_json::json;
use rheon_chat::testing::{Made, Scripted, script};
use rheon_chat::{Conversation, Reply, Request, run};

let request = Request {
    conversation: Conversation::from_openai(&[json!({"role": "user", "content": "hi"})], &[])?,
    max_tokens: Some(64),
    ..Request::default()
};
let format = Made::new();
let mut engine = Scripted::new(script("why</think>Hello.<end>"));
let mut events = Vec::new();
let report = run(&format, &mut engine, &request, |event| events.push(event))?;
let reply = Reply::from_events(events); // reasoning "why", content "Hello."
```

The rest is in [the crate's documentation](src/lib.rs).

## State

Built: conversations from OpenAI's messages and tools, templates in `minijinja` set up as transformers' environment, the tagged
reader with calls validated against their schemas, every tool choice, stop strings, reuse of saved points, stopping when asked, and
raw completions of text or ids.

Tested on the CPU, in CI: the runner, its stopping order and each tool choice on a made-up format and a scripted engine; the tagged
reader, `FunctionBlocks` under Qwen3.5's and Qwen4's settings, and the typing rules on a made-up tokenizer; and the contracts held against two formats unlike the first families' (calls as plain JSON text,
and a call's name in a header closed by the end token, in `tests/unlike.rs`). `tests/fixtures/conversations.json` is the set of
conversations that each family's crate encodes against its reference. Nothing is measured here; conversations on
real checkpoints are [recorded](../../docs/benchmarks/text/three-turns.md). Not checked yet: each family's call headers and its tool
choices through its own format ([remaining work](../../docs/roadmap.md#remaining-work-by-area)).

## To know

- The `testing` feature adds `testing`: a made-up format (`Made`, with its call grammar `Simple`), a scripted engine (`Scripted`)
  and their tokenizer, for tests of what runs conversations without a model; and for every family's chat tests, the conversations
  they run, a family's `Fixture` of its reference's encodings checked case by case, and a reply read whole (`read_whole`).
- A reply's structure is found by token ids, never by spelling: a tag the model spells in ordinary tokens is content.
- Validation reports and changes nothing: a call's problems are listed with it (a `Call`'s `problems`), and markup that can't be
  read is `Malformed`. A call cut short is never a call.
- A template is rendered and tokenized with control tokens allowed and nothing added, as the authors' code does.
