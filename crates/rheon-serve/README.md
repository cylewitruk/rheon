# rheon-serve

An OpenAI-compatible HTTP server over one engine: Chat Completions, Responses and text completions, whole and streamed, with the
model list and health. Use it to let OpenAI's clients and agent harnesses talk to a rheon engine; `rheon serve` is this crate behind
a socket.

## Where it fits

`router(config, format, make)` returns `Result<Router, SealError>`. If the server cannot obtain a missing
sealing key, it returns before starting the engine thread. On success, `make` builds a
`rheon_sample::TokenEngine` on that thread and `format` supplies its `rheon_chat::Format`. What the model sees and says is `rheon-chat`'s runner's; the
server reads requests, refuses what it can't serve, queues, reshapes, counts and sends. It knows no family, backend or builder:
`rheon-cli` joins it to an engine the builder made. [Text and serving](../../docs/design/text-and-serving.md#the-server) owns the
subject: endpoints, promises, refusals, the engine thread and the log lines.

| Endpoint | Serves |
| ---- | ---- |
| `POST /v1/chat/completions` | Whole and streamed, tool calls and every tool choice, log probabilities |
| `POST /v1/responses` | Whole and streamed, `previous_response_id` from responses held in memory, sealed reasoning |
| `POST /v1/completions` | A raw prompt, text or ids, plain text out |
| `GET /v1/models`, `GET /health` | The one model; `starting`, `ready`, `faulted` or `stopped`, and how many requests wait |

## How it is used

As `tests/client.rs` serves the made-up format and a scripted engine of `rheon-chat`'s `testing` feature on a local port:

```rust,ignore
use rheon_chat::testing::{Made, Scripted, script};
use rheon_serve::{Config, router};
use tokio::net::TcpListener;

let script = script(text);
let server = router(Config::new("made"), Made::new(), move || Ok(Scripted::new(script)))?;
let listener = TcpListener::bind("127.0.0.1:0").await?;
axum::serve(listener, server).await?;
```

`Config` sets the model's id and aliases, its context, the queue's bound, a request's send budget, how many responses are held, the
sealing key, and where telemetry and traces go. The rest is in [the crate's documentation](src/lib.rs).

## State

Built: the endpoints above, cancellation when a client leaves, back-pressure from a bounded buffer, the queue, refusals by name,
one telemetry line a request, and traces for replay.

Tested on the CPU, in CI, on a made-up format and a scripted engine: exact bytes of replies, chunks and events, and a client of
OpenAI's API (`async-openai`) over a socket. The requests that pinned agent harnesses sent are replayed from
[`tests/harnesses`](tests/harnesses). On real checkpoints, Codex CLI over Responses and Pi and mini-swe-agent over Chat Completions
completed tool turns on Qwen4 and GLM-5.3-Flash, on one Apple silicon host and on two
([recorded](../../docs/benchmarks/serving/agent-harnesses.md)); their pinned configurations are in [harnesses](docs/harnesses.md).
Its speed under load is not measured, and concurrent conversations are
[open](https://github.com/cylewitruk/rheon/issues/359).

## To know

- Every refusal is a status before any byte of a reply: what would change the reply and isn't served (constrained decoding,
  `logit_bias`, non-function tools and the rest of each API module's `REFUSED`) is refused by name.
- One request runs at a time, in the order they were queued. An engine that loses its link for good stops: that request, those
  waiting and later ones get 500, and health says `stopped`.
- It serves plain HTTP and checks no token. Without a sealing key, each process makes one, so reasoning sealed before a
  restart doesn't open.
- Traces (`Config::traces`) hold request bodies and reasoning in plain text, and the ids of every reply. `Lines` sends them to
  standard error or a channel; `rheon serve --traces FILE` makes their file new, readable by its owner alone.
