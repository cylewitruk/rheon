# An OpenAI-compatible server

Agent harnesses talk to models over HTTP. Most reach a local engine through OpenAI's Chat Completions API, directly or through
LiteLLM (mini-swe-agent, τ²-bench, Pi's `openai-completions` providers); current Codex CLI speaks only OpenAI's Responses API; Claude
Code speaks Anthropic's Messages API. This plan adds `rheon-serve`, an HTTP server for rheon's ready-made engines, on one host or on a
routing rank with its serving ranks, serving the OpenAI side of what local servers offer: Chat Completions, Responses and Models, with
every function-tool choice, then legacy text completions. Messages comes after this plan. It builds on [text in, text out](29-text.md), and
[agent benchmarks](31-agent-benchmarks.md) use it. Which harness works over which route is stated only once it is tested.

## What is right

- **The wire format** is OpenAI's published API reference for Chat Completions, Responses, Models and completions: fields, types,
  objects, the streamed chunks, error bodies. Where the reference is silent, the official client libraries' parsing decides, and the
  plan says so.
- **What the model sees and says** is plan 29's: the authors' encoding of the request's conversation, the reply as its parser reads it.
  The server reshapes, counts and streams; it adds nothing to the conversation.
- **What rheon adds** (`reasoning_content`, `top_k`, `min_p`, `chat_template_kwargs`, log probabilities before penalties) is marked as
  rheon's or as a common local extension.

## Who does what

| | Does |
| ---- | ---- |
| Plan 29's runner (`rheon-chat`) | Encoding, choosing, stopping (including ending at the first closed call when asked), reading the reply, token counts per field, reuse counts, log probabilities |
| `rheon-serve` | HTTP, validation, the queue and the engine thread, wire ids and timestamps, request and reply mapping, streaming, errors, logs |
| `rheon-cli` | The program, `rheon serve` |

`rheon-cli` depends on `rheon` (the ready-made engines) and `rheon-serve`; `rheon-serve` depends on `rheon-chat` and `rheon-sample`;
the facade doesn't re-export it.

## Endpoints

| Endpoint | First | Later |
| ---- | ---- | ---- |
| `POST /v1/chat/completions` | Whole and streamed | |
| `POST /v1/responses` | Whole and streamed ([below](#responses)) | |
| `GET /v1/models` | `{"object": "list", "data": [{"id", "object": "model", "created", "owned_by"}]}`, the one served model | |
| `GET /health` | Ready once the engine is, and on two hosts once the serving ranks have answered; with how many requests wait | |
| `POST /v1/completions` | A raw prompt in, text out, whole and streamed ([below](#text-completions)) | |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | | After this plan ([below](#anthropic-messages-after-this-plan)) |

## Chat Completions

### Requests

Before anything is sent, in this order: the fields are validated, the conversation is encoded once, its length checked against the
context, and the request admitted to the queue; the encoded request is what waits. So every refusal, an overlong prompt, a template
error and a full queue included, is an HTTP status before any SSE byte. The same holds for every endpoint.

| Field | Handling |
| ---- | ---- |
| `model` | The served model's id, or an alias the program is given; anything else is `model_not_found` |
| `messages` | To plan 29's conversation. `system`, `developer` (mapped as each family's encoding maps it), `user`, `assistant` (content may be null when it has `tool_calls`, or reasoning, rheon's; `reasoning_content` or `reasoning`; each call with `id`, `type: "function"`, `function.name` and `function.arguments` as a string), `tool` (with `tool_call_id`). Call and result ids are kept. Content is a string or text parts; other parts are refused. A participant's `name` and an assistant's `refusal` reach no encoding, so they are refused by name |
| `tools` | Function tools to the encoding. `strict: true` is refused (it promises schema-valid arguments, which needs constrained decoding) |
| `tool_choice` | `auto`, `none`, `required`, a named function, and allowed tools (`{"type": "allowed_tools", "allowed_tools": {"mode", "tools"}}`), as plan 29's [tool choice](29-text.md#tool-choice); a name not among the offered tools is refused, as is any choice but `none` with no tools offered, and a choice the family can't hold (plan 29), naming the field. Absent means `auto` with tools offered and `none` without, as the reference says; with no tools offered nothing is banned, and call markup the model writes anyway stays in `content` as text, never a `tool_calls` entry |
| `parallel_tool_calls` | `true`, or absent, as the models do it; `false` ends the reply at its first closed, well-formed call to a permitted name, when tools are offered, and is refused for a family that can't hold it (plan 29) (with none, call markup is text and nothing ends there) |
| `temperature`, `top_p`, `seed`, `presence_penalty`, `frequency_penalty` | To plan 29's chooser, resolved there against the checkpoint's defaults |
| `top_k`, `min_p`, `chat_template_kwargs` | Common local extensions, accepted |
| `reasoning_effort` | The encoding's reasoning setting, mapped per family; refused by name by a family whose encoding has none |
| `max_completion_tokens` | The reply's limit, reasoning included. `max_tokens`, deprecated, is the same limit; both with different values is refused. A limit beyond what the context has left ends the reply at the context's end, as `length`; a prompt longer than the context is refused |
| `stop` | Up to four strings |
| `n` | Choices drawn one after another from the same prompt (plan 29) |
| `stream`, `stream_options.include_usage` | Streaming, and a final usage chunk. `include_obfuscation` is accepted and has no effect: nothing is padded |
| `logprobs`, `top_logprobs` | `top_logprobs` from 0 to 20, only with `logprobs: true` |
| `response_format` | `{"type": "text"}`; the JSON modes need constrained decoding and are refused |
| `store` | `false` or absent; `true` promises stored completions and is refused |
| `user`, `metadata`, `service_tier` | Accepted and ignored: they don't change the reply. The reply gives no `service_tier`, as rheon has no tiers |
| `logit_bias` (non-empty), `modalities` other than text, `audio`, `prediction`, `web_search_options`, `verbosity`, `functions`, `function_call`, `moderation`, custom tools | Published fields that change the reply: refused by name until supported |
| Unknown fields | Ignored, their names logged, as harnesses send extensions for other servers |

### Replies

**Ids and times.** Each request gets a unique completion id (`chatcmpl-…`) and a Unix-seconds `created` before anything is sent, the
same in every chunk; each tool call gets its own id, unique in the reply. Repeatability is checked on the content of seeded replies, not
on ids, timestamps or cached counts.

**Whole:** `object: "chat.completion"`, `id`, `created`, `model`; `choices[]` with `index`, `message` (`role: "assistant"`, `content`,
`reasoning_content`, `tool_calls` with `id`, `type: "function"`, `function.name` and `function.arguments` as a JSON string),
`logprobs`, and `finish_reason`; `usage`.

**Streamed** (`text/event-stream`), `object: "chat.completion.chunk"`, per choice in turn:

1. A chunk with `delta.role: "assistant"`.
2. `delta.content` and `delta.reasoning_content` as the runner releases them, with `finish_reason: null`.
3. Each tool call as `delta.tool_calls[]` entries carrying the call's own `index`: the first with `id`, `type: "function"` and
   `function.name`, then `function.arguments` fragments that join to one JSON string (a closed call may send them in one fragment).
4. With log probabilities, `choices[].logprobs` beside `delta`.
5. A chunk with an empty `delta` and the choice's `finish_reason`.

One accumulator per choice turns the runner's events into deltas, and the whole reply is what it accumulates, so the two can't
differ: text as released, an unreadable call's raw text as `delta.content` in place, a closed call as one `tool_calls` entry with its
index in the choice; an unfinished call's text is held and sent last, before the finish chunk, as the whole reply appends it; a
choice whose content, reasoning and calls are all absent sends `delta.content: ""` there, as the whole message has `""`. Markers
with no Chat field (phase, reasoning cut) send nothing. Call indices and log probabilities start again with each choice.

Then, with `include_usage`, one chunk with `choices: []` and the request's `usage` (every earlier chunk has `usage: null`); then
`data: [DONE]`. While a request waits in the queue or its prompt is read, the stream sends SSE comment lines now and then, so clients
and proxies keep the connection.

**Finish reasons** follow the runner's actual stopping cause: `length` only when the limit or the context ends the reply; `stop` when
a stop string matches, or an end token ends a reply with no closed call (or cuts a call short); `tool_calls` when an end token, or the
first-call stop, ends a reply that has a closed call (the usual tool turn: call, then end token). Only closed calls go in
`tool_calls[]`; an unfinished call's raw text is appended to `content`, whatever ended the reply, so a harness never executes a
fragment.

**Usage:** `prompt_tokens` once for the request whatever `n` is; `completion_tokens` summed over choices, every generated id counted;
`prompt_tokens_details.cached_tokens` is what the first choice's read reused (`Read.reused`); `completion_tokens_details.reasoning_tokens`
is the generated ids the reader assigned to reasoning, wherever they are in the reply, a generated closing delimiter included and the
prefilled prefix not (0 with reasoning off).

**Log probabilities:** `logprobs.content[]` (with `refusal: null`), one entry per generated id the reader settled as visible text, in
order, each with `token` (the id's bytes as text, invalid UTF-8 replaced), `bytes`, `logprob` and `top_logprobs` alternatives; `bytes`
makes a character split across tokens exact. A reader settles each id it is given as reasoning, visible text or markup once it knows
(`Reader::settle`): at once in a tagged family, at the reply's end in one whose call opener is ordinary text. A call's ids are markup,
read or not, though an unreadable or unfinished call's text is shown. Each pushed id settles once, oldest first, and what `end`
settles is taken before the events it releases; the end token isn't pushed (the reader learns it as the end's cause) and has no
entry. Entries follow what the reader settled, not the returned bytes: an id of visible text keeps its entry when a stop string or a
trimmed edge hides its text (two ids spelling a stop string at the start give `content: ""` and two entries), and an id whose text a
release carries past a matched stop string keeps its too. Carrying ids through trimming and stop holding in every family, for
entries that match the bytes exactly, is left out. They are rheon's: the model's distribution before
penalties and temperature. Negative infinity is sent as `-9999.0`, as other local servers do, so every value is finite JSON; a pick
with no log probabilities (a forced pick on a row with a NaN) has `logprob: -9999.0` and no alternatives. OpenAI also uses `-9999.0`
for a pick outside the top 20; rheon's chosen value is always the pick's own. Streamed, entries go with the next chunk of their choice
that carries `delta.content`, and those left with its finish chunk, so a choice's entries, joined, are the whole reply's. An id's bytes
are the format's (`Format::bytes`).

## Responses

The same runner behind OpenAI's Responses API: a conversation is a list of items, a reply is a list of output items, and streaming is
named events. Where rheon serves a subset, the plan says so.

### Requests

| Field | Handling |
| ---- | ---- |
| `model` | As in Chat Completions |
| `instructions` | A system message before the input |
| `input` | A string is one user message. Items: `message` (roles `system`, `developer`, `user`, `assistant`; content a string or `input_text` and `output_text` parts, others refused), `reasoning`, `function_call` (`call_id`, `name`, `arguments`) and `function_call_output` (`call_id`, `output` as a string or text parts); into turns as [below](#from-items-to-turns). `item_reference` and other item types are refused |
| `previous_response_id` | The held response's whole item history (its input, resolved through its own previous responses, then its output), then this input. Earlier `instructions` aren't carried, as the reference says; system and developer items are. Responses are held in memory when `store` is true or absent (the reference's default); how many is a setting, which can be turned off. One not held is refused, naming the field. What is held is the resolved history as items, the output items exactly as sent (sealed reasoning included), so a chain reads back the same whatever was dropped since; the oldest held response is dropped first. A response is held once it ends `completed` or `incomplete`, not `failed` or cancelled, and before its terminal event or whole response is sent, so a client can go on from it at once |
| `store` | Accepted; `false` means not held. This continuation store is rheon's subset: retrieving and deleting responses aren't served |
| `tools` | Function tools (`type: "function"`, `name`, `description`, `parameters`). `strict: true` is refused; `false` is accepted; an absent `strict` is read as `false` and echoed so, rheon's subset, as it has no constrained decoding. Other tool types (hosted, custom, namespaces, tool search, MCP, shell) are refused by type |
| `tool_choice`, `parallel_tool_calls` | As in Chat Completions, in the Responses spellings: every function-tool choice. Hosted and custom tool choices are refused |
| `temperature`, `top_p`, `top_k`, `min_p` | To plan 29's chooser; the seed is chosen by the server and logged. There is no `n`: one choice |
| `reasoning.effort` | The encoding's reasoning setting, mapped per family |
| `reasoning.summary` | Absent, or `auto`, which gives no summary, as rheon has no summarizer (`summary: []`, the reasoning itself in `content`). `concise` and `detailed` are refused by name |
| `max_output_tokens` | The reply's limit, reasoning included |
| `include` | `reasoning.encrypted_content` ([below](#reasoning-items)) and `message.output_text.logprobs` (with `top_logprobs`, 0 to 20); others refused |
| `text` | `format` of type `text`; JSON formats and `verbosity` are refused |
| `truncation` | `disabled` or absent; `auto` changes what the model sees and is refused |
| `stream`, `stream_options.include_obfuscation` | Streaming; obfuscation accepted with no effect |
| `metadata`, `user`, `safety_identifier`, `prompt_cache_key`, `prompt_cache_retention`, `service_tier`, `max_tool_calls` | Accepted and ignored: they don't change the reply (`max_tool_calls` counts hosted tools, which aren't offered) |
| `background`, `conversation`, `prompt`, `context_management` | Refused by name |
| Unknown fields | Ignored, their names logged |

### From items to turns

Items keep their order. System, developer and user message items are those messages. A run of assistant-side items (`reasoning`,
assistant `message`, `function_call`) with no other item between is one assistant turn, its parts in the items' order (plan 29). A
family whose encoding takes parts by kind joins them, as plan 29 joins a reply's content regions, and then the same reply sent back
through Chat Completions encodes to the same ids; a family whose encoding keeps order (gpt-oss's preamble before a call) gets it, which
Chat Completions, sending parts by kind, can't give. `function_call_output` items are tool results, in the order given, each linked by `call_id` to a call earlier in the history;
one with no such call is refused.

### Reasoning items

A reply's reasoning is a `reasoning` item (`rs_…`) with `summary: []` and `content` of `reasoning_text` parts, rheon's local form, as
other local servers give it. With `reasoning.encrypted_content` included, the item also carries `encrypted_content`: the reasoning
sealed with XChaCha20-Poly1305 under the server's key, with the served model's id as associated data and a fresh random 24-byte
nonce per seal, carried in the envelope: `encrypted_content` is the standard base64 of the nonce then the sealed text (the reasoning's UTF-8 with
its tag). Each item is sealed once, and the same bytes are used in the completed item, the terminal response and the store. Nonces
are always random, whatever makes ids: fixtures check what sealed reasoning opens to, not its bytes. `Debug` doesn't show the key. The key is a setting; without
one, each process makes its own, so items from before a restart don't open. A `reasoning` item coming back is read from
`encrypted_content` when it has one (one that doesn't open is refused, naming the item), otherwise from `content`; a `summary` alone
carries no reasoning.

### Replies

**Whole:** `object: "response"`, `id` (`resp_…`), `created_at`, `model`, `status`, `incomplete_details`, `error`, `output`, `usage`,
and the request's settings echoed as the reference lists them, resolved values included, with the reference's values for what the
request left out: `background: false`, `instructions`, `max_output_tokens`, `max_tool_calls`, `previous_response_id`, `user`,
`safety_identifier` and `prompt_cache_key` as given or null; `metadata` as given or `{}`; `parallel_tool_calls` (`true`), `store`
(`true`), `tool_choice` (`"auto"`), `tools` (`[]`, each with `strict: false`), `top_logprobs` (`0`), `reasoning` (`{effort,
summary}`, each as given or null), `text` (`{format: {type: "text"}}`), `truncation` (`"disabled"`); `temperature` and `top_p` as
given, else the checkpoint's defaults (greedy, where it chooses so, is temperature 0); `completed_at` once completed. `response.created` and
`response.in_progress` carry it with `status: "in_progress"`, `output: []` and `usage: null`. Ids are
minted as in Chat Completions: `resp_`, `rs_`, `msg_`, `fc_`, and a call's `call_id` is its own id where the family writes one, else
minted. Output items, in the reply's order, one per run of the runner's events: a run of
reasoning is one reasoning item (two reasoning regions with nothing between them read as one), a run of visible text of one phase is
one message item (visible text, reasoning, visible text is three items), and each closed call is its own item:

- **`reasoning`**, as above.
- **`message`** (`msg_…`, `role: "assistant"`): `content` of one `output_text` part (`text`, `annotations: []`, `logprobs`: `[]`
  unless included, then entries as in Chat Completions: `token`, `bytes`, `logprob`, `top_logprobs` of `token`, `bytes`, `logprob`), and `phase` (`commentary` or `final_answer`) when the family's reader gives one; a message
  item's `phase` in `input` is kept, in the store and in traces too. Content before and after a tool call, or of another phase, is
  another message item, in order; an unreadable call's raw text is text of the message it falls in.
- **`function_call`** (`fc_…`): `call_id`, `name`, `arguments` as a JSON string, `status: "completed"`. Only closed calls; an unfinished
  call's raw text goes in a message item at the end.

**Log probabilities** belong to the message whose text comes after them: entries wait for the next text delta of a message, and
those still waiting when a message closes (a trimmed edge before a call) join its part and its `.done`; entries no message follows
are left out, as Responses has no place for them. Each delta event carries its own entries and the `.done` event all of the
part's, those held at its edge included, without `bytes` (`token`, `logprob`, `top_logprobs` of `token` and `logprob`);
`logprobs: []` unless included.

**Status:** `completed` when an end token or the first-call stop ends the reply; `incomplete` with `incomplete_details.reason:
"max_output_tokens"` when the limit or the context does, unfinished items marked `incomplete` (the item being written when the
reply was cut, and the message holding an unfinished call's text); `failed` with `error` when the engine
fails, or a stream's send budget runs out: the response as far as it was sent, open items `incomplete`, `usage: null`, and `error:
{code: "server_error", message}` (the telemetry line says `send_budget`; a whole response refused for it before it is sent is the 503
above). **Usage:** `input_tokens`, `input_tokens_details.cached_tokens`, `output_tokens`, `output_tokens_details.reasoning_tokens` and
`total_tokens`, counted as in Chat Completions.

**Streamed:** SSE events, each with an `event:` line naming its `type` and a `sequence_number` rising by one, no `[DONE]`:

1. `response.created`, then `response.in_progress`.
2. Per output item, `response.output_item.added`, then:
   - reasoning: `response.content_part.added` (a `reasoning_text` part), `response.reasoning_text.delta` events,
     `response.reasoning_text.done`, `response.content_part.done`;
   - a message: `response.content_part.added` (an `output_text` part), `response.output_text.delta` events,
     `response.output_text.done`, `response.content_part.done`;
   - a call, released when it closes: the item added with `arguments: ""`, then `response.function_call_arguments.delta` and `.done`;

   then `response.output_item.done`. Each carries its `output_index`, and `item_id` and `content_index` where the reference has them.
3. `response.completed`, `response.incomplete` or, on a failure after the stream started (an engine failure or a spent send
   budget), `response.failed`, each with the whole response (`failed` with its `error`); then the stream ends.

One accumulator turns the runner's events into these items and events, and the whole response is what it accumulates, as in Chat
Completions. The engine thread, its queue, buffer, send budget and stop flag are the same for both APIs: only the request's reading
and the reply's shaping differ.

## Text completions

`POST /v1/completions` reads a `prompt` as it is, with no template, so evaluation tools that render their own prompts can use rheon.
One prompt per request, a string or a list of ids (rheon's subset; a list of prompts is refused), and required: rheon has no default
document start. Text is read through the tokenizer with control tokens' spellings as those tokens and nothing added; an empty prompt
and an id not in the tokenizer's vocabulary are refused, as is a prompt longer than the context, each naming `prompt`. The reply is plain text: each id's bytes, control tokens included, the
end token not; nothing is reasoning or a call. `max_tokens` (16 when absent, as the reference says), `temperature`, `top_p`, `seed`,
the penalties, `top_k` and `min_p`, `stop`, `n`, `stream` and `stream_options` map as in Chat Completions, and `logit_bias` is refused
as there; `logprobs` is an integer from 0 to 5, in the legacy shape: `tokens`, `token_logprobs`, `top_logprobs` (each id's
alternatives by text, the likelier kept where two spell the same) and `text_offset`, where each id's bytes start in the text of the
ids before it, in characters, decoded as the reply is (an invalid byte, or a character the next id cuts short, is one replaced
character; an id that starts inside a character starts where the character does); an id whose bytes aren't text alone is spelled `bytes:` and each byte as `\xNN`. The reference
leaves the offset's unit unspecified; the pinned client reads unsigned 32-bit integers. Replies are `object: "text_completion"` with `choices[]` of
`text`, `index`, `logprobs` and `finish_reason` (`stop` or `length`), streamed as chunks of the same object, then usage when asked and
`[DONE]`; usage is Chat Completions'. `echo: false` and `best_of` equal to `n` (at most 20) are accepted; `echo: true`, `best_of` above `n` and
`suffix` are refused by name.

## Errors

Before a response starts: OpenAI's body, `{"error": {"message", "type", "param", "code"}}`, with 400 for a refused or malformed field,
404 for an unknown model, 503 when the server can't take the request (retryable), 500 when the engine fails. After a stream has
started, a Chat Completions or completions failure is sent as a `data:` event with that error body, and the stream ends without a
finish reason or `[DONE]`, so the client raises instead of reporting a finished reply; a Responses failure is `response.failed`.

## Running the engine

The engine is synchronous and owned by one thread; the HTTP side is asynchronous (`tokio`, `axum`), which is control plane.

- **One request at a time,** in order of arrival. A request whose client left while it waited is skipped. Long prompts and several
  choices make others wait; that wait is logged, and several conversations in one step are [helpers](09-helpers.md)' work.
- **Cancellation** is checked between prompt chunks as well as between decoded tokens: `read` takes a flag and stops after the chunk in
  flight, which commits as every step does, so the engine stays whole and a later request reuses what was read. Each admitted request
  has a stop flag, set when its connection goes (its response or stream is dropped) or its send budget runs out. The runner checks it
  before each decoded id and gives it to the engine's read (`TokenEngine::read_with`, which also carries the saved point's mark, in
  place of `read_marked`). The engine checks it before each chunk of the prompt's own ids, the first included, on both sides of the
  mark, and saves the mark's point only if it was reached. A read that stops returns marked stopped, with the ids it took from a saved
  point and the ids it read; nothing is decoded after it. The conversation is then where the read went (a saved point, with what it holds) and
  the chunks committed after it; a later read goes on from it as `fits` allows, as from any point. A read again to choose a held pick anew isn't stopped. If the last chunk completes, the read is
  whole, and the runner stops before its first decode. An engine whose read can't be cut reads whole. A stopped run ends as cancelled:
  what it gave stays given, what the reader held isn't released, the request's other choices don't run, and its telemetry line says so.
- **Back-pressure.** A reply's chunks go through a bounded buffer to its connection. With one engine thread, a reader that falls behind
  stalls everyone behind it: the engine waits for room. What bounds that is a budget of time spent blocked on one request's buffer,
  cumulative over its choices (not reset by each send), after which the request is cancelled; the queue's length is bounded too, with
  requests beyond it answered 503. Both are settings, each of which can be turned off (no budget, no bound), so one slow or stuck client
  can't hold the engine unless that is what's configured; their defaults are chosen when measured, and until then both are off. A send
  that finds the buffer full waits, without polling, for room, the connection's end or what is left of the budget, whichever comes
  first; only that wait is charged. The request's outcome (its reports, an engine failure, or cancelled) goes on a channel of its own,
  so reporting it never needs room in the buffer. Whole replies go through the same buffer to their handler, which reads it as it fills
  and answers once it has read every chunk and the outcome has come, so a chunk still buffered is never lost: an engine failure is a
  500 body, a spent budget a 503 body (`code: "send_budget"`); streamed, either is the error event above, with no `[DONE]` after it. A
  request cancelled because its connection went sends nothing more. The buffer's size, in
  chunks, is a setting too. A stream carries the request's stop flag and telemetry line with it, so both outlive the handler.
- **Prefix reuse across turns.** The engine goes on from the longest compatible saved state, which may lie before where two
  conversations differ, and reports what it reused. Eight points are shared by every conversation the server sees; whether marking a
  point at each reply's end (`mark`) pays is measured apart from plan 29's generation-prefix point.
- **Two hosts.** The server runs on the routing rank. It is ready after the serving ranks have answered the start-up exchange, keeps the
  links across requests, reports a lost peer as an engine failure and as unhealthy, and closes the links on shutdown. A link stopped
  for good (its peer gone, or a wait on it timed out) is an error of its own kind, `Lost`: the transport raises it once one of a
  link's channels has stopped (a landing's reader is told too), and it is kept through the errors that wrap it and through the
  runner. The engine thread then stops: health says `stopped` (503); the request, and those waiting, fail as engine failures (a
  whole reply 500, a stream already answered 200 its error event or `response.failed`), and requests arriving are refused with 500,
  as for an engine that stopped. A failure the peer reports for one request leaves the engine serving.

## Configuration and logs

The program, `rheon serve`, takes the model folder, the family, the role and host settings as `rheon run` does (layered TOML,
`--set`), the served model id and aliases, and the address (local by default). No authentication: a bearer token is accepted and not
checked, as harnesses send one. The request body limit (`axum`'s default is 2 MB, which long agent conversations pass) is a setting
too, and can be turned off. So is how many Responses are held for `previous_response_id`, 256 until measured, or none; and the key that seals
reasoning, else one made per process.

- **Telemetry, always:** one JSON line per request, however it ends; a field it never got to is null or absent. No prompts, tool
  arguments, other headers or raw parser output. Times ending in `_s` are in seconds, since the request arrived unless said otherwise:
  - Of the request: `endpoint`, `id`, `label` (the request's `x-rheon-label` header, whatever the harness puts there; null without
    one), `stream`, `unknown` (ignored field names), `status` (its HTTP status, or `cancelled`) and a refusal's or failure's `error`.
  - Its times: `arrived_s` (its head, before its body, since the server started), `received_s` (its body), `encoded_s`, with
    `encoding_s` how long encoding and checking its prompt took, `admitted_s`, `first_delta_s` (the first streamed text, reasoning or
    call), `blocked_s` (how long the engine waited for room in its buffer) and `ended_s`.
  - What it asked, resolved: `prompt` (its tokens), `seed`, and `settings`: `temperature` (0 for greedy), `top_p`, `top_k` and `min_p`
    if sampled, the penalties, and `max_tokens`, the limit with what the context leaves.
  - What the engine did: `reused` and `again`, the prompt tokens the first choice's read took from a saved point and read again; then a
    list each, one entry a choice started: `started_s`, `read_s` (how long its prompt's read took), `run_s` (how long it ran),
    `reply` (its tokens), `finish` (why it ended, or `Failed`; an end token's id is in traces alone), `calls` (`recognized`, the
    closed calls read; `passed`, those of them that pass the runner's checks against the offered tools, which leave out schema keywords
    such as `pattern`; `malformed`, those closed but unreadable) and `ids_us`, the whole microseconds from each generated id to the next, the first
    from the choice's start. So id `k` (from 0) came at `started_s` plus the first `k + 1` gaps, chosen with `prompt + k` tokens before it,
    and the first and last ids' times follow.

  The engine writes what it does into a record the request's connection shares, so a request cancelled or failed midway has what was done
  when its line was written: a choice still running then has a null `run_s` and `finish`.
- **Traces, only when asked for:** full request bodies and the replies' ids, and for Responses requests that name a previous response
  or carry `encrypted_content`, their resolved items with reasoning in plain text, for [plan 31](31-agent-benchmarks.md)'s replay,
  written to a file the run names (`Config::traces`, a channel of lines; the program's `--traces FILE`, created new and readable by its
  owner alone, as it holds prompts and tool output, and written out before the program ends). Each line is JSON with
  the request's `id`, which joins it to its telemetry line; each side writes what it alone knows, when it knows it, so a cancelled
  request's lines are exact without waiting on each other:
  - The request's line, written with its telemetry line, refusals and cancellations included: `endpoint`, `status` (as
    telemetry's), `arrived_s` (seconds since the server started), `body` (as received; one that isn't JSON as text, any bytes that
    aren't UTF-8 replaced, as replay doesn't resend refusals; none for a body refused unread, as one over the limit; a request
    refused before it has an id has none), and for
    those Responses requests `items`: the history the request went on from and its input, as resolved, each reasoning item's text
    in plain `content`, with no `encrypted_content` (earlier instructions aren't in it, as they aren't carried).
  - The engine's line, written once it has run the request (none for one it skipped): `served`, its service order from 0;
    `prompt_sha256`, the rendered prompt's ids, each as 4 little-endian bytes, hashed; `seed`, as resolved; `replies`, each choice
    it ran with its `ids`, `finish` (`Cancelled` for one stopped), and the prompt ids it `reused` and read `again`; `stopped_at`,
    where a read stopped during its prompt: the prompt ids the conversation then held; `failed`, if the engine failed, the failing
    choice's ids not kept (replay is of runs that completed). An engine that panics writes none.

## Anthropic Messages (after this plan)

Not in this plan. Its contract, for the plan that adds it: `POST /v1/messages` and `/v1/messages/count_tokens` per Anthropic's
reference (top-level `system`, content blocks with `tool_use` and `tool_result` linked by id, tools with `input_schema`, `stop_reason`,
usage with `cache_read_input_tokens`, named stream events from `message_start` to `message_stop`), and thinking blocks with their
signatures under a contract of their own. Until then, Claude Code can be tried through LiteLLM's route from Messages to Chat
Completions, tested before it is claimed.

## Tests

- **Raw fixtures:** HTTP requests and the exact replies and SSE bytes, whole and streamed, for every field above, on every endpoint,
  refusals and errors included, so a permissive client can't hide a missing field; ids, time and the sealing key and nonces are
  injected. An overlong rendered prompt and a full queue give their status before any SSE byte. A call then an end token; a call then
  text; a closed call, a partial call and the limit; a partial call cut by an end token: whole and streamed, in both chat APIs; a closed
  call then text matching a stop string, in Chat Completions (Responses has no stop strings); with `parallel_tool_calls: false`, a
  first call closing on the limit's last token (`tool_calls` in Chat Completions, `completed` in Responses). Tools in the history but none offered,
  with and without `parallel_tool_calls: false` and text after the closing tag: unsolicited call markup stays in `content`. Each
  function-tool choice, in both APIs. Responses' completed, incomplete and failed terminal events, each on its own. Completions'
  envelope, text offsets, `echo: false` and a prompt of ids.
- **Responses items:** a history of reasoning, messages, several calls and their outputs, grouped into turns with their parts in order, giving
  the same prompt ids as the same conversation sent to Chat Completions for the families here; a chain of three `previous_response_id`s and a branch from one response, each equal
  to sending the whole history; instructions changed and omitted along a chain; system items carried; parallel results returned out of
  order; a response not held; a result with no call; reasoning returned as `content` and as `encrypted_content`, read back the same,
  and an envelope from another key or model refused. A child continued at once from its parent's terminal event; with one response
  held, a chain that goes on after its parent is dropped; a `store: false` child that reads its parent, offers other tools and returns a
  result for the parent's `call_id`, giving the same prompt ids as its whole history sent explicitly with the same call ids and only
  the child's instructions and tools. Two reasoning regions with nothing between, and text, reasoning, text, each with their items and
  statuses, a limit right after reasoning closes among them; a trimmed edge before a call keeping its entry in the message before, after two text deltas, with every entry on `.done`;
`temperature: 0, top_p: 0.4` echoed as given; a
  minimal request's whole response and its `response.created`, byte for byte; a send budget spent after one text delta, its
  `response.failed` holding exactly what was sent.
- **Clients:** a Rust client, `async-openai`, pinned, in the server's own tests: Chat Completions whole and streamed; Responses whole
  and streamed, the final response checked on `response.completed` and the terminal event itself on the other two; completions; a
  mid-stream error raised. It parses more loosely than the raw fixtures (a stream chunk without `finish_reason` reads the same), so
  the fixtures, not the client, decide the bytes. LiteLLM is met through the pinned harnesses that use it, in step 5.
- **Equivalence:** the streamed events, assembled, equal the whole reply: several tool calls and a truncated call in both chat APIs;
  log probabilities and usage in each API; `n = 2` in Chat Completions and completions. Each against a fixture's own expected ids,
  entries and text per choice (a plain answer, a tool-only turn), not only against the other path, from the same seed and the same
  saved points.
- **Repeatable:** the same seeded request twice gives the same choices and messages, tool-call ids normalized.
- **Queue and cancellation:** a client gone while queued, during a long prompt and while decoding, a slow reader and a trickling one:
  the engine stays ready, the next queued request starts when the blocked-send budget runs out, and its reply equals a fresh engine's. A
  read stopped before its first chunk, between chunks on either side of a mark, and with its last chunk read; then the same prompt and
  a longer one, each equal to a fresh engine's, with saved points and without; a flag set before the read, on a prompt that goes on
  from a saved point holding a pick. A one-chunk buffer with the outcome ready before the reader: every chunk arrives, then the end.
- **Reuse:** conversations A, B, A with eviction, against a fresh seeded run; reused counts recorded.
- **Two hosts:** ready only after the peer; a lost peer; shutdown. An engine failing with `Lost` stops: its request, a queued one
  and a later one answer 500, a queued stream dropped unread is logged as 500, and health 503; another failure leaves health ready. On an in-process link, a peer gone gives `Lost`
  on both channels, and a failure the peer reports doesn't.

## Crates

| Crate | What changes |
| ---- | ---- |
| `rheon-serve` (new) | The server; its program is `rheon serve`, in `rheon-cli` |
| `rheon-sample` | `TokenEngine::read_with`, a read with a mark and a stop flag, in place of `read_marked`; `Read.stopped` |
| `rheon-core` | `Error::Lost`, a link stopped for good, and `Error::is_lost`, through `Upstream` |
| `rheon-transport-jaccl` | A stopped channel's fault is `Lost`, and a landing's reader is told so |
| `rheon-transport-inproc` | A request to a peer gone is `Lost` |
| `rheon-sched-single` | `read` stops between chunks when asked |
| `rheon-tokens` | `Utf8`, the decoder's rule for whole characters, over bytes, releasing text after an invalid byte at once; `Utf8::breaks`; `Tokens::contains`, a hole in the vocabulary not in it, an empty token in it |
| `rheon-chat` | `prepare`, which encodes and checks a request before it waits, and `run_prepared`; `prepare_raw`, of a raw prompt (`Raw`) whose reply a plain reader (`Plain`) reads; `Listen` told of the prompt's read and of each generated id; `Prepared::chooser`, the resolved chooser; `Format::tokens`, the tokenizer, with `bytes` from it; a context refusal of its own; the made-up format and scripted engine of its tests, for the server's too (now `rheon_chat::testing`, behind its `testing` feature); `Reader::settle`, in place of `Reader::reasoning`; `Format::bytes`; a runner that takes a stop flag and a listener (`Listen`: each event, and each pick of visible text once settled), and ends a stopped run as `Finish::Cancelled`; `Error::EngineLost`, an engine failure that is `Lost` |

Outside crates, used where they fit, rheon's own code where they don't:

| Need | Crate |
| ---- | ---- |
| HTTP and streaming | `axum` 0.8, its `Sse` with `KeepAlive` for the comment lines; `tower-http` for request tracing |
| The queue | A bounded `tokio` channel: a full one answers 503; with no bound, an unbounded one |
| Sealing reasoning | `chacha20poly1305`'s XChaCha20-Poly1305 |
| Wire types | rheon's own: requests are read field by field from JSON, so each refusal names its field, an omitted field and a null one stay apart, extensions are kept and unknown names logged; replies are written as the raw fixtures give them. `async-openai`'s type-only features were the first choice, but on the request side each of those needs fails with its types, and its stream choice omits a `null` `finish_reason`: the raw fixtures decide |

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | Chat Completions whole, `/v1/models`, `/health`, validation, errors, the queue, on a made-up model | Raw fixtures; the client reads them |
| 2 | Streaming, usage, log probabilities, cancellation, back-pressure | Equivalence; cancellation at each boundary leaves the engine ready |
| 3 | Tool calls, reasoning and every function-tool choice over several turns | A tool call, its result with the same id, and the next reply, through `async-openai` on a made-up model; `required` and a named function give a call |
| 4 | Responses, whole and streamed, items over several turns, `previous_response_id` | Raw fixtures; the client's Responses types; the same prompt ids as Chat Completions for the same conversation, for the families here |
| 5 | Real checkpoints, one host and two | Pinned harnesses complete tool call, tool result, final reply on GLM-5.3-Flash and Qwen4: mini-swe-agent and Pi over Chat Completions; Codex CLI over Responses, in a pinned configuration whose first request and tool-result follow-up are captured as fixtures first. If no configuration sends function tools only, the tool types it sends are planned apart and Codex isn't claimed |
| 6 | Text completions | Raw fixtures; the client |

## Where it stands

**Step 1 done.** `rheon-serve` serves `POST /v1/chat/completions` whole, `GET /v1/models` and `GET /health`, over one engine thread
and a queue with an optional bound; requests are prepared (encoded and checked, their seed resolved once for every choice) before
they wait. Every field of the request table is read: those that change the reply and aren't served are refused by name, and
malformed history is refused with the path of its field. One telemetry line per request, refusals and cancellations included,
written by a thread of its own to standard error or a channel. A reply of nothing is empty text, so it goes back as history. Tests on
the made-up format: a whole reply byte for byte, a tool turn, a call cut by the limit, two choices, an empty reply sent back, unknown
and ignored fields, refusals with their `param` and `code` (none reaches the engine), an overlong prompt, a body over its limit, a
full queue, a client gone while queued (skipped, and its line written once), an engine that fails to start with a request waiting
and one that panics, telemetry of a refusal, models and health; and `async-openai` reading a whole reply, the model list and a
refusal over a socket.

**Step 2 done.** Streaming, with usage at the end when asked; log probabilities of visible text, settled by each family's reader;
a stop flag per request, which the engine reads between prompt chunks and the runner before each pick; a bounded buffer per request
with a blocked-send budget (both settings, the budget off until measured), and the outcome on a channel of its own. Tests on the
made-up format: the streamed chunks byte for byte; streamed chunks joined equal the whole reply, and each the script's text, for a
plain answer, a tool-only turn, several calls, a call cut by the limit, two choices and log probabilities; entries of visible text only,
a stop string that hides two ids, an unfinished call's text with none; an engine failure mid-stream as an error event with no
`[DONE]`; a one-chunk buffer and a slow reader losing nothing; a reader behind past the budget cancelled with `send_budget`, and the
next request served; a reader whose every wait is shorter than the budget, cancelled as the waits add up past it while a queued
request is served, its line saying so though its stream was dropped unread; a client gone while decoding and during its prompt, the read stopping between chunks; 41 refusals with their
`param` and `code`. The runner cancels a run whose flag is set at its last pick, releasing nothing held; a JSON-shaped reader settles a candidate
call's ids at the end, as markup or as text. On a made-up GLM-5 model, a read stopped before, between and after its chunks, on either side of a mark, with
saved points and without, then read on as a fresh engine; one stopped at once keeps the point it went on from. `async-openai` reads
a whole reply, a streamed one and the model list, and raises a refusal and a failure mid-stream.

**Step 3 done.** Tool calls, reasoning and every function-tool choice over several turns, whole and streamed alike, on the made-up
format: a call then the end, a call then text, a closed call then a partial one cut by the limit, a partial call cut by the end, a
closed call then text matching a stop string, and without parallel calls a first call closing on the limit's last id, each with its
finish reason; call markup with tools in the history but none offered, with and without parallel calls, stays text; `auto`, `none`,
`required`, a named function, and allowed tools in either mode each hold, a required or named choice giving a call; a call, its result
under the same id and the next reply, with the reasoning sent back in the prompt. `async-openai` makes a required call, sends its
result back and reads the answer, and reads a streamed call to a named function. The server needed no change for it.

**Step 4 done.** `POST /v1/responses`, whole and streamed, over the same engine thread, queue, buffer, send budget and stop flag:
items read into turns (the same conversation, so the same prompt ids, as Chat Completions reads from the same history), responses
held for `previous_response_id` (256 by default, the oldest dropped first), reasoning sealed with XChaCha20-Poly1305 when asked, the
request's settings echoed with the reference's defaults, and one accumulator for the whole response and its named events. Tests on the
made-up format: a minimal request's response and its `response.created` byte for byte, and its events in order; items following the
runner's runs (two reasoning regions with nothing between as one item; text, reasoning, text as three) and what a cut marks
incomplete, whole and streamed alike; a call's item; log probabilities of visible text, and entries held at a message's edge before a
call kept on its `.done` and part; settings echoed as given; items and tools read into the conversation Chat Completions reads; a chain
of three and a branch, each the same prompt as its whole history, with earlier instructions not carried; a child continued at once
from its parent's terminal event, `store: false`, with other tools and a result for the parent's call; a chain going on after its
parent is dropped; sealed reasoning reading back as its text, and not under another key or model, and reasoning that can't be sealed
failing with what was sent; a closed call ending a phase and a cut call keeping it, with the text before it whole; every function-tool
choice, a first call closing on the limit's last id, and calls then one the limit cuts; each item's text and arguments its deltas
joined; 25 refusals, none reaching the engine; a send budget spent mid-stream failing with what was sent. `async-openai` reads a response, a call and its continuation, and
each terminal event of a stream.

**Step 5 done: Qwen4 and GLM-5.3-Flash, one host and two.** The program, now `rheon serve`, serves a family's ready-made engine
alone or as the routing rank of two hosts, with the serving rank running `rheon run --role helper`. Codex
CLI 0.171.0 over Responses, and Pi 0.73.1 and mini-swe-agent 2.4.6 (through LiteLLM 1.112.3) over Chat Completions, each fixed a
bug with a tool call, read its result and gave a final reply, on Qwen4 alone and on two hosts, every request answered 200, prompts
reused across turns. Codex sends function tools only with web search and subagents off; Pi's `minimal` and `medium` efforts,
which Qwen4 doesn't have, are marked unsupported ([the configurations](../../crates/rheon-serve/harnesses.md)). The same three
did the same on GLM-5.3-Flash (4 bits, paletted copies, experts read from disk), with a task of their own, alone on a 48 GB Apple
silicon host and on two hosts with expert stores of 24 and 33 GiB: 13 and 14 harness requests, every one answered 200, later turns
going on from the earlier ones' prompts (Pi ran at `high`; GLM-5's efforts are `low`, `high` and `max`). On two hosts, health was
`starting` until the serving rank answered. With the serving rank killed mid-reply, the stream, already answered 200, ended with its
error event and no `[DONE]` (its telemetry line 500), then health was `stopped` (503) and the next request 500. Killed between
requests, health stayed `ready` until the next request found the link gone (500). Ctrl-C between requests ended both ranks. Qwen4's requests,
captured with an empty home folder, are fixtures each read and answered: each harness's first request, and Codex's and Pi's
first tool result. Qwen4 on two hosts: health is `starting` until the serving rank answers, and requests wait; Ctrl-C lets running
requests end, then closes the link, and the serving rank returns; with the serving rank killed mid-reply, the reply answers 500,
health `stopped` (503) and the next request 500, as `Lost` says the link is gone. Emulated: an engine failing with `Lost` stops,
its request, a queued one and a later one answering 500 and a queued stream dropped unread logged as 500; another failure leaves
it ready; on in-process links a peer gone is `Lost` on both channels with no deadline to end the waits, a landing's reader and a
landing nobody claims included, and a failure the peer reports isn't. Telemetry gives each choice's read and run times
(`read_s`, `run_s`). Traces, when asked for (`--traces FILE`): each request's line (its body as received, arrival, status, and the
resolved items of Responses requests that go on from what the server holds or sealed, reasoning in plain text) and, for each
request the engine ran, its line (service order, prompt digest, seed, each choice's ids and finish, where a stopped read ended),
joined by id. Tests on the made-up format: both lines of whole requests in order, with their exact ids and reuse; a refusal and a
body that isn't JSON with the request's line alone; a read stopped after two chunks; a chain and sealed reasoning traced in plain
text, and a message's stray envelope left as it came.

**Step 6 done.** `POST /v1/completions`, whole and streamed: a raw prompt of text or ids prepared by `rheon-chat`'s `prepare_raw` and run
as every request is, its reply read as plain text, shaped by the same deltas as Chat Completions and sent in the legacy envelope.
Tests on the made-up format: the whole reply and the streamed chunks byte for byte; a prompt of ids and the same text, a control
token's spelling among it, reading the same ids, with no template; tags and call markup in the reply as text; 16 ids with no limit; a
stop string; streamed pieces joined equal to the whole reply for a plain answer, two choices with log probabilities, a stop string and
a character in two ids; legacy log probabilities, their escaped bytes and text offsets, those of ids held as the start of a stop string
and after an invalid byte or a character cut short; refusals naming their field (`echo`, `suffix`,
`best_of`, a list of prompts and a mixed list, `logprobs`, `n`, `logit_bias`, `stream_options`, the model), and an empty prompt, an id past the
vocabulary and an overlong prompt naming `prompt`; a raw prompt prepared with its seed and no mark, and its read stopped, traced with
its digest, seed and where it stopped; a failure mid-stream as an error event with no `[DONE]`; and `async-openai` reading a
completion whole and streamed over a socket.

**Telemetry done.** Every field above, for the three endpoints that generate. Tests on the made-up format: a labelled request's settings, counts and calls
(passing, not offered, unreadable) over two choices, its bearer token absent; a call that breaks only an unchecked keyword; a stream that
shows nothing, with no first delta; a client gone while the engine waits for it, the wait on its line; one gone while sending
its body; an engine that panics, its choice `Failed` with its time; a reply dropped after the engine
ended it, whole and streamed alike; a label on each endpoint and on its refusals, and none;
times in order through a held queue and a held read, the ids' gaps adding up within the run; a request cancelled while decoding, one
cancelled in the queue and one whose engine failed, each with what was done; a greedy request's limit as the context leaves it; and
the runner telling its listener of the read, then of each id before what it releases.

## Not in this plan

Anthropic Messages ([above](#anthropic-messages-after-this-plan)); several conversations in one step (helpers); constrained decoding
(`strict` tools, JSON formats); hosted tools; stored responses beyond `previous_response_id`, background responses and conversations;
stored chat completions; images; embeddings; authentication, TLS, and serving beyond a local network; log probability entries that
match the returned bytes exactly, carrying ids through decoding, trimming and stop holding in every family (entries follow what the
reader settled, [above](#replies)).
