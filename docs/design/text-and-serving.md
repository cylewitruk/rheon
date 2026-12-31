# Text and serving

An engine takes token ids and gives token ids. These crates turn a conversation into ids, choose each token as a request asks,
stop where the model and the request say, read the reply back as content, reasoning and calls, and offer all of it from a program
and over HTTP.

| Crate | What it does |
| ---- | ---- |
| `rheon-tokens` | Tokenizers: text to ids and back, streamed |
| `rheon-sample` | Choosing a token from a row of scores, and `TokenEngine`, what a runner asks of an engine |
| `rheon-chat` | A conversation's types, the contract of a family's format (`Format`), shared pieces to make one of, and the runner |
| `rheon-arch-*` (`chat`) | One family's format |
| `rheon-serve` | OpenAI's HTTP APIs over one engine thread, for any format and any `TokenEngine` |
| `rheon-cli` | The program, `rheon`: `run`, `serve`, `worker`, `migrate`, `verify` |

None of `rheon-tokens`, `-sample`, `-chat` and `-serve` knows a family or the builder. The [builder](composition.md#builder) joins
a model with its format or its tokenizer. Without either it reads no text files, and the engine takes ids.

## Who decides what is right

The model's authors, as for what the model computes ([Numbers](numbers.md)). Other engines' templates and parsers are comparisons.

| Part | Decided by |
| ---- | ---- |
| Text to ids and back | The checkpoint's tokenizer, as the authors' tokenizer reads it |
| A conversation to ids | The checkpoint's template as transformers renders and tokenizes it, or the authors' encoder where they publish code |
| A reply's structure | The authors' parser where there is one; else what the template writes, read back by its ids |
| Arguments' types | The authors' rule where there is one; else the tool's schema, by a rule written down with the family |
| End tokens, default choosing | `generation_config.json`, then `config.json`, as transformers' `generate` resolves them |
| Wire formats | OpenAI's published reference; where it is silent, how its official clients parse |

## What a family brings

`HasTokenizer` and `HasText` (`rheon::builder::text`) say that a model's folder has a tokenizer or a chat format. A format
implements `rheon_chat::Format`:

| Item | Gives |
| ---- | ---- |
| `encode(conversation, settings)` | The prompt's ids, and where its generation prefix starts. What the family can't render is refused, naming the setting |
| `reply(encoded, tools)` | A `Reader` of one reply, fed ids as they come |
| `holds(choice, parallel)` | Whether it can hold a tool choice; what it can't is refused before anything runs |
| `limits(…)` | What each pick may be under that choice (`Limits`), or none |
| `defaults()`, `tokens()` | The checkpoint's choosing defaults and end tokens; its tokenizer |

| Family | Encoder | Reader | Arguments | Reasoning settings |
| ---- | ---- | ---- | ---- | ---- |
| GLM-5.3-Flash | The checkpoint's template | By ids; the authors publish none | Text where the schema says string, else JSON if it reads as JSON, else text (`JsonOrText`) | Always thinks: `low`, `high`, `max` |
| Qwen4 | A port of the authors' `encoding_qwen4.py`, over their ranked vocabulary | As the authors' parser (`FunctionBlocks`) | JSON if it reads as JSON, else text; no schema (`JsonOrText`) | `off` (or `none`), `low`, `high`, `xhigh` |
| Qwen3.5 | The checkpoint's template | As transformers' fallback for `qwen3_5` (`FunctionBlocks`) | Coerced by the schema, as transformers does (`BySchema`) | On or off; an effort is refused |

Qwen3.5's format isn't joined to its model, which the builder loads. Llama has a tokenizer only. GLM-5.3-Flash's and Qwen3.5's
templates render no developer message, so one is rendered as a system message.

**Shared pieces,** which a family uses or not: `Templated` (a template and its tokenizer), `Tagged` (a reader of parts bounded by
tokens), `FunctionBlocks` (a grammar for calls written as `<function=NAME>` and `<parameter=KEY>` blocks), the `Typing` rules
that read an argument's text as a value (`BySchema`, `JsonOrText`), `HeaderLimits` ([tool choice](#tool-choice)) and `json` (JSON
and `str()` as Python writes them, which is what encoders and templates put in a prompt: key order kept, `1e-05`, `True`).

- **One grammar, settings for what readers differ in.** `FunctionBlocks` takes where white space goes (`Spacing`), what a name may
  be (`Names`) and what a key written twice gives (`Repeats`); Qwen3.5 reads `Loose`, `OneLine`, `Each` and Qwen4 `Lines`,
  `Shortest`, `LastValue`, each as its reference reads it. A family with other markup writes its own `Grammar`, as GLM-5.3-Flash
  does, and may type its values by a `Typing` rule all the same.

- **A template is data.** `Template` runs it in `minijinja` set up as transformers' environment, with transformers' own `tojson`,
  `raise_exception`, `strftime_now` and `generation` tag. The rendered text is tokenized with control tokens allowed and nothing
  added, so a control token's spelling in a user's text becomes that token, as with the authors' code.
- **Qwen4 encodes segments,** each alone: a segment's edge is an edge for BPE too, and control tokens appear only outside data.
  The `tokenizer.json` that its checkpoint also has isn't equivalent, as it turns some reserved spellings in data into one id.

## Text errors

A tokenizer distinguishes unreadable input, malformed data and unsupported operations. Rank files retain
line numbers and parser errors. Chat keeps template loading and rendering separate from configuration,
conversation and sampling failures. A missing template file can use the tokenizer configuration's template.
Other read failures keep the path and I/O cause.

The server maps known request failures to public fields and fixed explanations. Template-supplied text,
tokenizer diagnostics, checkpoint paths and engine causes stay private. A tool call in generated output
keeps its raw arguments and typed validation problems. Grammar and conversion implementations own their
error types. The reader records their diagnostics when it releases an event.

## Tokenizers

`Tokens` reads a `tokenizer.json`, whose ordinary tokens must be byte-level, or a file of ranks with its split pattern and
specials. Either way each id's bytes are known, so decoding is exact: `Decoder` releases text up to the last whole character, and
replaces what is left at the end. Text encoded as data only (`Specials::Plain`) needs ranks.

## Choosing tokens

Every `read` and `decode` of a `TokenEngine` takes a `Chooser` (greedy or sampled, penalties, seed, which choice of several, log
probabilities) and a `Limit` (none, banned ids, allowed ids, one forced id). The engine chooses a reply's first token as it ends
the prompt's read, so the request's settings have to be there.

**A held pick is reused only if the request would make it:** the same chooser and limit. Else it is chosen again, from the kept
row of scores if the host has it and no state is bound to the pick, or by reading again from the nearest saved point before the
last token. `Read::again` counts the ids read again.

**Guessing tokens ahead is for plain greedy replies only:** no sampling, penalties or log probabilities, and no tool choice that
sets limits, for the whole reply. Guessing *experts* ahead goes on, as it only loads them and never changes a route.

**The arithmetic** (`rheon_sample::choose`) is fixed, in `f32` and in this order, so a seed gives the same ids wherever the scores
are the same bytes:

1. A NaN fails the pick. The lowest id at +∞ wins. −∞ and ids outside the limit drop out.
2. Penalties: `score − frequency × count − presence`, counting the reply's own ids and not the prompt's. A greedy pick ends here:
   the highest, the lower id of a tie.
3. The largest score is subtracted, then each is divided by the temperature; what isn't finite drops out.
4. Top-k, sorted by score, the lower id of a tie first. This order holds from here on.
5. Softmax by rheon's own `exp`, summed in that order.
6. Top-p, with the token that crosses it; then min-p, against the largest probability.
7. The draw: Philox 4×32-10, keyed by the seed and counted by the token's position in the conversation and the choice's number. So
   it doesn't depend on how the prompt was cut or whether the reply was resumed.

With nothing left the pick fails, but for a plain greedy row of only −∞, which gives id 0. A forced id is bound without a choice.
Log probabilities are of the model's own distribution, before penalties, temperature and limits.

**A request's settings** resolve against the checkpoint's (`Defaults::resolve`): a temperature above 0 samples, 0 is greedy, and
none takes the checkpoint's `do_sample`, greedy if it says nothing, whatever temperature it lists. A sampled request without a
seed gets one, which is reported.

**On the device.** The engine's slot for choosing (`ChoosingOn`: `OnHost`, `OnDevice`) puts a `Block::Choose` after the scores,
and the host reads two words in place of a row. The op family, `ChooseTokens`, must give the host chooser's pick. Metal's and
CUDA's kernels take sampled picks with `top_k` up to 1,024 and penalized greedy ones, without limits or log probabilities; the
host chooses the rest. Metal flushes subnormals, so where that could change the pick its kernel hands the row back to the host. It
is faster on Qwen4 ([measured](../benchmarks/text/sampled-picks.md)); `with_choices_on_device` turns it on, or in the program's settings `engine.choose_on_device`.

## Reading a reply

- **Structure by id.** `Tagged` finds a part's edges by their tokens' ids, never by their spelling: a tag that the model spells in
  ordinary tokens is content. The last reasoning tag of the prompt says whether the reply begins inside reasoning. A call opens
  only in content, and only with tools offered; otherwise its markup is text.
- **Arguments raw first.** Each one's text is kept, then converted by the family's rule. Read as JSON or as an `integer`, a number
  past what 64 bits hold, or past a float's range, isn't rounded: it stays text, and the call says so (`Call::problems`). A
  `number` reads as Python's `float` reads it, as transformers' `_coerce` does.
- **Validation reports and changes nothing:** a name not offered, a missing argument, a value against its schema (the keywords
  tools commonly use) is listed with the call (`Call::problems`). A call whose markup can't be read is `Malformed`, with its raw
  text.
- **Streaming.** Text is released once it can't be part of an edge, a stop string or white space the family strips; a call when it
  closes. The events joined are the whole reply.

Two differences from the authors' code are on purpose: content on both sides of a call is joined, where Qwen4's parser keeps the
first region and transformers' Qwen3.5 fallback the last. Some GLM calls can't be read back exactly, as its template writes the
string `"1"` and the integer `1` alike; without a schema that is the integer. A string holding `</arg_value>` ends there.

## The runner

`prepare` encodes a request and makes every refusal, before anything runs; `run_prepared` reads, decodes and reads the reply,
telling a listener as it goes, and returns a `Report`. `prepare_raw` and `complete` do the same for a prompt without a template,
whose reply is plain text.

**What ends a reply,** first to last when one token does several: an end token; the first closed call, with parallel calls off; a
stop string; the limit. The limit counts every id, reasoning, markup and the end token included, and the context's end is a limit
too. Stop strings match the text shown, reasoning included, across ids, and aren't shown. A call cut short is given once as raw
text (`Unfinished`), and reasoning cut short is marked.

**A stop flag** ends a run between a prompt's chunks or before a pick. What was read stays, so the next request goes on from it.

**Reuse.** A read goes on from the longest saved point that its ids start with. `mark_prefix` also saves one where the generation
prefix starts, for a history that comes back with its last reply changed; off unless asked for, as its worth isn't measured.

### Tool choice

`HeaderLimits` is for families whose calls open with a token and a header that names the function. `Format::limits` gives each
permitted name's header: the ids from the opener to where the name has ended, as the authors' encoding of a call writes them,
never the name encoded alone, as an id may cross its edges.

| Choice | Limit of each pick |
| ---- | ---- |
| `auto`, or no tools offered | None |
| `none` | The opener is banned |
| `required`, a named function | Until a call is met, the end tokens are banned, and outside reasoning only white space and the opener are allowed. After every opener, only the permitted names' headers |
| Allowed functions | As `auto` or `required`, with their headers only |
| `parallel_tool_calls: false`, with any | Headers are limited under `auto` too, so that no other call can come first |

Without tools, Responses' `auto`, its default, is `none`; Chat Completions refuses any choice but `none`.

A requirement is met by a closed call that could be read. Until then stop strings aren't matched, so only the limit can cut the
reply short.

### Held against unlike formats

The families above write calls alike. The contracts are held against formats that don't, in tests with two made-up ones (calls as
plain JSON text; a call's name in a header, closed by the end token). Nothing is built for the families below.

| Family | How it writes a turn | What fits | What to know |
| ---- | ---- | ---- | ---- |
| gpt-oss | Harmony messages, several a reply: reasoning on `analysis`, the answer on `final`, a preamble or a call on `commentary`; a call's header names its function, and `<\|call\|>` ends it. The authors publish an encoder and a streaming parser | An encoder as code; a reader on the header's ids; parts in order, with their `Phase`; the end id tells a call from an answer | No call ids, so results go by name and order. Its template renders one call a turn: a history of several is refused. Limits of its own; until they are written, `auto` only |
| Llama 3.1, 4 | 3.1: a JSON object in plain text, behind `<\|python_tag\|>` in one mode, ended by `<\|eom_id\|>`. 4: a list of Python-style calls in plain text | The template, one named mode a checkpoint; a reader that holds the start of a reply until it knows | Limits on free text need constrained decoding: `auto` only. Llama 4's calls come together, so `parallel_tool_calls: false` is refused; Meta's decoder keeps only the first |
| Mistral | An encoder as code (mistral-common); ranks with ids offset past the specials, or SentencePiece. Calls: `[TOOL_CALLS]` then a JSON array (v2 to v7), or `[TOOL_CALLS]NAME[ARGS]{…}` (from v11) | Another reader of ranks; from v11, header limits and its own call ids | Before v11 only `none` can be held |

DeepSeek-V3 writes a type before the name, and Kimi K2 the call's id in the header, so even among families with call tokens the
shared header limits are a helper and no rule.

## The server

`rheon_serve::router(config, format, make)` and `router_with_inspection` return a `Result`. If the OS
cannot supply a missing reasoning key, they return `SealError` before starting the engine thread.
The router serves one model. A failure sealing an output or joining a preparation task sends a generic
execution error to the client. When enabled, local traces record the sealing diagnostic or whether
the preparation task panicked or was cancelled. Panic payloads stay out of the trace.

| Endpoint | Serves |
| ---- | ---- |
| `POST /v1/chat/completions` | Whole and streamed |
| `POST /v1/responses` | Whole and streamed, `previous_response_id` from responses held in memory |
| `POST /v1/completions` | A raw prompt, text or ids, one a request; plain text out |
| `GET /v1/models`, `GET /health` | The one model; `starting`, `ready`, `faulted` or `stopped`, and how many requests wait |

**Promises:**

- **Every refusal is a status before any byte of a reply.** A request is read, encoded and checked against the context, then
  admitted to the queue.
- **What would change the reply and isn't served is refused by name;** published fields that don't change it are ignored, and
  unknown ones ignored and logged. Refused: what needs constrained decoding (`strict: true`, JSON formats), `logit_bias`, tools
  that aren't functions, content that isn't text, stored chat completions, a participant's `name`, `background`, a `truncation` of
  `auto`, `echo`, `suffix`, and the rest listed in each API's module (`REFUSED`).
- **The whole reply is what the stream adds up to,** as both come from one accumulator.
- **An unfinished call is never a call.** Its text ends the content, so a harness doesn't run a fragment. `finish_reason` is
  `tool_calls` only for closed calls, and `length` only for the limit or the context.
- **rheon's own or common local extensions:** `reasoning_content` (and `reasoning` in history), `top_k`, `min_p`,
  `chat_template_kwargs`, and log probabilities taken before penalties. They cover ids that the reader settled as visible text
  (`Reader::settle`), so an id whose text a stop string or a trimmed edge hides keeps its entry. −∞ is sent as `-9999.0`.

**Responses.** A run of assistant-side items (`reasoning`, `message`, `function_call`) is one assistant turn, its parts in order,
so for the families here the same history gives the same prompt over either API. Output items follow the reply's order. A response
is held with its whole history before its last event is sent (`store` unless `false`; the oldest dropped first); its
`instructions` aren't carried on. Retrieving and deleting held responses isn't served. With `reasoning.encrypted_content`
included, reasoning is also sealed (XChaCha20-Poly1305, the model's id as associated data) under the server's key; without a key
given, each process makes one, so what was sealed before a restart doesn't open.

**The engine thread** runs one request at a time, in the order they were queued (each is encoded first), a request's choices one after another.

- *Cancellation.* Each request has a stop flag, set when its client leaves.
- *A slow reader.* A reply goes through a bounded buffer, and the engine waits for room when it is full. `send_budget` bounds that
  wait over the whole request, and `queue` how many may wait; both off unless set. A request past the queue's bound is refused
  with 503; one past its budget is cancelled, answered with 503 if nothing was sent yet.
- *Failures.* Before a reply, a 500 with OpenAI's error body. In a stream, an error event and no `[DONE]`, or `response.failed`.
  Stream headers and keep-alives wait for the first engine output. Chat preserves the typed execution cause. Clients
  get a generic server error. A peer refusing one request leaves the engine ready.

**Engine lifetime.** `router_with_inspection` also returns a local handle. It reports `starting` until the worker
subscribes to the engine's [fault record](execution.md#execution-failures). Construction failure or a panic means
`stopped`. A permanent fault, including one reported by retiring work, makes health return 503 and `faulted`.
The handle shares the original cause. It holds neither the engine nor the queue open.

The engine thread releases queued callers before invoking the peer hook once, even when idle. The CLI aborts
and stops the links then. The worker retains the engine until the last queue owner goes away. At shutdown the
rank drops engine-held references and closes the links, keeping the original error.

**Logs.** One JSON line a request, however it ends, with no prompts, arguments or token values:

| Fields | Say |
| ---- | ---- |
| `endpoint`, `id`, `label` (the `x-rheon-label` header), `stream`, `unknown`, `status` (or `cancelled`), `error` | Which request, and how it ended |
| `arrived_s` (since the server started); `received_s`, `encoded_s`, `admitted_s`, `first_delta_s`, `ended_s` (since it arrived); `encoding_s`, `blocked_s` (how long) | Its times |
| `prompt`, `seed`, `settings` | Its length in ids, and its choosing as resolved |
| `reused`, `again` | Of the first choice's read: ids from a saved point, and read again |
| `started_s`, `read_s`, `run_s`, `reply`, `finish`, `calls`, `ids_us` | One entry a choice. `ids_us` are the microseconds from each generated id to the next, the first from the choice's start |

`Config::traces` (`--traces FILE`) also writes request bodies, resolved Responses items with their reasoning in plain text, and
the ids of every reply, to replay a run. Each request has a line by its connection, and one more, joined by
`id`, if the engine ran it, with its service order and the digest of the prompt's ids. They hold prompts, so the file is made new and readable by its owner alone.

It listens on this host unless told otherwise, over plain HTTP, and checks no token.
[Harnesses](../../crates/rheon-serve/docs/harnesses.md) that work are pinned with their configurations, and
[recorded](../benchmarks/serving/agent-harnesses.md).

## The program

`rheon --help` lists commands and `rheon <command> --help` lists their options. The command line is parsed before opening
files or selecting a device. Each `--set` applies in order after the settings file. A relay takes only these settings options.

Clap handles help and usage errors. Command execution returns `rheon_cli::Failure`, retaining file paths and causes from
configuration, loading, execution and serving. The program renders the diagnostic once on standard error and exits with
status 1. Invalid arguments exit with status 2. Engine startup errors stay available to the command while HTTP clients
receive a fixed response.

`rheon run` takes one of three paths, by its input:

| Path | Input | Needs | Standard output |
| ---- | ---- | ---- | ---- |
| Chat | `--prompt` (or standard input) as the user's turn; `--conversation FILE.json`, with later turns under `then` | The chat format | The reply's content alone |
| Raw | `--raw` with a prompt | The tokenizer | The reply as the tokenizer spells it |
| Ids | `--input-tokens FILE.tok` | No text files | Nothing, or the ids decoded with `--text` |

Reasoning, calls, every chosen id and a versioned report go to files of their own; calls with no file go to standard error, so
none is lost. The options override the conversation's file, which overrides the checkpoint's defaults.

- **What can fail early does:** input is read and outputs are opened before the engine is built. An output that is a file the
  model is read from, or another output, is refused before any file is emptied.
- **The model's ends and the format's must agree,** as sets, or a chat engine isn't built.
- **Roles.** `alone`, `lead` (the rank that routes) and `helper` (a rank that serves experts, `run` only); a dense model runs
  alone. `relay` is a rank of a routed set that only forwards, and reads no model.
- **From a host's file** (`--config`): `run` and `serve` run the model on the device that it names, its experts shared by devices of this host
  and of others that join, and `worker` works for such a host, serving experts or passing messages on. The keys are in
  [the crate's readme](../../crates/rheon-cli/README.md#several-devices-and-hosts).
  - **A file picks one typed engine or worker,** once, at the start. What is chosen by type is a list in one place each: models, formats, backends,
    kinds of network. Devices of one backend are a list of providers, so an engine's type doesn't depend on how many there are.
  - **Settings are laid out for each device** by the program (`settings::said`): the model's preset, with what that says for the device's
    backend, then the file, `--settings` and each `--set`; of each layer what it says for all, then for the device. The model's options and the
    sections of the engine, of placement and of links are the host's.
  - **What a user said and nothing read is refused.** What a preset says is not.
  - **Every device's files are checked before any is opened:** what each reads, and what each writes.
- **Platforms, without a file.** macOS runs every command on Metal. Other Unix `run`, alone, of a dense model on the CPU, and a lead or helper over a
  routed set (`JACCL_RS_ROUTED`) on the CPU. Linux builds with `backend-cuda` also accept `--backend cuda` for
  `run` or `serve`. CUDA uses the same routed sets as the CPU. For a direct pair, `CopiedRdma`
  copies both ways through host memory. The program is Unix-only.
- **Expert serving.** Linux builds with `backend-vulkan` accept `run --role helper --backend vulkan` over a
  routed set. The program detects the model and its format as for any rank. The serving rank needs only
  [affine expert operations](backends.md#vulkan-expert-serving). The lead combines replies and chooses tokens.
  The builder opens the selected device once, using the same logical device for settings
  and execution. The Vulkan driver counts only integrated and discrete GPUs in enumeration
  order, before checking their capabilities. The CLI declares host memory for coherent
  mapped buffers. The driver checks all expert pipelines at open. Use
  `--vulkan-device 1` for the second GPU. The default is zero. Check the adapter that
  opened in `rank.device` in the helper report.
- **Standalone Vulkan.** On Linux, `run` and `serve` with `--backend vulkan` and role
  `alone` use the ordinary model and format visitors. A helper still uses its expert-only
  visitor. A lead requires a different backend. `--vulkan-device` selects a zero-based
  hardware ordinal, defaulting to zero. Use the same ordinal for preflight and execution.
  Opening belongs to the builder, after reading settings. The driver records the
  selected adapter for the command report when it opens. Standalone inference requires
  the forward pipelines. Expert serving retains its smaller feature set.
  An inference open checks all expert pipelines first, then all forward pipelines.
  The command reports the actual adapter in `device`. The server emits that event after
  the engine starts, independently of the listening address. Host files can use Vulkan devices for expert serving.

## What is checked

- **Against the authors' code** (transformers 5.26.0, and Qwen4's own): the rendered text of one set of conversations for all
  three families, in CI; their ids, the tokenizers over a corpus of mixed text and the replies read, where the checkpoint's text
  files are in the Hugging Face cache. GLM-5.3-Flash has no authors' reader, so its calls are read back from what its template
  writes.
- **Choosing:** fixed vectors, Philox's published ones and `exp` within one ulp; each backend's picks against the host's (CUDA's
  kernel hasn't run on a GPU); and the same ids across cuts, resumes and picks chosen again, against a fresh engine.
- **The server:** exact bytes of replies, chunks and events on a made-up format and a scripted engine, and a client of OpenAI's
  API (`async-openai`) over a socket. The bytes decide, as the client reads more loosely.
- **Not checked yet:** each family's call headers, and its tool choices through its own format ([remaining
  work](../roadmap.md#remaining-work-by-area)).
