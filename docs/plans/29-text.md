# Text in, text out

rheon's engines take and give token ids: `Engine::read` brings the conversation to a list of ids and chooses the next token,
`decode` returns it and goes on, and the caller turns text into ids and back ([plan 2](02-plain-engine.md)). To run a model in real
agent workloads, through the [server](30-server.md), something has to turn a conversation (messages, tool definitions, settings) into
the ids the model was trained on, choose tokens the way the request asks, stop where the model and the request say, and turn the ids
the model writes back into content, reasoning and tool calls. This plan adds that layer, for any family whose text format is
qualified by fixtures, with GLM-5.3-Flash, Qwen3.5 and Qwen4 first.

## What is right

The model's authors decide how a conversation becomes ids and how a reply is read, as they decide what the model computes:

| Part | Decided by |
| ---- | ---- |
| Text to ids, ids to text | The checkpoint's tokenizer, as the authors' tokenizer reads it |
| A conversation to ids | The authors' chat encoding: the checkpoint's Jinja template as transformers renders and tokenizes it, or the authors' encoder where they publish code instead (Qwen4) |
| The structure of a reply (content, reasoning, tool calls) | The authors' parser where they publish one; for a checkpoint without one, what its template renders, read back on the ids |
| The types of tool arguments | The authors' rule where they publish one; otherwise the tool's schema, written down per family |
| End tokens, default choosing | The checkpoint's `generation_config.json`, then `config.json`, resolved as transformers' `generate` resolves them |

Every step is tested against the authors' code on fixtures: ids byte for byte, parsed replies equal. Other engines' tokenizers,
templates and parsers are comparisons, not references.

## What the checkpoints say

| | Qwen4-35B-A3B | Qwen3.5 (35B, 122B) | GLM-5.3-Flash |
| ---- | ---- | ---- | ---- |
| Tokenizer | Ranked byte BPE (`tiktoken.model`): 248,044 ranks, 276 special or reserved slots, a split pattern, no normalizer | Byte-level BPE (`tokenizer.json`), NFC first | Byte-level BPE (`tokenizer.json`), digits in groups of up to three |
| Chat encoding | Python (`encoding_qwen4.py`): segments, each encoded alone; control tokens only outside data | `chat_template.jinja` | `chat_template.jinja`, which writes `[gMASK]<sop>` itself |
| Generation prefix | `<think>`, or `<think></think>` when reasoning is off | `<think>\n`, or an empty think block when off | `<think>` |
| Think and tool tags | Special tokens | Added tokens, not special | Added tokens, not special |
| Tool calls | `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>…` | The same | `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>…` |
| Tool results | A `tool` turn | A user turn of `<tool_response>` blocks | An `<\|observation\|>` turn |
| Ends | `<\|im_end\|>`, `<\|endoftext\|>` | The same | `<\|endoftext\|>`, `<\|user\|>`, `<\|observation\|>` |
| Default choosing | Sampled (`do_sample`), temperature 1.0, top-p 0.95, top-k 20 | Sampled; temperature 1.0 for the 35B, 0.6 for the 122B | Greedy: temperature and top-p given, `do_sample` not, so transformers doesn't sample |
| Authors' parser | `parse_assistant_response_ids`, on ids; a response template under `tokenizer-compat/` | transformers' serving fallback for `qwen3_5`, on ids, with the prompt | None in the checkpoint or transformers |

What a reimplementation has to match exactly:

- **Segments.** Qwen4 encodes each segment alone, so a segment boundary is a BPE boundary, and text that looks like a control token
  stays text. A tool call is a control opener with its newline, one ordinary segment for the whole function body, and a control closer.
  Its compatibility `tokenizer.json` is not equivalent: it marks some reserved tokens as added but not special, so data containing
  their spelling encodes to one id instead of ordinary BPE. The ranked BPE is the reference.
- **JSON as Python writes it.** `json.dumps(…, ensure_ascii=False)`: `", "` and `": "` separators, keys in insertion order from the
  request on, Python's float spelling (`1e-05`, `1.0`, `-0.0`), no HTML escaping. Qwen3.5 renders some argument values with Python's
  `str()` (`True`).
- **transformers' Jinja.** An immutable sandbox, `trim_blocks` and `lstrip_blocks`, loop controls, its `tojson`, `raise_exception`,
  `strftime_now`, a restricted `namespace`, its undefined values; the `generation` tag renders its body unchanged at inference.
  Before rendering, top-level message fields that are `None` are dropped, and reasoning is filled from its aliases in transformers'
  order of precedence. The rendered text is tokenized with specials allowed and nothing added.
- **Whitespace.** Each family strips or keeps the whitespace around earlier turns' content and reasoning in its own way.

## Choosing tokens

### Inside the engine

The engine chooses a reply's first token at the end of `read`, and holds it (`Held::Ready`) with the saved point at the prompt's end.
So the choice has to be made with the request's settings, and a held choice has to be one those settings would make:

- **A chooser is part of a read.** `read` and `decode` take the chooser's settings (greedy, or sampled with its parameters, seed and
  choice index) and the token limit for the pick they make ([below](#limits-on-what-may-be-chosen)), and one reply keeps one chooser
  from its first token to its end. The engine keeps, with a held pick, the settings and limit that chose it, and with a saved point, the
  last row's raw scores when they were read to the host.
- **A held pick is reused only if it fits.** Resuming a reply and starting one at the same ids are different: a new reply starts with
  zero penalty counts. A pick that is ready but not returned (`Held::Ready`) is reused only when it was chosen under the same limit,
  and for the same reply or for one with the same chooser settings and the same penalty history (empty, for a new reply), and the engine has what the request
  asks for with it (log probabilities need the raw scores). Otherwise it is chosen again: from the
  kept raw scores if there are any and no model state is bound to the old pick; otherwise (a greedy pick made on the device, or a pick
  the next state was already paired with after an accepted guess) by going back to the nearest saved point *before* the last prompt
  token, or to the start, and reading the missing ids again with scoring. `Read` reports how many ids were read again. Ids already
  returned (`Held::Returned`, and a reply's earlier tokens) are part of the conversation and are never chosen again.
- **Greedy stays as it is:** the device's best token where the model allows (`BestTokens`), the host's otherwise, ties to the lower id,
  NaN failing the choice and a row of only negative infinity giving id 0 (without log probabilities), as today. Today's greedy calls stay, as a wrapper over the new
  ones.
- **Guessing ahead is plain greedy only.** A check keeps a guess when the greedy pick agrees, which is right only for greedy choices
  without penalties or limits. A sampled or penalized reply, or one whose tool choice sets limits (for its whole length, unlimited
  stretches included), decodes without drafts and without given drafts (`check`): the runner says so with the reply's chooser, as the
  engine sees only the current pick's limit. Guessing experts ahead goes on, as it changes no token.

The runner talks to the engine through a narrow interface, implemented by `rheon-sched-single`'s engine: `read(ids, chooser, limit) ->
Read` (with `reused` and `read`), `decode(chooser, limit) -> u32`, `ends()`, and, for log probabilities, the chosen token's and the top
few's.

### Limits on what may be chosen

A pick can be limited, for `tool_choice` ([below](#tool-choice)): none, a set of banned ids, a set of allowed ids, or one forced id.
The engine knows only the limit for the pick it is making; the runner computes each one from the reply so far.

- **Banned and allowed ids** are excluded (banned, or not allowed) before step 1 of the arithmetic, as negative infinity is, whatever
  their scores; a NaN anywhere in the row still fails the choice. A row with nothing left fails the choice.
- **A forced id** is bound without a choice: no step runs and no draw is used (draws are keyed by position, so nothing shifts). An id
  outside the vocabulary fails the choice. The row is read only when log probabilities are asked for; a row with a NaN then gives the
  forced id with no log probabilities.
- **On the host.** A pick under banned or allowed ids is made from the row's scores on the host, greedy included (ties to the lower
  id), never from `BestTokens`; the row is read back for it. A device path for these comes later, qualified apart.
- **Penalty counts and log probabilities** are unchanged: a forced or limited pick is one of the reply's ids, and log probabilities
  stay the model's distribution, before the limit, under the rules for rows that aren't finite.

### Defaults

The token engine's default stays greedy. The chat layer resolves a request's settings:

- A request that sets a temperature above 0 is sampled, with its other fields or, where it omits them, the checkpoint's; a temperature
  of 0 is greedy. So a positive temperature samples GLM too, whose checkpoint alone would be greedy.
- A request that sets no temperature takes the checkpoint's `generation_config.json` as transformers resolves it: `do_sample` false or
  missing means greedy, whatever temperature it lists.
- The resolved settings are reported with the reply.

### Arithmetic

A seed fixes the draw; the same ids follow only where the scores are the same bytes, so on paths and hosts qualified for them
([numbers](../design/numbers.md)). All in `f32`, in this order:

1. **Scores that aren't finite**, before any arithmetic: a NaN fails the choice, as greedy does today; if some scores are positive
   infinity, the lowest such id is chosen and nothing below runs; negative infinity is excluded from what follows. A sampled row with
   nothing left fails the choice.
2. **Penalties**: `score − frequency × count − presence × (count > 0)`, with `count` a token's occurrences among the reply's own ids so
   far: reasoning, tool markup and earlier tokens of this reply and choice, not the prompt and not the generation prefix. Counts start at
   zero per reply and choice and are rebuilt from the returned ids when a reply is resumed. A penalized greedy request takes the highest
   penalized score here (ties to the lower id), on the host, not by `BestTokens`, and stops; with no candidate left, it fails.
3. **Temperature**: the largest remaining score is subtracted first, then each is divided by the temperature, in `f32`. A difference
   that overflows (scores near `±f32::MAX`) becomes negative infinity and is excluded, as is a quotient below the smallest `f32`; the
   vectors pin this.
4. **Top-k** keeps the `k` highest scores, ties to the lower id. The kept tokens are sorted by score, high first, ties to the lower id;
   this order is used from here on.
5. **Softmax**: each score minus the largest (0 after step 3), through rheon's portable `exp` (one `f32` implementation in `rheon-sample`, tested against
   `f64` within one ulp and used unchanged on every device), summed one by one in the sorted order, each term divided by the sum.
6. **Top-p** keeps tokens in the sorted order while the running sum of the kept probabilities is below `p`, including the token that
   reaches or crosses it. **Min-p** then drops tokens whose probability is below `min_p` times the largest. The kept probabilities are
   summed again, one by one in order, as `total`.
7. **The draw**: Philox 4×32 with 10 rounds (`rand_philox`'s `philox4x32_10`, which takes the counter and key as given), key `[seed low 32 bits, seed high 32 bits]`, counter `[position low, position high,
   choice index, draw number]`, where `position` is the index of the token being chosen in the conversation (the reply's first token is
   at `prompt.len()`) and the draw number is 0. Lane 0 of the output gives `u = (word >> 8) × 2⁻²⁴`. The token is the first in the sorted
   order whose running sum exceeds `u × total`; if rounding leaves none, the last kept token.

Keyed by position, not by a stream that advances per call, the draw doesn't depend on how the prompt was cut, or on whether the reply
was read in one session or resumed from a saved point. A request without a seed gets one, reported with the reply.

### Log probabilities and several choices

The chooser can return the chosen token's log probability and the top `n` tokens' from the model's distribution: the log-softmax of
the raw scores, before penalties and temperature. A row with a positive infinity gives that token 0 and every other token negative
infinity; a row with a NaN gives no log probabilities, as it gives no choice. Several choices for one prompt (`n > 1`) are sequential draws with distinct choice
indices, each reading the prompt from its saved point. Both are the chooser's; serializing them is the server's.

### Where

First on the host, from the last row's scores, which the decoder models already read back. The host reads the whole result buffer before
taking its last row; the bytes read and the step's time are measured. Choosing on the device comes after, behind an optional op family,
and must give the host's choices on the same scores and draws.

## The pieces

### Tokenizers (`rheon-tokens`, new)

- **`tokenizer.json`**, read by the `tokenizers` crate, the format's own implementation.
- **Ranked BPE** (`tiktoken.model` and its split pattern), read by `tiktoken-rs`'s core BPE, which takes the checkpoint's ranks,
  specials and split pattern, with no normalizer. Data segments are encoded with no specials; control tokens are added by id.
- **Specials.** Encoding takes whether control tokens may appear. Qwen4's encoder never allows them in data; the templates are
  tokenized as transformers does, so a control token's spelling in a user's text becomes that token, as with the authors' code.
- **Streaming decoding.** An incremental decoder releases text only up to the last complete UTF-8 character; at the end, what is left
  is replaced as the authors' decoder does.

### Chat formats (`rheon-chat`, new)

The request types, the same for every family: messages (system, developer, user, assistant with content, reasoning and tool calls,
tool results with their call ids), tool definitions as JSON Schema with their key order kept, and encoding settings (reasoning effort,
thinking on or off, keeping earlier reasoning, and any other checkpoint-specific template argument, passed through). Tool-call
arguments arriving as JSON strings are decoded for templates that expect mappings.

A family's format implements:

| Item | Does |
| ---- | ---- |
| `encode(conversation, settings) -> Encoded` | The prompt's ids, ending with the generation prefix, and what its parser needs to start: the prefix's ids, whether reasoning is on, the tools offered, and the delimiter ids |
| `reply(&Encoded) -> Reply` | A parser for one reply, fed ids as they come |
| `ends()`, `defaults()` | From the checkpoint |

Two implementations, each qualified by fixtures:

- **`Template`**: the checkpoint's Jinja template, in `minijinja` with an environment matching transformers' (above), then tokenized
  with specials allowed. A template is data, chosen from the checkpoint; one that uses a feature the environment doesn't match fails to
  load rather than render differently.
- **Code**: a family whose authors publish an encoder (Qwen4) gets a port of it.

`minijinja` with `minijinja-contrib`'s `pycompat` gives Python's string and mapping methods; transformers' `tojson`, its
`generation` tag and its globals are rheon's, on top. Python-compatible JSON is `serde_json` with `preserve_order` and rheon's
formatter for separators and Python's float spelling.

Each `arch-*` crate gets a `chat` feature with its family's format and parser. `rheon-chat` depends on no architecture and not on the
`rheon` facade; text-free builds don't build any of it.

### Reading replies

Three stages, kept apart:

1. **Structure: boundaries by id, grammar inside by text.** The tokens that bound a reply's parts are recognised by their ids, never by
   their spelling, whether special or merely added; text the model spells out in ordinary tokens is content. Inside a tool call, the
   decoded text is parsed by the family's grammar. The parser starts from the generation prefix (Qwen4's reasoning begins inside the
   prefilled `<think>`).

   | Family | Boundaries, by id | Inside a call, by text |
   | ---- | ---- | ---- |
   | Qwen4 | `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<\|im_end\|>`, `<\|endoftext\|>` | `<function=NAME>`, `<parameter=K>`, `</parameter>`, `</function>` |
   | Qwen3.5 | `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<\|im_end\|>`, `<\|endoftext\|>` | The same as Qwen4 |
   | GLM-5.3-Flash | `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`, the ends | The function name, the keys and the values |

2. **Arguments, raw first.** Each argument's raw text is kept, then converted by its family's reference:
   - **Qwen4:** the authors' parser tries JSON and keeps the string if that fails, with no schema. A schema-typed conversion (as in its
     compatibility response template) is a serving policy, off unless asked for, and tested apart from the native parse.
   - **Qwen3.5:** transformers' serving fallback, its coercion included (a boolean schema accepts `True` and `1`).
   - **GLM-5.3-Flash:** with a schema type of string, the raw text; otherwise JSON if the text is valid JSON, else the raw text. So `1`
     without a schema is the integer 1.
   A value that doesn't convert keeps its raw text and says so.
3. **Validation.** An unknown function name, a missing required argument or a value against its schema is reported with the call; the
   call isn't dropped or changed.

Some calls can't be read back exactly. GLM renders the string `"1"` and the integer `1` the same, which the rule above reads as the
integer. A string value containing `</arg_value>` is tokenized with that token's id, so the value ends there, and the text up to the next
boundary is reported as malformed. Tests check exact round trips on calls that aren't ambiguous, and these outcomes on those that are.

**Streaming.** Content and reasoning are released per field as soon as their ids can't be the start of a boundary, and their text
can't be the start of a stop string or whitespace the family strips at a boundary; what is held is released or dropped by the family's
rule when the field ends. A tool call is released whole when it closes, while the reply may go on to another. Whatever ends the reply,
the released events, joined, equal the whole reply: content in several regions (before and after a tool call) is their concatenation.
transformers' Qwen3.5 fallback keeps only the last region in its whole reply while streaming all of them; rheon differs there on
purpose, and a fixture records it.

### Stopping

One contract for ending a reply, the same streamed or whole:

- **End tokens** come from the checkpoint once (`generation_config.json`, then the model's), and the engine's `ends` takes them; the
  ready-made engines pass them through. Qwen4's n-gram end, which its model uses internally, stays the model's. The engine returns an
  end token once: it counts as a reply token, its spelling isn't shown, and the parser is finished with that cause.
- **Stop strings** apply to the text the reply would show (content, and reasoning when it is shown), after decoding. Text that could be
  the start of a stop string is held back across tokens; a match inside a token's text cuts there; the string isn't shown.
- **The limit** counts every generated id: reasoning, tool markup and the end token.
- **Precedence**, when one token ends the reply several ways: the end token, then the first-call stop (below), then a stop string,
  then the limit. So a first call that closes on the last token the limit allows ends the reply as a call.
- **Cut short.** On an end token, a stop string or the limit, what was released stays and isn't released again; held text that matched
  no stop string is released; an unfinished tool call is given once as raw text, marked unfinished; reasoning that was being released
  gets an unfinished mark.

### Tool choice

The runner turns a request's tool choice into each pick's limit, from the parser's state. A family's `chat` feature declares its call
opener, closer and end ids, and each name's header ([below](#call-headers)); a request for these choices on a family that declares none
is refused.

| Choice | Limits |
| ---- | ---- |
| `auto`, or no tools offered | None; call markup written with no tools offered is text ([plan 30](30-server.md)) |
| `none`, tools offered | The opener is banned for the whole reply |
| `required` | Until a call is met (below): the end ids are banned; after reasoning ends, or from the start with reasoning off, only the opener and ids whose text is whitespace are allowed; after each opener, the header of one of the offered names. Once met, only the headers, at every later opener |
| A named function | As `required`, with only that name |
| Allowed functions, `auto` | After each opener, the header of one of the allowed names |
| Allowed functions, `required` | As `required`, with only the allowed names |

**Met** means the parser has released a closed, well-formed call to a permitted name. A call that closes malformed doesn't meet it: the
limits go on after its closer. Until it is met, stop strings aren't matched (the reply so far is reasoning and whitespace), so the only
other ends are the reply's length limit and the context's end, which end it as cut short, an unfinished call given as raw text. Once it
is met, end ids, text and stop strings are back, and every later opener is still followed by a permitted header. With
`parallel_tool_calls: false`, under any choice with tools offered, every opener is followed by a permitted header (the offered names
under `auto`), so no other call can come first, and the reply ends at its first closed, well-formed call (the first-call stop,
[plan 30](30-server.md)).

#### Call headers

A name's header is the ids that follow the opener up to where the name has ended, taken from the authors' encoding of a call to that
name, never by encoding the name alone:

- **Qwen4 and Qwen3.5:** the opener's newline and `<function=NAME>\n`. Fixtures check that these ids are the same whatever arguments
  follow (none included), for names holding digits, dots, underscores and dashes, and a short name that prefixes a longer one.
- **GLM-5.3-Flash:** the name's ids, right after the opener, then one of the ids that may follow a name, `<arg_key>` or `</tool_call>`,
  which are part of the header.

The headers of the permitted names make a tree of ids, delimiters included, branching where their ids differ: a text prefix needn't be
an id prefix (in Qwen3.5, `a` is written with the id for `=a`, and `ab` with `=` then `ab`), and where it is, both the short name's
delimiter and the continuation to the longer name are allowed. The model could spell a header with other ids; the limit admits only the encoding's.

### A conversation runner

`rheon-chat` joins these: resolve the settings, encode, read (the engine reuses the longest saved prefix), decode with the chooser,
stop, decode text and read the reply, giving events.

**A second point, optional.** When the history a client resends renders an earlier reply differently (reasoning dropped by the client
or by the template), the next turn reuses only up to where they differ, so the prompt-end point is lost. The runner can ask the full
`read` to also save a point at a token offset (the start of the generation prefix), in the same read, with no intermediate choice, so
a longer match still wins. Whether it pays is measured, marks on and off: prompt time, bytes kept, points evicted (the ready-made
engines keep eight) and ids actually reused; it can only help where the difference starts after the offset. Each reply reports its prompt ids, prompt tokens, reused tokens (`Read.reused`),
reply tokens, the resolved settings, why it ended and its times. A small program (`examples/chat`) runs a conversation from a JSON
file against a ready-made engine, and prints the events and the report.

## Tests

- **Fixtures first.** Generators at pinned versions: transformers 5.26 for the templates, tokenizers and Qwen3.5's parser; the
  checkpoint's own Qwen4 code (`tokenization_qwen4.py`, `encoding_qwen4.py`), which needs `tiktoken`. Small synthetic text and ids
  only, from public checkpoint revisions.
- **Tokenizers,** all three families: a corpus with mixed scripts, combining marks, digits, whitespace runs, emoji, control-token
  lookalikes (`<|fim_prefix|>`, `<think>`) in data and, for each template, in a user's text; very long words; decoding back, and streaming split at every token.
- **Chat formats,** all three: system and developer messages; turns with and without reasoning, every reasoning setting and template
  argument; tools with nested schemas, `1e-05`, `1.0`, `-0.0`, `<>&`, booleans; parallel calls; tool results out of order; empty and
  `None` fields; arguments sent as JSON strings.
- **Replies:** the authors' parsers' results (Qwen4, Qwen3.5) on the same ids, thinking on and off, whole and streamed; the same text
  from different ids (a tag against its spelling); GLM round trips on unambiguous calls, documented outcomes on ambiguous ones; unknown
  names and bad values reported.
- **Choosing:** Philox's published known-answer vectors, a nonzero counter, adjacent draws, an exact boundary of the running sum; fixed
  score and draw vectors through every step and edge (ties, NaN, infinities, a row of only negative infinity, a tiny temperature, top-p
  crossing, min-p, penalties, log probabilities of nonfinite rows); then
  the same seed gives the same ids across cuts and resumes, and on qualified hosts; a retry with a changed seed equals a fresh engine,
  token one included; greedy equals today's picks; the distribution over many seeds matches the computed one.
- **Stopping:** an end token as the first pick; end, stop string and limit on one token; a stop string across tokens and inside one;
  partial UTF-8; the limit inside a second tool call; an end token inside a call; joined events equal the whole reply for each cause.
- **Reuse:** on a made-up model and each template, a tool follow-up, a new user turn, and several tool turns followed by a new user
  turn, with reasoning kept, dropped and whitespace changed, and tool results reordered, marks on and off: the reused counts reported
  against a fresh run, and the replies equal.
- **Limits:** fixed vectors with banned, allowed and forced ids, greedy (including a row whose best token is banned, a penalized row
  and a row of only negative infinity) and sampled; a row with nothing admitted; a forced id outside the vocabulary; a forced id and
  the next draw; log probabilities of forced picks on rows that aren't finite.
- **Tool choice,** for each family on a made-up model, whole and streamed: `none` gives no call; `required`, a named function and an
  allowed set each give a call to a permitted name, against each competing end (a stop string in reasoning, a malformed closer, the
  length limit, `parallel_tool_calls: false`); a permitted call followed by an attempt at an excluded name; a budget too short to close
any call; with `parallel_tool_calls: false`, an unknown name attempted before an offered one under `auto`, and a first call closing on
the limit's last token; names `a` and `ab` offered together; a call with no arguments; a draft that would be accepted, across an opener.
- **Held picks:** a device-greedy prompt then a sampled request on it; a held pick under a different limit; greedy then a request for log probabilities; two choices of one
  prompt; a pick whose earlier point was evicted; an accepted guess followed by a new request ending at that boundary; a penalized
  request on a pick chosen without penalties: each against a fresh engine.

## Crates

| Crate | What changes |
| ---- | ---- |
| `rheon-tokens` (new) | Tokenizers, streaming decoding |
| `rheon-chat` (new) | Request types, the format and parser traits, the template format, Python-compatible JSON, stopping, tool choice, the runner |
| `rheon-sample` (new) | The chooser: greedy and sampled, limits, the portable `exp`, log probabilities |
| `arch-qwen4`, `arch-qwen35`, `arch-glm5` | A `chat` feature: the family's format, parser, and call opener, closer and name spelling |
| `rheon-sched-single` | Choosing with a request's settings and limits, held picks kept with them, scores kept with points; no drafts when sampling or limited |
| `rheon` | Ready-made engines take ends from the checkpoint; re-exports behind a `chat` feature |

Outside crates, each where it is the format's own implementation or a pinned algorithm, tested by the same fixtures as rheon's code:
`tokenizers` (`tokenizer.json`), `tiktoken-rs` (ranked BPE), `minijinja` and `minijinja-contrib` (templates), `serde_json` with
`preserve_order` (JSON), `rand_philox` (the draw; a device port is tested against it).

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | Fixtures, and the engine's chooser contract with greedy only | Fixtures for all three families; greedy unchanged through the new interface |
| 2 | `rheon-tokens` | The authors' ids on the corpus, all three families |
| 3 | `rheon-chat`: types, JSON, the template format; Qwen4's encoder | Prompt ids equal the authors', all three |
| 4 | Reading replies, streaming | The authors' parsed replies; GLM's round trips and documented outcomes |
| 5 | Stopping, limits in the greedy chooser on the host, tool choice, the runner, `examples/chat` | On a made-up model: replies end where they should; each tool choice holds; reuse reported on follow-ups |
| 6 | `rheon-sample` on the host, sampled limits, held picks and kept scores | Fixed vectors; same seed, same ids across cuts and resumes; changed-seed retries equal fresh runs |
| 7 | GLM-5.3-Flash and Qwen4 on the ready-made engines | Prompt ids, parsed fields, why each reply ended, usage and reused counts on a tool follow-up and a new user turn |
| 8 | Choosing on the device | The host's choices on the same scores and draws; measured |

## Not in this plan

The HTTP server ([plan 30](30-server.md)); several conversations at once ([helpers](09-helpers.md)); images and audio; constrained
decoding (grammars, JSON schemas, schema-valid tool arguments); guessing ahead with sampling or limits.
