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
   penalized score here (ties to the lower id), not by `BestTokens` (on the host, or the device's choice from step 8), and stops; with
   no candidate left, it fails.
3. **Temperature**: the largest remaining score is subtracted first, then each is divided by the temperature, in `f32`. A difference
   that overflows (scores near `±f32::MAX`) becomes negative infinity and is excluded: every quotient that isn't finite is excluded,
   and every finite one stays, signed zero included; the vectors pin this.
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
taking its last row; the bytes read and the step's time are measured. Choosing on the device comes after
([below](#on-the-device)), and must give the host's choices on the same scores and draws.

### On the device

Step 8. The step chooses its last scored row's pick by the arithmetic above, and the host reads one id in place of a row of scores.

- **A stage of its own.** After the passes, the engine inserts `Block::Choose` right after the stage that writes the trunk's scores,
  which are `Drive::result(plan, false)`, whether or not the plan also picks greedily. A round that decides in the step reads the pick
  at its landing, before the guessing layer runs; cuts and landings are found on the final plan. It writes the last row's pick and a
  status, two `u32`: 0 for a pick, 1 for a row with a NaN, 2 for nothing left, 3 for "choose on the host". It is only inserted when
  the step is scored and read (not `Need::Nothing`). `Block::Best` is unchanged: every row's greedy id. A guessing layer's head keeps
  what it reads today, scores or greedy ids. The model plans as it does today, so no family changes; decoder plans that pick aren't
  needed, and are left for later.
- **An op family, `ChooseTokens`** (`layers-base`): `chooses(chooser, dtype, width) -> bool`, and `choose_tokens(batch, dtype, width,
  scores, chooser, position, counts, out)`. `counts` is the reply's distinct ids with their counts, host data that the backend uploads
  and keeps until the batch resolves. It takes `rheon-sample`'s `Chooser`, so `layers-base` depends on `rheon-sample`, which depends
  only on `core`. `rheon-sample` gains `choose_counted`, a pick from counts that `choose` and the CPU's implementation both call.
- **Optional, as a slot.** `Engine<…, C = OnHost>`: `OnHost` chooses nothing on the device and needs nothing of the backend, so
  existing builders don't change. `OnDevice` lowers `Block::Choose` with `ChooseTokens`; `Option<OnDevice>` chooses on the device
  if it is `Some`, so a setting can decide when the engine is built. They are in `layers-base`, beside `Picker`. The ready-made
  engines take `Option<OnDevice>`, from `engine.choose_on_device`; `ready::routing` stays on the host for any backend, and
  `routing_on` takes a slot. The engine counts the picks the device chose and those it left
  to the host.
- **Which picks.** A sampled pick with no limit and no log probabilities, and `top_k` at most 1024. Above 1024, or with no `top_k`, the
  host chooses: a dispatch threshold, measured, not a refusal. Also a penalized greedy pick with no limit and no log probabilities,
  which is an argmax and needs no `top_k`. Plain greedy stays with `Block::Best`, or the host's best; limits, log probabilities and
  what the backend doesn't choose read the row, as now. A backend answers `chooses` for the dtype and width too.
- **One path a step.** The engine settles each step's path once, before planning: scores to the host, the device's greedy ids, a
  chosen id, or a bare forced id (which reads nothing). It is passed through `submit`, prefill's last chunk included. The position and
  the counts come from the reply's ids, committed and pending, before encoding. The trunk's scores are kept with the step and read
  only for status 3; a prompt's row read for status 3 is kept with its point, as the host's are, so a held pick is chosen again from
  it. A round that decides in the step reads the id and status at its landing, and checks them before it binds what
  follows. Status 1 and 2 are the host chooser's errors. A pick chosen with status 0 keeps no raw scores, so a held pick that doesn't
  fit is chosen again by reading again, as one the device made greedily is today.
- **The kernel** (Metal, CUDA) uses one threadgroup for the row, in `f32`, with no contracted products: Metal's `fp contract(off)`
  and `precise::divide`, CUDA's compile options (`fmad`, `ftz` and `prec-div` set for IEEE).
  - First, from the raw row: any NaN gives status 1, and the lowest raw +∞ is the pick.
  - Penalties at the counted ids: a rounded product, then two subtractions, `(score − frequency × count) − presence`. A penalized
    score that is NaN or −∞ drops out; only a raw NaN fails the row.
  - A penalized greedy pick is the argmax of the penalized row. A +∞ made by a penalty wins it, the lowest id first.
  - For a sampled pick, a +∞ made by a penalty leaves nothing finite after step 3, so status 2, as on the host.
  - It selects the top `k` by a radix select on 64-bit keys (the finite tempered score's ordered bits, with −0 as +0, then the
    complemented id), and sorts them by key in threadgroup memory. The keys are a total order, so any correct sort gives the host's order.
  - One thread then runs steps 5 to 7 over the at most `k` tokens, in order, with the portable `exp` and Philox ported line for line.
- **Subnormals.** Metal flushes `f32` subnormals to zero. This was measured on an Apple silicon GPU with the backend's options: a
  smallest-normal halved gives 0, and −1 divided by 10³⁸ gives −0. CUDA's kernels keep them. Where a flush could change the pick, the
  Metal kernel writes status 3 and the host chooses from the kept row. Each guard is tested so that a flush can't skip it: by
  magnitude, on bits read before any arithmetic, or on a result that is zero where its operands weren't. They cover:
  - a subnormal score, from its bits in the score type;
  - a temperature, penalty, top-p or min-p that is subnormal, from its bits on the host (`chooses` answers false);
  - an operand of a subtraction (a penalty's, or the largest's in step 3) that is nonzero with a magnitude below 2⁻¹⁰⁰; a nonzero
    frequency times a count of at least 1 can't underflow;
  - a nonzero difference whose tempered quotient has a magnitude below 2⁻¹²⁵, zero included;
  - a nonzero min-p whose floor has a magnitude below 2⁻¹²⁵, zero included.

  Weights and probabilities that flush can't change the pick: the weights' running sum starts at 1 (the largest's weight) and the
  probabilities' at the largest's, at least 1/k, so a subnormal term adds nothing to either.
- **The host's top-k** selects the `k` first (`select_nth_unstable_by`, on the same total order) and then sorts only those, in place
  of sorting the whole row. The picks don't change.

## Held against unlike families

The three families above write tool calls alike (a call token, then XML-like text). The contracts below are held against three
families that don't ([families](../design/families.md)), from their authors' public formats:

| Family | How it writes a turn | Fits | Doesn't, and why that is all right |
| ---- | ---- | ---- | ---- |
| gpt-oss | OpenAI's harmony messages, several per reply, separated by `<\|end\|>`: reasoning on the `analysis` channel, the answer on `final`, a visible preamble or a call on `commentary`; a call's header names `to=functions.NAME` (before or after the channel) and its JSON arguments end with `<\|call\|>`. Results come as a message from `functions.NAME`, with no call ids. Ends: `<\|return\|>`, `<\|endoftext\|>`, `<\|call\|>`. The authors publish an encoder and a streaming parser (the harmony library); the checkpoint's template renders one call per turn | Encoding as code; a reader on the header's ids (`<\|start\|>`, `<\|channel\|>`, `<\|message\|>`) with the header's text parsed, the end id telling a call from an answer; the turn's parts in order; limits computed from the header's state | No call ids: the runner links results to calls by id, and the family renders them by name and order. A history it can't render (several calls in one turn) is refused. Its limits are written when the family is added; until then, `auto` only |
| Llama 3.1, Llama 4 | Header ids per role. 3.1: a call as a JSON object in plain text (`name`, `parameters`) behind `<\|python_tag\|>` and ending with `<\|eom_id\|>` when the ipython environment is on, or a prompted `<function=NAME>{…}</function>` ending with `<\|eot_id\|>`; results in an `ipython` turn. 4: a list of Python-style calls in plain text, several at once; Meta's decoder keeps only the first | The template encoding, one named mode per checkpoint; a reader that recognises calls by the authors' text rule, holding the reply's start until it knows | Boundaries by id don't apply, and limiting a call written as free text needs constrained decoding: `auto` only, and `parallel_tool_calls: false` refused for Llama 4, whose calls come together. Fixtures name the mode and parser; returning all of Llama 4's calls where Meta's decoder keeps one is a recorded difference |
| Mistral | Its authors' encoder is code (mistral-common); tekken ranks (ordinary ids offset past the reserved specials) or SentencePiece. Calls: none in v1; `[TOOL_CALLS]` then a JSON array in v2 to v7; `[TOOL_CALLS]NAME[ARGS]{…}`, or `NAME[CALL_ID]ID[ARGS]{…}`, per call from v11, with no id in the stream from v13. Results in `[TOOL_RESULTS]`; reasoning in `[THINK]` (special) or `<think>` (text); ends `</s>`. mistral-common has an experimental reply parser for these layouts | Encoding as code; tekken into the ranked BPE, with the offset; from v11, call-header limits (`[TOOL_CALLS]` opens, `[ARGS]` or `[CALL_ID]` ends the name), native call ids kept where the stream has them | Before v11, `none` bans `[TOOL_CALLS]`; other limits need constrained decoding, as the calls are one JSON array |

So the contracts are: a family's encoding is a template or code, given each assistant turn's parts in order; its reader is its own, on
shared pieces, and sees the exact end id; its limits are its own computation, or none, and it declares which tool choices and
`parallel_tool_calls` settings it holds. Header shapes differ even among families with call tokens (DeepSeek-V3 writes a type and a
separator before the name; Kimi K2 writes the call id in the header and echoes it with the result), so the shared header computation
is a helper a family may use, never a requirement. Nothing here is built for these three; each is added with its own fixtures.

## The pieces

### Tokenizers (`rheon-tokens`, new)

- **`tokenizer.json`**, read by the `tokenizers` crate, the format's own implementation.
- **Ranked BPE** (`tiktoken.model` and its split pattern), read by `tiktoken-rs`'s core BPE, which takes the checkpoint's ranks,
  specials and split pattern, with no normalizer. Data segments are encoded with no specials; control tokens are added by id. Another
  file of ranks (Mistral's tekken JSON) is another reader into the same core.
- **SentencePiece-only checkpoints** (a `tokenizer.model` and no `tokenizer.json`) need a reader of their own, added with the first
  such family; nothing above changes for it.
- **Specials.** Encoding takes whether control tokens may appear. Qwen4's encoder never allows them in data; the templates are
  tokenized as transformers does, so a control token's spelling in a user's text becomes that token, as with the authors' code.
- **Streaming decoding.** An incremental decoder releases text only up to the last complete UTF-8 character; at the end, what is left
  is replaced as the authors' decoder does.

### Chat formats (`rheon-chat`, new)

The request types, the same for every family: messages (system, developer, user, assistant, tool results with their call ids); an
assistant turn holds its parts in order (reasoning, content, calls, as a reply wrote them, or reasoning, content then calls where a
client sends them by kind), each visible part with an optional phase (commentary, such as a preamble before a call, or the final
answer) where the family's reader tells them apart, with joined views by kind for encodings that take them so; call ids are kept, and every result is linked to
its call before encoding, so a family renders by id, name or order as its format does; tool definitions as JSON Schema with their key order kept, and encoding settings (reasoning effort,
thinking on or off, keeping earlier reasoning, and any other checkpoint-specific template argument, passed through). Tool-call
arguments arriving as JSON strings are decoded for templates that expect mappings.

A family's format implements:

| Item | Does |
| ---- | ---- |
| `encode(conversation, settings) -> Encoded` | The prompt's ids, ending with the generation prefix, and the family's own state for its reader: the prefix's ids, whether reasoning is on, the tools offered, its delimiters. A conversation the family can't render is refused |
| `holds(choice, parallel) -> bool` | Whether its limits can hold a tool choice with a `parallel_tool_calls` setting, tools offered; what it can't hold is refused before any reply. A request without tools is resolved before this check, needs no limit, and is always held |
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

1. **Structure, by the family's reader.** Where a family bounds a reply's parts with tokens of their own, special or merely added,
   they are recognised by their ids, never by their spelling, and text the model spells out in ordinary tokens is content; inside a
   tool call, the decoded text is parsed by the family's grammar. A family whose authors bound a part by text alone (Llama 3.1 writes a
   call as a JSON object in plain text) is read by its authors' text rule, and says so. The reader starts from the generation prefix
   (Qwen4's reasoning begins inside the prefilled `<think>`). `rheon-chat` gives the readers' shared pieces: id boundaries, held text,
   call assembly; each family's reader is its own.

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

**Streaming.** Content and reasoning are released per field as soon as the family's reader knows they can't be part of a boundary or a
call (for an id boundary, at once; for a call recognised by text, possibly not until the reply's text rules it out), and their text
can't be the start of a stop string or whitespace the family strips at a boundary; what is held is released or dropped by the family's
rule when the field ends. A tool call is released whole when it closes, while the reply may go on to another. Whatever ends the reply,
the released events, joined, equal the whole reply: content in several regions (before and after a tool call) is their concatenation.
transformers' Qwen3.5 fallback keeps only the last region in its whole reply while streaming all of them; rheon differs there on
purpose, and a fixture records it.

### Stopping

One contract for ending a reply, the same streamed or whole:

- **End tokens** come from the checkpoint once (`generation_config.json`, then the model's), and the engine's `ends` takes them; the
  ready-made engines pass them through. Qwen4's n-gram end, which its model uses internally, stays the model's. The engine returns an
  end token once: it counts as a reply token, its spelling isn't shown, and the reader is given that id and finishes. In some families
  an end id also closes a call (gpt-oss's `<|call|>`, Llama 3.1's `<|eom_id|>`): the reader decides, so a call whose arguments are
  complete is closed, and one cut short (truncated JSON, then `<|call|>`) is unfinished; why the reply ended follows from that.
- **Stop strings** apply to the text the reply would show (content, and reasoning when it is shown), after decoding. Text that could be
  the start of a stop string is held back across tokens; a match inside a token's text cuts there; the string isn't shown.
- **The limit** counts every generated id: reasoning, tool markup and the end token.
- **Precedence**, when one token ends the reply several ways: the end token, then the first-call stop (below), then a stop string,
  then the limit. So a first call that closes on the last token the limit allows ends the reply as a call.
- **Cut short.** On an end token, a stop string or the limit, what was released stays and isn't released again; held text that matched
  no stop string is released; an unfinished tool call is given once as raw text, marked unfinished; reasoning that was being released
  gets an unfinished mark.

### Tool choice

The runner turns a request's tool choice into each pick's limit. The limit comes from the family's `chat` feature, from its reader's
state, so a family whose calls are shaped differently computes its own. `rheon-chat` gives the computation below, for families whose
calls open with an id and a name header ([below](#call-headers)): Qwen and GLM here, and other families of that shape. A family that
computes no limits takes `auto` and requests without tools; its other choices are refused until it can hold them. A family whose end
id closes a call admits that id where the call can close, under `required` as under any choice.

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
- **Unlike shapes,** on made-up formats in tests: one whose calls are JSON objects in plain text with no call token (a synthetic shape, near Llama's: Meta's documented 3.1 JSON
  call has a `<|python_tag|>` boundary),
  taking `auto` only; one whose call names sit in an id-bounded header before the arguments and whose end token closes the call
  (gpt-oss's shape), with limits of its own. Each goes through its reader, streaming, stopping, tool choice and the runner, so the
  contracts are shown to hold them: a tool follow-up then a later final answer in the second; a valid and a truncated call each ended by
  the closing end id; a candidate call that turns out to be content holding a stop string; a preamble, then a call, then a follow-up, its phase kept and
  its prompt ids the same; on one family that holds `auto` only, a request without tools accepted and an explicit `none` with tools
  refused; reasoning counted across several messages.
- **Held picks:** a device-greedy prompt then a sampled request on it; a held pick under a different limit; greedy then a request for log probabilities; two choices of one
  prompt; a pick whose earlier point was evicted; an accepted guess followed by a new request ending at that boundary; a penalized
  request on a pick chosen without penalties: each against a fresh engine.
- **On the device:**
  - every fixed vector of `rheon-sample` that a backend chooses, and random rows over each score type, settings and seeds (a bounded
    number), through each backend's `choose_tokens`, against `choose`: the CPU everywhere, Metal on macOS, CUDA where there is a
    device; vectors with limits, log probabilities or subnormal settings are routed to the host (`chooses` answers false);
  - on Metal, the portable `exp` and the divisions on their own, against the host over a sweep with the reduction's ties: bit for
    bit where the host's result is normal, zero where it is subnormal; each guard by a vector that needs it, which gives status 3
    and the host's pick;
  - top-k on tempered scores that round to a tie: scores `[0, 1, 2²⁵]`, temperature 2²⁵, `k` 2 keep ids 2 and 0;
  - on the made-up GLM-5 and a made-up decoder model, sampled and penalized replies with choosing on the device and on the host: the
    same ids across cuts, resumes and held picks chosen again (a changed seed, log probabilities), against a fresh engine; status 0
    and status 3 at a landing that decides in the step; a changed seed at a prompt's status-3 point chooses again with nothing read
    again (`Read.again` 0);
  - a prompt scored at every row with a NaN only in a row before the last; errors at a landing and after the step;
  - the path that ran is asserted, with the host chosen at `top_k` 1025, with no `top_k`, and for an unsupported dtype.
- **Measured** (step 8): decode steps of a sampled reply on Qwen4, along the same token path, by the
  [protocol](../../.agents/skills/bench-protocol/SKILL.md). Three arms: the host sorting the whole row (as at the end of step 7), the
  host selecting, and the device, at the checkpoint's `top_k` (20) and at 1024. For each: the step's time, the bytes read back
  (scores, ids, a guess head's), the bytes uploaded (counts) and how often the device left a pick to the host. The device against the
  selecting host decides whether choosing on the device pays; the two `top_k` show the cost at the threshold, not where the two
  cross.

## Crates

| Crate | What changes |
| ---- | ---- |
| `rheon-tokens` (new) | Tokenizers, streaming decoding |
| `rheon-chat` (new) | Request types, the format and parser traits, the template format, Python-compatible JSON, stopping, tool choice, the runner |
| `rheon-sample` (new) | The chooser: greedy and sampled, limits, the portable `exp`, log probabilities; top-k by selection |
| `arch-qwen4`, `arch-qwen35`, `arch-glm5` | A `chat` feature: the family's format, parser, and call opener, closer and name spelling |
| `layers-base` | `ChooseTokens`, the op family that chooses on the device; `OnHost` and `OnDevice` |
| `core` | `Block::Choose` |
| `backend-cpu`, `backend-metal`, `backend-cuda` | `ChooseTokens`: the host chooser on the CPU, a kernel on the others |
| `rheon-sched-single` | Choosing with a request's settings and limits, held picks kept with them, scores kept with points; no drafts when sampling or limited; picks chosen in the step |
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

## Where it stands

Steps 1 to 8 are done.

- **Fixtures** (steps 1 to 4): every conversation of `rheon-chat`'s `conversations.json` renders and encodes to the authors' ids in all
  three families (transformers 5.26.0 for the templates and Qwen3.5's reader; the checkpoint's own code for Qwen4), and the replies
  read as the authors' readers read them. Two differences are on purpose and recorded in the tests: rheon joins a reply's content
  regions, where Qwen4's reader keeps the first and transformers' Qwen3.5 reader the last. Qwen3.5's template has no developer role, and GLM-5.3-Flash's renders nothing for one, so rheon renders a developer message as a system one in both. Tests that need a checkpoint's tokenizer are ignored where it isn't in the
  Hugging Face cache.
- **Choosing** (steps 5 and 6): the arithmetic on fixed vectors, Philox's published vectors, the portable `exp` within one ulp; through
  the engine on a made-up GLM-5: the same seed gives the same ids across cuts, resumes and a model that guesses ahead; a changed seed, a
  device-greedy pick, log probabilities, a second choice, a penalized request and an accepted guess each choose again as a fresh
  engine does. The runner's stopping, precedence and tool choices are tested on a made-up format with an engine that follows a script, and the contracts on two made-up formats shaped like the unlike families (calls as plain JSON text; a call's name in a header, closed by the end token).
  Ready-made engines take their end tokens from the checkpoint's `generation_config.json`.
- **Real checkpoints** (step 7), `examples/chat`, greedy, a tool offered, a reply of at most 256 tokens, three turns (the call, its
  result, a new user turn):

  | Model and host | Turn 1 | Turn 2 | Turn 3 |
  | ---- | ---- | ---- | ---- |
  | Qwen4-35B-A3B, 4-bit experts held, on an Apple silicon host (64 GB) | 214 prompt ids, a call `get_weather {"city": "Paris"}`, ended by `<\|im_end\|>` | 258 of 284 prompt ids reused, an answer | 364 of 388 reused, an answer |
  | GLM-5.3-Flash, 4 bits, experts read from disk, on an Apple silicon host (48 GB) | 199 prompt ids, a call `get_weather {"city": "Paris", "unit": "c"}`, ended by `<\|observation\|>` | 280 of 298 reused, an answer, ended by `<\|user\|>` | 346 of 362 reused, an answer |

- **Choosing on the device** (step 8): Metal's kernel gives the host chooser's pick on every fixed vector it takes, and in 648
  comparisons over 12 random rows of 1 to 248,320 scores in `f32` and `bf16` (each after a row with a NaN, with several seeds,
  choice indices and positions past 32 bits), on an Apple silicon GPU; the portable `exp` and the divisions are the host's bit for
  bit where the host's result is normal, and the guards hand back the rows they should, a penalty's 50 times over in every SIMD
  group. Through the engine, on the made-up GLM-5, Qwen4 and Llama (whose plans score every row of a chunk), replies chosen on the
  device are the host's across cuts, resumes, held picks, landings that decide in the step, and rows handed back. CUDA's kernel and its test are written; the test has run with the CPU in
  the device's place, not on a GPU. Measured on an Apple silicon host (64 GB), Qwen4-35B-A3B with 4-bit experts held
  (`examples/qwen4`, `store.gib=20`, preloaded), a 58-token prompt, sampled by the checkpoint's settings with seed 1, 160 tokens, ms a
  token over the calls after the first eight rounds, three runs an arm, arms alternating, warm:

  | Arm | `top_k` 20 | `top_k` 1024 |
  | ---- | ---- | ---- |
  | The host sorting the whole row, as at step 7 | 37.3 to 42.5 (one slow run; its median call 37.6) | 37.6 to 38.1 |
  | The host selecting the top `k` | 28.5 to 29.2 | 28.6 to 29.4 |
  | The device | 23.9 to 25.6 | 24.7 to 24.8 |

  Every run of both `top_k` gave the same 160 ids. The device chose all 160 picks of each timed run and handed none back; the host reads
  8 bytes a pick in place of a row of 248,320 `f32` scores, and uploads 8 bytes of counts (the reply has no penalties). The host chooser alone
  takes 2.5 ms a pick on that row with selection; the rest of the 4 to 5 ms isn't attributed (reading the row back and converting
  it weren't timed apart). So `rheon::ready::qwen4` chooses on the device (`engine.choose_on_device`); GLM-5.3-Flash's is off until measured.

## Not in this plan

The HTTP server ([plan 30](30-server.md)); several conversations at once ([helpers](09-helpers.md)); constrained decoding (grammars,
JSON schemas, schema-valid tool arguments); guessing ahead with sampling or limits; images and audio. Many open models take images, so
the request's content parts are an open set and `Encoded` is a type that can grow: a later plan adds image parts and the spans of a
prompt where their embeddings go, with the engine's read taking them (it takes ids only today), and text-only families don't change. Two different images can sit behind the same placeholder ids, so from then on a saved point
matches a prompt only up to the first input whose identity differs, not by ids alone.
