# From a folder, text in and out

Running a model today means picking a program written for its family (`examples/qwen4`, `examples/glm5-flash`), handing it token
ids in a JSON file and reading ids back. The pieces for text exist: each family's chat format and tokenizer (`rheon-chat`,
`rheon-tokens`, [plan 29](29-text.md)), used by `examples/chat` (alone) and `rheon-serve` (over HTTP), each with its own `match` over
the families and its own copy of their setup. Nothing puts a family together from its folder in one place: the ready-made engines are
a module per family (`rheon::ready::{qwen4, glm5_flash}`), which [composition](../design/composition.md#builder) calls a stand-in for
a builder.

This plan builds the builder [plan 2](02-plain-engine.md#building-it) sketched, in the facade, over a new contract, the *family*:

```rust
let ready = rheon::Engine::builder()
    .with_backend(metal::Backend::new()?)
    .with_model::<Qwen4>(&folder)
    .with_settings(settings)
    .with_text()
    .build()?;                            // alone: every step's work happens here, in order
let reply = ready.reply_to("Write a haiku about rust.")?;
```

and one program, `rheon`, over the builder, whose prompts and replies are plain text by default. Engines keep speaking ids
([plan 29](29-text.md)): text is a step of the builder, and a build without text features builds none of it.

## Beside plan 37

[Plan 37](37-deepseek-v41.md)'s step 5 moves GLM-5 and Qwen4 onto pieces they share with DeepSeek-V4.1, inside their architecture
crates, with their outputs frozen first. This plan works a level above: it calls each family's loaders from the facade. So:

- **Its implementation starts after plan 37's step 5 lands,** on the loaders' signatures that step leaves. That step freezes GLM-5's
  bytes and Qwen4's picks; this plan reuses them where they cover the same engines, and freezes the ready-made engines' logits and
  ranks' behaviour itself.
- **Plan 37's step 8** (the real checkpoint through "the ready-made engine, serving") makes DeepSeek-V4.1 a family on this plan's
  builder, not a `ready::deepseek_v41` module, if this plan's step 2 has landed by then; else its module moves onto the builder
  later, as the other two do in step 2. The change that adds its adapter updates plan 37's crate table to name it.

## A family

A family is what turns a model folder into a model, and its text files into a format. Its traits live in the facade
(`rheon::family`), with an adapter for each family behind that family's cargo feature, next to the code each ready-made module has
today. Architecture crates don't depend on the facade and don't change.

**What every family is, apart from any backend:**

```rust
pub trait Family {
    const NAME: &'static str;                 // for `--family` and reports
    /// The whole typed root of its settings, as each ready-made module has it now, and its preset.
    type Settings: DeserializeOwned + Serialize;
    const PRESET: &'static str;
    /// Its config, as the arch crate parses it: the `Architecture::Config` of every model it loads.
    type Config: Clone;
    /// Whether `config.json` is this family's: its outer and inner `model_type` tags, matched here.
    fn tagged(config: &serde_json::Value) -> bool;
    /// Its config, by the arch crate's parser, whose errors are kept.
    fn config(config: &serde_json::Value) -> Result<Self::Config>;
}
```

**How it loads on a backend,** implemented for each family and backend that go together, so a family's own bounds on `B` (its op
families, `MoeCombine`, its route) are the implementation's, not the trait's:

```rust
/// A dense family: its model from the folder alone.
pub trait LoadDense<B: Backend>: Family {
    type Model: Drive<B, Config = Self::Config>;
    fn load(backend: Arc<B>, folder: &Folder<'_>, settings: &Self::Settings) -> Result<Loaded<B, Self::Model>>;
}

/// A family with routed experts: what it takes to make their catalog and store, then its model over them.
pub trait LoadRouted<B: Backend>: Family {
    type Experts: Experts;
    type Model<S: ExpertStore<B> + Send + Sync + 'static>: Drive<B, Config = Self::Config, Experts = Self::Experts>;
    /// The folder read once: its config as read (`Self::Config: DeserializeOwned + PartialEq`, compared between hosts) and as the
    /// settings change it, its weights' format, where its experts are read from (Qwen4's may be a folder of their own).
    fn prepare<'a>(folder: &Folder<'a>, settings: &Self::Settings) -> Result<Prepared<'a, Self>>;
    /// The values two hosts must share, beside the config (Qwen4: its activations' type as its tensors give it, and whether its
    /// experts come from a folder of their own).
    fn shared(prepared: &Prepared<'_, Self>) -> serde_json::Value;
    /// The expert records' names, and the catalog of the experts its folder holds, with those a peer `described` over them.
    fn expert_names(prepared: &Prepared<'_, Self>) -> Result<Vec<LayerNames>>;
    fn catalog(prepared: &Prepared<'_, Self>, described: Described) -> Result<Arc<ExpertCatalog<Self::Experts>>>;
    /// The routers a guesser reads, in the weights' format.
    fn routers(prepared: &Prepared<'_, Self>) -> Result<Routers<B>>;
    fn load<S: ExpertStore<B> + Send + Sync + 'static>(
        backend: Arc<B>,
        prepared: &Prepared<'_, Self>,
        parts: (Arc<ExpertCatalog<Self::Experts>>, S),
    ) -> Result<Loaded<B, Self::Model<S>>>;
}
```

`Loaded` is the model, its config and its first state. The routing constructor keeps its bounds (`BestTokens`, `ReadBack`, a cloneable
checkpoint, `MoeCombine`, the exchange and the experts' runner), on the builder's `build`. Migration and verification stay on the
routed adapter, as each module has them now.

**A detected folder picks an adapter, not a type:** Qwen4's routed and dense variants are different Rust models, so a Qwen4 folder
picks the routed or the dense adapter from its config before anything is built. GLM-5 and routed Qwen4 share an expert kind
(`Set<Swiglu, Affine, Own>`), so names, routers and migration come from the adapter, never from that type.

**Settings keep their roots.** Each family's settings type is its whole root, as now; the builder takes the sections it uses from the
adapter, and a family without a section (GLM-5 has no `load`) has none. The reader keeps preset, then host file, then each `--set` in
order, strict types, unread paths and the retired-key messages; existing host files read unchanged.

Which families join: Qwen4 (routed and dense) and GLM-5, whose ready-made modules move onto it, and Llama (dense, made-up, on the CPU),
the smallest composition that runs the same API. Qwen3.5 has a chat format but no ready-made engine yet.

### Held against unlike families

| Family | Fits | Where it differs |
| ---- | ---- | ---- |
| Qwen4 | Routed experts, a layer that guesses, n-gram tables read from disk, an encoder ported from its authors | Two adapters, routed and dense; its tables are a section of its settings; its experts may come from a folder of their own (`--experts`) |
| GLM-5 | An architecture of its own, not a `Decoder`; sigmoid routers; a template format | The routing rank may take expert descriptions from its peer before its catalog; nothing asked is about the model's insides |
| Llama | Dense: no experts, no guesser, no layer that guesses | `LoadDense` only; the hosts step doesn't exist for it |
| DeepSeek-V4.1 | FP8 and FP4 weights; an encoder its authors publish | Its weights' format is the model's business; its `Format` is a port |
| A base model without a chat template | | Chat fails naming the raw path below, which needs only the tokenizer |

## The builder

`rheon::Engine::builder()` is a typestate builder whose steps *collect* their inputs; `build` does the work, in the order it must
happen.

| Step | Takes | Exists |
| ---- | ---- | ---- |
| `with_backend(b)` | A backend | First |
| `with_model::<F>(folder)` | An adapter and its folder (with `--experts`' folder, where the family reads one) | After the backend |
| `with_settings(s)` | The family's settings; the preset's if not given | After the model |
| `with_text()`, `with_text_from(dir)` | Where its text files are: the model's folder by default | `F: HasText` |
| `with_tokenizer()`, `with_tokenizer_from(dir)` | Its tokenizer alone, for raw text | `F: HasTokenizer` |
| `routing(link)`, `serving(link)` | This rank's role among several, over a link to the others | `F: LoadRouted<B>` |

Terminals, each returning its own type: `build()` (alone, or the routing rank after `routing`) gives a `Ready`; `serve_experts()`
(after `serving`) gives a running server of this rank's experts, until the routing rank stops.

**What `build` does, in order:** read the settings; read and check the config, and prepare the folder; read the text files; for
several ranks, agree with the peers (the whole config, its parsed meaning, then the adapter's `shared` values), then take their
experts' descriptions; make the catalog, then the store (its settings' section, the preset's if not set); place, preload and let
layers stay; load the model and check that the engine's end ids (the settings' if given, else the model's, as the engine takes them)
are the format's, as sets; make the engine through `Engine::new`; tell the peers the placement. A failure at any step names it. Once
a link is up, a failure lets the peers go: before they are told the placement, as `ready::give_up` does; after, as a routing rank's
`finish` does. Tests: ends from `generation_config.json` that override the model's pass; a `--text` folder with other ends fails; a
routing rank failing its end-id check with a serving rank connected in one process, and the serving rank returning.

- **Missing steps.** `build` is defined on every state, bounded by `Given<Backend>` and `Given<Model>` on the state's markers; a
  marker for a step not taken doesn't implement it, and the trait's `#[diagnostic::on_unimplemented]` names the step to call. Steps
  that need another step's types exist only on states that have them. Each missing step, `routing` on a dense adapter and `build`
  after `serving` have compile-fail tests.
- **The observer** stays `()`, as the ready-made engines have it; a step for it waits for an observer worth threading through routing.
- **`Ready`** holds the engine and what a run reports (reads, room, marks, landings, table reads, guesses), as `Single` and `Lead` do
  now; with text or a tokenizer, those too.
- `rheon_sched_single::Engine::new` stays the plain engine's constructor; `rheon::ready::{routing, serving}` become the builder's
  internals.

**Scope.** The Metal presets move onto the builder through their adapters; what they share becomes the builder's, generic over the
backend where it already is (stores, placement, preloading, agreement). What is Metal's stays Metal's (`ready::metal`: GPU timing, the
keep-awake hold, allocator settings, the jaccl link). The CPU composition is the smallest that exercises the same API.

## Text

Three paths, each from what it needs:

| Path | Needs | In | Out |
| ---- | ---- | ---- | ---- |
| Ids | Nothing but the engine | Ids, read as they are; no chat format or tokenizing of the prompt (a model may still read what its own loading needs from its folder, as DeepSeek-V4.1 maps its n-gram tokens from its tokenizer) | Ids; also decoded as raw text if text files are given (`--text`) |
| Raw | The tokenizer (`with_tokenizer`) | Text through the tokenizer, control tokens' spellings read as those tokens (`Specials::Allowed`), no template | The ids decoded as the tokenizer spells them, control tokens included |
| Chat | The format (`with_text`) | One user message, or a whole conversation, through `rheon_chat::run` | Content, reasoning and calls, apart, as the family's reader gives them |

The format's defaults apply unless asked otherwise (Qwen4 thinks at its default effort; the checkpoint's generation settings choose,
sampling where they say so, with a seed the run reports). The program's options override the conversation file, which overrides the
defaults. `serve` takes the format and a factory of the engine apart, as `rheon_serve::router` does now, so the engine is still made on
the server's engine thread.

## One program

`rheon`, a binary crate (`crates/rheon-cli`):

```text
rheon run     --model DIR [--family NAME] [--role alone|lead|helper] [--experts DIR] [--text DIR]
              [--prompt FILE | --conversation FILE.json | --input-tokens FILE.tok] [--raw]
              [--output FILE] [--reasoning FILE] [--calls FILE] [--output-tokens FILE.tok] [--report FILE.json]
              [--max-tokens N] [--greedy] [--seed N] [--top-k N] [--warm] [--thinking LEVEL]
              [--settings HOST.toml] [--set path=value]...
rheon serve   --model DIR [--family NAME] [--role alone|lead] [--text DIR] [--experts DIR] … rheon-serve's options, unchanged
rheon migrate --model DIR --to DIR [--experts DIR] [--settings …] [--set …]
rheon verify  --model DIR --to DIR [--experts DIR] [--settings …] [--set …]
```

**Input.** `--prompt FILE` (or `-`, standard input, the default) is the user's turn as text, through the chat path; with `--raw`,
through the raw path. `--conversation` reads what `examples/chat` reads today, later turns (`then`) included. `--input-tokens` takes
the ids path. The three exclude each other. A `.tok` file is the ids in decimal, separated by white space; the
program writes one id a line, and reads a JSON array of ids too, so existing files work.

**Output.** Standard output (or `--output FILE`) is the reply's content and nothing else: text on the chat path, the decoded ids on
the raw path, and on the ids path the decoded ids if `--text` is given, else nothing. `--reasoning FILE` gets the reasoning, where
the family writes one. `--calls FILE` gets the calls, one JSON object a line: a read call's name, arguments as converted and each
argument's raw text, and what validation found; an unfinished or malformed one's whole raw text, marked so. A reply of calls only
writes no content. Calls with nowhere else to go are written to standard error, one a line, so none is lost. `--output-tokens` gets
every id the engine chose, the end token included.

**The report** (`--report`) is versioned and machine-read: the program's version and source revision; the family, role and folder;
the settings as read, and unread paths; the chooser as resolved (seed included); why the reply ended; the prompt's and every round's
times and the time a token after the first eight rounds; rounds, guesses checked and right; and the rank's counters (reads by source,
room, marks, landings, table reads, guessed experts, exchanges). It joins what the examples print now with `rheon_chat`'s report.

**Roles.** `alone` is the default. A serving rank reads no prompt and no text files, writes no reply, reports its own counters and
exits when the routing rank stops, or fails if the link does. A dense family refuses `lead` and `helper`, naming why.

**Family.** Each built-in family is asked whether the folder's `config.json` carries its tags (outer and inner `model_type`), and
the one that does parses it with its arch crate's parser, whose errors are kept. `--family` picks one instead, and its parser still
checks the folder. None, or more than one, is refused, naming what was found.

**Dispatch.** One `match` over the adapters built in, each arm the whole command monomorphized for its adapter, including `serve`,
whose HTTP library is already generic over its format and engine: `rheon-serve`'s `enum Ready`, matched on every forwarded call,
goes. A macro writes the arms from the facade's list.

**Platforms.** macOS runs every command on Metal. Linux runs `run` alone on the CPU, on a made-up dense folder in CI; expert-backed
runs on Linux and a Windows build are later work, each to name its family, command and check. CUDA isn't qualified here.

`examples/glm5-flash`, `examples/chat` and `examples/serve` go (`rheon-serve`, the library, stays). `examples/qwen4` keeps only
`qwen4-quantize` and the helpers it needs, until a migration writes 4-bit experts.

## Prompt sets

Measurements name their prompts as text, in the repository: `bench/prompts/<set>/NN-name.txt`, each a user's turn.

- **`reference`:** the 33-token and 2,266-token prompts that Qwen4's measurements read, kept as Qwen4 `.tok` files. Their ids decode
  to a whole conversation (its turns, role markers and generation prefix); the user's message is taken out of it, with the settings
  that made it, and the whole vector its encoding gives is compared with the kept ids, which a test checks. Where they differ, the ids
  stay the measurements' replay input, and the text is a new workload, named so.
- **`mixed`:** the 24 prompts of other kinds ([plan 6](06-loading-experts.md#measured-24-prompts-all-on-against-all-off-with-power),
  [plan 34](34-paletted-scales.md#measured-the-mixed-prompts)): 16 short questions and 8 that paste a source file, kept as the text
  the set was made from, with the GLM-5 ids plan 34 read; where a pasted file came from is recorded only where it is known. Each is
  read for anything private before it goes in.
- **GLM-5's ids.** Those 24 were tokenized for plan 34 outside the engine. Encoded through GLM-5's format now, they're compared with
  those ids, and the format with the checkpoint's template, apart. A difference changes nothing measured then (both arms read the
  same ids); it says which ids the set's text gives from now on.
- **The measuring skill** names the sets, and its scripts compare `.tok` outputs for "the same ids".

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | Freeze | Before anything moves (plan 37's frozen outputs where they cover the same engines): the ids and logits of every ready-made test and of the made-up folders below, alone and on emulated ranks of uneven budgets; the reference prompts as `.tok` per family, and their text where it is recovered, or a record that it isn't |
| 2 | Families and the builder | Qwen4 (routed and dense) and GLM-5 through the builder: every frozen output equal, ids and logits. Settings: an existing host file, a typo, a wrong type, a retired key, unequal budgets. Agreement: a real disagreement, a quantization or inferred-type mismatch failing before descriptions are taken, a routing rank holding part of its experts. On the CPU: a made-up Llama folder and a made-up Qwen4 folder through the builder equal to their engines made by hand; two Qwen4 ranks in one process (`rheon-transport-inproc`) equal to one, and the serving rank's stop and failure there. Compile-fail tests for each missing step, `routing` on a dense adapter and `build` after `serving` |
| 3 | Text | On small offline fixtures (a tokenizer and template written for the test, and the arch crates' existing format fixtures): a text prompt's ids equal ids derived from the authors' code, not only the format's own `encode`; the reader's content, reasoning and calls; the raw path with the template removed; the ids path with no text files; a folder without a template refused for chat, naming the raw path |
| 4 | `rheon` | On the CPU, in CI (the existing jobs, and one Linux run of the program on a made-up dense folder): every input and output option, `.tok` both ways, the end id in `--output-tokens`, calls with and without `--calls`; detection: flat and nested tags, a foreign tag on otherwise valid dimensions, a known tag with invalid settings, none, two, a family not built in, `--family`. `serve`'s library tests unchanged and a smoke test of the command; `migrate` then `verify` for each routed family, Qwen4 with `--experts`. On Metal, below |
| 5 | Prompt sets | The `reference` and `mixed` sets in, read for private details; the GLM-5 comparison; the skill and its scripts on `rheon` |
| 6 | The examples go | Nothing runs them; [crates](../design/crates.md), [composition](../design/composition.md#builder) (the builder, and the engine's six slots with the choosing one), [status](../status.md) and the [roadmap](../roadmap.md) say what replaced them |

**On Metal (step 4):** Qwen4 `bf16` alone and on two hosts (a serving rank in its own process over jaccl), and GLM-5 on two hosts,
each at its tuning: each family's reference `.tok` through `rheon --greedy` against the example it replaces, the same length and
warm-up on both arms (GLM-5's example has no warm-up, so neither arm warms), the same ids; then timed as the [measuring
skill](../../.agents/skills/bench-protocol/SKILL.md) says, alternating, four pairs each, decode (ms a token after the first eight
rounds) and the long prompt. The program adds nothing if each difference's 95% interval lies within ±1%; otherwise the result is
reported as it is, inconclusive or not.

## Steps 1 and 2, built

**The freeze.** Greedy picks and their top four log probabilities, from a ten-token prompt, of the ready-made engines on made-up
folders on Metal: Qwen4 with experts (every expert held, then room for twelve that land, guessing ahead) and GLM-5 (every expert,
then room for four). Each family's budgets gave the same bytes, so one recording a family holds every budget. Ranks are held to
one rank in one process on the CPU (below); the jaccl link needs two hosts, which step 4 runs. The reference prompts as `.tok`
move to step 5: they are the sets' inputs, read for private details there.

**The builder,** as above, but:

- `LoadRouted`'s model is over the builder's store, not any store; its prepared folder is the family's own type. Each family loads
  on the CPU and Metal through an impl for each, as the families' models name their states only for a backend.
- `routing` and `serving` take a connector, which makes the link once the backend is prepared, of the link's settings. The
  builder's links are `Requesting` and `ServingLink`: jaccl's lands replies where the GPU reads them, `rheon-transport-inproc`'s
  copies them. The routing rank links before it reads its folder, so that a folder that fails lets the other rank go.
- Qwen4's weights' format is made once known: from its own folder, or from the other rank's descriptions when its folder of experts
  holds none, so a quantization that the descriptions make moot isn't checked. Qwen4 without experts has its own settings root and
  preset, with no store.
- A folder of experts given to a family that reads none is refused. The ranks of Qwen4 that route or serve guess as `guesses`
  says, as the one alone did; its tuning guesses nothing, so its ranks run as before.
- The CPU says which products it reads (`Reads`): activations it computes in, and rounded weights only where scales and
  activations are `bf16`, as its products check, so the builder checks the same on every backend.
- The end-id checks come with text (step 3, below), and `tagged` with detection (step 4).

**Shown:** through the builder, the recorded bytes on Metal, for both families at every budget. On the CPU: made-up Llama and
Qwen4 folders give their engines made by hand; two Qwen4 ranks in one process give one rank's, with even and uneven budgets, and
with the routing rank's disks lacking layer 0's first four experts, which the other runs; the serving rank stops once the routing
rank does; two ranks guessing ahead give one rank's too. A Qwen4 without experts gives its engine made by hand. Ranks whose models
differ (a norm's epsilon) both fail, naming the settings; ranks whose model settings differ (the experts' bits), or whose inferred
activations differ (one rank's embedding in `f32`), both fail at the hello, before descriptions are taken. A routing rank whose
folder fails lets the other go, and one whose folder of experts holds none takes their storage from the other's descriptions. Settings: a host's file, a typo named, a wrong type and a
retired key refused. Each missing step, `routing` on a dense family and `build` after `serving` fail to compile, naming why.

## Step 3, built

**Text,** as above, but:

- `with_text` and `with_tokenizer` (and `…_from(dir)`) exist for `F: HasText` or `F: HasTokenizer` (`rheon::ready::text`), on
  a rank alone or the one that routes; `serving` exists only without them. GLM-5 and Qwen4, with experts and without, have both; Llama has a tokenizer only, its
  chat format not being ported. A step without text reads no text files, and the engine takes ids.
- The text files are read once the folder is prepared, before the ranks agree; a dense family reads its config as it loads its
  model, so its text files are read first. Once the model is loaded, before the engine is made, the engine's end ids (its
  settings', else the model's; `rheon_sched_single::Settings::ends_for`) must be the chat format's, as sets; the raw path has no
  format's ends to hold them to. A checkpoint's config with ends only in its `text_config`, as GLM-5's, gives them to both sides.
- The ready engines run conversations (`run`, `reply_to`) on the chat path and continue text (`complete`) on the raw path. The raw
  path's loop is `rheon_chat::complete`, beside `run`: the prompt through the tokenizer, control tokens' spellings as those tokens,
  choosing as the generation settings beside the tokenizer say unless asked otherwise (as the chat path's come from its text
  files), and the reply decoded as the tokenizer spells it, its end token left out; a prompt's read stopped when asked takes no
  decode.
- The fixture is a tokenizer written for the test, shaped as GLM-5's (its pre-tokenizer, decoder and added tokens over the 256
  bytes), with GLM-5's template; its expected ids are transformers'. Qwen4's authors' tokenizer numbers its control tokens after
  however many ranks its file has, and the port at 248,044, so a small file can't give their ids: Qwen4's are checked with the
  checkpoint's text files, when the cache has them.

**Shown,** on the CPU: every conversation of the shared cases through GLM-5's chat path has the ids transformers gives (a developer
message as a system one, as GLM-5's format renders it); a reply written by a scripted model comes apart into reasoning, content and
a call as GLM-5's reader reads it, through `run` and `reply_to`; a folder without a template is refused for chat, naming the raw
path, and the raw path reads the rendered text as the chat path's ids and replies the same ids, decoded as the tokenizer spells
them; a scripted reply's end token is in its ids and not its text, a limit of zero reads only, and a stopped read decodes
nothing; with no text files the engine reads those ids and replies the same. The generation settings' ends override the model's, on
both sides, and without them the text model's config gives both; text files with other ends are refused; a routing rank refusing them, with a serving rank connected in one process,
lets it go. `with_text` on Llama fails to compile, naming the raw path, as does text with `serving` in either order. With Qwen4's text files in the cache (on an Apple silicon
host), every conversation's ids through the builder are those its authors' code gives.

## Step 4, built

**The program,** `rheon` (`crates/rheon-cli`), as above, but:

- **Detection.** Each family says whether a `config.json` carries its tags (`Family::tagged`), reads it with its arch crate's
  parser (`Family::config`) and says whether that config is one it loads (`Family::fits`), which picks Qwen4's routed or dense
  adapter. `rheon::ready::detect` asks the families built in; with `--family`, only those of that name, the parser checking the
  folder either way. Built-in tags don't overlap, so no folder is two families; the refusal is there if one ever were.
- **Dispatch.** `Detected` is the facade's list; the program's `match` over it calls each command for the family's type. Each
  family's commands are implemented for each backend by one of two macros, routed or dense, as the facade's adapters are.
- **Running a ready engine.** `rheon::ready::builder::Ready` gives the program a built rank of either kind: its engine and text
  together, its counters for the report, and its link's once it has finished. `rheon::ready::Timed` times any path's reads and
  decodes. The ids path's loop is `rheon_chat::generate`, which `complete` uses.
- **Before the engine.** A run reads its input and opens its outputs before it builds the engine, so that what fails there
  fails before a rank links. Outputs are opened first, and a regular file is emptied only once they are seen to be apart from
  each other and from the files of the folders the engine reads (the model's, its experts', its text files', the store's
  sources); the files the engine writes itself (the store's recording, and the GPU times a Metal backend writes), made if they
  don't exist yet (and removed again if the check fails), are held apart from those too, on `run`, a serving rank and `serve`, whose
  traces are then made new. Their writers open them again by path: as the mapped files themselves, the paths are taken not to
  change while the program runs. Every path refuses a prompt its context can't hold.
- **Serving** reads the format once, for the server; the engine thread maps the tensors, builds the engine and checks its ends
  against that format (`rheon::ready::text::ends_agree`, which the builder's check uses), and keeps the tensors until the
  engine has finished. One generic wrapper replaces the example's `enum` of engines.
- **Options.** Each command refuses another's options. `--thinking off` turns thinking off and any other level is the format's
  reasoning effort, over the conversation file's; template arguments the file gives still reach the template as given. GLM-5's
  format now refuses thinking off and an effort other than `low`, `high` or `max`, where its template would think at `max`.
  The report's chooser is its fields, and each turn's ids and each call's round are in it. A serving rank writes its
  counters to `--report`, else standard error. Off macOS, the program runs `run` of a dense family alone on the CPU; the library
  runs every family on the CPU, for tests.
- **On Metal,** the roles on two hosts and the timed comparisons [below](#step-4-measured-on-metal). The examples stay until step 6.

**Shown,** on the CPU through the program's library, with the made-up GLM-5 and Qwen4 folders: a prompt from a file and from
standard input give the same ids, with the reasoning, the output ids and a report (version, program and revision, family, role,
folder, settings, each turn's chooser, finish, ids and times, and the rank's counters); a conversation runs its later turns; raw
text and the same ids, as lines or a JSON array, give the same reply, decoded with `--text` and not without; a model whose first
pick is its end keeps that id among the output ids; inputs that exclude each other are refused, and an input that can't be read
fails before the engine is built; `--output` writes the content, and `--warm` changes no id; outputs over the model's files, its text
files or the store's sources (a shard, a link to it) or onto each other (one name, or a link to a file not made yet) are refused,
as is a recording over either, and a sink that isn't a regular file is written, not emptied; a prompt longer than the context is refused on every path; the options
override the conversation's choosing; `--thinking` takes GLM-5's levels and refuses the rest; options of another command, and a
folder of experts that GLM-5 doesn't read, are refused. Calls go to `--calls`, else to
standard error, a malformed or unfinished one marked so. Detection: nested and outer tags, a flat config's text-model tag (no `text_config`, or a null one), a name of two adapters, none (naming
`--family`), a foreign tag (and its parser's error, named), a known tag over invalid settings, a family not built in. A dense
family refuses `lead` and `helper`; the CPU refuses them for a routed family. `serve` answers a chat completion. `migrate` then
`verify` for GLM-5, and for Qwen4 with `--experts`; a dense family has nothing to migrate. In CI, on Linux, the program itself
runs a made-up dense folder.

## Step 4, measured on Metal

`rheon run --greedy` against the example it replaces (`examples/qwen4`, `examples/glm5-flash`), each built alone at `2c3cf4b`, the
same binaries on both hosts (sha256 `f5411850…`, `a7a4967a…`, `0865c4a7…`), as `lead` and `helper` on two. Hosts: an Apple silicon host with 48 GB alone; on two, a 64 GB host
routes (its desktop in use, its file cache not purged) and the 48 GB host serves over Thunderbolt RDMA, its file cache purged before
every run. Each setup at its tuning: Qwen4-35B-A3B `bf16` (`Qwen/Qwen4-35B-A3B@849378c8`) alone at 24 GiB, escaped copies on both
disks ([plan 39](39-escaped-experts.md#the-48-gb-host-alone)'s C), and on two hosts at 33 and 31 GiB, plain copies, split 52/48,
every expert preloaded (its A), its layer that guesses on; GLM-5.3-Flash, 4 bits, paletted copies at 40 and 33 GiB, drafts on
([plan 34](34-paletted-scales.md#measured-two-hosts-decode)'s C). Each family's reference ids: Qwen4's `01-short` (33 ids, 512
tokens, no warm-up) for decode and `02-long` (2,266 ids after a one-token warm-up, 32 tokens) for the prompt; GLM-5's 283-token
prompt, 128 tokens, no warm-up, both numbers from that run. A trial run of each program first, discarded; then four pairs, the order
alternating. Decode is ms a token after the first eight rounds; the prompt is its seconds. A difference is the mean over pairs of
`rheon`'s minus the example's, as a share of the example's median, with its 95% interval.

| Setup | Decode, example | Decode, `rheon` | Difference | Prompt, example | Prompt, `rheon` | Difference |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Qwen4, one host | 44.42–45.16 ms | 44.30–44.44 ms | −0.62% (−1.98 to +0.75) | 16.33–16.35 s | 16.33–16.36 s | −0.02% (−0.18 to +0.15) |
| Qwen4, two hosts | 20.88–21.12 ms | 20.86–21.01 ms | −0.50% (−1.69 to +0.70) | 4.29–4.41 s | 4.29–4.40 s | −0.45% (−2.04 to +1.14) |
| GLM-5, two hosts | 92.68–96.15 ms | 92.73–94.27 ms | −0.39% (−3.93 to +3.16) | 11.81–11.97 s | 11.77–11.84 s | −0.53% (−1.79 to +0.74) |

- **The same ids in every run of a setup and kind, and the same guesses right** (239 of 271 for Qwen4's decode, 54 of 73 for
  GLM-5's); the same settings and room on each rank, paired peak memory within 0.04 GB; on two hosts, the same link counts (none
  lost).
- **By the rule above, the program adds nothing to Qwen4's prompt on one host;** the other five intervals reach past ±1%, so they
  are inconclusive. Every mean is below zero. The widest come from one slow run of either program (45.16 ms of the example's
  Qwen4 decode on one host; 96.15 and 94.27 ms in GLM-5's pairs).
- **GLM-5 decodes slower than plan 34 measured** with the same settings, room and guesses: medians of 92.9 ms a token (the
  example) and 93.1 (`rheon`) against 83.4. Plan 34's own build is as slow today (a median of 93.6 ms over three runs, against
  93.7 for today's, alternating): the slowdown also reproduces with plan 34's binary. A budget control implicates memory pressure on the routing host: at
  40 GiB the host compressed roughly 10 to 13 GB of memory a run, at 36 GiB at most 15 MB. One diagnostic run of plan 34's build
  at each, with GPU times and store recordings joined as plan 34 did, against plan 34's own (routing rank, per token):

  | Run | Decode, ms a token | GPU busy, ms | GPU idle after a commit, ms | GPU idle before local experts, ms | GPU idle before a combine that waits for the reply, ms |
  | ---- | ---- | ---- | ---- | ---- | ---- |
  | Plan 34, 40 GiB | 83.5 | 28.6 | 3.4 | 38.2 | 13.7 |
  | Today, 40 GiB | 101.4 | 28.5 | 31.8 | 31.9 | 24.1 |
  | Today, 36 GiB | 91.8 | 28.4 | 1.9 | 48.0 | 12.4 |

  Decode is after the first eight rounds; the other columns are over all 128 tokens. Idle after a commit is the GPU's idle time
  between a buffer's commit (or the previous buffer's end, if later) and its start, so it overlaps the two columns after it. The
  serving rank's work (28.6 against 29.2 ms a token) and the round trip between the hosts outside it (172 against 179 µs at the
  median) stayed as they were. At 36 GiB the late starts went, but with fewer slots (2,941 against 3,268) the time went to waiting
  for reads, and two plain runs took 92.0 and 92.7 ms; so a host with plan 34's room to spare is the likely difference, not
  shown. The 2.8% more reads (medians of 141.19 and 141.35 GB against 137.43) come with the same 23,188 expert requests, layer
  by layer.

Raw results: `p40-step4-metal`.

## Step 5, built

**The sets,** in `bench/prompts`, as above:

- **`reference`:** the two prompts' ids decode to one user's turn at Qwen4's defaults (reasoning effort `high`, no tools); that text
  through Qwen4's format gives the kept ids, every one, so the text and the ids are one workload.
- **`mixed`:** the 24 prompts' text is the user's turn of the conversations their GLM-5 ids were made from. Through GLM-5's format,
  each gives those ids with the template's system turn (`Reasoning Effort: Max`, 7 ids after `[gMASK]<sop>`) that the ids made
  outside the engine lack, and the format gives what transformers gives with the checkpoint's template. The kept ids stay plan
  34's replay input; the text through the format is that workload with the system turn.
- **What the pasted files are:** seven are the start of a file of the repository at one commit, named in the sets' README; one is a
  state of a file that no commit holds. Every prompt was read for private details.
- **The measuring skill** names the sets; `run-set.sh` runs a set through `rheon` as text or kept ids, and `same-ids.py` compares
  two runs' `.tok` files.

**Shown,** with the checkpoints' text files in the cache: the reference text gives its kept ids; the mixed text gives plan 34's ids
but for the system turn, and GLM-5's format gives the checkpoint template's ids through transformers (`tests/prompts.rs`, the
fixture from `tests/fixtures/prompts/generate.py`).

## Step 6, built

**The examples go,** as [step 4's comparisons](#step-4-measured-on-metal) allow: through `rheon`, the same ids, guesses and link
counts as through the examples, and every difference's mean below zero (Qwen4's prompt on one host within ±1%, the other five
intervals inconclusive). `examples/glm5-flash`, `examples/chat` and `examples/serve` are gone;
`examples/qwen4` keeps only `qwen4-quantize` and its helpers. `rheon-serve` stays a library, and the harnesses' configurations
moved beside it (`crates/rheon-serve/harnesses.md`), served by `rheon serve`. No script, skill or CI job ran the examples, the
measuring skill's having moved onto `rheon` in step 5.

**Docs:** [crates](../design/crates.md) names what is left of the examples; [composition](../design/composition.md#builder) names
the program over the builder, and the engine's six slots, where it chooses tokens (`OnHost` or `OnDevice`) among them; a migration is
`rheon migrate` in [experts](../design/experts.md) and GLM-5's preset; [status](../status.md) and the [roadmap](../roadmap.md)
mark the plan done.

## Not in this plan

- A dynamic adapter (`rheon-dyn`) and Python bindings: the program's `match` is the only runtime choice.
- Picking the backend at run time: one per platform.
- An observer step on the builder.
- Several conversations in one run, and a prompt set as one command: scripts loop over files.
- Writing 4-bit experts through `migrate`.
