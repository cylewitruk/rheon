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
| GLM-5 | An architecture of its own, not a `Decoder`; sigmoid routers; a template format | The lead may take expert descriptions from its peer before its catalog; nothing asked is about the model's insides |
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
lead failing its end-id check with a helper connected in one process, and the helper returning.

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

**Roles.** `alone` is the default. A helper reads no prompt and no text files, writes no reply, reports its own counters and exits
when the routing rank stops, or fails if the link does. A dense family refuses `lead` and `helper`, naming why.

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
| 2 | Families and the builder | Qwen4 (routed and dense) and GLM-5 through the builder: every frozen output equal, ids and logits. Settings: an existing host file, a typo, a wrong type, a retired key, unequal budgets. Agreement: a real disagreement, a quantization or inferred-type mismatch failing before descriptions are taken, a lead holding part of its experts. On the CPU: a made-up Llama folder and a made-up Qwen4 folder through the builder equal to their engines made by hand; two Qwen4 ranks in one process (`rheon-transport-inproc`) equal to one, and the helper's stop and failure there. Compile-fail tests for each missing step, `routing` on a dense adapter and `build` after `serving` |
| 3 | Text | On small offline fixtures (a tokenizer and template written for the test, and the arch crates' existing format fixtures): a text prompt's ids equal ids derived from the authors' code, not only the format's own `encode`; the reader's content, reasoning and calls; the raw path with the template removed; the ids path with no text files; a folder without a template refused for chat, naming the raw path |
| 4 | `rheon` | On the CPU, in CI (the existing jobs, and one Linux run of the program on a made-up dense folder): every input and output option, `.tok` both ways, the end id in `--output-tokens`, calls with and without `--calls`; detection: flat and nested tags, a foreign tag on otherwise valid dimensions, a known tag with invalid settings, none, two, a family not built in, `--family`. `serve`'s library tests unchanged and a smoke test of the command; `migrate` then `verify` for each routed family, Qwen4 with `--experts`. On Metal, below |
| 5 | Prompt sets | The `reference` and `mixed` sets in, read for private details; the GLM-5 comparison; the skill and its scripts on `rheon` |
| 6 | The examples go | Nothing runs them; [crates](../design/crates.md), [composition](../design/composition.md#builder) (the builder, and its five slots with the choosing one), [status](../status.md) and the [roadmap](../roadmap.md) say what replaced them |

**On Metal (step 4):** Qwen4 `bf16` alone and on two hosts (a helper in its own process over jaccl), and GLM-5 on two hosts, each at
its tuning: each family's reference `.tok` through `rheon --greedy` against the example it replaces, the same length and warm-up on
both arms (GLM-5's example has no warm-up, so neither arm warms), the same ids; then timed as the [measuring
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
- The end-id checks come with text (step 3), and `tagged` with detection (step 4).

**Shown:** through the builder, the recorded bytes on Metal, for both families at every budget. On the CPU: made-up Llama and
Qwen4 folders give their engines made by hand; two Qwen4 ranks in one process give one rank's, with even and uneven budgets, and
with the routing rank's disks lacking layer 0's first four experts, which the other runs; the serving rank stops once the routing
rank does; two ranks guessing ahead give one rank's too. A Qwen4 without experts gives its engine made by hand. Ranks whose models
differ (a norm's epsilon) both fail, naming the settings; ranks whose model settings differ (the experts' bits), or whose inferred
activations differ (one rank's embedding in `f32`), both fail at the hello, before descriptions are taken. A routing rank whose
folder fails lets the other go, and one whose folder of experts holds none takes their storage from the other's descriptions. Settings: a host's file, a typo named, a wrong type and a
retired key refused. Each missing step, `routing` on a dense family and `build` after `serving` fail to compile, naming why.

## Not in this plan

- A dynamic adapter (`rheon-dyn`) and Python bindings: the program's `match` is the only runtime choice.
- Picking the backend at run time: one per platform.
- An observer step on the builder.
- Several conversations in one run, and a prompt set as one command: scripts loop over files.
- Writing 4-bit experts through `migrate`.
