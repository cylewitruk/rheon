# rheon-cli

`rheon`, the program: give it a model's folder and it runs it from text to text (`run`), serves it over OpenAI's HTTP APIs
(`serve`), has a host work for another that runs one (`worker`), or migrates its experts to contiguous copies and reads them back (`migrate`, `verify`). Not published.

## Where it fits

The top of the stack: it builds every engine with the facade's builder (`rheon::Engine::for_model`), serves through
[`rheon-serve`](../rheon-serve), and names its models once, in a list in `src/lib.rs` that says how each loads, its text,
whether it migrates, the formats it is read in and its preset (in [`presets/`](presets), with the values for Metal in a file of their own):

| `--family` | Model | Loads | Text | Migrates | Formats | Preset |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| `glm5` | [`rheon-arch-glm5`](../rheon-arch-glm5)'s `Glm5` | Routed | Chat | Yes | `dense`, `affine` | `GLM5_FLASH` |
| `qwen4` | [`rheon-arch-qwen4`](../rheon-arch-qwen4)'s `Qwen4Moe` | Routed | Chat | Yes | `dense`, `affine` | `QWEN4` |
| `qwen4` | `rheon-arch-qwen4`'s `Qwen4` | Dense | Chat | No | `dense`, `affine` | `QWEN4_DENSE` |
| `llama` | [`rheon-arch-llama`](../rheon-arch-llama)'s `Llama` | Dense | Tokenizer | No | `dense`, `affine` | None |

A folder's model is detected from its `config.json`'s tags, or its family named with `--family`; its format from its tensors, or
named with `--stored-as`. [Text and serving](../../docs/design/text-and-serving.md#the-program) owns the program; the code is
[the crate's documentation](src/lib.rs).

## How it is used

Use `rheon --help` or `rheon run --help` for the options and `rheon --version` for the package version. Usage errors
go to standard error and exit with 2. A failed command exits with 1. With no input option or with `--prompt -`, a run
reads standard input. Repeated `--set` and `--alias` values keep their order.

```text
rheon run     (--model DIR | --config HOST.toml [--model DIR]) [--family NAME] [--role alone|lead|helper] [--backend cuda|vulkan] [--vulkan-device GPU] [--experts DIR] [--stored-as affine|dense] [--text DIR]
              [--prompt FILE | --conversation FILE.json | --input-tokens FILE.tok] [--raw]
              [--output FILE] [--reasoning FILE] [--calls FILE] [--output-tokens FILE.tok] [--report FILE.json]
              [--max-tokens N] [--greedy] [--seed N] [--top-k N] [--warm] [--thinking LEVEL]
              [--settings HOST.toml] [--set path=value]...
rheon serve   (--model DIR | --config HOST.toml [--model DIR]) [--family NAME] [--role alone|lead] [--backend cuda|vulkan] [--vulkan-device GPU] [--experts DIR] [--stored-as affine|dense] [--text DIR]
              [--id NAME] [--alias NAME]...
              [--address HOST:PORT] [--context IDS] [--queue N] [--body-limit BYTES] [--buffer CHUNKS] [--send-budget-ms MS]
              [--held N] [--sealing-key FILE] [--mark-prefix true|false] [--traces FILE] [--settings HOST.toml] [--set path=value]...
rheon worker  --config HOST.toml [--settings FILE] [--set path=value]...
rheon migrate --model DIR --to DIR [--family NAME] [--experts DIR] [--stored-as affine|dense] [--settings HOST.toml]
              [--set path=value]...
rheon verify  --model DIR --to DIR [--family NAME] [--experts DIR] [--stored-as affine|dense] [--settings HOST.toml]
              [--set path=value]...
rheon relay   [--settings HOST.toml] [--set path=value]...
```

Command lines from `tests/program.rs`, each with the made-up model's `--set`s:

```text
rheon run --model DIR --prompt prompt.txt --greedy --max-tokens 6 --output-tokens ids.tok --reasoning reasoning.txt
rheon run --model DIR --conversation conversation.json --output-tokens ids.tok --report report.json
rheon run --model DIR --prompt prompt.txt --raw --greedy --max-tokens 5 --output-tokens raw.tok
rheon run --model DIR --input-tokens lines.tok --greedy --max-tokens 5 --output-tokens got.tok --text DIR
rheon serve --model DIR --id made --address 127.0.0.1:0
rheon migrate --model DIR --to COPY --set migrate.encoding=plain
rheon verify --model DIR --to COPY --set migrate.encoding=plain
rheon migrate --model DIR --experts EXPERTS --to COPY --set store.gib=1
```

A conversation file is OpenAI's `messages` and `tools`, with settings beside them (listed in `src/conversation.rs`): `stop` is a
string or a list of them, `seed`, `top_k`, `logprobs` and `max_tokens` whole numbers from 0, and a null field is as if missing. A
field of another kind is refused by its path before anything runs.

`serve` listens on `127.0.0.1:8000` unless told, and answers `/v1/chat/completions`, `/v1/responses`, `/v1/completions`,
`/v1/models` and `/health`.

### Several devices and hosts

With `--config` a file says what the host is, and which devices run the model and its experts. Each host has its own. On one that has room
for some experts, `shelf.toml`:

```toml
name = "shelf"
memory_gib = 40
devices.gpu = { backend = "metal", memory = "host" }
ports.left = { to = "desk", rdma = { device = "rdma_en5" } }

leader = "192.168.1.10:7000"

[[serves]]
experts = "/models/glm"
on = "gpu"

[settings]
store.gib = 36
```

On the one that runs the model, `desk.toml`:

```toml
name = "desk"
memory_gib = 40
devices.gpu = { backend = "metal", memory = "host" }
ports.left = { to = "shelf", rdma = { device = "rdma_en5" } }

listen = "0.0.0.0:7000"

[model]
folder = "/models/glm"
on = "gpu"

[experts]
over = ["gpu", "shelf.gpu"]

[settings]
store.gib = 30
```

```text
rheon worker --config shelf.toml
rheon serve  --config desk.toml
rheon run    --config desk.toml --prompt prompt.txt
```

A worker stays, whatever becomes of its leader, until Ctrl-C. One host with several devices needs no other, nor `listen`:

```toml
name = "tower"
memory_gib = 48
devices.ada = { backend = "cuda", own_memory_gib = 7 }
devices.cores = { backend = "cpu", memory = "host" }

[model]
folder = "/models/glm"
on = "ada"

[experts]
over = ["ada", "cores"]

[settings]
devices.ada.store.gib = 5
devices.cores.store.gib = 32
```

The first part of a file is the host's [description](../rheon-cluster/README.md#how-it-is-used): its devices, and what its ports lead to. A
device's `backend` is `metal`, `cuda`, `vulkan` or `cpu`; one of three keys chooses a GPU. Without one, it is the driver's first:

| Key | Backend | GPU |
| ---- | ---- | ---- |
| `ordinal = 1` | `cuda`, `vulkan` | The driver's number for it, from zero. It can change |
| `kind = "integrated"` | `vulkan` | The only one that is built into the processor. `"discrete"` is the only one with memory of its own |
| `uuid = "GPU-5f3c1a2b-0d4e-4c6f-8a9b-1c2d3e4f5a6b"` | `cuda`, `vulkan` | The one with this UUID, as `nvidia-smi -L` or `vulkaninfo` prints it. It is the same for both |

The other keys:

| Key | Of | Says |
| ---- | ---- | ---- |
| `leader` | A worker | Where it joins |
| `[[serves]]` `experts`, `on` | A worker | The folder of the model whose experts it serves, and the device, or a list of them: `on = ["ada", "cores"]`, each with its own `devices.NAME` settings. With several, requests are copied from a link, also if a leader asks one alone. There is one at most. Also `family`, `stored_as`, `experts_from`, as the options say them for a leader (`--experts` is `experts_from`). A host that only passes on what others say has none |
| `listen` | A leader | Where others join. Needed if `over` names a device of another host, and refused if not |
| `also_wait_for` | A leader | Hosts that no cable says, such as one that passes messages on behind a switch |
| `[model]` `folder`, `on` | A leader | The model's folder, unless `--model` names one, and the device that it runs on. Also `family`, `stored_as`, `experts_from`, `text` |
| `[experts]` `over` | A leader | The devices that share the experts: `"gpu"`, one of the host's own, or `"shelf.gpu"`, another's. The model's alone, if left out. `{ device = "shelf.gpu", through = "left" }` chooses the port of this host that requests to another host's device leave through, for hosts that several cables connect |
| `[settings]` | Both | [Settings](#to-know), over the preset and under `--settings` and `--set` |
| `[settings]` `devices.NAME` | Both | Settings of one of the host's devices: its backend's section, `store`, `load` and `guesses`. In each layer they win over what that says for all |
| `[settings]` `cluster.join_s`, `cluster.connect_s` | Both | How long hosts are waited for, and networks: 300 s each. A worker waits for its leader for as long as it takes, and has the second alone |

- **The devices that `over` names share about evenly,** whatever the preset has for `placement.helper_share`. Say it in `[settings]` for
  another split, or `placement.weights = { "shelf.gpu" = 2.0, cores = 1.0 }`, or `placement.uses` and `placement.rooms`.
- **`networks`** in the description says which kinds a host connects, the preferred first: `jaccl-routed`, for any number of hosts, and
  `jaccl-pair`, for the two at a cable's ends. All of them, if left out, in that order. The leader's order counts.
- **What nothing reads is refused** by its path, as is a device or a host that isn't there. `--role`, `--backend` and `--vulkan-device` are
  refused beside a file, which says them.
- **Once the engine is built,** `run` and `serve` say on standard error how many experts are assigned to each device, and over which networks. The report
  has it as `experts`, and each device's work under `link.exchanges`. Once `run` or `serve` has ended in order, a device of another host has
  there, as `served`, what its worker says that it did: `jq '.link.exchanges["shelf.gpu"].served' report.json`.
- **A worker writes a line of JSON for each session** with a leader: `served` with what each of its devices did, by name under `devices`, `unasked`, or `lost` or `refused` and why. It exits with
  0 once it is stopped, and with 1 if something of its own is wrong or it can't go on. A second Ctrl-C ends it at once.
- **Joining is for networks that you trust:** it isn't encrypted, and asks nobody who they are.
- Paths in a file are from where the program is run, as those on its command line.

### Two hosts without a file

The serving host runs `rheon run --role helper` and the routing host `run` or `serve`
with `--role lead`; on macOS they link over Thunderbolt RDMA as JACCL's environment says (`JACCL_RANK`, `JACCL_IBV_DEVICES`,
`JACCL_COORDINATOR`).

Over a routed set, on any number of hosts of either platform, every rank of the graph is started with `JACCL_RS_ROUTED=1`, `jaccl-rs`'s
`JACCL_RANK`, `JACCL_IBV_DEVICES` (the physical graph) and `JACCL_COORDINATOR` (rank 0's address on the management network), and
`RHEON_ROUTED_GENERATION`, the same on every rank and changed between attempts. `RHEON_ROUTED_PEERS` lists a rank's logical peers by
`jaccl-rs` rank: the lead's, the helpers it asks, in the order it numbers them; each helper's, the lead's; a rank that only forwards
names none and runs `rheon relay`, which reads no model. `link.router_cpu` keeps a CPU for the set's router on Linux, out of the
rank's own threads; `link.mapped`, `link.routed_frames` and `link.measure` are the set's too. Ranks of mixed platforms keep
`build.validation` strict, as trusting skips the agreement on arithmetic.

The lead needs a backend that runs the whole model. A helper on a routed set can use a backend
that serves only its experts.

### Linux Vulkan

Build with `cargo build --locked --release -p rheon-cli --features backend-vulkan`.

For standalone inference, set `MODEL` to a checkpoint folder and `SETTINGS` to the
model's settings file, including the expert budget where applicable. Use Native
arithmetic. The HTTP server needs a model with chat support.

```sh
target/release/rheon run --backend vulkan --model "$MODEL" --settings "$SETTINGS" --input-tokens prompt.tok --greedy --report run.json
target/release/rheon serve --backend vulkan --model "$MODEL" --settings "$SETTINGS" --vulkan-device integrated
```

The [forward checks](../rheon-backend-vulkan/README.md) run before loading weights.
The run report and the server's startup event on stderr identify the adapter in
`device`. The listening address can appear before the engine is ready. The GPU can
select greedy tokens. Sampled or penalized choices stay on the host even with
`engine.choose_on_device`. The report records this in `device.sampled_tokens`. Hardware qualification is pending.

A Vulkan rank can run alone or serve experts. Use another backend for a lead.
In a `--config` host file, assign Vulkan devices to expert serving. Use the standalone
`--backend vulkan` commands above to run or serve a whole model.
On a helper of a routed set (`JACCL_RS_ROUTED`), set `MODEL` to the checkpoint folder and
`SETTINGS` to a settings file with the helper's `store.gib` budget. Then run

```sh
target/release/rheon run --model "$MODEL" --role helper --backend vulkan --vulkan-device integrated --settings "$SETTINGS"
```

`--vulkan-device` accepts `integrated`, `discrete`, a UUID or a number, which counts integrated and discrete
GPUs in Vulkan enumeration order from zero. Omitting the option selects zero. If no GPU matches, or several do,
the run fails and lists the GPUs. It also fails on an incompatible GPU. Enumeration order can change. Check `rank.device` for the index, device UUID, name,
type, vendor and device IDs, driver name and raw API and driver versions. The report
also includes `settings.vulkan` with the requested tuning. The lead routes and combines. Use compatible affine experts with BF16 rows, fused 4-bit products
and hidden and intermediate widths divisible by 256. See [device requirements and settings](../../docs/design/backends.md#vulkan-expert-serving).
An explicit selection fails if unavailable. The default backend stays the same.

### Linux CUDA

Build with `cargo build --locked --release -p rheon-cli --features backend-cuda`.
Select `--backend cuda` on `run` (alone, lead or helper) or `serve` (alone or lead).
After [device qualification](../rheon-backend-cuda/README.md#run-on-one-cuda-device),
run with `MODEL` set to the checkpoint directory.

```bash
target/release/rheon run --backend cuda --model "$MODEL" --input-tokens prompt.tok --greedy
target/release/rheon run --backend cuda --model "$MODEL" --role helper
```

A helper needs a model with experts and a matching lead. With `JACCL_RS_ROUTED`,
use the routed configuration above. Otherwise a direct pair uses the existing JACCL
environment. A CUDA rank copies both channels through host memory. A Metal peer can still
receive directly on the small channel. Use matching JACCL versions.
Linux Thunderbolt RDMA requires the experimental `tb_uc` driver. CUDA and the hardware link await testing.

### Settings from Rust

The library reads the same settings files as the program. Each section of a file is a type in `rheon_cli::settings`, with a method that
returns the configured engine part. [`bench`](../../bench)'s replay of a store and the families' tests on real checkpoints use it:

```rust,ignore
use rheon_cli::{
    presets,
    settings::{Layers, metal, store},
};

let mut settings = Layers::new()
    .toml(presets::QWEN4)
    .toml(presets::QWEN4_ON_METAL)
    .change("store.gib=24")?
    .settings()?;
let gpu = settings.section::<metal::Tuning>()?.driver();
let cache = store::Tuning::read(&mut settings)?.cache();
```

| Section | Configures |
| ---- | ---- |
| `[model]` | The model's options (GLM-5 and Qwen4) |
| `[engine]`, `[build]` | The engine's builder |
| `[tables]` | Where a model's tables are kept |
| `[store]`, `[load]` | The cache that keeps experts, in the layout named by `store.layout` |
| `[guesses]` | Which experts are loaded ahead |
| `[placement]` | Which rank or device runs which experts |
| `[link]` | The links between hosts |
| `[cluster]` | How long hosts wait for each other, with `--config` |
| `[migrate]` | `migrate` and `verify` |
| `[metal]`, `[cuda]`, `[vulkan]` | The backend's driver |

An option that a file leaves out keeps the engine's default. To support another family, add its preset and, if it has options, a module for
its `[model]` section.

## State

- **Built:** the six commands; chat, raw and ids paths; `.tok` files both ways (ids one a line, or a JSON array); a versioned
  report with the build's revision; detection; every role, over a two-host link or a routed set.
- **Tested** on the CPU over made-up folders (`tests/program.rs`): every input and output, detection, the roles a model refuses,
  `serve` answering a request, `migrate` then `verify` for GLM-5 and Qwen4 with experts, and a lead, two helpers and a relay over a
  routed set in one process giving one rank's ids (on Linux too, a router's CPU kept apart). From files (`tests/program/hosts.rs`), in one process
  too: a leader that comes three times to a worker behind one that only passes on, two devices of one host, and what is refused. Not tried
  on real hosts, nor on GPUs.
- **Real checkpoints, on Metal (Apple silicon):** Qwen4-35B-A3B `bf16` on one 48 GB host and on two, and GLM-5.3-Flash in 4 bits
  on two, give the ids and guesses of the programs it replaced. In elapsed time (decode's per token, the prompt's whole) every mean
  difference from them is below zero; only Qwen4's prompt on one host is shown to be within ±1%, the other five comparisons are
  inconclusive. Three agent harnesses completed tool turns over `rheon serve` on GLM-5.3-Flash, alone on a 48 GB host and on two.
- **Measured:** [`rheon` against the examples it replaced](../../docs/benchmarks/text/rheon-against-the-examples.md) and
  [agent harnesses](../../docs/benchmarks/serving/agent-harnesses.md).
- **Open:** DeepSeek-V4.1 isn't in the list ([#339](https://github.com/cylewitruk/rheon/issues/339)), nor
  Qwen3.5, whose family has no chat format joined to it nor a migration ([#165](https://github.com/cylewitruk/rheon/issues/165)). GLM-5.3-Flash's folder and two hosts
  through today's builder ([#130](https://github.com/cylewitruk/rheon/issues/130)). `migrate` doesn't quantize yet:
  `examples/qwen4` (`qwen4-quantize`) writes Qwen4's 4-bit experts.

## To know

- **Platforms.** On macOS every command runs on Metal. By default on other Unix `run`, alone, of a dense model, on the CPU, and any rank over a
  routed set (`JACCL_RS_ROUTED`), on the CPU. Linux also offers explicit CUDA and Vulkan selection. `relay` runs anywhere. Off Unix the program exits at once, as the builder isn't there.
- **From a file.** Select devices with backends enabled in the build. For Vulkan, host files assign expert-serving work.
- **Roles.** A dense model runs alone. `serve` is `alone` or `lead`; a helper runs `rheon run --role helper`; a rank that only
  forwards runs `rheon relay`.
- **Reports.** `serve` writes a line to standard error when it listens, and one with what its links counted (for a lead) when it
  ends; `relay` writes one line to standard output when the set has closed.
- **Settings** are layered: the model's preset, then `--settings HOST.toml`, then each `--set`, in order. A host adds its own
  `store.gib` and `store.sources`. The report lists what nothing read.
- **Each backend has its section,** `[metal]`, `[cuda]` or `[vulkan]`, which tunes its driver: `--set metal.keepalive_us=50` keeps an Apple
  GPU awake, and 0 lets it sleep. What a preset says for a backend is layered only where that runs.
- **Experts of unlike sizes.** `--set store.layout=arena` gives each expert room of its own size, not of the largest
  ([an arena](../../docs/design/experts.md#packed-slots)). `equal` is the default, and best left for experts of one size. `sized` has slots
  of a few sizes and reads no `store.gib`: a settings file lists them, under `[store]`, as
  `sizes = [{ kib = 7680, slots = 500 }, { kib = 13824, slots = 900 }]`. The largest has to hold the largest expert.
- **Placement by use.** A lead's report counts how often each expert was picked, in the layers it split:
  `jq .rank.picks_layer_expert_count report.json > uses.json`. Given back as `--set 'placement.uses="uses.json"'`, with
  `placement.rooms=[N, …]`, how many each rank is given this way, the most picked go to the first ranks with room, and the rest are
  placed as without counts. Recording with `placement.helper_share=1.0` counts every layer of which a helper holds an expert.
- **What can fail early does:** input is read and outputs are opened before the engine is built; an output that is one of the
  model's files, or another output, is refused before any file is emptied.
- **The model's files are mapped** (`Checkpoint::map`): they mustn't change while the program runs.
- **The revision** in a report is `git rev-parse HEAD` when the program was built, marked `-dirty` if the tree differed; edits not
  yet staged don't rebuild it, so the mark can lag.
