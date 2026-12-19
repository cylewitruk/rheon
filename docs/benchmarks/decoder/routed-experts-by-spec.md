# Routed experts by spec

What describing routed experts cost and saved: the lines Qwen3.5's and Qwen4's crates lost and what a next routed family writes, and
Qwen4's speed and memory against `main` before the change (`72fbc49`). The change is `0c31f12` to `a806d05`
(#216, #217, #219 to #222); #218, between them, touched neither crate nor the decoder.

## Lines

Lines of code, `code` as tokei 12.1 counts it (no blank, comment or doc-comment lines), of each crate's Rust source and tests at
`72fbc49` and at `a806d05`; plain lines of its readme. Fixtures, which are generated, are left out. Made by:

```text
for r in 72fbc49 a806d05; do mkdir -p lines/$r && git archive $r crates examples/composed | tar -x -C lines/$r; done
tokei -f -t Rust lines/*/crates/rheon-arch-qwen35/src lines/*/crates/rheon-arch-qwen35/tests
tokei -t Rust lines/72fbc49/crates/CRATE/src lines/a806d05/crates/CRATE/src
```

| Crate | What | `72fbc49` | `a806d05` | Change |
| ---- | ---- | ---- | ---- | ---- |
| Qwen3.5 | Its model: choices, names, loading (`model.rs`, `spec.rs`) | 465 | 289 | −176 |
| Qwen3.5 | Its family for the builder (`family.rs`), which it didn't have | 0 | 54 | +54 |
| Qwen3.5 | Its config, chat format and `lib.rs` | 549 | 554 | +5 |
| Qwen3.5 | Source, in all | 1,014 | 897 | −117 |
| Qwen3.5 | Tests | 892 | 1,164 | +272 |
| Qwen3.5 | `README.md`, lines | 74 | 97 | +23 |
| Qwen4 | Source | 2,722 | 2,710 | −12 |
| Qwen4 | Tests | 4,912 | 4,953 | +41 |

Qwen3.5's tests gained its runs through the builder (`tests/builder.rs`, 271 lines in all), which it lacked; Qwen4's, experts read
from tensors in memory. What the families lost went to shared pieces, which also gained routed models composed in code and ranks that
compare specs; their source, the same count: `rheon-decoder` 8,112 to 9,771 (+1,659), `rheon` 6,458 to 7,249 (+791), `rheon-predict`
+144, `rheon-layers` +63, `rheon-experts` +21, `rheon-core` +19. Llama's crate didn't change (500).

What moved where:

- **Qwen3.5's loader** (its `Model`, and `load` reading each layer's mixer, router, shared expert and experts by name) became its spec:
  `rheon-decoder`'s `spec` loads each piece by its description (gated delta, gated attention, a feed scaled by a gate), lists the
  routed experts, their routers and names from the spec, and builds the model (`build_with`). Its routers' values went to
  `rheon-layers` (`moe::router_values`).
- **The builder's loading contract** for routed experts (names, catalog, routers, what records may run with) is `rheon`'s, once for
  every spec (`family::Specced`), so Qwen3.5's family is 54 lines.
- **Qwen4** loads its mixers and shared feed by Qwen3.5's descriptions (`LoadMixer`, `LoadFeed`), its routers' gates by
  `rheon::family::gates`, and opens its folder in `FromFolder`; its own loader builds the rest (streams, n-grams, the layer that
  guesses).

What a next family writes:

- **Composed in code, without a crate:** `examples/composed/tests/routed.rs`, a shift and attention with SwiGLU experts, writes its
  choices (`Routed`, 9 lines) and its spec (`spec`, 60, with the settings its tests vary), over `made::bare` (16: joins, ends, last
  norm, prefix).
- **A family with checkpoints, through the builder,** as Qwen3.5 now: its spec (`spec.rs`, 170: its choices 10, `spec` 63, its
  attention and route 34, imports 23, `catalog` and `load` 40) and its family (`family.rs`, 54: names, its experts' names and what its
  files hold, read from the spec, and its tag), beside its config and chat format (its config gained three lines, checking
  attention's type).

## Speed and memory

`rheon run --greedy` built alone at `72fbc49` (`before`) and at `a806d05` (`after`), the same ids in, the same settings and room,
measured as [`rheon` against the examples it replaced](../text/rheon-against-the-examples.md) was. Measured on an Apple M4 Pro
(48 GB) alone, macOS 27.3, on 2026-12-17, Metal; the file cache purged before every run.

- **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B@849378c8`, `bf16`) at its tuning on this host: 24 GiB for experts, read from escaped
  copies on two disks, an escaped matrix decoded into scratch first in products of 32 rows or more, its layer that guesses on. Qwen4
  is in part composed (above), so this measures the pieces it shares, not a whole spec.
  Decode: `01-short` (33 ids), 512 tokens, ms a token after the first eight rounds (the report's `ms_after_8`). Prompt: `02-long`
  (2,266 ids after a one-token warm-up, `--warm`), 32 tokens, its seconds (`prompt_s`).
- **Qwen3.5** waits for a checkpoint, and for `rheon run` to list it ([#165](https://github.com/cylewitruk/rheon/issues/165)):
  neither revision's `rheon` lists it, and `72fbc49` has no family for the builder, so the program can't run it before the change.
- **Llama's spec and the made-up dense model** aren't timed: `rheon run` lists no made-up family, and nothing outside tests writes a
  made-up Llama folder. Their tests give the bytes of the model made by hand (`crates/rheon-arch-llama/tests/builder.rs`,
  `crates/rheon/tests/composed.rs`).

A trial run of each program first, discarded; then four pairs, the order alternating. `before` and `after` are the medians of four
runs. A difference is the mean over pairs of `after`'s minus `before`'s, as a share of `before`'s median, with its 95% interval
(Student's t, 3 degrees of freedom). Peak memory is the process's peak footprint (`/usr/bin/time -l`'s `peak memory footprint`), the
range over the four runs.

| Case | `before` | `after` | Difference | Peak `before` (GB) | Peak `after` (GB) |
| ---- | ---- | ---- | ---- | ---- | ---- |
| Qwen4, decode (ms a token) | 46.37 | 46.41 | +0.07% (−0.18 to +0.33) | 32.65 to 32.66 | 32.65 to 32.67 |
| Qwen4, prompt (s) | 17.61 | 17.57 | −0.17% (−0.63 to +0.29) | 33.68 | 33.69 to 33.70 |

Answers: the same ids in every run of a case, trial runs included (`same-ids.py`); the same settings as read, and none unread (each
report's `settings` and `unread`).

What it shows: no slowdown of Qwen4 is found; both intervals include zero, decode's within ±0.33% and the prompt's within −0.63 to
+0.29%. Its peak footprint is a little larger after, in all eight pairs, by 3 to 20 MB; what held it isn't known, and a later
measurement detects no increase on `main` ([below](#where-the-larger-peak-went)). Not measured: Qwen3.5, the dense paths and two hosts.
Raw results: `qwen4-routed-spec-2026-12-17`.

### How it was run

Each revision built alone, then the runs, in Bash; `QWEN4` is the checkpoint's folder, `COPIES` its escaped experts' copies, `HOST4`
the host's settings file (whose `store.sources` names the copies on both disks), `OUT` a new folder:

```bash
mkdir OUT
for rev in 72fbc49 a806d05; do
  git worktree add --detach "build-$rev" "$rev"
  (cd "build-$rev" && cargo build --release -p rheon-cli) && cp "build-$rev/target/release/rheon" "OUT/rheon-$rev"
done

run() {  # arm (72fbc49 or a806d05), case, name
  sudo purge
  case $2 in
    decode) ids=01-short args=(--max-tokens 512) ;;
    prompt) ids=02-long args=(--max-tokens 32 --warm) ;;
  esac
  /usr/bin/time -l caffeinate -is "OUT/rheon-$1" run --model QWEN4 --experts COPIES --settings HOST4 \
    --set store.gib=24 --set model.guessing=true --set host.escaped_decoded_from=32 --greedy "${args[@]}" \
    --input-tokens "bench/prompts/reference/$ids.qwen4.tok" \
    --output-tokens "OUT/$2-$3-$1.tok" --report "OUT/$2-$3-$1.json" 2> "OUT/$2-$3-$1.time"
}

for c in decode prompt; do
  run 72fbc49 $c trial; run a806d05 $c trial
  for p in 1 2 3 4; do
    if (( p % 2 )); then order="72fbc49 a806d05"; else order="a806d05 72fbc49"; fi
    for arm in $order; do run $arm $c $p; done
  done
done
```

Per run: `jq .turns[0].ms_after_8` (decode) or `jq .turns[0].prompt_s` (prompt) of its report, and the `peak memory footprint` line
of its `.time`. Ids: `python3 -I .agents/skills/bench-protocol/scripts/same-ids.py A.tok B.tok` for every run against the first.

## Where the larger peak went

Peak footprint of `rheon run --greedy` built alone at `72fbc49` (before), `a806d05` (after) and `72a19f1` (`main` after
[Qwen4 became wholly its spec](qwen4-by-spec.md), and after other changes since, such as shorter keep-awake launches). Measured on an
Apple M4 Max (64 GB), one heavy run at a time, macOS 27.2, on 2026-12-19, Metal, Qwen4's fixed `Native`
arithmetic; the file cache not purged; every run at `nice -n 20`. Unlike the runs above: another host, experts read as stored rather than
from escaped copies, caches not purged.

- **Real:** Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B@849378c8`, `bf16`), read as stored from an external disk.
- **Made-up:** its text tensors' names, shapes and files, laid out by the authors' code (`transformers` 5.26.0) from its `config.json`:
  routed experts and n-gram tables zero, every other tensor random as the fixtures' generator scales it.
- Both: 24 GiB for experts, its layer that guesses on, `01-short` (33 ids), 512 tokens.

A trial run of each, discarded, then rounds of all three in rotating order: four on the real checkpoint, six on the made-up one. A
difference is the mean over rounds of the later revision's peak footprint (`/usr/bin/time -l`) minus the earlier's, in MB, with its 95%
interval (Student's t).

| Checkpoint | `a806d05` − `72fbc49` | `72a19f1` − `72fbc49` | `72a19f1` − `a806d05` | `72a19f1`'s median (GB) |
| ---- | ---- | ---- | ---- | ---- |
| Real | +3.20 (−0.50 to +6.89) | +0.50 (−2.63 to +3.62) | −2.70 (−3.92 to −1.49) | 32.4999 |
| Made-up | +2.32 (−0.34 to +4.98) | −0.72 (−2.85 to +1.41) | −3.04 (−6.54 to +0.47) | 32.5025 |

Answers: the same ids in every run of a checkpoint, trials included. The most threads sampled in a run (`ps -M`, every 0.5 s, not
necessarily at its peak), on the real checkpoint: 35 at `72fbc49`, 36 to 38 at `a806d05`, 36 at `72a19f1`.

What each piece holds, on made-up Qwen4s of the fixture's shapes through the builder (layer 0 copied into new layers, experts into new
experts, routers' rows tiled; hidden width 32, not varied), at 40 layers of 256 experts and the layer that guesses: Qwen4's tuning,
`store.gib=1`, a slot for every expert, its layer that guesses on; with guessing ahead, also `load.stay=false` and
`guesses.ahead=[4, 2]`. Host heap counted by a global allocator in a test, `72a19f1` against `72fbc49`:

- On the CPU, after building: +0.39 MB; at its peak while building: +0.69 MB; the same with guessing ahead. Of it, the store's eviction
  state (#240, #243) is 0.31 MB, and the resolved spec (its declarations, parts and resolution) +57 KB over the model it replaced; these
  grow with layers and experts, not with the hidden width. The catalog, the experts' names and the routers' `f32` copies, the model's and
  the guessers', are the same size at both (the routers' grow with the hidden width).
- On Metal, eight alternating pairs: its resources (`MTLDevice.currentAllocatedSize`) the same, 35.42 MB; the footprint after building,
  the difference of medians −0.80 MB, within the 6 MB spread of one revision's runs.
- At `a806d05` the counted heap is `72fbc49`'s to the byte. Code: `__TEXT` 0.11 MB larger at `a806d05` and 0.36 MB at `72a19f1`, the
  same `__DATA`.

What it shows: the larger peak after the change is seen again here (3.2 MB on the checkpoint, its interval reaching just below zero),
and `72a19f1`'s is 2.7 MB smaller than `a806d05`'s (−3.92 to −1.49), with no increase found over `72fbc49`'s (+0.50 MB, up to +3.62).
The test's counted heap shows none of it at `a806d05`; what held it isn't named. Not measured:
escaped copies, two hosts, the prompt. Raw results: `qwen4-footprint-2026-12-19`.
