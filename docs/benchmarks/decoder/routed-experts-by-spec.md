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
+0.29%. Its peak footprint is a little larger after, in all eight pairs, by 3 to 20 MB. Not measured: Qwen3.5, the dense paths, two
hosts, and what the resolved spec itself holds. Raw results: `qwen4-routed-spec-2026-12-17`.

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
