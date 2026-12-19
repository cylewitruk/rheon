# DeepSeek-V4.1 by spec

What making DeepSeek-V4.1 its spec cost and saved: the lines its crate and its builder adapter lost or gained, what moved where, and
what a next family with pieces of its own writes. The change is plan 48's step 5, from `72a19f1` (#253, which holds the baselines and
the checkpoint's capture) to `600c57b` (its hand loader gone, and what was left only for it), over #254, #260, #263, #264 and the pull request that made
it its spec. `600c57b` also holds #262 (a family's config given in code), which touched DeepSeek-V4.1's config and adapter; its lines are
told apart below.

## Lines

Lines of code, `code` as tokei 12.1 counts it (no blank, comment or doc-comment lines), of each crate's Rust source and tests at
`72a19f1` and at `600c57b`; plain lines of its readme, before and after this change. Fixtures, which are generated, are left out. Made by:

```text
for r in 72a19f1 600c57b; do mkdir -p lines/$r && git archive $r crates | tar -x -C lines/$r; done
tokei -f -t Rust lines/*/crates/rheon-arch-deepseek4/src lines/*/crates/rheon-arch-deepseek4/tests
tokei -t Rust lines/72a19f1/crates/CRATE/src lines/600c57b/crates/CRATE/src
```

| Crate | What | `72a19f1` | `600c57b` | Change |
| ---- | ---- | ---- | ---- | ---- |
| DeepSeek-V4.1 | Its model: choices, numbering, loading (`model.rs`; `spec.rs`, which it didn't have) | 654 | 683 | +29 |
| DeepSeek-V4.1 | Its pieces' running code (`attention/`, `ngrams.rs`) | 1,536 | 1,536 | 0 |
| DeepSeek-V4.1 | Its config, token map, `numpy.rs` and `lib.rs` (#262's `Config::validate`, +27; the hand loader's expert arithmetic, −6) | 551 | 572 | +21 |
| DeepSeek-V4.1 | Its `testing` module | 1,008 | 1,080 | +72 |
| DeepSeek-V4.1 | Source, in all | 3,749 | 3,871 | +122 |
| DeepSeek-V4.1 | Tests | 3,035 | 3,215 | +180 |
| DeepSeek-V4.1 | `README.md`, lines | 95 | 99 | +4 |
| `rheon` | Its family for the builder (`src/builder/deepseek4.rs`; #262, +9) | 227 | 102 | −125 |

Its crate's source didn't shrink: `model.rs`, which numbered states and values by hand, read its routers, its shared expert, its
streams' entries and its ends by hand and loaded its attention and n-grams, gave way to `spec.rs`, which describes its two pieces of its
own for any spec (`SparseSpec`, about 290 lines; `NGramsSpec`, about 160) beside its spec function (about 160) and its choices and types.
What it lost is in its adapter: 134 lines of its own loading contract, before #262 added 9. Its source and adapter but its `testing`
module, together: 2,968 to 2,893 (−75), or −111 without #262's 36. Its tests gained tests of its pieces loaded by their descriptions
and what they refuse (`tests/model.rs`, +253), and lost the arms of its hand loader.

What the families lost went to shared pieces, whose source grew: `rheon-decoder` 11,205 to 11,557 (+352: states and values by name,
hyper-connections described, a bias to pick by and a shared expert in the sum, `LoadCx::ids`), `rheon-layers` +26 (the hash's range
check, a residual's settings apart from its backend, routes on a bias), and `rheon` 7,561 to 7,776 (+215: #262's +268, the adapter's −134, and +81 for a rank's role in preparation,
the tokenizer a spec asks for and what ranks share of a folder).

What moved where:

- **Numbering states and values by hand** (`Numbers`, `layout`, `uses`) became names in its spec: a layer's window of its own, its
  group's entries (`entries.{s}`, written at their source, read in the step elsewhere), picks (`picks.{i}`) and candidates, numbered when
  the spec resolves (`rheon-decoder`, #254).
- **Its streams** (`hyper` as running settings, their entries and last merge read by hand, `mix_reads`) are `rheon-decoder`'s
  `HyperSpec`, `pre` carried among its settings (#260); `hyper` now gives that description.
- **Its routers, route and experts** (`router`, `routers`, `HostRouter`, `route`, `expert`, `expert_names`, the shared expert read
  by hand) are `ExpertsSpec`, `RoutesSpec` and a bias to pick by (`RouterSpec::pick`), its shared expert in the sum by its experts'
  arithmetic (#263); its catalog is its records' spec's.
- **Its attention** (`attention_params`, `Reader::attention`, `frequencies`) is its crate's `SparseSpec`, its output's first products
  row slices of one matrix, one rotation table a kind of layer; **its n-grams** (`Reader::ngrams`, the map and fill in `load`) its
  `NGramsSpec`, each table two planes opened apart and joined, the token map uploaded once (`LoadCx::ids`), the hash's range checked by
  `rheon-layers` (#264).
- **Its model type and loader** (`DeepSeek4<Q, H>`, `load`) are `Built` of its spec (`DeepSeek` names it), and **its adapter's
  loading contract** (`ExpertSource`, `FromFolder`, `Routers`, `LoadRouted`) is `Specced`: its spec, its records' spec for a rank that
  serves (`Specced::served`), the tokenizer it asks for (`Specced::TOKENIZER`) and the `quantization_config` ranks share
  (`Specced::shared`).
- **Its tests** that read the parsed config's numbering (`rheon/tests/deepseek4_cut.rs`, `tests/captures.rs`, `testing/whole.rs`)
  read names of the resolved spec. Its baselines hold the spec to what its loader recorded at `ec93601` (the fixture's readme says so), which `72a19f1`
  holds, unchanged; the builder's
  engine is held to its spec built directly.

What a next family with pieces of its own writes, as DeepSeek-V4.1 now: its spec function (`spec`, `records`, `catalog`, and what can
fail made a layer at a time before anything is declared), a description of each piece of its own (`Describe`, `Named`, its slot's
loading and `Compared`), and its family for the builder (names, reads, experts, options, tags and `Specced`), beside its config and
what its spec needs beside it (here a token map).

## Speed and memory

The greedy test (`the_checkpoints_greedy_tokens_are_printed` of `rheon/tests/deepseek4.rs`, which prints `timed`'s fields beside its
ids) built alone at `72a19f1` (`before`, the hand loader) and at `beeee44` (`after`, the spec, the hand loader gone; `600c57b`
changes no code it runs). Both revisions' test turns the GPU's keep-awake off; both were run with it on, as the tuning has it
(`host.awake=true`), by the same change to the test that `489602a` makes.
Measured on an Apple M4 Max (64 GB) alone, on 2026-12-19, Metal; DeepSeek-V4.1-Flash-1017 as the checkpoint stores it, read from an
external drive, 16 GiB of expert slots, its tables on disk, the file cache purged and a minute's rest before every run. Two prompts a
run, each then 64 tokens greedy: `01-short` (15 ids) and `02-long` (2,192 ids). A trial of each, then six pairs in alternating
order. Decode is milliseconds a token after the first eight rounds (`ms_after_8`), the prompt its seconds (`prompt_s`). A difference
is the mean over pairs of `after`'s minus `before`'s, as a share of `before`'s median, with its 95% interval (Student's t). Peak memory
is the process's peak footprint (`/usr/bin/time -l`), the range over the six runs of an arm.

| Case | Pairs | `before` (median) | `after` (median) | Difference | Peak, `before` (GB) | Peak, `after` (GB) |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Short prompt (s) | 6 | 9.12 | 9.12 | +0.98% (−0.98 to +2.94) | 29.252 to 29.261 | 29.216 to 29.220 |
| Its decode (ms a token) | 6 | 526.4 | 512.3 | −0.85% (−10.63 to +8.94) | | |
| Long prompt (s) | 6 | 220.65 | 220.68 | +0.02% (−0.06 to +0.10) | | |
| Its decode (ms a token) | 6 | 556.5 | 540.3 | −1.67% (−9.39 to +6.06) | | |

Answers: the same ids in every run of both arms, trials included.

What it shows: no slowdown is found. The prompts take the same time. Decode's intervals are wide (each arm's runs span about 486 to
582 ms a token), so a slowdown of up to about 9% is neither found nor ruled out; both lean slightly faster after. The peak footprint is
about 36 MB smaller after. The bytes the resolved spec holds weren't measured separately: each arm's peak footprint includes them, but
can't isolate them.

Kept asleep (`host.awake=false`, as the test had it before `489602a`), the GPU settles at a lower clock for a whole run in about one
run in four, at either revision, and decode then takes about 670 ms a token rather than about 605: its times split in two. On the
short prompt, 32 runs over the revisions between `72a19f1` and `beeee44` asked the store the same 2,560 times in the same order, loaded
the same 6,053 experts on demand and launched the same 5,293 command buffers; their time followed the GPU's clock (r = −0.99), and
the slow runs fell at every revision, the hand loader's included. That explains the split; it doesn't by itself rule out a small
effect of the revision. Raw results: `deepseek4-spec-2026-12-19`.

## The checkpoint's capture

`rheon/tests/deepseek4_capture.rs`, unchanged since `72a19f1`, writes every row's logits of each step of a fixed prompt through the
builder: the first 32 ids of `bench/prompts/reference/02-long.deepseek.tok`, 16 as the prompt and the next 16 one a step, 17 steps. Its
files at `72a19f1` (the hand loader) and at `65a3468` (the spec, its loader still beside it) are byte for byte the same, on an Apple
M4 Max (64 GB), Metal, with 16 GiB of expert slots and the tables read from disk. DeepSeek-V4.1-Flash-1017, `rheon-quant-fp`'s
`BlockFloat` as the checkpoint stores it.
