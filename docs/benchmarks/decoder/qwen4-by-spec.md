# Qwen4 by spec

What making both of Qwen4's models its spec cost and saved: the lines its crate lost, and what a next family of several models
writes. The change is plan 48's step 4, from `93fc177` (before it) to `4950ce4` (#241, #242, #244, #245 and the pull request that made
Qwen4 its spec); #234, #235, #239, #240 and #243, between them, touched neither Qwen4's crate nor the decoder, though #240 and #243
changed how a full store of experts chooses what to evict, so speed is measured against `93fc177` with those two applied
([below](#speed-and-memory)).

## Lines

Lines of code, `code` as tokei 12.1 counts it (no blank, comment or doc-comment lines), of each crate's Rust source and tests at
`93fc177` and at `4950ce4`; plain lines of its readme. Fixtures, which are generated, are left out. `family.rs` holds its unit tests
in a module of its own, counted apart. Made by:

```text
for r in 93fc177 4950ce4; do mkdir -p lines/$r && git archive $r crates | tar -x -C lines/$r; done
tokei -f -t Rust lines/*/crates/rheon-arch-qwen4/src lines/*/crates/rheon-arch-qwen4/tests
tokei -t Rust lines/93fc177/crates/CRATE/src lines/4950ce4/crates/CRATE/src
```

| Crate | What | `93fc177` | `4950ce4` | Change |
| ---- | ---- | ---- | ---- | ---- |
| Qwen4 | Its model: choices, names, loading (`model.rs`; `spec.rs`, which it didn't have) | 865 | 341 | −524 |
| Qwen4 | Its family for the builder (`family.rs`, but its unit tests) | 371 | 235 | −136 |
| Qwen4 | `family.rs`' unit tests | 388 | 429 | +41 |
| Qwen4 | Its config, hash, chat format, `testing.rs` and `lib.rs` | 1,086 | 1,073 | −13 |
| Qwen4 | Source, in all | 2,710 | 2,078 | −632 |
| Qwen4 | Tests | 4,953 | 5,620 | +667 |
| Qwen4 | `README.md`, lines | 107 | 116 | +9 |
| Qwen3.5 | Source | 897 | 826 | −71 |

Qwen4's tests gained, over the step, the baselines its hand loader recorded (`tests/baselines.rs`, 342) and the checkpoint's capture
(`tests/checkpoint.rs`, 62); tests of the step's pieces through its model (`tests/model.rs`, +108); building of the spec in place of
the hand loader (`tests/common`, +126); and a migration's catalog of a layer that guesses of every kind (`tests/forms.rs`, +39). Its config lost the n-gram parts whose
rows the host gathers, which loading now records beside the resolved spec. Qwen3.5 lost the route, routers and expert names only
Qwen4's hand loader called, and gained its experts' and routes' descriptions as functions Qwen4 calls too. What the families lost went
to shared pieces, which also gained token parts, tables handed to loading, a layer that guesses in a spec, and dense specs through the
builder; their source, the same count: `rheon-decoder` 9,771 to 11,205 (+1,434), `rheon` 7,289 to 7,480 (+191), `rheon-layers` +3,
`rheon-states` +3. Llama's crate lost 24 lines (500 to 476), onto the builder's dense contract.

What moved where:

- **Qwen4's hand loader** (`load`, `load_routed`, `load_with_rows`, `load_dense`, its `Reader`, `layout` and `draft_layout`, its
  routers read by hand and the catalog of its own names) became its spec: one function of its config and `Home` for both models
  (`spec`), generic over a choice of its own (`Follows`) that says what differs, its token parts and what follows a mixer. Its
  descriptions of indexed attention, gated streams, n-grams and the join of its layer that guesses are `rheon-decoder`'s.
- **Its family's loading contract** (`ExpertSource`, `FromFolder`, `Routers`, `LoadRouted`, `LoadDense`) is `rheon`'s, of its spec
  (`Specced`), for both models. The family keeps its names, what a folder's tensors are read as, its options, tags, release, migration
  and chat; a migration's catalog is its spec's records (`records`), which declare the layer that guesses' experts without running it.

What a next family writes, as Qwen4 now: its spec (`spec.rs`, 315: its choices and model types, `Follows` for its two models, `spec`,
`records` and `catalog`, and its descriptions of streams, join, n-grams and indexed attention), and its family for the builder (`family.rs`, 235: names, reads, options and the guessing setting, tags, a release's sizes, `Specced` for both models,
its migration and text files), beside its config, hash and chat format.

## Speed and memory

`rheon run --greedy` built alone at three revisions, the same ids in, the same settings and room. Measured on an Apple M4 Pro (48 GB)
alone, macOS 27.3, on 2026-12-18, Metal; the file cache purged before every run.

- `before`: `93fc177` with #240's and #243's changes to a full store applied (`git diff 3a6111e^ 3a6111e` and `696ed51^ 696ed51`,
  `crates` and `bench`), so that eviction is the same in every arm.
- `PRs 1–3`: `main` at `7bb2456`, after the step's first pull requests (#241, #242, #244, #245).
- `after`: `bdbab7c`, the last pull request's code as measured (`4950ce4` with a fix to n-gram layers listed twice, which this
  checkpoint doesn't have).
- **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B@849378c8`, `bf16`) read as stored, not from escaped copies: 24 GiB for experts, its layer that
  guesses on, its tables on disk. Decode: `01-short` (33 ids), 512 tokens, `ms_after_8`. Prompt: `02-long` (2,266 ids after a one-token
  warm-up, `--warm`), 32 tokens, `prompt_s`.

Two runs. The first: `before` and `after`, a trial each, then four pairs in alternating order, decode and prompt. The second, decode
alone: a trial, then six rounds of all three in rotating order. A difference is the mean over pairs of the later arm's minus the
earlier's, as a share of the earlier's median, with its 95% interval (Student's t). Peak memory is the process's peak footprint
(`/usr/bin/time -l`), the range over every run of that arm in either run, trials included, also where a row's times come from one run.

| Case | Pairs | Earlier arm (median) | Later arm (median) | Difference | Peak, earlier (GB) | Peak, later (GB) |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Decode (ms a token), `before` → `after`, both runs | 10 | 71.65 | 71.70 | +0.89% (−0.26 to +2.04) | 32.406 to 32.409 | 32.401 to 32.406 |
| Decode, `before` → `PRs 1–3`, second run | 6 | 70.75 | 71.81 | +1.23% (−1.17 to +3.62) | 32.406 to 32.409 | 32.405 to 32.410 |
| Decode, `PRs 1–3` → `after`, second run | 6 | 71.81 | 71.30 | −0.68% (−1.42 to +0.07) | 32.405 to 32.410 | 32.401 to 32.406 |
| Prompt (s), `before` → `after`, first run | 4 | 36.30 | 36.26 | +0.04% (−1.27 to +1.35) | 33.082 to 33.084 | 33.076 to 33.079 |

Answers: the same ids in every decode run and every prompt run of all arms, trials included; the same settings as read, and none
unread. The scores of `tests/checkpoint.rs`' capture (a 15-token prompt, then 8 decode steps, the layer that guesses on, tables on
disk, the same host) are bitwise equal at `93fc177`'s loading (#241's first revision) and at `4950ce4`.

What it shows: no slowdown is found beyond the spread of repeated runs. None is detected from the last pull request against the ones
before it (−0.68%, the interval reaching +0.07%). Over the whole step decode's interval reaches +2.04%, and `before`'s own runs spread from 69.8
to 73.1 ms, so a slowdown of up to about 2% is neither found nor ruled out. None is detected in the prompt (+0.04%, −1.27 to +1.35). The largest peak footprint
observed is 3.05 MB smaller after in decode and 4.70 MB smaller in the prompt; a later measurement detects no increase in `main`'s peak over
its peak before routed experts became a spec ([measured](routed-experts-by-spec.md#where-the-larger-peak-went)). Not measured: escaped copies, two hosts, the dense model on its checkpoint, and what the resolved spec itself holds on it (on
made-up models, [measured](routed-experts-by-spec.md#where-the-larger-peak-went)). Raw
results: `qwen4-spec-2026-12-18` and `qwen4-capture-2026-12-18`.
