# Experiment 3: latent MoE (experts narrower than the trunk)

Worktree `.claude/worktrees/agent-abd0d3b21b97fe7e4`, base `ef9c4a0`, local commit `da4aa45` (test code only, unsigned, not pushed).
Everything ran on this Mac's CPU, with the CPU backend and made-up f32 weights. No non-test code was changed, and no probe patch was needed.

Sizes: trunk 32, latent 8 (1/4), expert inner 16, shared inner 24, 6 experts, top 2, 2 layers, decode of 2 rows.
Routing: sigmoid scores, a correction bias used only to pick, normalized top-k weights times 2.5. Experts and the shared expert are ungated relu².

Commands (from the worktree root):

```text
CARGO_BUILD_JOBS=6 nice -n 20 cargo nextest run -p rheon-decoder --test experts latent --no-capture
CARGO_BUILD_JOBS=6 nice -n 20 cargo nextest run -p rheon-parallel-expert --features testing --test latent --no-capture
```

Both pass: 1/1 and 2/2. Clippy pedantic lints on the new test file were not cleaned up; it is experiment code.

Files: `crates/rheon-decoder/tests/experts.rs` (`latent_experts_are_refused`) and `crates/rheon-parallel-expert/tests/latent.rs`.

## 1. The decoder refuses latent experts

Test: the existing Qwen3.5 decoder fixture, with experts at width 8 and the router still at 32 (`route.hidden == HIDDEN`). `Decoder::with_experts` fails:

```text
invalid config: layer 0's experts take rows of Activations { dtype: BF16, width: 8 }, not Activations { dtype: BF16, width: 32 }
```

The source is `Routed::check` (`crates/rheon-decoder/src/experts.rs:165-176`). It requires experts width == trunk width AND router width == trunk width. `check_parts` passes it the trunk rows (`decoder/mod.rs:1126-1129, 1149`). Even if that check were relaxed, four other decoder sites assume the experts read the trunk rows (see 4).

## 2. Below the decoder, the pass works at latent width unchanged

The test model's plan, per layer: `FeedForward(down) x→z`, then `Moe(z, route)→m`, then `FeedForward(up) m→u`, then `FeedForward(shared) x→s`, then `Add(u,s)`. The catalog is at latent width; the down-projection runs on the routing rank before the pass's stages. The pass is `ExpertParallel` with `serve` on in-process links. Expert e lives on rank e % ranks. Each link is wrapped so that it records every request (`unpack`ed) and its reply length.

- **Correct:** the one-rank output matches a host reference of the whole latent block within 1e-4. It is byte-equal to the output split over 2 and 3 ranks, at width 8 and at a trunk-width control (32), for both shared-expert positions. Each serving rank answered exactly one request per layer in which it owned a pick.
- **Bytes per request:**

| Width the experts run at | Row bytes per request (all rows of the step × width × 4) | Reply bytes per pick | Whole request, bytes |
| ---- | ---- | ---- | ---- |
| 8 (latent) | 32 per row | 32 | 96 (2 rows, 1–2 picks), 112 (3 picks) |
| 32 (trunk control) | 128 per row | 128 | 288 (2 picks), 304 (3 picks) |

  The row payload and the replies are exactly 1/4 of the trunk's. Fixed overhead (header plus 10 bytes per pick, padded to 16) is unchanged.
- **Every row goes to every peer:** the request carries every row of the step, not only the rows a peer's picks use (`request.rs:103`, `bytes[at..].copy_from_slice(x)`). This holds for both widths and is not specific to latent MoE.
- **Why it works:** every width the pass uses comes from the catalog. That covers the row check (`pass.rs:604-607`), the exchange (`pass.rs:652-654`, `715-720`), the combine (`pass.rs:813-814`) and `serve`. Early starts read the block's actual input and the catalog's width (`moe/cuts.rs:81-86, 195`). So the pass is width-agnostic as long as the `Moe` block's input is already at the experts' width.
- **Coverage gap:** in the 3-rank latent run, rank 2 owned no pick, so it got no request (2 rows × 2 picks is small). The 3-rank trunk-width control did send requests to both peers.

## 3. The guesser silently guesses nothing; results stay right

`Lookahead` guesses layer 1 from layer 0's rows, using `Gate<Sigmoid, Best>` with the correction bias. Distance-1 accuracy is measured, and the run uses 1 and 2 ranks.

| Gates, and the rows the guesser is shown | [hits, picks] at layer 1, 1 rank | Experts guessed, 1 rank | [hits, picks], 2 ranks | Experts guessed, 2 ranks |
| ---- | ---- | ---- | ---- | ---- |
| Trunk-width gates (the model's router), latent rows (what the pass shows today) | [0, 4] | 0 | [0, 4] | 0 |
| Latent-width gates (made up), latent rows (shows the mechanism is live) | [2, 4] | 2 | [2, 4] | 1 |
| Trunk-width gates, trunk rows (fed by a test wrapper, `Trunk<G>`) | [2, 4] | 2 | [2, 4] | 1 |

In every case the output is byte-equal to one rank's and matches the reference. The first row is the failure: no error and no log, just no guesses.

- **Cause:** `local()` hands the guesser the experts' rows (`pass.rs:620-624`, `guesses.saw(layer, x, ...)`). `Gate::best` then returns nothing for a row of another width (`rheon-predict/src/lib.rs:76`). The `Guesses::saw` contract says "`layer`'s router saw `x`" (`rheon-core/src/experts.rs:60`), and the pass assumes that what the router saw is what the experts read. The serving-side `serve_with` tells its guesser the same experts' rows.
- **What it needs:** the trunk row the router read. In a decoder plan that is the `Router` stage's input, `entered` (`decoder/mod.rs:1900-1905`). In the pass it is reachable at `run()` (`pass.rs:252`): `plan.producer(route)` gives the `Router` stage, and its `inputs[0]` is the trunk row. The pass would add that value as an extra input of `MoeLocal`, or of `Dispatch`, which already calls `guesses.picked`, and `saw` it there. When there is no router stage (routes given as inputs), it falls back to `x`.

## 4. Where the projections live, and what assumes trunk width

- **They must be plan stages on the routing rank.** The down-projection goes before `Moe`/`Dispatch` (its output is the block's `x`). The up-projection goes after `Moe`/`Combine`. The shared expert reads the trunk row and is added after the up-projection with `Moe{shared:false}` plus an `Add`. This is what the test does, and it works.
- **Why not elsewhere:**
  - *Inside an `ExpertPart` wrapper's `Moe` lowering:* once the pass splits a layer, `Moe` is replaced by `Dispatch`, `Exchange`, `MoeLocal` and `Combine`, which the pass's own lowerer handles (`pass.rs:248-343, 870-890`). A wrapper's projections would be skipped, and the pass would then refuse trunk rows at `check_bytes` (`pass.rs:607, 654`). A wrapper also can't name a latent value, because the plan's values are fixed (`Bindings::new(plan)`).
  - *On the serving rank:* it would send trunk rows (4× the bytes) and need the per-layer projections on every peer.
- **Pass assumptions about width:** none in the exchange or combine.
  - The shared-expert move (`pass.rs:289-291`) recognizes a shared expert only as a `FeedForward` right after `Moe` that reads `[x]`, the experts' rows. A latent shared expert reads the trunk row, so it is never moved beside the exchanges. The result is still right (the test asserts that it isn't moved and that bytes are equal), but its overlap with the exchanges is lost.
  - `Moe{shared:true}` / `Combine{shared:true}` add the term at the experts' width (`pass.rs:814`; `Sum::with`/`Sum::check`, `moe.rs:485-498`). That is wrong for latent MoE, where the shared expert is added after the up-projection; `shared_in_sum` must stay false.
- **Decoder assumptions** (each has to change for latent MoE):
  - `part_stages` emits `Router(entered)` → `Moe(entered, route)` → `[FF(entered) → Add]` (`decoder/mod.rs:1898-1921`). There is no projection stage. `Work::Experts(u16, Option<F>)` (`lib.rs:146`) has no room for projection weights, and `Model::Feed` is one type for both dense feeds and the shared expert.
  - `check_parts` → `Routed::check` checks experts and router against the trunk rows together (`mod.rs:1149`; `experts.rs:165-176`).
  - The decoder lowers an owned `Moe` with an output descriptor derived from the trunk width, `input_rows` (`mod.rs:781, 839-848`). `Routed::lower` allocates that (`experts.rs:200`), so latent rows would be miscounted or refused.
  - `accepts` → `shared_term` → `read_by_experts` requires that the experts read exactly the router's input (`mod.rs:1716`) and that this is a part's entered rows (`mod.rs:553-556`). A plan whose `Moe` reads `down(entered)` is refused at every `Moe`/`Combine` stage, even with `shared:false`.
- **Already width-neutral:** `check_shared` (`mod.rs:2024`) only asks whether the experts weigh their picks. The router pieces already exist and take the trunk width: `Parted<Sigmoid, Best, OfScores>` (bias for the pick only, `route.rs:295-308`; normalize and scale in `OfScoresParams`, `route.rs:368-377`). GLM-5 uses `Gate<Sigmoid, Best>` with a bias.

## 5. Ungated relu² experts

- **Nothing computes `down(relu(up x)²)` today.** The only expert kind outside tests is `Swiglu` (`rheon-layers/src/moe.rs:309`; its `Formula` is at `moe/parts.rs:175-198`). The fused kernels (`Own`/`MoeExperts`) are SwiGLU-only. The decoder's feeds are `Gated` (SwiGLU, `feed.rs:60`) and `Scaled` (`feed.rs:264`): there is no relu² dense feed for the shared expert.
- **The building blocks exist.** `Unary::Relu` and `Unary::Square` are at `base.rs:647-649`, with CPU (`math.rs:92-94`), CUDA (`base.rs:727-728`) and Metal (`elementwise.rs:33-34`) versions and CPU backward (`back.rs:416-424`).
- **A ~25-line test kind works.** `Relu2` implements `Expert` (two matrices `[I,H]` and `[H,I]`, no `weighs`) and `Formula` (`product(0)` → Relu → Square → `product(1)`). Run as `Set<Relu2, Dense, ByParts>`, it matches the host reference within 1e-4 and gives the same bytes on 1, 2 and 3 ranks. The same pattern is in the existing `Foreign` test kind (`tests/weights.rs:1037-1063`).

## Grades

| # | Finding | Grade | Where |
| ---- | ---- | ---- | ---- |
| a | A relu² expert kind, and a relu² dense feed for the shared expert | New functionality (expected); the kind plugs into an existing extension point | `moe.rs:309`, `moe/parts.rs:165-198`, `decoder/src/feed.rs:24,60` |
| b | Fused relu² expert kernels (`MoeExperts`) for speed | New functionality (expected) | `moe.rs` `MoeExperts`/`Own` |
| c | Running experts at a width other than the trunk's below the decoder | Existing extension point; works unchanged | `pass.rs:604-607, 652, 715, 813`, `serve.rs` |
| d | `Routed::check` ties experts width and router width to the trunk rows | Unnecessary contract requirement: the router should be checked against the trunk, the experts against the block's input | `decoder/src/experts.rs:165-176`, `decoder/mod.rs:1126-1149` |
| e | The decoder plan has no projection stages; `Work::Experts` has no projection weights | Change to shared infrastructure (decoder layout, plan builder, a block or sublayer for the projections) | `decoder/mod.rs:1898-1921`, `decoder/src/lib.rs:146` |
| f | The `Moe` output descriptor comes from the trunk width (`input_rows`) | Unnecessary contract requirement: take it from the catalog, as the pass does | `decoder/mod.rs:781, 839-848`, `experts.rs:200` |
| g | `accepts`/`read_by_experts` require the experts to read the router's input, and that to be a part's entered rows | Unnecessary contract requirement for latent MoE: it should allow a projection between them | `decoder/mod.rs:553-556, 1662-1716` |
| h | The guesser is shown the experts' rows as "what the router saw"; `Gate::best` silently returns nothing for another width | Change to shared infrastructure (pass: feed `saw` the router's input). The silent empty is worth a build-time width check: proposed, not added | `pass.rs:252, 620-624`, `rheon-core/src/experts.rs:60`, `rheon-predict/src/lib.rs:76` |
| i | The shared-expert move only recognizes a shared expert that reads the experts' rows | Unnecessary contract requirement: could move any `FeedForward` that doesn't depend on the block's output. Costs only the overlap, not correctness | `pass.rs:289-291` |
| j | A shared term in the sum (`shared:true`) is at the experts' width | Not a defect: correct for its families. Latent MoE must use `shared:false` plus `Add` after the up-projection | `pass.rs:814`, `moe.rs:485-498` |
| k | Requests carry every row of the step, not only the rows a peer's picks use | Observation, independent of latent MoE: a possible byte saving | `request.rs:103` |
