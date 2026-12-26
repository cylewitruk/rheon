# GLM-5 by spec

What making GLM-5 its spec cost and saved: the lines each crate lost or gained over the plan, and what moved where. The change runs
from `8b6d2f9` (before #392, which recorded the made-up model's bytes and the checkpoint's capture) to the pull request that removed
its hand loader, over #392, #394, #396, #399, #401, #403, #404, #405, #413, #422, #427 and #431. Its checkpoint's capture and its speed
against the loader, on two hosts, aren't measured yet.

## Lines

Lines of code, `code` as tokei 12.1 counts it (no blank, comment or doc-comment lines), of each crate's Rust source (`src`) and tests,
before and after each pull request of the plan, counted for each crate that it changed; other pull requests merged meanwhile are left
out. Fixtures, which are generated, are left out. Made by:

```text
for r in PR^ PR; do mkdir -p lines/$r && git archive $r crates | tar -x -C lines/$r; done
tokei -f -t Rust -o json lines/PR^/crates lines/PR/crates   # code lines summed by crate and by src or tests
```

| Pull request | What | GLM-5 `src` | GLM-5 tests | `rheon-decoder` `src` | `rheon-layers` `src` | Others' `src` |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| #392 | Its bytes and the capture recorded | +17 | +221 | 0 | 0 | `rheon-testing` +8 |
| #394 | Product limits retired | −295 | −533 | 0 | 0 | 0 |
| #396 | A spec's experts run by parts | 0 | 0 | +19 | +15 | `rheon` +33 |
| #399 | A route by a table of tokens | 0 | 0 | +83 | 0 | `rheon` +4, others +3 |
| #401 | Routes finished on the device for every runner | 0 | 0 | +80 | +119 | `rheon-experts` +17 |
| #403 | Weights chosen by profile in descriptions | 0 | 0 | +135 | 0 | 0 |
| #404 | A draft's join of two rows | 0 | 0 | +106 | 0 | 0 |
| #405 | Its delta and latent attention described | +269 | +478 | +8 | +10 | 0 |
| #413 | Norms per entry, feeds stacked as laid out | +2 | +274 | +49 | +4 | 0 |
| #422 | A spec model exact by its pieces | +2 | 0 | +91 | 0 | `rheon-testing` +124 |
| #427 | The fused route described, experts declared for their records | 0 | 0 | +74 | +1 | −1 |
| #431 | GLM-5 is its spec | +398 | +743 | 0 | 0 | 0 |
| This one | Its hand loader gone | −736 | −125 | 0 | 0 | 0 |
| All | | −343 | +1,058 | +645 | +149 | +188 |

Its crate's source lost 343 lines over the plan: the hand loader and its model (`model.rs`, `Glm<P>`, `Parts`, `Preset`, its
loading, catalog and routers, about 740 lines) and the product limits (about 300) went, and its spec and pieces described for any spec
came (`spec.rs`, `mixers/described.rs`, the family on `Specced`). What it lost went to shared pieces, whose source grew by 645 lines
in `rheon-decoder` and 149 in `rheon-layers`, beyond the 300 to 500 the plan expected; each is a piece any family can choose. Its
tests grew by 1,058 lines, most of them made while both models ran: the recorded bytes, its attention and feeds loaded by their
descriptions, and the spec's model against the hand loader's, which this change replaced by recordings and comparisons of its own
(`tests/oracle.rs`). `examples/foreign-expert`'s tests lost 166 lines, its own model against the hand loader's.

What moved where:

- **Its model and loader** (`Glm<P>`, `Glm5<B, P, S, D, T>`, `GlmRouted`, `load`, `load_routed`, the loader's weights by kind) are
  `Built` of its spec (`spec::Glm5`), its layout and its parts' numbers its spec's.
- **Its replaceable parts** (`Parts`, `Preset`, `GlmExperts`, `GlmRoute`) are the choices of a spec (`Glm5Choices<R, W, K, E>`), alike
  its preset's; `spec::spec_of` takes experts and a route of one's own.
- **Its catalog and routers** (`catalog`, `expert_names`, `routers`, `HostRouter`) are its records' spec's (`spec::catalog`) and
  `Resolved::routers`.
- **The hand model as the spec's oracle** became bytes its hand loader recorded at `7cdb46f`, where nothing else holds them: the route
  in parts on Metal, whose bytes there aren't the fused route's; a single pick by either route; layers that guess of a dense layer and
  without shared experts (`tests/fixtures/recorded`, `glm5_parted_metal`, `glm5_one_pick_*`, `glm5_other_drafts_cpu`, 7.2 MB). On
  the CPU, the route in parts gives the fused route's bytes, and on both, experts run on the device give those run from the host.

## On two hosts

Not measured yet: GLM-5.3-Flash's capture through the builder against #379's (`d99fefd7…`, `8b6d2f9`), and decode and prompt time
against the measurement's control, in pairs.
