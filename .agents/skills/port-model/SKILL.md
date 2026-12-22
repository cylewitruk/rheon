---
name: port-model
description: Assess a new model family for Rheon, plan its port, or resume an approved port through real-checkpoint qualification.
---

# Port a model

Start at the current phase. For a resumed port, recover the accepted step, decisions and remaining authorization
from the step record and the assigned issue, its tracker and named dependencies. Read only the guides needed now.

| Task | Guide |
| ---- | ---- |
| Assess a checkpoint or plan a port | [Survey](references/survey.md) and, when drafting, [plan template](assets/plan-template.md) |
| Wire a family, preset, spec, rank or migration | [Family integration](references/family-integration.md), plus the composed pieces guide below for custom pieces |
| Add or generalize a piece | [New capability](../new-capability/SKILL.md) |
| Check composed arithmetic, rank comparison or exactness | [Composed pieces](../new-capability/references/composed-pieces.md) |
| Prove accuracy or preserve a loader's existing bytes | [Reference fixtures](../reference-fixtures/SKILL.md) |
| Implement an op on a GPU | [Device kernel](../device-kernel/SKILL.md) |
| Measure alternatives or a checkpoint | [Bench protocol](../bench-protocol/SKILL.md) |
| Prepare a review or check fixes | [Review procedure](references/review.md) and [checklist](references/review-checklist.md) |

## Scope and decisions

Use the agreed scope or the existing plan's tracker. The [step record](assets/step-record.md) covers reviewer,
autonomy, version control, downloads, machines, reference environment, comparisons and budget. Honor prior
decisions. Settle missing items before the step that needs them. Keep private details outside the repository.

For gated repositories the user accepts licenses and authenticates in their own environment. Never put access
tokens in prompts or files.

Bring the user decisions about model variants, optional capabilities and comparisons, changes to existing model
bytes, conflicting references, and unresolved contract or review disagreements. Confirm any unapproved downloads,
deletions, publication or machine use. A survey alone ends with a recommendation.

## Each authorized step

1. Follow [the plan lifecycle](../../../AGENTS.md#a-plans-life). Review the design until clean before implementing it.
   Revisit changes to the design with the reviewer.
2. Build on the CPU first against pinned authors' code. Before replacing an existing implementation, capture
   the original path's outputs and retained state. Compare the new path on the same steps.
3. Prove bug and invariance tests by reintroducing the failure. Run the applicable [CI checks](../../../.github/workflows/ci.yml)
   including outside crates and target-specific jobs. Report device coverage and checks needing other runners.
4. Review the round and resolve findings. After acceptance move shared contracts into the design, model contracts
   into crate docs and limits into [numbers](../../../docs/design/numbers.md#testing-and-conformance). Update the
   family README, [status](../../../docs/status.md), measurements and step record. Close completed steps through their PRs.
5. Continue within the agreed scope. Finish with the real checkpoint on each agreed topology. Record comparisons
   and unresolved hardware coverage separately. Leave waiting steps open.
