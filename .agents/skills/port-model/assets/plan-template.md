# Plan template

<!-- A plan is a tracker issue and a sub-issue for each step, as AGENTS.md's "A plan's life" says. Write in the repository's plain
style: short sentences, tables, no narrative; absolute links (https://github.com/cylewitruk/rheon/blob/main/...); no order tables or
progress, which the sub-issue list holds. Delete the comments. -->

## The tracker: `plan(<area>): <model or family>`

<What the model is, in two or three sentences, against the nearest family rheon already runs: what it keeps, what it adds. What this
plan adds, each as a capability other families can use.>

### What is right

<The reference: the authors' public code, its package and version (or repository and commit), the model types it covers. Each
comparison (another engine, a converted checkpoint) and what it is for: speed, a sanity check, an optional part's check. What runs the
model today and what doesn't.>

| Model type | <What differs between the types in scope> |
| ---- | ---- |
| | |

### The open checkpoint

<Each checkpoint in scope, at a pinned revision: its settings as `config.json` gives them (sizes, layer pattern, heads, experts,
contexts, optional parts), the defaults that apply where it omits a key, and its stored layout from the shard headers (dtypes,
integer buffers, fused or stacked tensors, compressed weights, how tables are spread across files). Its size per precision, and what
fits where on the hardware in scope.>

### The model

| | <This model> | <Nearest family> |
| ---- | ---- | ---- |
| <Part> | | |

### Crates

<The family's `arch-*` crate holds its model and, in its `family` module, its family and models for the builder. It depends on
`rheon` and names no backend. The program (`rheon-cli`) gets an entry for each model, its preset and the section for its options.>

| Crate | What changes |
| ---- | ---- |
| | |

### Not in this plan

<What is left out, and why: variants, optional parts, comparisons that can't run yet.>

## A step: `<area>: <what it builds or shows>`

<!-- When it is adopted, the pull request that finishes it closes it: its shared contracts go into docs/design/, the model's own into
its rustdoc, its bounds into docs/design/numbers.md, what was measured into a record where docs/benchmarks/README.md says (the family
crate's docs/ for the model itself), and what was built and where its tests ran into the family crate's readme state. -->

<The new capability, exact enough to implement: shapes, order of operations, where values round, edge cases (ties, empty inputs). Where
it lives (crate, trait), and which existing piece it generalizes, if any. When it changes a shared contract, checked against three
unlike families: which would use it, which wouldn't, why that is fine. Its speed questions: what to measure before choosing a form.>

**Needs first:** <steps or other plans' steps, by issue>.

**Shows it done:** <the test or measurement>.
