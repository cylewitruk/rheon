# <Model or family>

<!-- Copy to docs/plans/NN-<name>.md, with NN the number after the highest ever used on main, closed plans included. Delete the
comments. Write in the repository's plain style: short sentences, tables, no narrative. The plan is open while something designed in
it isn't built; it closes in the change that moves its contracts into docs/design/ and its measurements into docs/benchmarks/, says
where what was still open went, and moves the links to it. -->

<What the model is, in two or three sentences, against the nearest family rheon already runs: what it keeps, what it adds. What this
plan adds, each as a capability other families can use.>

## What is right

<The reference: the authors' public code, its package and version (or repository and commit), the model types it covers. Each
comparison (another engine, a converted checkpoint) and what it is for: speed, a sanity check, an optional part's check. What runs the
model today and what doesn't.>

| Model type | <What differs between the types in scope> |
| ---- | ---- |
| | |

## The open checkpoint

<Each checkpoint in scope, at a pinned revision: its settings as `config.json` gives them (sizes, layer pattern, heads, experts,
contexts, optional parts), the defaults that apply where it omits a key, and its stored layout from the shard headers (dtypes,
integer buffers, fused or stacked tensors, compressed weights, how tables are spread across files). Its size per precision, and what
fits where on the hardware in scope.>

## The model

| | <This model> | <Nearest family> |
| ---- | ---- | ---- |
| <Part> | | |

### <New capability>

<What it computes, exact enough to implement: shapes, order of operations, where values round, edge cases (ties, empty inputs). Where
it lives (crate, trait), and which existing piece it generalizes, if any. When it changes a shared contract, checked against three
unlike families: which would use it, which wouldn't, why that is fine. Its speed questions: what to measure before choosing a form.>

## Crates

<The family's `arch-*` crate holds its model and, in its `family` module, its family and models for the builder with a preset; it
depends on `rheon`, and names no backend. The program's list of models gets an entry for each.>

| Crate | What changes |
| ---- | ---- |
| | |

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | | |

<!-- Each step below gets "### <Step> (step N, as designed)" when its design is reviewed, and "### <Step> (step N)" with what was
built and where tests ran, when it is adopted. What was measured is a record in the family crate's docs/, listed in its readme and linked from the step. -->

## Not in this plan

<What is left out, and why: variants, optional parts, comparisons that can't run yet.>
