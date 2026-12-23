# Set tolerances

Specify a metric, scale, finiteness check and bound per operation, dtype and arithmetic profile.

- Measure spread on separate calibration inputs. Document the bound and rationale in the test and
  [family limits](../../../../docs/design/numbers.md#testing-and-conformance). Show a plausible bug fails it.
- Compare gathers and integer operations byte for byte. Require identical picks on identical scores with the
  same tie rule. Check computed scores and weights against their own bounds.
- Against the authors' code, a different pick is acceptable only if its score interval overlaps the cutoff.
  With equal absolute allowances the largest ambiguous gap is twice the allowance.
- Justify any row-specific exception and apply it only to that row.

These examples apply to the named ports only.

| Comparison | Metric | Bound |
| ---- | ---- | ---- |
| A made-up model's logits against the authors' code (Qwen4, CPU) | Absolute error / `max(1, abs(reference))` | First layer bit for bit, then layers/256 |
| The same, a converted checkpoint (Qwen3.5) | The same | layers/64, with 1/8 for row 3 in prefixes 3 and 4 only, after an exact router tie |
| A made-up model on Metal against the CPU (Qwen4, `bf16`) | Absolute logit error, of the largest reference logit | 1/16 with greedy picks agreeing where both rows' margins are clear |
