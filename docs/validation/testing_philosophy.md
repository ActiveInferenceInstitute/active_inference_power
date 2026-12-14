# Testing philosophy

The suite uses real NumPy arrays, SciPy distributions, seeded RNGs, actual
files, and the pinned `pymdp` agent. Mocks are prohibited because they
would test interaction shape rather than mathematical output.

The gate is:

```bash
./run.sh test-full
./run.sh types
```

Use `./run.sh test-fast` for the existing `not slow` selection without a
release-coverage claim. See the [gate run guide](../RUN_GUIDE.md).

## Reading the coverage report

Compare the raw `totals` in `coverage.json` with `quality.json` from the
same run. The producer uses these independent measurements.

| Quality field | Numerator | Denominator | Minimum |
| --- | --- | --- | --- |
| `line_coverage_pct` | `covered_lines` | `num_statements` | 95% |
| `branch_coverage_pct` | `covered_branches` | `num_branches` | 95% |

The producer multiplies each ratio by 100 and compares it before rounding.
Counts must be integers. A denominator must be positive and a numerator
must be between zero and its denominator. Missing or invalid measurements
stop the producer. The test run must also succeed and collect at least one
test. The collection count includes any skipped cases.

With branch measurement enabled, pytest-cov reports `percent_covered`
over statements and branches together. For example, 16 of 17 executable
lines and all 12 branch outcomes give a combined 28 of 29 (96.55%).
The line score of 94.12% fails the gate. Earlier reports could store
that combined value in the line field. Keep those receipts intact and
regenerate from current source before using a report for a new manuscript.

## Real generated fixtures

Tests consuming the session-scoped `generated_fast_bundle` fixture (including
indirect fixture dependencies) are marked `slow` during collection. They stay
in the unfiltered full suite; default feedback never generates that bundle.

Coverage must be accompanied by a non-zero collection count and a successful
quality snapshot. Add property tests for invariants (permutation equivariance,
monotonicity, bounded probabilities), hand-computed cases, invalid-input
branches, and at least one independent oracle where available.

When a test touches generated output, use a real temporary directory and the
actual generator. Do not weaken a test because a certificate is noisy; record
the Monte-Carlo standard-error band in the certificate instead.
