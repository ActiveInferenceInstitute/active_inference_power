# GNN conformance

[`gnn conformance (pinned)`](workflows/ci.yml) is the display name of job key
`gnn-conformance`. Its source of truth is
[`models/gnn-pin.json`](../models/gnn-pin.json), schema
`gnn-importer-pin/v1`, pinning
`ActiveInferenceInstitute/Generalized_Notation_Notation` at tag `v2026.12.12`,
version `2026.12.12`, commit `20989d4af4b57e8afcce95bf1106c8ccf980c253`,
with parser entry point `gnn.parsers.markdown_parser:MarkdownGNNParser`.

Hosted GitHub Actions is currently unavailable for the organization, so the job
does not run; the evidence is a local `./run.sh gnn` with
`ACTIVE_INFERENCE_POWER_GNN_ROOT` set to a provisioned pinned checkout.

The job clones that repository at the pinned tag into
`../Generalized_Notation_Notation`, asserts the checkout's `HEAD` equals the
pin commit, installs it into its own virtual environment, and exports
`ACTIVE_INFERENCE_POWER_GNN_ROOT` before running the public `./run.sh gnn`
arm.

## Adopted: one reader, run from the pinned revision

The arm checks the custody pin and requires this pointer to name the revision,
workflow and job. The same reader parses and type-checks every discovered
`*.gnn.md` file outside build and cache directories. Its JSON report includes
the file list, syntax failures and a separate count and list of type failures.

```bash
python -m gnn.importers check --repo . --typecheck --require-pointer \
  --workflow ci.yml --job gnn-conformance --json
```

[`scripts/gnn_importer_check.py`](../scripts/gnn_importer_check.py) runs that
command under the checkout's interpreter with the pinned commit's `src/gnn`
extracted from Git onto `PYTHONPATH`, so the reader and the parser it validates
with are the pinned release's bytes rather than the checkout's live working
tree. The checkout stays read-only: the script reads it with
`git cat-file` / `git archive` only.

The following historical pins explain when the shared reader became available.

- **Historical old pin:** `v5.0.3` at
  `8f293d9ba810e6eda5c09842d9c7ed9ffa5f92c1`. That revision predates
  `src/gnn/importers.py`, so this repository carried an interim local pin reader
  (`active_inference_power.gnn_specs.load_upstream_pin`) behind the same arm
  and could not call `python -m gnn.importers`.
- **Historical new pin at that cutover:** `v5.1.0` at
  `75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`. It ships the reader, so the
  interim reader and its pin-shape tests were deleted in the same change:
  reading a pin, validating it with its pointer, and validating specification
  syntax each have one home again.
- **Active pin history after that cutover:** the pin later advanced to `v6.0.0`
  at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`, and then to the current
  `v2026.12.12` at `20989d4af4b57e8afcce95bf1106c8ccf980c253` recorded at the
  top of this document and in [`models/gnn-pin.json`](../models/gnn-pin.json).

After the reader, the arm keeps the two member checks it already owned:
[`scripts/validate_gnn_specs.py`](../scripts/validate_gnn_specs.py) binds every
declared variable and matrix to the runtime models built by
`build_generative_model` and `make_reference_action_scenario`, and
[`tests/test_gnn_specs.py`](../tests/test_gnn_specs.py) requires the pinned
upstream parser to reproduce the project digest for each specification. Those
two read the two shipped specifications,
[`models/reference_action_loop.gnn.md`](../models/reference_action_loop.gnn.md)
and
[`models/sequential_evidence_agent.gnn.md`](../models/sequential_evidence_agent.gnn.md);
the shared reader, not the member checks, is what scans the rest of the
repository for `*.gnn.md`. The digest comparison also carries a non-vacuity
control: a specification whose duplicated `InitialParameterization` block the
two readers resolve differently must be reported as a divergence.

For an offline local run, provision the upstream checkout and its parser
environment in advance. Select it with `ACTIVE_INFERENCE_POWER_GNN_ROOT`;
when unset, the gate resolves the sibling `../Generalized_Notation_Notation`
checkout and passes the root explicitly to its conformance subprocesses.
Follow the [run guide](../docs/RUN_GUIDE.md). The gate does not clone, fetch,
install into, or modify that reference checkout, and a missing checkout or an
absent pinned commit is not a successful conformance result. The workflow
provisions its own CI checkout separately.

<!-- power:setup-uv:start -->
The workflow pins `astral-sh/setup-uv` to
`36300bab3f61b84e19f32b6bd26b7897f3c7e951`.
<!-- power:setup-uv:end -->

The action installs uv `0.13.6`. CI calls the action directly.
See [reviewing an action update](../docs/RUN_GUIDE.md#reviewing-an-action-update)
for the independent tag check.

## Type checking action-conditioned specifications

The [v2026.12.12 release](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/releases/tag/v2026.12.12)
includes the [action-axis fix](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/pull/515).
The previous pin, `v6.0.0` at `574a43ed25670d52e1e6c0a8418ab25cb2f47041`,
treated the leading action axes as observation or state axes.
The reference loop declares `A[6,2,8]` in action, observation, state order
and `B[6,8,8]` in action, next-state, previous-state order.

On the release pinned above, both shipped models passed syntax and type
checks locally. The regression test changes the likelihood declaration to
`A[6,3,8]` in a temporary copy while keeping two observations and two
preferences. Syntax still passes. The type checker rejects only the
reference loop. The separate runtime and digest checks continue to use
the original specifications. [Power #43](https://github.com/ActiveInferenceInstitute/active_inference_power/issues/43)
