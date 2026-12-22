# Gate run guide

The repository-root [`run.sh`](../run.sh) delegates to
[`scripts/gate.py`](../scripts/gate.py). That dispatcher is the single source
of gate commands and composition for local work and
[CI](../.github/workflows/ci.yml); this guide documents the public arms,
not a second list of backend tool invocations.

## One locked environment

From the repository root, prepare the development environment once:

```bash
env -u VIRTUAL_ENV uv sync --locked --extra dev
```

The gates cover Python 3.12, 3.13 and 3.14. The committed
[`.python-version`](../.python-version) selects 3.14, the version the static
checks use, so uv does not pick a newer interpreter that the locked JAX build
has no wheels for. Add `-p 3.12` or `-p 3.13` to the command to check another
supported version. Advance the file only after the lock supports the new version.

The `dev` extra supplies the test, coverage, lint, and type-check tools.
Reuse that project environment across arms; the gate runner does not need a
new dependency synchronization for every check. The optional demo application
and controlled publication renderer are not prerequisites for the default
source checks. GNN conformance has a separately provisioned, read-only upstream
parser checkout, described below.

## Public arms

Run commands from the repository root. Select one leaf for focused work, the
default fast aggregate for ordinary source feedback, or the all aggregate for
the complete source-gate composition.

| Public command | Contract |
|---|---|
| `./run.sh` or `./run.sh fast` | Default aggregate: lint, types, test-fast, docs, in that order |
| `./run.sh lint` | Source compilation and Ruff checks |
| `./run.sh types` | Project type checking |
| `./run.sh test-fast` | Existing `not slow` selector; the full-lane marker also covers consumers of the real generated-bundle fixture; no release coverage claim |
| `./run.sh test-full` | Existing quality-report producer: full pytest with configured 95% line/branch coverage gates, writing coverage and quality evidence under `output/` |
| `./run.sh docs` | Local Markdown-link audit and checked generated gate documentation; checks do not rewrite evidence |
| `./run.sh gnn` | The shared `gnn.importers` reader over the pin, this repository's GNN pointer and every specification, including syntax and tensor type checks, then specification/runtime binding and GNN specification tests against the pinned upstream parser; missing upstream prerequisites fail rather than silently skip conformance |
| `./run.sh package` | Package build and clean wheel-install/import checks |
| `./run.sh all` | Aggregate: lint, types, test-full, docs, gnn, package, in that order |

`test-full` is the full-test arm; `all` is the full source-gate aggregate.
The fast path deliberately omits slow tests, full coverage, upstream GNN
conformance, and packaging. Passing it does not establish a release coverage
receipt. Passing `all` also does not render, finalize, or publish a scientific
bundle: follow the separate [rendering pipeline](publication/rendering_pipeline.md) and
[release review](publication/release_review.md) for that evidence chain. The
[testing philosophy](validation/testing_philosophy.md) defines the real-fixture and
coverage policy.

Collection marks tests whose fixture closure includes `generated_fast_bundle`
as `slow`. This avoids generating the scientific bundle for default feedback,
without removing those tests or changing the unfiltered full quality gate.

The full-test arm delegates to
[`scripts/generate_quality_report.py`](../scripts/generate_quality_report.py)
and writes `output/coverage.json` and `output/quality.json`. The first
records raw line and branch counts. The second applies the
[independent thresholds](validation/testing_philosophy.md#reading-the-coverage-report).
A passing combined percentage in the pytest summary can still leave one
measure below threshold. The quality receipt alone does not render,
finalize, or publish a bundle.

Its path-bound `quality_input_sha256` includes the required `models/`
directory: the pin and both shipped specifications are quality inputs. Changed
bytes, additions, removals, or renames invalidate a prior witness; exact path
and byte restoration restores it. Missing required directories fail explicitly.
Generated output, build products, environments, and excluded caches remain
outside the witness. This quality-input inventory is distinct from the shared
execution-source allowlist and does not change GNN ownership or pins.

## Offline pinned GNN conformance

The authoritative pin is [`models/gnn-pin.json`](../models/gnn-pin.json), using
schema `gnn-importer-pin/v1`. It identifies
`ActiveInferenceInstitute/Generalized_Notation_Notation`, tag `v2026.12.12`,
version `2026.12.12`, and exact commit
`2bb42d5b8acc5ccb20709aa83c9f7832933bbfd5`. The parser entry point is
`gnn.parsers.markdown_parser:MarkdownGNNParser`; the pin also retains its
recording dates. Do not replace this identity with the current upstream branch.

The shared `gnn.importers` reader checks the pin and requires this repository's
`.github/GNN.md` pointer to name the pinned revision, workflow and job.
It runs both syntax and type checks on each specification. Inspect
`specs.typecheck.checked` and `specs.typecheck.failed` in the JSON printed by
`./run.sh gnn`. A syntactically valid tensor can still fail the type check.
The arm then checks runtime values and agreement with the pinned parser.
This repository carries no pin reader of its own: until `v5.1.0` shipped that
module the pin was `v5.0.3` at `8f293d9ba810e6eda5c09842d9c7ed9ffa5f92c1`, which
predates it, and an interim local reader stood in. The local reader was deleted
in the same change that advanced the pin.

Provision the pinned upstream Git checkout and its parser environment before
an offline run. Set `ACTIVE_INFERENCE_POWER_GNN_ROOT` to that checkout's path
to select it explicitly; when unset, the runner uses the sibling
`../Generalized_Notation_Notation` checkout. The GNN gate passes the resolved
root explicitly to its conformance subprocesses so the upstream comparison
cannot be silently skipped. A missing checkout or parser prerequisite is a
failure, not proof of conformance.

The gate does not clone, fetch, install into, or modify the reference checkout.
Do not repair a missing prerequisite by mutating a shared reference repository;
provision a separate checkout/environment outside the gate. CI provisions its
own checkout before calling the same public arm.

The [model inventory](../models/README.md) describes the shipped models;
[`.github/GNN.md`](../.github/GNN.md) is the focused workflow pointer. The exact
CI job key is `gnn-conformance` and its display name is
`gnn conformance (pinned)`.

## CI mapping

**Hosted CI is currently unavailable.** GitHub Actions is turned off for the
ActiveInferenceInstitute organization, so the workflow below does not run and a
hosted run is not evidence. The evidence for a change is a local run of
`./run.sh all` (with `ACTIVE_INFERENCE_POWER_GNN_ROOT` pointing at a
provisioned pinned GNN checkout for the `gnn` arm), or `./run.sh fast` for
source-only edits. The workflow file is kept as the contract for when hosted
CI returns.

The [workflow source](../.github/workflows/ci.yml) remains authoritative for
job dependencies, timeouts, and setup steps.

| CI responsibility | Shared gate mapping |
|---|---|
| Static source and package checks, once in the shared Python 3.14 matrix environment | `./run.sh lint types docs package` |
| Python test matrix for Python 3.12, 3.13, and 3.14 | test-full in each matrix cell |
| `gnn-conformance` / `gnn conformance (pinned)` | Provision pinned upstream checkout, then gnn |
| Fast scientific artifacts within the Python 3.14 test lane | Generate results before test-full; reuse its quality receipt for hydration, audits, and examples afterward |

There is no separate fast-artifacts job or duplicate full-test invocation for
that artifact sequence. The Python 3.14 lane retains one output root across
its producer, quality report, hydration, and integrity checks. This remains a
non-release scientific-artifact lane, not the fast source aggregate or a
rendered publication candidate.

The static checks share that same Python 3.14 setup and locked environment;
there is no extra static-job installation. Other matrix runtimes and the
pinned upstream parser keep their separately required environments.

<!-- power:setup-uv:start -->
The workflow pins `astral-sh/setup-uv` to
`36300bab3f61b84e19f32b6bd26b7897f3c7e951`.
<!-- power:setup-uv:end -->

The action installs uv `0.13.6`. CI calls the action directly. The project uses
the locked development environment. CI provisions the upstream parser separately.

### Reviewing an action update

After a proposed change to `.github/workflows/ci.yml`, run the read-only
preview in the prepared environment from the project root.

```bash
.venv/bin/python scripts/preview_setup_uv.py
```

Exit 0 means both guides agree. Exit 1 prints a unified patch on stdout for
the stale references in this guide and [the GNN pointer](../.github/GNN.md).
Exit 2 means stop and inspect stderr. Check that each CI job has one full
action commit and the two agree. Keep one visible sentence between the
`power:setup-uv:start` and `power:setup-uv:end` comments in each guide.
Keep historical examples outside those markers. A malformed block in either
guide prevents the whole preview. The preview runs offline and never writes
files. The uv executable version and `models/gnn-pin.json` have their own
review paths.

Before accepting any change, find the intended release independently on the
[upstream release page](https://github.com/astral-sh/setup-uv/releases).
Set `tag` to that exact release tag, then query the upstream repository.

```bash
git ls-remote --exit-code https://github.com/astral-sh/setup-uv.git \
  "refs/tags/$tag" "refs/tags/$tag^{}"
```

Use the peeled `^{}` commit for an annotated tag or the direct commit for a
lightweight tag. Stop if the tag is missing or the full commit differs from
either workflow step or the proposed replacement. This separate online check
establishes the tag mapping. Review the release changes before adoption.

To apply a reviewed proposal manually, redirect the preview into a new patch
file, confirm exit 1 and inspect the saved diff. Run `git apply --check` and
then `git apply` with that file. Inspect `git diff`, rerun the preview for
exit 0 and run `./run.sh fast`. The patch changes only the quoted action
commit inside each stale block.

## Measured evidence and freshness

Read the generated [gate runtime evidence](_generated/gate-runtimes.md) for
before/after per-arm observations and their provenance. Its companion JSON
is machine-readable evidence, not another hand-maintained table.
[`scripts/measure_gates.py`](../scripts/measure_gates.py) owns generation and
checking: `--phase before|after` selects the measurement phase, `--write`
updates generated documentation from recorded evidence, and `--check`
checks freshness. The docs arm uses check mode.

These bounded observations are host- and environment-specific diagnostics,
not repeated benchmark estimates, scientific results, coverage receipts, or
speed guarantees. Keep all measured durations and comparisons in the generated
page; never hand-copy them into this guide, the hub, or the manuscript. A
configured coverage threshold is a contract, not a measured coverage claim.

For the full document inventory, return to the
[flat index](documentation-index.md) or [documentation hub](README.md).
