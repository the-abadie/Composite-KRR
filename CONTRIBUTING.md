# Developing KITE

## From proposal to merge

1. Start with one [proposal](.github/ISSUE_TEMPLATE/feature.md). Specify the
   hypothesis, current behavior, control, success threshold and regression
   limits before collecting results. Check [existing proposals](ROADMAP.md).
2. Branch from the integration branch (currently `master`) for one independently
   testable change. Keep new search behavior opt-in. Preserve the default
   template and released JSON files. Open a draft PR with the test plan.
3. Add focused regression tests, update the reference and run the checks below.
   For scientific comparisons, commit the candidate and control before
   freezing each plan. Link the corresponding studies and reports from the PR.
4. Decide whether to merge, revise or decline. Merging an option leaves the
   released preset intact. Record negative results that inform the decision.
   Recheck evidence if subsequent code changes affect what was measured.
5. Use a separate release PR to decide which merged features become defaults.
   Validate the combined configuration and document the outcome.

## Checks

From the workspace root, run `experiments/check standard KITE`. Add
`experiments/check standard experiments` for planner, artifact or compatibility
changes. The [workspace checks](../experiments/README.md#tests) use the
existing environments. Keep the type baseline unchanged.

In a standalone checkout use `uv sync --locked` and
`.venv/bin/python -m unittest discover`. PyTorch coverage requires a compatible
Torch installation. The [PR workflow](.github/workflows/checks.yml) installs
CPU Torch. Record skipped tests and use representative hardware for GPU claims.
Documentation and tooling PRs can give a relevant check or example in place
of a scientific comparison.

## Evidence for scientific changes

- **Correctness** — Include a failing case, a regression test and agreement
  on ordinary inputs. Test the compatibility path, disabled option and
  boundary cases. Make changes to numerical tolerances explicit.
- **Performance** — Match hardware, dtype, workers and work performed.
  Measure end-to-end and phase time, host peak RSS, GPU peak allocation
  and reserved memory when available. Report failures and cost shifts.
  Check selected parameters, scores and predictions within stated tolerances.
- **Search quality** — Compare against the current released preset at a
  matched budget. Record actual evaluations, wall time, stop reasons and
  exact original-unit inner-CV error. Include per-seed losses as well as wins.
  Add a Staged Bayes control when comparing methods or changing shared code.

Keep reusable code here, study declarations and manifests in
[experiments](../experiments/docs/reference.md#study-lifecycle), and verified
results in [reports](../reports/README.md#source-of-truth). Record the
software commits, template names, frozen config and input hashes, descriptors,
preprocessing, target units, sample counts and splits. Use paired seeds
`1`, `12` and `123` by default. Keep inner CV separate from official outer
folds. Retain training/CV kernel alignment including target alignment.

Use CV for variant and default selection. Freeze the decision before final
held-out evaluation. Report per-seed metrics, mean and sample standard
deviation, and link authoritative `source_result_path` entries for the
whole comparison. Keep incomplete runs visible. Do not commit raw arrays
or generated study directories to the engine.

## Releases

Use independent identifiers for software, optimizer presets and configuration
schema. See [run provenance](docs/reference.md#software-and-preset-identity).

| Identifier | When to change it |
|---|---|
| Software `X.Y.Z` and Git tag `vX.Y.Z` | Patch for compatible fixes, minor for compatible features, major for breaking interfaces. Use `.dev0` for development and `rc1` for a release candidate. |
| Preset `kite-X.Y` | Add a new file when adopting a new scientific recipe. Retain all old JSON bytes, names, tests and historical tags. A software release can reuse a preset. |
| `schema_version` | Change when readers need a migration. Keep optional metadata absent from unlabelled configurations. |
| Commit and config SHA-256 | Record the exact build and resolved settings for each comparison, including development builds. |

### Release checklist

- [ ] List included PRs, evidence and limitations in [the changelog](CHANGELOG.md).
- [ ] Test the combined candidate against the released control on the agreed
  [matrix](ROADMAP.md#release-candidate). Explain interactions and regressions.
- [ ] If adopting a preset, add the JSON, its digest test and CLI choice.
  Update the default in `kite.py` only with an explicit adoption decision.
  Recheck old templates, Staged Bayes, saved models and frozen studies.
- [ ] Set the software version in `pyproject.toml` and
  `composite_krr/__init__.py`. Refresh `uv.lock` without unrelated upgrades.
  Verify `uv lock --check`, `kite.py --version`, tests and example commands.
- [ ] After review, create an annotated software tag on the validated release
  commit. Preserve `kite-1.0` and `kite-1.1`. Link the exact tested revisions,
  release notes and verified studies. Start the next development version separately.
