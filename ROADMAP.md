# KITE roadmap

The released control is [KITE 1.1](presets/kite-1.1.json). Staged Bayes is
the compatibility and method comparison control. The [1.2 development
template](presets/kite-1.2.json) selects cross-cycle distance reuse from
[#3](https://github.com/the-abadie/KITE/issues/3). Each search retains
the first whole geometries that fit under a configurable 6 GiB host
cap and streams the rest ([#10](https://github.com/the-abadie/KITE/issues/10)).
Check the combined recipe before tagging 1.2.0.

## Proposed order

| Change | First comparison | Decision evidence |
|---|---|---|
| 1. Stabilize the loss and gradient | Reproduce overflow with a log-standardized target. Exercise extreme finite errors, invalid candidates and a search with no valid candidate. | Preserve ordinary scores and gradients within declared tolerances. Journal rejected candidates. Fail clearly when no valid solution exists. |
| 2. Measure screening and stopping | Instrument distance builds, transfers, cache residency, solver status and stationarity. Keep expensive diagnostic screens opt-in. | Replay identical proposals. Show instrumentation overhead, explain stop reasons and distinguish unchecked convergence from failed convergence. |
| 3. Reuse screening distances | First reuse an admitted term's staged distances. Separately test a byte-limited cache across cycles against reuse disabled. | Verify fold, preprocessing, metric, block and precision isolation. Report hits, rebuilds, bytes moved, search and total time, host RSS and GPU peaks. Compare selected trials and predictions. |
| 4. Improve the Adam to SLSQP transition | Compare the current handoff with a local weight radius based on accepted Adam displacement. Test coordinate scaling independently. | Keep the simplex, a floor for newly admitted weights, the exact CV incumbent and the same evaluation budget. Report overshoot, late improvements, failed solves and final CV MAE. |
| 5. Test smoothing and budget policies | Start with a fold-local smoothing scale on QM9 U0. Test a budget change separately with a fixed-cost control. | Use exact original-unit CV MAE for selection. Check transfer to other targets and the cost of lost late improvements. |

## Release candidate

Run the selected changes together and compare with the last release. Include
an ablation for interactions that could change the decision. A cache speedup
and an optimizer improvement measured separately may interact when the
optimizer requests different distances.

Suggested coverage includes QM7 and QM7b for quick comparisons, QM9 U0 and
dipole moment for contrasting target scales, MD17 for molecular trajectories,
and Matbench and QMOF for periodic data. Include a memory-constrained size
when testing storage. Choose exact targets, sample counts, splits, seeds,
hardware and thresholds in the study before fitting.

Track each proposal in an [issue](.github/ISSUE_TEMPLATE/feature.md) and link
the study and decision in its [PR](.github/pull_request_template.md).
See [evidence and releases](CONTRIBUTING.md).
