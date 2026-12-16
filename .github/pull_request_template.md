## Change

Link the proposal. Describe the behavior before and after, how to enable
or revert it, and which defaults change.

## Verification

- [ ] Added regression coverage and recorded the commands, outcomes and skips.
- [ ] Checked existing presets, Staged Bayes and affected compatibility paths.
- [ ] Updated the reference and examples for interface changes.

## Evidence

For tooling or documentation, give a reproducible check. For a scientific
change, link the frozen plans and the report with per-seed results, mean,
sample SD, failures and authoritative result paths.

| Comparison | Control | Candidate |
|---|---|---|
| Commit, preset and configuration digest | | |
| Study, targets, samples, splits and seeds | | |
| Device, dtype, workers and budget | | |
| Inner-CV error and evaluations | | |
| Search and end-to-end time | | |
| Host and device peak memory | | |

## Decision

Compare results with the proposed thresholds. Summarize regressions and
uncertainty. Recommend merge as opt-in, adopt through a release PR, revise
or decline. Identify any outstanding combined validation.
