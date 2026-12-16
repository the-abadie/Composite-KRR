# KITE changelog

## Unreleased

Development version `1.2.0.dev0` uses the existing `kite-1.1` optimizer preset.
No optimizer settings or evaluation budgets changed in the project migration.

- Adopted KITE as the project name. Existing `composite_krr` imports,
  `main.py --config`, `krr_cli.py`, Staged Bayes and release JSON files remain supported.
- Added `kite.py` with a version command and labelled templates for KITE and
  Staged Bayes. Use the compatibility CLI to generate JSON for older engines.
- Added software and source identity under `runtime.kite` in new run metrics.
  Portable study paths keep the historical `Composite-KRR` directory key.
- Aligned search settings in metrics and journals with the resolved JSON.
  Shared-kernel runs omit the unused default task coupling grid. Coupled
  runs and custom grids retain it.

## Historical optimizer releases

These tags predate project-wide software versioning.

| Tag | Date | Commit | Preset and change |
|---|---|---|---|
| `kite-1.1` | 2026-12-08 | `d12e6e8` | [1.1](presets/kite-1.1.json) adds optional per-descriptor clipping, disabled by default. |
| `kite-1.0` | 2026-12-07 | `7d8be84` | [1.0](presets/kite-1.0.json) sets float64 H20, M4a, A6, S2, E4 and low-gain stopping. |

See [preset details](docs/reference.md#kite-11-release) and the
[release checklist](CONTRIBUTING.md#releases).
