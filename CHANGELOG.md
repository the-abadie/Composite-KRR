# KITE changelog

## Unreleased

Development version `1.2.0.dev0` uses the [`kite-1.2` preset](presets/kite-1.2.json)
for new `kite.py template` configurations. The 1.0 and 1.1 presets, existing
unlabelled configurations and the Staged Bayes default in `krr_cli.py` keep
their previous behavior.

- [#8](https://github.com/the-abadie/KITE/pull/8) reuses G4 screening
  distances at admission and across cycles.
- [#10](https://github.com/the-abadie/KITE/issues/10) raises the development
  cap to 6 GiB per search. The [first comparison](../reports/studies/optimizers/kite_issue10/README.md)
  at `71f6b36` moved the cap from 256 MiB to 3 GiB after saving 2.37%
  in search and 2.18% end to end, below the original 5% and 3% targets.
  In the [follow-up](../reports/studies/optimizers/kite_cache6/README.md)
  at `1ca8310`, 6 GiB eliminated all 1,296 fold rebuilds on the 12 large
  ADED pairs. Search and elapsed time fell 12.01% and 9.18% relative to
  3 GiB with identical predictions. Peak host RAM increased by up to
  1.87 GiB within a pair. Whole geometries remain the default. Set
  `search.g4_budget.screening_cache_bytes` to another byte limit or to
  zero to [disable reuse](docs/reference.md#reusing-staged-g4-distances).
- The `kite-1.2` preset keeps the first whole geometries that fit and
  streams later misses without eviction. In the [3 GiB overflow comparison](https://github.com/the-abadie/KITE/issues/10#issuecomment-7794648337)
  at `57edfb6`, fixed retention saved 3.00% in search and 2.51% end to end
  versus LRU. Both fell short of the 5% and 3% targets. All 12 pairs
  finished faster with identical predictions and the same peak retained
  bytes. This motivated adoption at the existing 6 GiB cap. All geometries
  already fit at 6 GiB on that panel. Configurations with an explicit
  cache limit and no policy keep LRU.
- The [Tier 1 ADED comparison](https://github.com/the-abadie/KITE/issues/3#issuecomment-7786573296)
  at `e5e0ad1` included [#6](https://github.com/the-abadie/KITE/pull/6)
  and [#7](https://github.com/the-abadie/KITE/pull/7). Across cycles the
  two-task elapsed time fell 10.08% versus off with identical predictions
  and no increase in peak GPU memory. Admission alone slowed phonons by
  13.71% in the first pair. The slowdown did not persist over three more
  pairs. The 32 MiB stress case produced no hits. This one-seed check
  informs the template choice. Combined release validation remains open.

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
