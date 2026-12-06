# Santa 2026

Verified incumbent: **125,190** instructions across 1,000 puzzles. Frozen baseline: `baselines/baseline_20261205T133529Z` (manifest SHA-256 `947fa88895ba689228f81e3f897ab108909a53196b4bc0213351663a8120816b`).

## Active pipeline

- `data/puzzles.csv`, `solutions/` — puzzles and the incumbent store
- `src/manager.py`, `src/verify.py` — load, exact replay, export
- `src/window_one.py` — current one-intermediate window search
- `src/public_import.py`, `src/archive.py` — candidate ingestion
- `tests/` — regression tests

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python -m src.manager --stats
.venv/bin/python -m src.window_one
```

`src.window_one` compares the old novel generator with the indexed one, then searches a fixed window manifest. It does not write `submission.csv` unless a strictly shorter program is accepted.

## Cleanup manifest

Tracked files removed from this working tree are still at `522ec103af81e166880ff71f9b277baaadf7b1d3` on `origin/main`. Untracked window-search code and local logs from before this cleanup are on `origin/archive/pre-cleanup-20261206` at `afe48fc8c256a60daa3f21ff67a057413c4f1aaa`.

```bash
git fetch origin
git checkout 522ec103af81e166880ff71f9b277baaadf7b1d3 -- native data/public src/solvers
git checkout afe48fc8c256a60daa3f21ff67a057413c4f1aaa -- reports/WINDOW_ONE.md
```

| Removed from the working tree | Why | Recovery |
|---|---|---|
| `src/solvers/`, `src/eda.py`, `src/forensics.py`, `src/run_native.py`, `src/run_portfolio.py` | Portfolio solvers with no caller in the window pipeline | `522ec10` |
| `src/run_triwalk.py`, `src/run_restart_pilot.py`, `src/run_matched_restart.py`, `src/run_repair_experiment.py`, `tests/test_run_triwalk.py` | Superseded experiment runners | `522ec10` |
| `native/` | C++ optimizer not used by the window search | `522ec10` |
| `data/public/` | Vendored third-party dump | `522ec10` |
| `baselines/baseline_20261205T085357Z/`, `baselines/baseline_20261205T121358Z/` | Earlier snapshots; the frozen baseline remains | `522ec10` |
| `artifacts/submission_*.csv`, `artifacts/merged_public.csv`, `artifacts/provenance.csv` | Redundant exports of the same store | `522ec10` |
| Old files under `reports/` | Superseded by `reports/EXPERIMENT.md` | `522ec10` or `afe48fc` for `WINDOW_ONE.md` and `window_one.json` |
| `artifacts/submission_replay.csv`, `reports/*.txt` console logs | Untracked duplicates and logs | `afe48fc` |
| `__pycache__/`, `.pytest_cache/`, `native/optimizer` | Caches and a local build output | Rebuild; source is in git |

About 34MB of working-tree files were removed. Git objects for the tracked copies are still in `.git`, and `.venv` was left in place because it is not in the archive.

`joint_rebuild.py`, `recombine_region.py`, and `window_replace.py` stay. Tests still import them, and zero measured gain is not a reason to delete them.
