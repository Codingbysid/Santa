# Santa 2026 — Runner / Archive / Restart / Joint / Recombine

Frozen incumbent: **125,190** (`baselines/baseline_20261205T121358Z`, commit at freeze `b5d01a6…`).  
Target reference: **123,190** (gap **2,000**). Public import is **not** counted as optimizer gain.

Validated export: `artifacts/submission_current.csv` → **125,190** (re-opened and re-verified).

---

## 1. Runner correctness fixes

| Fix | Status |
|---|---|
| Run identity = puzzle/input hash + incumbent hash + engine hash + seed + config + budget | Done (`make_run_identity`) |
| Seeds from stable puzzle IDs (`stable_seed`), not batch index | Done |
| Atomic state writes | Done (`atomic_write_json`) |
| Subprocess RC + stderr preserved; timeout salvage of complete blocks | Done |
| Status taxonomy: improved / no_gain / engine_error / timeout / malformed / invalid | Done — errors are **not** successful no-gain |
| Verify **R and V**; V = equal-length alternative | Done |
| Archive V/R with and without `--apply`; improvements only into `SolutionManager` | Done |
| Stratified pilot by length × target-count × magnitude (+ family kNN) | Done (`--pilot`) |
| Explicit `--first20` reproduction mode | Done |
| Tests | `tests/test_run_triwalk.py` — **6 passed** |

---

## 2. Archive diversity

Path: `artifacts/variant_archive.json`

| Metric | Value |
|---|---:|
| Puzzles with variants (pilot set) | 60 |
| Total variants | 179 |
| Unique structural keys | 179 |
| Mean variants / puzzle | 2.98 |
| Dedup | normalized value/recipe graphs (not register renaming) |

Cap: 8 useful + 2 slack (+1/+2) per puzzle. Incumbent never replaced by longer variants.

---

## 3. Restart-search gains (bounded ~30 CPU-min)

| Item | Value |
|---|---|
| Stratified puzzles | 60 |
| Harvest | 3.0s × 60 |
| Arms | A = incumbent restarts; B = archived alternatives |
| Configs / arm | 2 (`TW_CFGS` 0 and 3) |
| Search budget | 6.8s × 240 = **~30.0 CPU-min** |
| Wall | 7.5 min (4 jobs) |
| Alternatives available after harvest | 28 / 60 |
| Arm A improved / ops saved | **0 / 0** |
| Arm B improved / ops saved | **0 / 0** |
| Successful searches (A / B) | 106 / 103 |
| Failures (A / B) | 14 / 17 |
| Savings per CPU-hour | **0.0** |

**Both arms yielded zero improvement** → proceeded to joint reconstruction (no runtime multiplication).

---

## 4. Joint-rebuild gains

Pilot: 60 stratified puzzles × 3s (`src/joint_rebuild.py --apply`).

| Metric | Value |
|---|---:|
| Improved puzzles | **0** |
| Instructions saved | **0** |
| Score after | **125,190** |

---

## 5. Recombination gains

Pilot: 40 stratified puzzles × 4s CP-SAT+greedy (`src/recombine_region.py --apply`, ortools 9.x/10).

| Metric | Value |
|---|---:|
| Improved puzzles | **0** |
| Instructions saved | **0** |
| Score after | **125,190** |

---

## 6. Totals

| Stage | Score | Δ |
|---|---:|---:|
| Frozen baseline (post-public) | 125,190 | — (not optimizer) |
| After runner+archive+restart | 125,190 | **0** |
| After joint rebuild | 125,190 | **0** |
| After recombination | 125,190 | **0** |
| **Current verified total** | **125,190** | |
| Gap to 123,190 | **2,000** | not closed |

No overnight sweep launched. No push / no Kaggle submit.

### Repro

```bash
.venv/bin/python -m pytest tests/test_run_triwalk.py -q
.venv/bin/python -m src.baseline
.venv/bin/python -m src.run_restart_pilot --apply --jobs 4 --cpu-budget 1800
.venv/bin/python -m src.joint_rebuild --apply --pilot-n 60 --time 3
.venv/bin/python -m src.recombine_region --apply --pilot-n 40 --time 4
.venv/bin/python -c "from src.manager import SolutionManager; print(SolutionManager().export_submission('artifacts/submission_current.csv'))"
```
