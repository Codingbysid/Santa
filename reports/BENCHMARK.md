# Santa 2026 — Import + Triwalk Benchmark Report

## Phase 1 — Incumbent freeze

| Field | Value |
|---|---|
| Git commit (at freeze) | `566906a0a6d311b4e71f98fbe5682b809ab76a39` |
| `data/puzzles.csv` SHA-256 | `b0c70d849eca…` (full in baseline manifest) |
| Validated programs | **1000 / 1000** |
| Missing / invalid | **0 / 0** |
| **A. Original local score** | **191,998** |

Baseline snapshot: `baselines/baseline_20261205T085357Z/` (immutable per-puzzle JSON + `manifest.json`).

`SolutionManager.submit_candidate` remains atomic (`os.replace`) and strictly non-regressing.

## Phase 2 — Public import / merge

### Downloads

| Dataset | URL | License (dataset page) | Local path |
|---|---|---|---|
| goodpjw2008/santa-2026-dag-lns-programs | https://www.kaggle.com/datasets/goodpjw2008/santa-2026-dag-lns-programs | Apache-2.0 | `data/public/goodpjw2008/` |
| ishankarnick/santa-2026-frontier-programs | https://www.kaggle.com/datasets/ishankarnick/santa-2026-frontier-programs | Apache-2.0 | `data/public/ishankarnick/` |

File-level SHA-256 hashes: `reports/public_download_meta.json`.

### Independently validated source scores (B)

| Source CSV | Coverage | Verified score |
|---|---:|---:|
| goodpjw2008/frontier_20nov.csv | 1000 | 135,916 |
| goodpjw2008/frontier_22nov.csv | 1000 | 132,236 |
| goodpjw2008/our_programs.csv | 1000 | 125,190 |
| goodpjw2008/public_frontier.csv | 1000 | 125,190 |
| ishankarnick/submission.csv | 1000 | 125,190 |

All program rows validated with **our** `src/verify.py` against **our** `data/puzzles.csv`.

### Merge (C / D)

| Metric | Value |
|---|---:|
| **C. Merged score** | **125,190** |
| **D. Public-inherited** | **984 puzzles improved, −66,808 ops** |
| Kept incumbent | 16 puzzles |
| Rejected invalid | 0 |

Serialized + re-verified: `artifacts/submission_after_public.csv` → **125,190**.

**Do not attribute this drop to our optimizer** — it is inherited from public programs.

## Phase 3 — Triwalk integration

| Item | Detail |
|---|---|
| Upstream | `yasumorishima/kaggle-competitions` @ `372b9776…` |
| Vendor path | `third_party/goodpjw2008/` (+ `NOTICE.md`, `PINNED.md`) |
| macOS build | local `bits/stdc++.h` shim; `g++ -O3 -std=c++17 -I…` |
| Runner | `src/run_triwalk.py` (P-block I/O, verify, resume state, archive) |

### Pilot (`scored_0001`–`0020`, 20s, seed 2605, 4 jobs)

On the **public-merged** pool (already ~125/puzzle):

- Improved: **0 / 20**
- Failures: **0**
- Note: exploratory evidence at commit `566906a` (pre-import, ~202 ops/puzzle on those ids) is **not** comparable to the polished 125k pool.

### Full sweep (8s/puzzle, seed 2605, 4 jobs, ~33.5 min)

- Improved: **0 / 1000**
- Failures: **0**
- Ops saved by Triwalk: **0**
- Log: `reports/triwalk_all.txt`

Native post-merge polish on heaviest 48 puzzles (updated LNS/SA): **0** improvements.

## Phase 4 — Search restriction fixes (implemented)

Confirmed still present; patched:

1. **`optimize_dag_lns`**: removed hard `pass < 4` ceiling + “break after first improve then stop” stagnation; now deadline / work-budget / stagnation driven with separate incumbent vs working DAG.
2. **`solve_basis_sa`**: accepts neutral and mild heuristic worsenings; final gate remains compiled program verification.

These are engineering fixes — **not** claimed to reach 120k alone.

## Score ledger

| Stage | Score | Δ vs previous |
|---|---:|---:|
| A. Local incumbent | 191,998 | — |
| C. After public merge | 125,190 | −66,808 (public) |
| E. After our search | **125,190** (no further reduction) | **0** (Triwalk 8s×1000 + native heavy-48) |
| Restart A/B + joint + recombine (see `PHASE5_6_REPORT.md`) | **125,190** | **0** (measured; gap to 123,190 = 2,000) |

## Repro commands

```bash
PYTHONPATH=. python3 src/baseline.py
PYTHONPATH=. python3 src/public_import.py --apply
PYTHONPATH=. python3 src/run_triwalk.py --pilot --time 20 --seed 2605 --jobs 4 --apply
PYTHONPATH=. python3 src/run_triwalk.py --all --time 8 --seed 2605 --jobs 4 --apply
```
