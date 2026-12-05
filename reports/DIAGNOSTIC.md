# Zero-gain audit (incumbent frozen at 125,190)

Baseline: `baselines/baseline_20261205T133529Z`. Store after this audit: **125,190**. No broad sweep. Gap to 123,190 is not a measured saving.

## 1. The 31 restart “failures”

All 31 (arm A 14, arm B 17) are the same case. Detail: `reports/failure_audit.json`.

| | |
|---|---|
| Category | Finished search, equal length, **no stdout block** |
| Exit code | **0** on every run |
| Stderr | ` scored_<id> L -> L` only |
| Timeouts | **0** |
| Crashes / nonzero rc | **0** |
| Invalid programs | **0** (nothing was emitted to validate) |
| Configs | `--cap 1 --T 0.2 --rb 0.6 --deep 0.1` (14) and `--cap 2 --T 0.2 --rb 0.85 --deep 0.4` (17) |

Puzzles (count): scored_0440 (4), scored_0689 (4), scored_0224 (4), scored_0664 (3), scored_0013 (2), scored_0491 (2), scored_0573 (2), scored_0632 (2), scored_0342 (2), scored_0552 (2), scored_0502 (2), scored_0662 (1), scored_0544 (1).

Reproduced `scored_0013`, seed 422316369, 6.75s, cap-1 config: rc 0, empty stdout, stderr `165 -> 165`. Triwalk had finished at the incumbent length and its end-state schedule (20k attempts, preferring `feasSet` over `bestSet`) emitted nothing. The runner then labeled that **malformed**.

Fix: one more schedule pass on `bestSet` (80k attempts). If that still fails, emit the incumbent program and log `no-sched-fallback`. The same reproduction now prints a 165-instruction `V` block and does not take the fallback. Empty `L -> L` output is classified `no_gain` / `no_variant_scheduled`, not a completed-search failure. A claimed shorter length with no block stays `malformed`. Nonzero exit codes stay `engine_error`. Timeouts stay `timeout`.

## 2. Restart comparison, genuine alternative graphs only

51 puzzles where arm B had a graph with a different value set or a different recipe set. Hashes: `reports/restart_matched.json`.

| | Arm A (incumbent graph) | Arm B (alternative graph) |
|---|---:|---:|
| Calls | 51 | 51 |
| Requested budget | 2.0s each (102s) | 2.0s each (102s) |
| Measured CPU (user+sys) | **93.1s** | **100.6s** |
| Status | 51 `no_gain` (`verified_equal`) | 51 `no_gain` (`verified_equal`) |
| Ops saved | **0** | **0** |

Wall clock for both arms together: **53.7s** at 4 jobs. Requested seconds are the engine’s wall budget, not CPU. 13 of 51 alternatives kept the same values and changed recipes; 38 changed the value set. Instructions saved: **0**.

## 3. Joint rebuild and recombination (8 puzzles, richest archives)

`reports/instrumented_sample.json`.

Joint, per puzzle: 8 regions. Removable cones were large (hundreds of ops). Boundary outputs were required. Archives contributed 77–129 recipes that are not in the incumbent. New helper values were proposed (248–477) but not tied to a consumer. `cheaper_before_schedule` counted cone closures under the cone budget, not full programs. Full-program greedy on an incumbent pool is **not** shorter (`not_cheaper`). Cycles rejected: 0. Replay failures: 0. Accepted: **0**.

CP-SAT, before the cap fix, was **INFEASIBLE** in ~0.02–0.15s on 7/8 once cross recipes were added, because the per-value cap dropped the incumbent recipe. Incumbent-only on `scored_0010`: **OPTIMAL objective 170 = length 170** (encoded pool only), then register allocation **failed**. `scored_0552` was OPTIMAL at 208 and also failed to schedule.

## 4. Known-improvement fixtures (not part of the score)

`tests/test_recovery.py` (10 tests passed). Synthetic programs only.

| Case | Pool | Result |
|---|---|---|
| Shared helper, short recipes included (A) | length-3 `2*3` plus the longer chain | recovers **3** |
| Short recipes withheld, no cross (B) | length-4 chain only | stays **4** |
| Same pool plus cross on values the long program already has | generates `2*3` | recovers **3** |
| Helper 6 absent from the long value set | bare unused helpers | does **not** recover |
| Same, helper tied to output 24 | bridge recipes | recovers **3** |

Selection works when a shorter recipe is actually in the pool. Unused helpers do not.

## 5. Archive diversity

`reports/archive_diversity.json`. 179 variants, 60 puzzles.

| Versus incumbent | Count |
|---|---:|
| Same program (the seeded incumbent) | 60 |
| Scheduling only (same values and recipes) | **0** |
| Different recipes, same values | 25 |
| Different value set | 94 |

51 puzzles have at least one genuine alternative. Extra recipes versus the incumbent: min 1, median 24, max 129.

## 6. Bottleneck

**Recipe selection on the real pool, then register allocation.** Not execution reliability (the 31 were mislabeled no-gain runs) and not search time (CP-SAT returns in well under a second).

The encoded pool’s optimum is the incumbent length. Cross recipes were not being selected, because the recipe cap deleted the only feasible construction and the model went infeasible. When that cap keeps the incumbent recipe, the model is feasible and the objective is still the incumbent length. The list scheduler then fails to place that equal-length graph into 48 registers, so nothing is emitted.

## Bounded experiment (the cap fix, 8 puzzles)

Keep each value’s incumbent recipe inside the 6-recipe cap, then solve the cross-recipe pool. `reports/capfix_experiment.json`.

| Puzzle | Status | Objective | Bound | Incumbent | Scheduled |
|---|---|---:|---:|---:|---|
| scored_0010 | OPTIMAL | 170 | 170 | 170 | failed |
| scored_0408 | OPTIMAL | 147 | 147 | 147 | failed |
| scored_0158 | OPTIMAL | 138 | 138 | 138 | failed |
| scored_0544 | OPTIMAL | 162 | 162 | 162 | failed |
| scored_0552 | OPTIMAL | 208 | 208 | 208 | failed |
| scored_0013 | OPTIMAL | 165 | 165 | 165 | failed |
| scored_0214 | FEASIBLE | 123 | — | 123 | failed |
| scored_0632 | OPTIMAL | 171 | 171 | 171 | failed |

OPTIMAL means optimal for the encoded candidate pool only. Accepted shorter programs: **0**. Score remains **125,190**.
