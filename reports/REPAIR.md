# Repair and retest

Incumbent before and after this run: **125,190**. Frozen baseline `baselines/baseline_20261205T133529Z` is unchanged (manifest total 125,190). No push and no Kaggle submit.

Independent replay of the current store, exported and opened again with `score_submission`: **125,190** across 1,000 puzzles.

## Fixes

- `schedule_recipes` releases a result with no later reader, including a finished target, and releases operands on their last use. Ready order prefers instructions that free registers. A miss is recorded as `heuristic_register_pressure` with `schedule_is_proof: false`. The original program is kept when reconstruction fails.
- Ancestors and cut boundaries use the producer stored in each source register at the read. The regression `starts=[1]`, instructions `+ + +`, gives ancestors `{0, 1}` for instruction 1.
- `bridge_recipes` emits a helper only with a consumer that reaches a required output (`+`, `-`, `*`, `/`). Joint rebuild and CP-SAT recombination both call it. Starts are the only free inputs.
- Recipe and value caps sort deterministically, keep the first incumbent write of each value, and log generated, retained, removed, and selected counts plus a pool hash. A CP-SAT optimum is only for that encoded pool. The objective counts values, not a scheduled instruction sequence.
- `score_submission` requires the header `id,program` in that order and rejects duplicate, missing, and unexpected ids. Boolean register indices are rejected.

## Tests

`pytest tests/test_repair.py tests/test_recovery.py tests/test_run_triwalk.py tests/test_public_import.py`

21 passed. `test_duplicate_ids_keep_shortest_valid` failed as before this change: the public-import fixture does not load `scored_0001`. It does not use the submission checker.

Synthetic recovery is separate from competition results: `improve_puzzle` on a length-4 chain to 24, with bridges enabled, returns a verified length-3 program. That fixture is not a scored puzzle.

## Incumbent reconstruction (same eight puzzles)

| Puzzle | Length | Scheduled | Failure | Peak live |
|---|---:|---|---|---:|
| scored_0010 | 170 | kept reference | heuristic register pressure | 48 |
| scored_0408 | 147 | yes | | 43 |
| scored_0158 | 138 | yes | | 44 |
| scored_0544 | 162 | yes | | 42 |
| scored_0552 | 208 | kept reference | heuristic register pressure | 48 |
| scored_0013 | 165 | yes | | 42 |
| scored_0214 | 123 | yes | | 38 |
| scored_0632 | 171 | yes | | 47 |

Six graphs schedule and replay at the incumbent length. Two still miss under the list-scheduler heuristic. That is not a proof they need more than 48 registers: the stored programs already fit. Detail: `reports/incumbent_reconstruction.json`.

## Eight-puzzle experiment

Command: `python -m src.run_repair_experiment --one <id> --arm A|B --deadline 6`, one worker, subprocess timeout 20s. CP-SAT inside that call was capped at 3s. Arm A is the existing pool. Arm B adds helper bundles. Pool hashes and counts: `reports/repair_experiment.json`.

Wall clock for all 16 calls: 14.1s. Verified instructions saved: **0**.

Every encoded objective equalled the incumbent length. Six puzzles scheduled that equal-length graph. `scored_0010` and `scored_0552` hit heuristic register pressure again. On five puzzles the bound matched the objective (optimal for the encoded pool). `scored_0214` was only feasible: objective 123, bound 108.

Helper bundles changed the encoded pool on `scored_0158` and were generated on three other puzzles, but none of those solves beat the incumbent length. On several puzzles the helpers were removed by the value cap, so arm B’s hash matched arm A.

## Follow-up

Only `scored_0214` had a bound below the incumbent, so it was solved again for 15s (`reports/repair_followup_0214.json`). Status stayed feasible, objective 123, bound 109, scheduled length 123. Saved: **0**.

## Score

**125,190.** Accepted competition improvements: **0**. `submission.csv` was not rewritten.

## Next experiment

Give the list scheduler a short backtrack on the two puzzles that still die at 48 live registers (`scored_0010`, `scored_0552`), using the stored program as the feasibility reference. That addresses the only reconstruction failures in this set. It does not, by itself, show a shorter encoded objective. Separately, `scored_0214` still has a bound of 109 against a feasible 123 after 15s; a longer solve of that one pool is the only place this run left an open gap inside the encoded model.
