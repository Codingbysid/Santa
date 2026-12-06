# One-intermediate window search

Score before and after: **125,190**. No program was accepted. `submission.csv` was not written. The frozen baseline was not touched.

Settings: spans 3–6, at most 16 alignments per span, 4 candidate new values, 800 register states per novel, 0.02s per window, 180s overall. Seed is unused; operand and novel order is sorted.

The regression in `tests/test_window_one.py` builds 24 as four adds. With no new value the production search does not shorten it. Allowing 6, which that window never computed, yields a verified 3-instruction program.

## Eight diagnostic puzzles

Every one of `scored_0010`, `scored_0408`, `scored_0158`, `scored_0544`, `scored_0552`, `scored_0013`, `scored_0214`, `scored_0632` returned 0 verified improvements, and each hit its per-puzzle slice of the budget.

## Stratified expansion

One pass of 12 length-stratified puzzles was started with the time left. Completed with no improvement: `scored_0485` (too short for span 3), `scored_0654`, `scored_0522`, `scored_0486`, `scored_0152`. `scored_0972` was not searched; the 180s budget was already spent.

## Totals

| | |
|---|---:|
| Windows attempted | 434 |
| Windows that hit a node or time cap | 376 |
| Alignments not sampled | 3,056 |
| Templates generated | 9,158 |
| Verified improvements | 0 |
| Wall | 180.2s |
| CPU | 179.8s |

This is not an exhaustive failure. Most attempted windows stopped at a candidate or time limit, and most alignments were never generated.
