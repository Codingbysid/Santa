# Local pass

Score before and after: **125,190**. The frozen baseline was not modified. No shorter program was accepted.

## Public-import test

The importer was right. `load_candidates_from_csv` uses `csv.reader`, so a program cell has to be one quoted CSV field. The test wrote raw JSON after a comma, and every row was split into invalid fragments, so `scored_0001` never entered the map.

The fixture now writes the file with `csv.writer`. Duplicate ids keep the shortest valid program, and the invalid row is counted. `tests/test_public_import.py` and `tests/test_window.py` pass.

## Helper bundles

A bundle counts only when some one-step construction of the helper uses values built outside the incumbent region, the region's other exports stay available, and `region instructions - 2` is at least 1. A synthetic chain to 36 meets that bar.

On the eight diagnostic puzzles, bundles emitted and uses examined were nonzero for three puzzles. **Positive net savings: 0.** Connected helpers were not cheaper replacements of those regions. `reports/bundle_savings.json`.

## Instruction windows

A window keeps the prefix register state, the suffix's live-out registers, and targets first covered inside the window. The replacement has to be shorter and the spliced program has to pass exact replay.

| Scan | Coverage | Verified saves |
|---|---|---:|
| Delete a dead 1-instruction window | all 1,000 puzzles | 0 |
| Span 2, at most 2 written registers | all 1,000 | 0 |
| Span 3, at most 3 written registers | all 1,000 | 0 |
| Span 4, at most 3 written registers | the eight diagnostic puzzles | 0 |

The search may only build values the window already produced, plus the entry registers. It did not find a shorter legal splice.

## scored_0214

12 seconds on the incumbent, its archived variants, cross recipes, and helper bundles.

| | |
|---|---|
| Status | FEASIBLE, not optimal |
| Objective | 123, equal to the incumbent |
| Bound | 108 |
| Scheduled program verified | 123 |
| Instructions saved | 0 |

The bound is unfinished search in that encoded pool. It is not a program, and it is not evidence that a 108-instruction solution exists. `reports/scored_0214_side.json`.
