# Context for the next model

Repo: https://github.com/Codingbysid/Santa
HEAD on `main`: `29f5ff8` (window-search index + working-tree cleanup).
Do not treat a lower solver bound as a program. Do not claim a capped search proved that no shorter program exists. Score has not moved since the public merge.

## Score

| Stage | Score | What it was |
|---|---:|---|
| Local programs before any public import | 191,998 | Our own search, commit `566906a` |
| After merging public CSVs, independently replayed | **125,190** | Inherited. Not an optimizer gain. 984 puzzles shorter, 16 kept |
| Every later search (Triwalk, restarts, joint rebuild, CP-SAT recombine, dead-window deletion, span 2–3 on all 1,000, one-intermediate windows) | **125,190** | Verified instructions saved: **0** |

Frozen baseline: `baselines/baseline_20261205T133529Z`
Manifest SHA-256: `947fa88895ba689228f81e3f897ab108909a53196b4bc0213351663a8120816b`
1,000 / 1,000 programs valid. Mean length about 125. Length quartiles roughly 93 / 113 / 168. Target counts 1–32. Registers are 48. Value limit is per puzzle and can be enormous.

Gap from 125,190 to 123,190 is 2,000. Nothing we measured supports projecting that gap closed.

## What a puzzle is

Santa 2026 Elf Calculator. Each row of `data/puzzles.csv` has `id`, `starting_values`, `targets`, `value_limit`, `registers`.

A program is a list of `[op, i, j, d]` with `op` in `+ - * /`. Sources must already hold values. Subtraction must be strictly positive. Division must be exact. Every result is an integer in `[1, value_limit]`. Writing a register overwrites it. A target counts as covered the first time it appears, even if a later instruction overwrites it. There is no move instruction: the only way to place a value in a register is to compute it there. Score of a puzzle is the instruction count. Competition score is the sum over `scored_0001` … `scored_1000`.

`src/verify.py` is the referee. `src/manager.py` stores one best program per puzzle under `solutions/scored_XXXX.json` and replaces it only when a candidate is valid and strictly shorter (`os.replace`). Export requires the CSV header `id,program` in that order and rejects duplicate, missing, and unexpected ids. Boolean register indices are rejected (`bool` is an `int` subclass).

## Architecture that is actually on disk

```
data/puzzles.csv --> SolutionManager --> solutions/scored_*.json
                         |
                         v
                    verify_program / score_submission
                         |
         +---------------+--------------------+
         v               v                    v
   window_one.py    joint_rebuild.py    public_import.py
   (active search)  recombine_region.py  archive.py
                    window_replace.py    program_graph.py
```

Active search path is only `src/window_one.py`:

1. Replay the incumbent up to a window `[i, j)` of 3–6 instructions.
2. Entry state is the real register file at `i`.
3. A register is live-out if the unchanged suffix reads it before overwriting it. That value must sit in that same register after the replacement. No free copy and no renaming at the boundary.
4. Any target whose first appearance is inside the window must still be produced.
5. The replacement may compute one value that the window's entry values and the window's own results did not already contain. Building it and using it both cost instructions.
6. Candidates are templates: legal ops whose result is that new value, a required output, or a direct operand of those templates. They come from one arithmetic index of the operand pool (capped around 24 values), not from a fresh nested scan per candidate.
7. BFS walks executable register states. Suffix-live results are written only into the required physical register. Scratch registers that currently hold the same contents share one destination. The state key is relevant registers and definedness, target coverage, which new value is in play, and whether it has been built. A longer path to the same key is dropped.
8. The candidate is spliced into the full program and `verify_program` replays the whole thing. Accept only if strictly shorter.

`joint_rebuild.py` and `recombine_region.py` are older whole-graph rebuilds (greedy closure and CP-SAT over recipes). They are still imported by tests. They have not saved an instruction on a real puzzle. CP-SAT "OPTIMAL" means optimal for the encoded recipe pool only. A bound below the incumbent means the solver did not finish. It is not a program of that length. `scored_0214` was the example: incumbent 123, feasible objective 123, bound 108 after 12s on a large pool, verified schedule still 123. On the incumbent-plus-cross pool alone it closed at OPTIMAL 123.

`window_replace.py` is the earlier window search that may not introduce a new value. Span-1 dead deletion, span-2, and span-3 were run on all 1,000 puzzles. Span 4 on the eight diagnostic ids. Verified saves: 0.

Removed from the working tree, still on GitHub: Python portfolio solvers, the C++ `native/` optimizer, Triwalk runners, `data/public/` third-party dump, extra baselines, old reports. Recovery:

```bash
git fetch origin
git checkout 522ec103af81e166880ff71f9b277baaadf7b1d3 -- native data/public src/solvers
git checkout afe48fc8c256a60daa3f21ff67a057413c4f1aaa
```

`522ec10` is `origin/main` before cleanup. `afe48fc` is `origin/archive/pre-cleanup-20261206`.

## Where we are stuck

No verified instruction has been saved on a real puzzle since the public programs were merged. The machinery can shorten a synthetic case: four adds that build 24 from 2 cannot be shortened inside that value set; allowing the new intermediate 6 yields a verified 3-instruction program (`tests/test_window_one.py`). Real windows have not produced an analogous splice that survives full replay.

The latest search is fast and still empty. A fixed manifest of 300 windows (8 diagnostic + 8 length-stratified, five alignments, spans 3–6) finished in 2.5s CPU. 300 attempted, 8 hit a state or time cap, about 360,000 lower-ranked new values were never tried, 0 improvements. Details: `reports/window_compare.json` and `reports/EXPERIMENT.md`.

So the blocker is not "the machine is too slow to run the search we specified." It is:

1. The operand pool is about 24 values and the novel cap keeps 4 helpers per window. Most backward-generated helpers are discarded before the BFS. Ranking is "how many outputs does this touch," then "can both construction operands be entry values," then the integer. That is not a measured instruction saving against the incumbent region.
2. Templates only rebuild the new value, the live-out goals, and the direct operands of those templates. A shorter plan that needs a different known intermediate never enters the graph.
3. Scratch destinations collapse registers that currently hold the same value. That is safe for the suffix, and it can also block a schedule that needed two different scratch slots with equal current contents.
4. Whole-program recipe search, when it was tried, either reproduced the incumbent length or failed to schedule the chosen graph into 48 registers (`scored_0010` and `scored_0552` hit a heuristic register-pressure failure even on their own recipes). Six of the eight diagnostic graphs do reschedule at the same length. Failure there is not a proof they need more than 48 registers: the stored programs already fit.
5. Public frontiers we imported were already polished. Restarts from the incumbent and from structurally different archived variants, Triwalk, joint cones, and CP-SAT recombination all saved 0 on the samples we ran. Helper bundles that are merely connected to an output were measured separately: on the eight puzzles, zero bundles had a positive net replacement of the incumbent region.

## What not to propose as if it were new evidence

- Another audit that reruns Triwalk, joint rebuild, or CP-SAT on `scored_0214` and treats a bound as a length.
- "No shorter program exists" from any capped window.
- A 1,000-puzzle sweep of the same 4-novel, 24-operand template set. The 300-window manifest already finished in 2.5s with no gain. More of the same alignments is cheap and has not been shown to be the missing ingredient.
- Deleting `joint_rebuild.py` just because its measured gain is zero. Tests still use it.

## Files to attach with this note

- `README.md`
- `reports/EXPERIMENT.md`
- `reports/window_compare.json`
- `src/window_one.py`
- `src/verify.py`
- `tests/test_window_one.py`

Older narrative, not in the working tree: `reports/DIAGNOSTIC.md` and `reports/LOCAL_PASS.md` at commit `522ec10`. `reports/WINDOW_ONE.md` is at `afe48fc`.

## Suggested question

Given these rules and a verified 125,190 store, propose one experiment that can save a verified instruction on a real puzzle. Name which candidate limit it changes (novel cap, operand pool, template depth, or scratch-register policy), how a negative result would be labeled, and why that differs from searching more alignments of the current 4-novel template BFS.
