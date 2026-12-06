# Window search after the arithmetic-index fix

Independently replayed score: **125,190**. Instructions saved: **0**. `submission.csv` was not rewritten. Baseline manifest hash `947fa88895ba689228f81e3f897ab108909a53196b4bc0213351663a8120816b` is unchanged.

## What the profile showed

On `scored_0010`, spans 3–4, the previous generator spent 5.38s on three windows and expanded almost no states. `apply_op` was called 21.8 million times inside `_builds`, which `_backward_novels` invoked once per candidate value and which scanned the whole operand pool whenever the value could not be built.

The 0.02s limit was checked only after that scan, and each window also replayed the program before the timer started. “800 states” is the BFS expansion cap **per novel**, not per window and not a cap on arithmetic. The novel cap keeps the first 4 (this run) or 8 (default) ranked helpers and drops the rest. On a mid-program window of `scored_0010` that dropped 2,159 helpers, so a useful helper can be excluded. That is a candidate limit, not a proof.

Entry/exit extraction was about 1ms for those three windows. Register search, before the fix, barely ran.

## What changed

One forward pass builds every legal `+`, positive `-`, `*`, and exact `/` on the operand pool. Backward requirements then look up whether a new value has a construction. Helpers are ranked by how many outputs they touch, then by whether both construction operands are already entry values, then by the value.

Register search writes a suffix-live value only into the physical register that must hold it. Scratch registers that currently hold the same contents share one destination. The state key is the relevant registers and their definedness, target coverage, which novel is in play, and whether it has been built. A longer path to that same key is dropped. A missing live-out that cannot be written in the remaining instructions is pruned. Hitting the node cap or the novel cap is not an exhaustive result.

## Comparison

Same span-3 prefix window, novel cap 4. The old scan of candidate values took 0.53s on `scored_0010` instructions 80–84 (pool 42, 2,163 build checks). The index took 0.006s. The full optimized window, including the register search, took 0.016s, expanded 129 states, and did not hit the state cap. The eight prefix windows in the table below are too small for the old scan to show that gap; several finished in under 1ms on both sides.

Fixed manifest, chosen from lengths before the search: the eight diagnostic puzzles plus eight length-stratified puzzles (`scored_0485`, `scored_0253`, `scored_0738`, `scored_0669`, `scored_0185`, `scored_0670`, `scored_0725`, `scored_0183`). Five alignments each (0, 0.25, 0.5, 0.75, 1) at spans 3, 4, 5, and 6. Round-robin across puzzles. Spans 5–6 were queued behind 3–4 and the whole manifest finished before the 480s handoff, still inside the 600s CPU budget.

| Set | Windows | Hit a cap | States | Templates | Novels dropped by the cap | Improvements |
|---|---:|---:|---:|---:|---:|---:|
| Diagnostic | 160 | 3 | 6,292 | 21,360 | 198,078 | 0 |
| Stratified | 140 | 5 | 4,463 | 19,407 | 161,872 | 0 |

Wall 2.5s, CPU 2.4s. Duplicate-state rejections: 48,335 diagnostic and 83,344 stratified. Three hundred alignments were in the manifest; 300 were attempted. Eight of those stopped at the state or time cap.

No shorter spliced program passed full replay. This does not mean no shorter window exists: the novel cap discarded on the order of 10^5 candidate helpers, and eight windows did not finish their state search.
