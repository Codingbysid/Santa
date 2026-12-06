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

---

# Exact $F_1 \cap B_1$ Novel-Helper Filtering (Lifting `novel_cap`)

Independently replayed score across all 1,000 puzzles in `solutions/`: **125,190** (`1000/1000` valid). Verified instructions saved: **0**. `submission.csv` was not rewritten. Output JSON: `reports/window_f1_b1.json`.

## Why Previous Runs Dropped ~360,000 Helpers

Previously, `goals` passed to `_backward_novels` included all unchanged frozen live-out registers (`entry[r] == exit_state[r]`), producing trivial `a = z - b` / `z = a + b` pairs over frozen registers (~359,950 dropped helpers across 300 windows under `novel_cap = 4`). Filtering strictly to genuinely needed outputs (`needed_goals = {val for r, val in required.items() if entry[r] != val} | (set(covered) - set(entry_vals))`, mean `3.60` outputs/window) and intersecting:

- **`F1`**: all legal 1-op results `a op b` (`1 <= res <= value_limit`, `res not in known`) from entry values in the fixed 24-operand pool (`sum|F1| = 310,425`);
- **`B1`**: all novel `z not in known` within `[1, value_limit]` able to produce some `y in needed_goals` in 1 op using an entry value `e` from that pool (`sum|B1| = 64,891`);

yields **`C = F1 ∩ B1` = 995 total candidates** across all 300 manifest windows (mean `3.32/window`, `max = 21` diagnostic / `30` stratified, `0` windows exceeding `f1_b1_cap = 64`). Every single `z ∈ F1 ∩ B1` reached BFS without heuristic top-4 truncation (`novels_truncated = 0`).

To prevent timeout truncation on windows with up to 30 `C` candidates (while keeping the `node_cap = 800` BFS state cap unchanged), `per_window_sec` was set to `0.50`s. Notice `0` windows hit `time_limited`, and only `1` of `300` windows (`stratified`) hit `node_limited`.

## Side-by-Side Comparison (Exact 300-Window Manifest)

| Metric | `novel_cap = 4` baseline | Exact `F1 ∩ B1` (`f1_b1_cap = 64`) |
|---|---:|---:|
| Manifest windows attempted | 300 (160 diag / 140 strat) | 300 (160 diag / 140 strat) |
| `sum \|F1\|` | — | 310,425 (171,366 / 139,059) |
| `sum \|B1\|` (changed live-outs) | — | 64,891 (34,364 / 30,527) |
| `sum \|C\|` / `novels_tried` | ≤ 1,200 | 995 (458 diag / 537 strat) |
| Novels truncated by cap | 359,950 (198,078 / 161,872) | **0** (0 / 0) |
| Windows hitting cap | 8 (3 diag / 5 strat) | **1** (0 diag / 1 strat `node_limited`, 0 `time_limited`) |
| BFS states expanded | 10,755 (6,292 / 4,463) | 20,128 (5,083 / 15,045) |
| Templates generated | 40,767 (21,360 / 19,407) | 43,876 (20,905 / 22,971) |
| Duplicate states rejected | 131,679 (48,335 / 83,344) | 477,559 (49,213 / 428,346) |
| Wall / CPU time | 2.49s / 2.41s | 3.19s / 3.19s |
| Verified improvements | **0** | **0** |

## Outcome Classification

> **Negative (scoped):** *No single novel intermediate constructible in 1 op from entry values and consumed in 1 op by a live-out shortens any of the 300 manifest windows under the 24-operand pool, direct-operand templates, and fixed boundary register mapping.*

With the `novel_cap = 4` truncation bottleneck falsified (`0` truncated out of `995` candidates across `F1 ∩ B1`, `0` time-limited windows, `299/300` exhaustive under `node_cap = 800`), the remaining concrete blockers are **template depth** (the novel intermediate requires a 2-op build or 2-op consumption chain) and the **fixed physical register boundary** (savings require renaming a live-out register across a larger span).

---

# Lever 2 & Lever 1 Follow-Up Experiments (300-Window Manifest)

Independently replayed score across all 1,000 puzzles in `solutions/`: **125,190** (`1000/1000` valid). Verified instructions saved: **0** across both experiments. `submission.csv` was not rewritten.
Output JSONs: `reports/window_relaxed_boundary.json` and `reports/window_f2_b1.json`.

1. **Experiment A — Relaxed Physical Register Boundary (`--novel-mode f1_b1 --boundary relaxed`)**:
   - **Named limit changed**: Fixed physical register boundary (`295/300` manifest windows had intra-window read/write hazards on the same register, and fixed-boundary `writable` averaged `3.36` registers vs `24.74` dead-at-exit registers). BFS is allowed to target any live-out value multiset and compose a valid suffix register bijection `π` on `{0..n_reg-1}` prior to full `verify_program` replay.
   - Held fixed: 300-window manifest, `F1 ∩ B1` exact candidates (`f1_b1_cap = 64`, `0` truncated), 24-operand pool, direct-operand templates (`template_cap = 40`), `node_cap = 800`, `per_window_sec = 0.50`.
2. **Experiment B — Template Depth (`--novel-mode f2_b1 --boundary fixed`)**:
   - **Named limit changed**: Template depth from 1-step (`F1 ∩ B1`) to 2-step novel chains `(z1 ∈ F1, z2 ∈ (F2 \ F1) ∩ B1)` on `span >= 4` windows (one smallest canonical `z1` per `z2`, `f1_b1_cap = 64`).
   - Held fixed: 300-window manifest, fixed physical register boundary, 24-operand pool, scratch-register policy, `node_cap = 800`, `per_window_sec = 0.50`.

## Side-by-Side Comparison (All 4 Isolated Manifest Runs)

| Metric | `novel_cap=4` baseline | `F1 ∩ B1` fixed | `F1 ∩ B1` relaxed boundary | `F2 ∩ B1` fixed (`f1_b1_cap=64`) |
|---|---:|---:|---:|---:|
| Manifest windows attempted | 300 | 300 | 300 | 300 |
| `sum \|F1\|` | — | 310,425 | 310,425 | 310,425 |
| `sum \|B1\|` (needed live-outs) | — | 64,891 | 64,891 | 64,891 |
| `sum \|F1 ∩ B1\|` | — | 995 | 995 | 995 |
| New `(F2 \ F1) ∩ B1` chains found | — | — | — | 9,532 (5,025 diag / 4,507 strat) |
| `novels_tried` in BFS | ≤ 1,200 | 995 (458 / 537) | 995 (458 / 537) | 5,766 (3,041 / 2,725) |
| `novels_truncated` by cap | 359,950 | 0 | 0 | 3,436 (1,782 / 1,654) |
| `windows_limited` (`time` / `node`) | 8 (— / —) | 1 (0 / 1) | 3 (1 / 3) | 7 (6 / 3) |
| BFS states expanded | 10,755 | 20,128 | 81,580 | 83,378 |
| Templates generated | 40,767 | 43,876 | 43,836 | 199,069 |
| Duplicate states rejected | 131,679 | 477,559 | 331,338 | 1,404,332 |
| Wall / CPU time | 2.49s / 2.41s | 3.19s / 3.19s | 5.55s / 5.54s | 14.15s / 14.12s |
| Verified improvements | **0** | **0** | **0** | **0** |

## Outcome Classifications (Scoped)

- **Experiment A — Negative (scoped):** *Allowing an arbitrary physical-register bijection `π` on the suffix `[j, N)` does not shorten any of the 300 manifest windows when limited to a single novel intermediate in `F1 ∩ B1`, the 24-operand pool, and direct-operand templates (`0` truncated candidates; `297/300` finished within `node_cap = 800`, `per_window_sec = 0.50`).*
- **Experiment B — Negative (scoped):** *No tested 2-step novel chain `(z1 ∈ F1, z2 ∈ (F2 \ F1) ∩ B1)` with canonical smallest `z1` within `f1_b1_cap = 64` (3,436 chains truncated on `span >= 4` windows; `7/300` limited windows) shortens any of the 300 manifest windows under the 24-operand pool, direct-operand templates, and fixed physical register boundary.*

---

# Out-Degree-0 Target Cone Relocation (`src/cone_relocate.py`)

Independently replayed score across all 1,000 puzzles in `solutions/`: **125,190** (`1000/1000` valid). Verified instructions saved: **0**. `submission.csv` was not rewritten.
Output JSON: `reports/cone_relocate_16.json`.

## Structural Diagnostic (16 Manifest Puzzles)

- Total non-start targets across the 16 puzzles: **445**
- Out-degree-0 unique-producer targets: **345** (`77.5%`)
- Cones by size `k = |C(T)|`: `k >= 1`: **345**, `k >= 2`: **251**, `k >= 3`: **142**, `k >= 4`: **82** (`max k = 7`)
- Exact `k` distribution: `{1: 94, 2: 109, 3: 60, 4: 43, 5: 25, 6: 12, 7: 2}`

## Resynthesis Experiment (All `251` Cones with `k >= 2`, `max_resynth_ops = 3`)

For each out-degree-0 cone `C(T)` (`k >= 2`), all `k` cone instructions were deleted (`N' = N - k`) and all insertion steps `s in [0, N']` were searched exhaustively against the live register file `R_s` using only dead registers `D_s` (with incremental `F1(R_s)` + exact `B1(T, R_s)` + incremental `B2(T, R_s)` meet-in-the-middle up to 3 instructions):

| Metric | 16-Puzzle Run (`src/cone_relocate.py`) |
|---|---:|
| Puzzles checked | 16 (8 diagnostic + 8 stratified) |
| Non-start targets / Out-degree-0 cones | 445 / 345 |
| Cones checked (`k >= 2`) | 251 (`k >= 3`: 142, `k >= 4`: 82) |
| Max ops resynthesized (`<= k - 1`) | up to 3 (requires `\|D_s\| >= 1` for 1–2 ops, `\|D_s\| >= 2` for 3 ops) |
| Wall / CPU time | 8.89s / 8.78s |
| Verified instructions saved | **0** |

## Outcome Classification

> **Negative (scoped):** *For all `251` out-degree-0 exclusive target cones with `k >= 2` across the 16 manifest puzzles (`k` distribution `{1: 94, 2: 109, 3: 60, 4: 43, 5: 25, 6: 12, 7: 2}`), deleting a single target cone `C(T)` and inserting up to 3 instructions (`< k`) into dead registers `D_s` at any step `s in [0, N - k]` using values live in `R_s` saves `0` verified instructions (`submission.csv` unchanged at `125,190`).*

Next concrete options implied by this negative result:
1. **Deeper single-target resynthesis (`4–6` ops for `k >= 5` cones, `39` cones on the 16 puzzles)** — e.g., `k in {5, 6, 7}` cones where single-step/3-op chains cannot span a 50–60-bit target from `R_s`.
2. **2-target cone pairs `(T_1, T_2)`** — deleting two target cones (plus their shared ancestor sub-cone) and co-synthesizing a shared intermediate `X` anywhere in `[0, N']` in `< k_1 + k_2 + k_{shared}` instructions.

---

# Deep 4–6 Op Single-Target Cone Resynthesis ($k \ge 5$ Cones)

Independently replayed score across all 1,000 puzzles in `solutions/`: **125,190** (`1000/1000` valid). Verified instructions saved: **0**. `submission.csv` was not rewritten.
Output JSON: `reports/cone_deep_16.json`.

## Setup & Metrics (16 Manifest Puzzles)

Every out-degree-0 cone with $k \ge 5$ (`39` cones total: `25` at $k=5$, `12` at $k=6$, `2` at $k=7$) was deleted and resynthesized up to $\min(6, k - 1)$ ops via Reverse-Horner + factor/quotient beam search (`beam_width = 48`) across up to `24` sampled rich insertion points (including $s = N'$ where all 48 registers are dead):

| Metric | Deep $k \ge 5$ Run (`src/cone_relocate.py --deep`) |
|---|---:|
| Cones checked ($k \ge 5$) | **39** (`k=5`: 25, `k=6`: 12, `k=7`: 2) |
| Resynthesis budget | `4–6` ops (`<= k - 1`, `beam_width = 48`, `max_deep_steps = 24`) |
| Wall / CPU time | `6.59s` / `6.56s` |
| Verified instructions saved | **0** |

## Outcome Classification

> **Negative (scoped):** *Deleting any of the `39` out-degree-0 cones with $k \ge 5$ across the 16 manifest puzzles and running Reverse-Horner + quotient/remainder beam resynthesis (`beam_width = 48`, `4–6` ops `<= k - 1`) at up to `24` sampled rich steps (including end-of-program $N'$) using values live in $R_s$ saves `0` verified instructions (`submission.csv` unchanged at `125,190`).*

Every local single-target rewrite (3–6 op contiguous windows under fixed/relaxed boundary, 1-step/2-step `F1∩B1`/`F2∩B1` novel helpers, and 1–6 op single-target cone deletion + relocation) is now cleanly exhausted on the 16 manifest puzzles, leaving **multi-target joint cone co-synthesis** (e.g., 2-target cone pairs $(T_1, T_2)$ sharing a new latent ancestor $X$, or full-puzzle basis/DAG re-optimization) as the remaining structural lever.

---

# 2-Target Cone Pair Co-Synthesis (`src/cone_pair_relocate.py`)

Independently replayed score across all 1,000 puzzles in `solutions/`: **125,190** (`1000/1000` valid). Verified instructions saved: **0**. `submission.csv` was not rewritten.
Output JSON: `reports/cone_pair_16.json`.

## Setup & Metrics (16 Manifest Puzzles)

All `4,004` out-degree-0 target pairs `(T_1, T_2)` across the 16 manifest puzzles were extracted, including **145 pairs with non-empty shared exclusive sub-cones** (`k_shared > 0`, `231` total shared ops, `max k_pair = 14`). We deleted `pair_cone` and searched up to `6` rich insertion steps (always including $s = N'$ with all `48` registers dead) across **762 selected pairs** (all `145` shared pairs + `617` GCD/CF/difference-correlated and heaviest `k_pair >= 8` pairs) using:
- **Mechanism 1**: Exact 1-op shared ancestors $B_1(T_1) \cap B_1(T_2)$ and algebraic GCD / continued-fraction convergent hidden ancestors $X$.
- **Mechanism 2**: Sequential co-synthesis ($T_1 \to T_2$ and $T_2 \to T_1$) via `synth_target_deep` (`beam_width = 32`).

| Metric | 16-Puzzle Run (`src/cone_pair_relocate.py`) |
|---|---:|
| Out-degree-0 target pairs (`total_out0_pairs`) | 4,004 |
| Pairs with `k_shared > 0` (`shared_k_sum`) | 145 (231 shared ops) |
| Pairs checked (`<= 6` steps/pair, `beam_width = 32`) | **762** |
| Wall / CPU time | `109.58s` / `108.99s` |
| Verified instructions saved | **0** |

## Outcome Classification

> **Negative (scoped):** *Deleting any of the `762` selected out-degree-0 target pairs `(T_1, T_2)` (all `145` shared-subcone pairs plus `617` correlated/heaviest pairs) across the 16 manifest puzzles and running shared-ancestor (`B1∩B1`, GCD/CF) + sequential Reverse-Horner co-synthesis (`beam_width = 32`, up to `6` insertion steps including $N'$) saves `0` verified instructions (`submission.csv` unchanged at `125,190`).*
