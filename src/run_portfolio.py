"""Portfolio Runner: benchmark on practice_puzzles.csv & run on puzzles.csv."""

from __future__ import annotations

import collections
import csv
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.eda import CLASSIFIER_FEATURES, extract_features, knn_predict_one, standardize
from src.manager import SolutionManager
from src.solvers import solve_base, solve_diff, solve_hybrid, solve_mult, solve_tiny
from src.verify import verify_program

SOLVER_NAMES = ("base", "diff", "mult", "hybrid", "tiny")


def _naive_len(starts: List[int], targets: List[int]) -> int:
    # Exact match to sample_submission formula: 1 + sum(1 + (b-1) + (pop-1) for t > 1)
    s_set = set(starts)
    uncov = [t for t in set(targets) if t not in s_set]
    total = 1
    for t in uncov:
        if t > 1:
            total += 1 + (t.bit_length() - 1) + (t.bit_count() - 1)
    return total


def _solve_one(task: Tuple[str, List[int], List[int], int, int]) -> Tuple[str, Dict[str, Optional[List[List]]], int]:
    pid, starts, targets, vlim, nreg = task
    solvers = (
        ("base", solve_base),
        ("diff", solve_diff),
        ("mult", solve_mult),
        ("hybrid", solve_hybrid),
        ("tiny", solve_tiny),
    )
    results: Dict[str, Optional[List[List]]] = {}
    for name, fn in solvers:
        prog = fn(starts, targets, vlim, nreg)
        if prog is not None:
            ok, msg, _ = verify_program(starts, targets, vlim, prog, nreg)
            if not ok:
                raise RuntimeError(f"{pid} solver {name} produced INVALID program: {msg}")
        results[name] = prog
    return pid, results, _naive_len(starts, targets)


def run_practice_benchmark(workers: int) -> List[Dict]:
    practice_tasks = []
    meta: Dict[str, Dict] = {}
    practice_feats = []

    with open("data/practice_puzzles.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            starts = json.loads(row["starting_values"])
            targets = json.loads(row["targets"])
            vlim = int(row["value_limit"])
            nreg = int(row["registers"])
            fam = row["family"]
            lb = int(row["lower_bound"])
            practice_tasks.append((pid, starts, targets, vlim, nreg))
            meta[pid] = {
                "family": fam,
                "lb": lb,
                "n_targets": len(targets),
            }
            feat = extract_features(starts, targets, vlim)
            feat["family"] = fam
            practice_feats.append(feat)

    t0 = time.perf_counter()
    by_fam: Dict[str, List[Dict]] = collections.defaultdict(list)
    all_records: List[Dict] = []

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for pid, res, naive_l in ex.map(_solve_one, practice_tasks, chunksize=4):
            rec = {"id": pid, "naive": naive_l, **meta[pid]}
            best_len = naive_l
            best_name = "naive"
            for name in SOLVER_NAMES:
                prog = res[name]
                l = len(prog) if prog is not None else None
                rec[name] = l
                if l is not None and l < best_len:
                    best_len = l
                    best_name = name
            rec["best"] = best_len
            rec["winner"] = best_name
            by_fam[rec["family"]].append(rec)
            all_records.append(rec)

    dt = time.perf_counter() - t0
    print("=" * 92)
    print(f"PRACTICE BENCHMARK (200 puzzles, {workers} workers, {dt:.1f}s)")
    print("=" * 92)
    header = (
        f"{'family':<15} {'n':>3} {'naive':>8} {'base':>8} {'diff':>8} "
        f"{'mult':>8} {'hybrid':>8} {'tiny':>8} {'best':>8} {'lb':>6} {'drop%':>7}"
    )
    print(header)
    print("-" * len(header))

    families = ["independent", "shared", "mixed", "multiplicative", "tiny"]
    for fam in families + ["OVERALL"]:
        rs = all_records if fam == "OVERALL" else by_fam[fam]
        n = len(rs)
        m_naive = statistics.mean(r["naive"] for r in rs)
        m_best = statistics.mean(r["best"] for r in rs)
        m_lb = statistics.mean(r["lb"] for r in rs)
        drop = 100.0 * (1.0 - m_best / m_naive)

        def fmt(col: str) -> str:
            vals = [r[col] for r in rs if r[col] is not None]
            if not vals:
                return f"{'—':>8}"
            if len(vals) < n:
                # Show mean on solved (with *)
                return f"{statistics.mean(vals):7.1f}*"
            return f"{statistics.mean(vals):8.1f}"

        print(
            f"{fam:<15} {n:>3d} {m_naive:8.1f} {fmt('base')} {fmt('diff')} "
            f"{fmt('mult')} {fmt('hybrid')} {fmt('tiny')} {m_best:8.1f} {m_lb:6.1f} {drop:6.1f}%"
        )

    return practice_feats


def run_scored(practice_feats: List[Dict], workers: int) -> None:
    mgr = SolutionManager("data/puzzles.csv", "solutions")
    # Ensure baseline sample_submission is initialized if any missing
    if mgr.total_score()[1] < len(mgr.puzzle_order):
        mgr.init_from_submission("data/sample_submission.csv", source="sample_submission")

    baseline_lengths: Dict[str, int] = {}
    with open("data/sample_submission.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            baseline_lengths[row["id"]] = len(json.loads(row["program"]))

    tasks = []
    puzzle_meta: Dict[str, Dict] = {}
    scored_feats = []

    train_vecs, std_stats = standardize(practice_feats, CLASSIFIER_FEATURES)
    train_labels = [r["family"] for r in practice_feats]

    for pid in mgr.puzzle_order:
        starts, targets, vlim, nreg = mgr.puzzles[pid]
        tasks.append((pid, starts, targets, vlim, nreg))
        feat = extract_features(starts, targets, vlim)
        scored_feats.append(feat)
        puzzle_meta[pid] = {
            "n_targets": len(targets),
            "max_bits": max(t.bit_length() for t in targets),
            "headroom": vlim / max(targets),
            "baseline": baseline_lengths[pid],
        }

    scored_vecs, _ = standardize(scored_feats, CLASSIFIER_FEATURES, stats=std_stats)
    for pid, vec in zip(mgr.puzzle_order, scored_vecs):
        puzzle_meta[pid]["est_family"] = knn_predict_one(vec, train_vecs, train_labels, k=5)

    t0 = time.perf_counter()
    solver_totals: Dict[str, int] = collections.Counter()
    solver_solved: Dict[str, int] = collections.Counter()
    strict_wins: Dict[str, int] = collections.Counter()
    tie_wins: Dict[str, int] = collections.Counter()
    portfolio_rows: List[Tuple[int, str, str]] = []

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for pid, res, _ in ex.map(_solve_one, tasks, chunksize=8):
            valid_cands: List[Tuple[int, str, List[List]]] = []
            for name in SOLVER_NAMES:
                prog = res[name]
                if prog is not None:
                    l = len(prog)
                    solver_totals[name] += l
                    solver_solved[name] += 1
                    valid_cands.append((l, name, prog))
                else:
                    # Fallback to baseline for standalone solver total comparison
                    solver_totals[name] += puzzle_meta[pid]["baseline"]

            # Submit longest first, shortest last so manager stores shortest + winning solver name
            valid_cands.sort(key=lambda x: (-x[0], x[1]))
            for l, name, prog in valid_cands:
                mgr.submit_candidate(pid, prog, source=name)

            best_stored = mgr.get_best(pid)
            assert best_stored is not None
            best_len = int(best_stored["length"])
            best_src = str(best_stored["source"])
            strict_wins[best_src] += 1

            for l, name, _ in valid_cands:
                if l == best_len:
                    tie_wins[name] += 1

            portfolio_rows.append((best_len, pid, best_src))

    dt = time.perf_counter() - t0
    new_total = mgr.export_submission("submission.csv")
    base_total = sum(baseline_lengths.values())
    saved = base_total - new_total

    print("\n" + "=" * 92)
    print(f"SCORED DATASET RESULTS (1,000 puzzles, {workers} workers, {dt:.1f}s)")
    print("=" * 92)
    print(f"Baseline score: {base_total:,}")
    print(f"New total score: {new_total:,}  (saved {saved:,} ops, -{100.0 * saved / base_total:.2f}%)")
    print(f"Mean length/puzzle: {new_total / len(mgr.puzzle_order):.2f} (was {base_total / len(mgr.puzzle_order):.2f})")

    print("\nSolver breakdown (1,000 puzzles):")
    print(f"{'solver':<12} {'solved':>7} {'standalone_tot':>15} {'wins(unique)':>13} {'ties_for_best':>14}")
    print("-" * 66)
    for name in SOLVER_NAMES:
        print(
            f"{name:<12} {solver_solved[name]:>7d} {solver_totals[name]:>15,} "
            f"{strict_wins[name]:>13d} {tie_wins[name]:>14d}"
        )
    if strict_wins.get("sample_submission", 0) > 0:
        print(f"{'sample_sub':<12} {1000:>7d} {base_total:>15,} {strict_wins['sample_submission']:>13d}")

    # Estimated family breakdown
    fam_base: Dict[str, int] = collections.Counter()
    fam_new: Dict[str, int] = collections.Counter()
    fam_cnt: Dict[str, int] = collections.Counter()
    for best_len, pid, _ in portfolio_rows:
        ef = puzzle_meta[pid]["est_family"]
        fam_cnt[ef] += 1
        fam_base[ef] += puzzle_meta[pid]["baseline"]
        fam_new[ef] += best_len

    print("\nEstimated Family Score Drop:")
    print(f"{'est_family':<15} {'count':>6} {'baseline':>11} {'new_score':>11} {'drop%':>8} {'new_mean':>9}")
    print("-" * 65)
    for fam in ["independent", "shared", "mixed", "multiplicative", "tiny"]:
        b = fam_base[fam]
        nw = fam_new[fam]
        cnt = fam_cnt[fam]
        dr = 100.0 * (1.0 - nw / b) if b else 0.0
        print(f"{fam:<15} {cnt:>6d} {b:>11,} {nw:>11,} {dr:>7.2f}% {nw / max(1, cnt):>9.1f}")

    # Top 10 heaviest remaining puzzles
    portfolio_rows.sort(reverse=True)
    print("\nTop 10 Heaviest Puzzles After Phase 2:")
    print(f"{'id':<13} {'new_len':>8} {'base_len':>9} {'winner':<10} {'est_fam':<14} {'tgts':>5} {'bits':>5} {'headroom':>9}")
    print("-" * 80)
    for best_len, pid, best_src in portfolio_rows[:10]:
        m = puzzle_meta[pid]
        print(
            f"{pid:<13} {best_len:>8,} {m['baseline']:>9,} {best_src:<10} "
            f"{m['est_family']:<14} {m['n_targets']:>5d} {m['max_bits']:>5d} {m['headroom']:>8.3f}x"
        )


def main() -> None:
    workers = min(8, os.cpu_count() or 4)
    practice_feats = run_practice_benchmark(workers)
    run_scored(practice_feats, workers)


if __name__ == "__main__":
    main()
