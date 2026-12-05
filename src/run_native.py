"""Phase 3 Native C++20 Driver: Practice Benchmark & Scored Portfolio Optimization."""

from __future__ import annotations

import collections
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.eda import CLASSIFIER_FEATURES, extract_features, knn_predict_one, standardize
from src.manager import SolutionManager
from src.solvers import solve_base, solve_diff, solve_hybrid, solve_tiny
from src.verify import verify_program

NATIVE_BIN = Path("native/optimizer")
NATIVE_SRCS = (
    Path("native/optimizer.cpp"),
    Path("native/arith.hpp"),
    Path("native/basis_opt.hpp"),
    Path("native/relations.hpp"),
    Path("native/mult_dag.hpp"),
    Path("native/phase5.hpp"),
    Path("native/phase6.hpp"),
)
PRACTICE_CACHE = Path("solutions/.practice_phase2_cache.json")


def ensure_compiled() -> None:
    need_build = not NATIVE_BIN.exists()
    if not need_build:
        bin_mtime = NATIVE_BIN.stat().st_mtime
        for src in NATIVE_SRCS:
            if src.stat().st_mtime > bin_mtime:
                need_build = True
                break
    if need_build:
        print("Compiling native/optimizer...")
        subprocess.run(
            [
                "clang++",
                "-O3",
                "-std=c++20",
                "-mcpu=native",
                "-pthread",
                "native/optimizer.cpp",
                "-o",
                str(NATIVE_BIN),
            ],
            check=True,
        )


def run_native_batch(
    items: Sequence[Tuple[str, List[int], List[int], int, int, List[List]]],
    threads: int,
) -> Dict[str, Tuple[str, List[List]]]:
    """Serialize puzzles + initial programs to temp file, run native/optimizer, verify outputs."""
    ensure_compiled()

    lines: List[str] = [str(len(items))]
    lookup: Dict[str, Tuple[List[int], List[int], int, int]] = {}
    for pid, starts, targets, vlim, nreg, prog in items:
        lookup[pid] = (starts, targets, vlim, nreg)
        lines.append(
            f"{pid} {vlim} {nreg} {len(starts)} "
            + " ".join(map(str, starts))
            + f" {len(targets)} "
            + " ".join(map(str, targets))
            + f" {len(prog)}"
        )
        for op, i, j, d in prog:
            lines.append(f"{op} {i} {j} {d}")

    with (
        tempfile.NamedTemporaryFile("w", suffix=".in.txt", delete=False) as fin,
        tempfile.NamedTemporaryFile("r", suffix=".out.txt", delete=False) as fout,
    ):
        fin.write("\n".join(lines) + "\n")
        fin_path, fout_path = fin.name, fout.name

    try:
        subprocess.run(
            [str(NATIVE_BIN), fin_path, fout_path, "--threads", str(threads)],
            check=True,
        )
        with open(fout_path, "r", encoding="utf-8") as f:
            toks = iter(f.read().split())
        n = int(next(toks))
        out: Dict[str, Tuple[str, List[List]]] = {}
        for _ in range(n):
            pid = next(toks)
            strat = next(toks)
            np = int(next(toks))
            prog: List[List] = []
            for _ in range(np):
                op = next(toks)
                i, j, d = int(next(toks)), int(next(toks)), int(next(toks))
                prog.append([op, i, j, d])
            starts, targets, vlim, nreg = lookup[pid]
            ok, msg, _ = verify_program(starts, targets, vlim, prog, nreg)
            if not ok:
                raise RuntimeError(f"Native optimizer emitted INVALID program for {pid}: {msg}")
            out[pid] = (strat, prog)
        return out
    finally:
        for p in (fin_path, fout_path):
            try:
                os.unlink(p)
            except OSError:
                pass


def _phase2_practice_one(task: Tuple[str, List[int], List[int], int, int]) -> Tuple[str, List[List]]:
    pid, starts, targets, vlim, nreg = task
    cands = []
    for fn in (solve_diff, solve_base, solve_tiny):
        p = fn(starts, targets, vlim, nreg)
        if p is not None:
            cands.append(p)
    best = min(cands, key=len)
    return pid, best


def run_practice_benchmark(threads: int) -> List[Dict]:
    practice_meta: Dict[str, Dict] = {}
    practice_tasks: List[Tuple[str, List[int], List[int], int, int]] = []
    practice_feats: List[Dict] = []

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
            practice_meta[pid] = {
                "starts": starts,
                "targets": targets,
                "vlim": vlim,
                "nreg": nreg,
                "family": fam,
                "lb": lb,
            }
            feat = extract_features(starts, targets, vlim)
            feat["family"] = fam
            practice_feats.append(feat)

    phase2_progs: Dict[str, List[List]] = {}
    if PRACTICE_CACHE.exists():
        with open(PRACTICE_CACHE, "r", encoding="utf-8") as f:
            phase2_progs = json.load(f)
    else:
        print(f"Building Phase 2 practice baseline across {threads} workers...")
        with ProcessPoolExecutor(max_workers=threads) as ex:
            for pid, prog in ex.map(_phase2_practice_one, practice_tasks, chunksize=4):
                phase2_progs[pid] = prog
        with open(PRACTICE_CACHE, "w", encoding="utf-8") as f:
            json.dump(phase2_progs, f, separators=(",", ":"))

    items = [
        (pid, practice_meta[pid]["starts"], practice_meta[pid]["targets"], practice_meta[pid]["vlim"], practice_meta[pid]["nreg"], phase2_progs[pid])
        for pid, *_ in practice_tasks
    ]

    t0 = time.perf_counter()
    native_res = run_native_batch(items, threads=threads)
    dt = time.perf_counter() - t0

    by_fam: Dict[str, List[Tuple[int, int, int, str]]] = collections.defaultdict(list)
    all_rows: List[Tuple[int, int, int, str]] = []
    for pid, *_ in practice_tasks:
        p2_len = len(phase2_progs[pid])
        strat, p3_prog = native_res[pid]
        p3_len = len(p3_prog)
        rec = (p2_len, p3_len, practice_meta[pid]["lb"], strat)
        by_fam[practice_meta[pid]["family"]].append(rec)
        all_rows.append(rec)

    print("=" * 128)
    print(f"PRACTICE BENCHMARK — PHASE 6 NATIVE C++20 (200 puzzles, {threads} threads, {dt:.1f}s; Phase 5 overall was 196.5)")
    print("=" * 128)
    print(
        f"{'family':<15} {'n':>4} {'phase2':>9} {'phase6':>9} {'drop%':>8} {'lb':>7} "
        f"{'bilin':>5} {'laten':>5} {'lean':>5} {'stein':>6} {'mitm':>5} {'bsa':>5}"
    )
    print("-" * 118)
    for fam in ["independent", "shared", "mixed", "multiplicative", "tiny", "OVERALL"]:
        rs = all_rows if fam == "OVERALL" else by_fam[fam]
        m2 = statistics.mean(x[0] for x in rs)
        m6 = statistics.mean(x[1] for x in rs)
        mlb = statistics.mean(x[2] for x in rs)
        drop = 100.0 * (1.0 - m6 / m2)
        n_bil = sum(1 for x in rs if x[3] == "native_bilinear")
        n_lat = sum(1 for x in rs if x[3] == "native_latent_dag")
        n_lean = sum(1 for x in rs if x[3] == "native_lean_dag")
        n_st = sum(1 for x in rs if x[3] == "native_steiner")
        n_mitm = sum(1 for x in rs if x[3] == "native_mitm")
        n_bs = sum(1 for x in rs if x[3] == "native_basis_sa")
        print(
            f"{fam:<15} {len(rs):>4d} {m2:>9.1f} {m6:>9.1f} {drop:>7.2f}% {mlb:>7.1f} "
            f"{n_bil:>5d} {n_lat:>5d} {n_lean:>5d} {n_st:>6d} {n_mitm:>5d} {n_bs:>5d}"
        )

    return practice_feats


def run_scored(practice_feats: List[Dict], threads: int) -> None:
    mgr = SolutionManager("data/puzzles.csv", "solutions")
    p1_lengths: Dict[str, int] = {}
    with open("data/sample_submission.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p1_lengths[row["id"]] = len(json.loads(row["program"]))

    train_vecs, std_stats = standardize(practice_feats, CLASSIFIER_FEATURES)
    train_labels = [r["family"] for r in practice_feats]

    scored_feats = []
    items = []
    p2_lengths: Dict[str, int] = {}
    puzzle_meta: Dict[str, Dict] = {}

    for pid in mgr.puzzle_order:
        starts, targets, vlim, nreg = mgr.puzzles[pid]
        best = mgr.get_best(pid)
        assert best is not None
        p2_lengths[pid] = int(best["length"])
        items.append((pid, starts, targets, vlim, nreg, best["program"]))
        scored_feats.append(extract_features(starts, targets, vlim))
        puzzle_meta[pid] = {
            "n_targets": len(targets),
            "max_bits": max(t.bit_length() for t in targets),
            "headroom": vlim / max(targets),
        }

    scored_vecs, _ = standardize(scored_feats, CLASSIFIER_FEATURES, stats=std_stats)
    for pid, vec in zip(mgr.puzzle_order, scored_vecs):
        puzzle_meta[pid]["est_family"] = knn_predict_one(vec, train_vecs, train_labels, k=5)

    p2_total = sum(p2_lengths.values())
    p1_total = sum(p1_lengths.values())

    t0 = time.perf_counter()
    native_res = run_native_batch(items, threads=threads)
    dt = time.perf_counter() - t0

    strat_counts: Dict[str, int] = collections.Counter()
    improved_cnt = 0
    scored_rows: List[Tuple[int, str, str]] = []

    for pid in mgr.puzzle_order:
        strat, prog = native_res[pid]
        accepted, _, _, _ = mgr.submit_candidate(pid, prog, source=strat)
        if accepted:
            improved_cnt += 1
            strat_counts[strat] += 1
        else:
            strat_counts["unchanged"] += 1
        best_now = mgr.get_best(pid)
        assert best_now is not None
        scored_rows.append((int(best_now["length"]), pid, str(best_now["source"])))

    new_total = mgr.export_submission("submission.csv")
    tot_targets = sum(puzzle_meta[pid]["n_targets"] for pid in mgr.puzzle_order)

    print("\n" + "=" * 84)
    print(f"SCORED DATASET — PHASE 6 NATIVE C++20 (1,000 puzzles, {threads} threads, {dt:.1f}s)")
    print("=" * 84)
    print(f"Phase 1 baseline: {p1_total:,}")
    print(f"Previous best   : {p2_total:,}")
    print(
        f"Phase 6 score   : {new_total:,}  "
        f"(saved {p2_total - new_total:,} vs prev [-{100*(1 - new_total/p2_total):.2f}%], "
        f"-{100*(1 - new_total/p1_total):.2f}% vs Phase 1)"
    )
    print(
        f"Mean len/puzzle : {new_total / len(mgr.puzzle_order):.2f} | "
        f"Mean ops/target: {new_total / tot_targets:.2f}"
    )
    print(f"Puzzles improved: {improved_cnt}/1,000 | Strategy breakdown: {dict(strat_counts)}")

    fam_p1: Dict[str, int] = collections.Counter()
    fam_prev: Dict[str, int] = collections.Counter()
    fam_p4: Dict[str, int] = collections.Counter()
    fam_cnt: Dict[str, int] = collections.Counter()
    fam_tgts: Dict[str, int] = collections.Counter()
    for p4_len, pid, _ in scored_rows:
        ef = puzzle_meta[pid]["est_family"]
        fam_cnt[ef] += 1
        fam_tgts[ef] += puzzle_meta[pid]["n_targets"]
        fam_p1[ef] += p1_lengths[pid]
        fam_prev[ef] += p2_lengths[pid]
        fam_p4[ef] += p4_len

    print("\nEstimated Family Breakdown (Phase 1 -> Prev Best -> Phase 6):")
    print(f"{'est_family':<15} {'cnt':>5} {'phase1':>10} {'prev':>9} {'phase6':>9} {'drop%':>8} {'ops/tgt':>8}")
    print("-" * 70)
    for fam in ["independent", "shared", "mixed", "multiplicative", "tiny"]:
        s1, sp, s6 = fam_p1[fam], fam_prev[fam], fam_p4[fam]
        dr = 100.0 * (1.0 - s6 / sp) if sp else 0.0
        opt = s6 / fam_tgts[fam] if fam_tgts[fam] else 0.0
        print(f"{fam:<15} {fam_cnt[fam]:>5d} {s1:>10,} {sp:>9,} {s6:>9,} {dr:>7.2f}% {opt:>8.2f}")

    scored_rows.sort(reverse=True)
    print("\nTop 10 Heaviest Puzzles After Phase 6:")
    print(f"{'id':<13} {'p6_len':>8} {'prev':>8} {'source':<18} {'est_fam':<14} {'tgts':>5} {'bits':>5} {'headroom':>9}")
    print("-" * 88)
    for p6_len, pid, src in scored_rows[:10]:
        m = puzzle_meta[pid]
        print(
            f"{pid:<13} {p6_len:>8,} {p2_lengths[pid]:>8,} {src:<18} "
            f"{m['est_family']:<14} {m['n_targets']:>5d} {m['max_bits']:>5d} {m['headroom']:>8.3f}x"
        )


def main() -> None:
    threads = min(8, os.cpu_count() or 4)
    practice_feats = run_practice_benchmark(threads)
    run_scored(practice_feats, threads)


if __name__ == "__main__":
    main()
