"""Bounded restart comparison: incumbent restarts vs archived alternatives.

Declared total pilot budget ≈ 30 CPU-minutes. Does not launch overnight sweeps.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

from src.archive import VariantArchive
from src.manager import SolutionManager
from src.run_triwalk import (
    ensure_triwalk_built,
    run_batch,
    stratified_pilot_ids,
    _load_family_labels,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CPU_BUDGET_SEC = 30 * 60


def pick_alternative(
    arch: VariantArchive,
    pid: str,
    incumbent: List[List],
) -> Optional[List[List]]:
    """Prefer a structurally diverse archived alternative; else None."""
    inc_hash = json.dumps(incumbent, separators=(",", ":"))
    cands = []
    for v in arch.variants(pid):
        if json.dumps(v["program"], separators=(",", ":")) == inc_hash:
            continue
        if int(v["length"]) > len(incumbent) + 2:
            continue
        cands.append(v)
    if not cands:
        return None
    cands.sort(
        key=lambda v: (abs(int(v["length"]) - len(incumbent)), -int(v.get("n_recipes", 0)))
    )
    return cands[0]["program"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Restart comparison pilot (~30 CPU-min)")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--solutions-dir", default="solutions")
    ap.add_argument("--pilot-n", type=int, default=60)
    ap.add_argument("--cpu-budget", type=float, default=DEFAULT_CPU_BUDGET_SEC)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2605)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--archive", default="artifacts/variant_archive.json")
    ap.add_argument("--report", default="reports/restart_pilot.json")
    ap.add_argument("--harvest-secs", type=float, default=3.0)
    ap.add_argument(
        "--search-secs",
        type=float,
        default=0.0,
        help="Override per-search seconds (0 = auto from budget)",
    )
    args = ap.parse_args()

    ensure_triwalk_built()
    mgr = SolutionManager(args.puzzles, args.solutions_dir)
    before, _, _ = mgr.total_score()
    fams = _load_family_labels(mgr)
    ids = stratified_pilot_ids(mgr, args.pilot_n, fams)
    arch = VariantArchive(ROOT / args.archive)

    for pid in ids:
        best = mgr.get_best(pid)
        if best is None:
            continue
        starts, targets, vlim, nreg = mgr.puzzles[pid]
        arch.seed_from_best(pid, best["program"], starts, targets, vlim, nreg)

    n = len(ids)
    cfgs_ab = [0, 3]
    harvest_cpu = min(args.cpu_budget * 0.15, n * args.harvest_secs)
    harvest_secs = harvest_cpu / max(1, n)
    remain = args.cpu_budget - harvest_cpu
    n_searches = n * 2 * len(cfgs_ab)
    search_secs = args.search_secs or max(2.0, remain / max(1, n_searches))

    print(
        f"Pilot: {n} puzzles | harvest {harvest_secs:.1f}s | "
        f"search {search_secs:.1f}s × {n_searches} | "
        f"budget≈{args.cpu_budget:.0f}s CPU | jobs={args.jobs}"
    )

    wall0 = time.perf_counter()

    h_stats = run_batch(
        ids,
        mgr,
        secs=harvest_secs,
        seed0=args.seed + 100,
        jobs=args.jobs,
        state_path=ROOT / "artifacts" / "triwalk_state_harvest.json",
        archive=arch,
        apply=args.apply,
        cfg_indices=[1],
    )
    ran_h = h_stats["successful_searches"] + h_stats["fail"]
    engine_h = harvest_secs * ran_h

    start_A: Dict[str, List[List]] = {}
    start_B: Dict[str, List[List]] = {}
    n_with_alt = 0
    for pid in ids:
        best = mgr.get_best(pid)
        if best is None:
            continue
        start_A[pid] = best["program"]
        alt = pick_alternative(arch, pid, best["program"])
        if alt is not None:
            start_B[pid] = alt
            n_with_alt += 1
        else:
            start_B[pid] = best["program"]

    print(f"Archive after harvest: {arch.diversity_stats()} | alts: {n_with_alt}/{n}")

    stats_a = run_batch(
        ids,
        mgr,
        secs=search_secs,
        seed0=args.seed + 200,
        jobs=args.jobs,
        state_path=ROOT / "artifacts" / "triwalk_state_armA.json",
        archive=arch,
        apply=args.apply,
        cfg_indices=cfgs_ab,
        start_programs=start_A,
    )
    ran_a = stats_a["successful_searches"] + stats_a["fail"]
    engine_a = search_secs * ran_a

    stats_b = run_batch(
        ids,
        mgr,
        secs=search_secs,
        seed0=args.seed + 300,
        jobs=args.jobs,
        state_path=ROOT / "artifacts" / "triwalk_state_armB.json",
        archive=arch,
        apply=args.apply,
        cfg_indices=cfgs_ab,
        start_programs=start_B,
    )
    ran_b = stats_b["successful_searches"] + stats_b["fail"]
    engine_b = search_secs * ran_b

    wall = time.perf_counter() - wall0
    engine_total = engine_h + engine_a + engine_b
    after, _, _ = mgr.total_score()
    ops = stats_a["ops_saved"] + stats_b["ops_saved"] + h_stats["ops_saved"]
    improved_puzzles = stats_a["improved"] + stats_b["improved"] + h_stats["improved"]
    cpu_hours = engine_total / 3600.0
    savings_per_cpu_hour = (ops / cpu_hours) if cpu_hours > 0 else 0.0

    report = {
        "before_score": before,
        "after_score": after if args.apply else before,
        "pilot_n": n,
        "ids": ids,
        "alts_available": n_with_alt,
        "harvest_secs": harvest_secs,
        "search_secs": search_secs,
        "cfgs": cfgs_ab,
        "declared_cpu_budget_sec": args.cpu_budget,
        "engine_time_sec": {
            "harvest": engine_h,
            "arm_A": engine_a,
            "arm_B": engine_b,
            "total": engine_total,
        },
        "wall_time_sec": wall,
        "harvest": h_stats,
        "arm_A_incumbent_restarts": stats_a,
        "arm_B_alternative_restarts": stats_b,
        "archive": arch.diversity_stats(),
        "puzzles_improved": improved_puzzles,
        "instructions_saved": ops,
        "savings_per_cpu_hour": savings_per_cpu_hour,
        "both_arms_zero": (stats_a["ops_saved"] == 0 and stats_b["ops_saved"] == 0),
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Restart pilot summary ===")
    print(f"Wall time: {wall/60:.1f} min | Engine time: {engine_total/60:.1f} CPU-min")
    print(f"Arm A (incumbent): improved={stats_a['improved']} saved={stats_a['ops_saved']} "
          f"ok={stats_a['successful_searches']} fail={stats_a['fail']}")
    print(f"Arm B (alts):      improved={stats_b['improved']} saved={stats_b['ops_saved']} "
          f"ok={stats_b['successful_searches']} fail={stats_b['fail']}")
    print(f"Archive: {report['archive']}")
    print(f"Ops saved: {ops} | per CPU-hour: {savings_per_cpu_hour:.1f}")
    print(f"Score: {before} -> {report['after_score']}")
    if report["both_arms_zero"]:
        print("Both arms yielded zero improvement — proceed to joint reconstruction.")
    print(f"Wrote {args.report}")


if __name__ == "__main__":
    main()
