"""Bounded repair experiment on the eight diagnostic puzzles.

Arm A: corrected scheduling and boundaries, existing recipe pool.
Arm B: the same pipeline plus output-linked helper bundles.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

from src.archive import VariantArchive
from src.joint_rebuild import reconstruct_incumbent
from src.manager import SolutionManager
from src.recombine_region import improve_puzzle

ROOT = Path(__file__).resolve().parent.parent
EIGHT = [
    "scored_0010",
    "scored_0408",
    "scored_0158",
    "scored_0544",
    "scored_0552",
    "scored_0013",
    "scored_0214",
    "scored_0632",
]


def _cpu() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


def run_one(pid: str, arm: str, deadline: float) -> dict:
    t0 = time.perf_counter()
    cpu0 = _cpu()
    mgr = SolutionManager()
    arch = VariantArchive(ROOT / "artifacts" / "variant_archive.json")
    best = mgr.get_best(pid)
    starts, targets, vlim, nreg = mgr.puzzles[pid]
    program = best["program"]
    variants = [v["program"] for v in arch.variants(pid)]
    use_bridges = arm == "B"
    cand, meta = improve_puzzle(
        starts,
        targets,
        vlim,
        nreg,
        program,
        variants,
        time_limit=deadline,
        use_bridges=use_bridges,
    )
    verified = None
    saved = 0
    if cand is not None and len(cand) < len(program):
        from src.verify import verify_program

        ok, msg, n = verify_program(starts, targets, vlim, cand, nreg)
        if ok and n < len(program):
            verified = n
            saved = len(program) - n
            accepted, _msg, old, new = mgr.submit_candidate(pid, cand, source=f"repair_{arm}")
            if not accepted:
                saved = 0
                verified = len(program)
        else:
            meta["replay_note"] = msg
    cp = (meta.get("cp_logs") or [{}])[-1] if meta.get("cp_logs") else {}
    return {
        "id": pid,
        "arm": arm,
        "incumbent": len(program),
        "pool_hash": cp.get("pool_hash"),
        "recipes_generated": cp.get("recipes_generated"),
        "recipes_retained": cp.get("recipes_retained"),
        "recipes_removed_by_cap": cp.get("recipes_removed_by_cap"),
        "recipes_selected": cp.get("recipes_selected"),
        "new_recipes_selected": cp.get("new_recipes_selected"),
        "new_helpers": meta.get("new_helpers"),
        "cp_status": cp.get("cp_status"),
        "cp_objective": cp.get("cp_objective"),
        "cp_best_bound": cp.get("cp_best_bound"),
        "cp_optimal_for_encoded_pool": cp.get("cp_optimal_for_encoded_pool"),
        "schedule": cp.get("cp_schedule"),
        "peak_live": cp.get("peak_live"),
        "verified_length": verified if verified is not None else len(program),
        "instructions_saved": saved,
        "cpu_sec": _cpu() - cpu0,
        "wall_sec": time.perf_counter() - t0,
    }


def reconstruct_eight() -> list:
    mgr = SolutionManager()
    rows = []
    for pid in EIGHT:
        best = mgr.get_best(pid)
        starts, targets, vlim, nreg = mgr.puzzles[pid]
        prog, diag = reconstruct_incumbent(starts, targets, vlim, nreg, best["program"])
        rows.append(
            {
                "id": pid,
                "incumbent": len(best["program"]),
                "reconstructed": len(prog),
                "kept_reference": diag.get("kept_reference"),
                "schedule_failure": diag.get("schedule_failure"),
                "peak_live": diag.get("peak_live"),
                "schedule_is_proof": diag.get("schedule_is_proof"),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", default="", help="Evaluate a single puzzle id")
    ap.add_argument("--arm", default="A", choices=("A", "B"))
    ap.add_argument("--deadline", type=float, default=6.0)
    args = ap.parse_args()
    if args.one:
        print(json.dumps(run_one(args.one, args.arm, args.deadline)))
        return
    rows = reconstruct_eight()
    Path("reports/incumbent_reconstruction.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
