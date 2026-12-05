"""Bounded-region recipe recombination (CP-SAT when available, greedy fallback).

Builds a recipe hypergraph from the best program + archived variants. Every selected
non-start computation is charged. Closure feasibility alone does not imply register
feasibility — candidates must schedule and pass exact replay.
"""

from __future__ import annotations

import argparse
import collections
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.archive import VariantArchive
from src.joint_rebuild import (
    _cross_recipes,
    _pool_recipes,
    greedy_rebuild,
    schedule_recipes,
    select_joint_groups,
)
from src.manager import SolutionManager
from src.program_graph import Recipe, recipe_set
from src.verify import verify_program

ROOT = Path(__file__).resolve().parent.parent

try:
    from ortools.sat.python import cp_model

    HAS_ORTOOLS = True
except ImportError:
    HAS_ORTOOLS = False

MAX_RECIPES_PER_VALUE = 6
MAX_CP_VALUES = 220


def cp_sat_recombine(
    starts: Sequence[int],
    targets: Sequence[int],
    recipes: Set[Recipe],
    nreg: int,
    vlim: int,
    time_limit: float,
    hint_prog: Optional[Sequence[Sequence]] = None,
    diag: Optional[dict] = None,
    cross: bool = True,
) -> Optional[List[List]]:
    """Solve the encoded pool only. OPTIMAL is optimal for that pool, not for all programs."""
    t0 = time.perf_counter()

    def finish(prog, **info):
        if diag is not None:
            diag.update(info)
            diag["cp_runtime_sec"] = time.perf_counter() - t0
            diag["cp_pool_note"] = "optimal_refers_to_encoded_pool_only"
        return prog

    if not HAS_ORTOOLS or time_limit <= 0.05:
        return finish(None, cp_status="unavailable")
    sset = set(starts)
    T = set(targets) - sset
    values = {v for *_, v in recipes} | {a for _, a, _, _ in recipes} | {
        b for _, _, b, _ in recipes
    } | sset
    # Cross recipes only among a capped value set to keep the model tractable
    if len(values) > 160:
        # Prefer starts, targets, and values appearing in hint
        keep = set(starts) | set(targets)
        if hint_prog is not None:
            rs = recipe_set(starts, hint_prog, nreg) or set()
            for op, a, b, v in rs:
                keep.update((a, b, v))
        rest = sorted(values - keep)
        values = keep | set(rest[: max(0, 160 - len(keep))])
    recipes = {r for r in recipes if r[1] in values and r[2] in values and r[3] in values}
    if cross:
        recipes |= _cross_recipes(values, vlim)

    rec_by_v: Dict[int, List[Recipe]] = collections.defaultdict(list)
    for r in recipes:
        op, a, b, v = r
        if v in sset or v == a or v == b:
            continue
        if a < 1 or b < 1 or v < 1 or v > vlim:
            continue
        rec_by_v[v].append(r)

    # Hint recipes must survive the per-value cap; otherwise the model can
    # drop the only acyclic construction and become infeasible.
    hr: Dict[int, Recipe] = {}
    need_hint: Set[int] = set()
    if hint_prog is not None:
        rs = recipe_set(starts, hint_prog, nreg)
        if rs:
            for op, a, b, v in rs:
                hr.setdefault(v, (op, a, b, v))
            stack = list(T)
            while stack:
                v = stack.pop()
                if v in need_hint or v in sset:
                    continue
                need_hint.add(v)
                if v in hr:
                    _, a, b, _ = hr[v]
                    stack.extend([a, b])

    for v in list(rec_by_v):
        recs = rec_by_v[v]
        hint = hr.get(v)
        if hint is not None:
            recs = [hint] + [r for r in recs if r != hint]
        rec_by_v[v] = recs[:MAX_RECIPES_PER_VALUE]

    V = list(need_hint)
    extras = [v for v in rec_by_v if v not in need_hint]
    V.extend(extras[: max(0, MAX_CP_VALUES - len(V))])
    V = [v for v in V if v in rec_by_v]
    missing_targets = [t for t in T if t not in rec_by_v]
    if missing_targets:
        return finish(None, cp_status="missing_target", cp_missing_targets=len(missing_targets), cp_values=len(V))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        m = cp_model.CpModel()
        new_bool = getattr(m, "new_bool_var", None) or m.NewBoolVar
        new_int = getattr(m, "new_int_var", None) or m.NewIntVar
        add = getattr(m, "add", None) or m.Add
        add_imp = getattr(m, "add_implication", None) or m.AddImplication
        minimize = getattr(m, "minimize", None) or m.Minimize
        add_hint = getattr(m, "add_hint", None) or m.AddHint

        x = {v: new_bool(f"x{v}") for v in V}
        x_set = set(x)
        big = len(V) + 1
        lvl = {v: new_int(1, big, f"l{v}") for v in V}
        chosen_ys: Dict[int, List[Tuple[Recipe, object]]] = {}

        for t in T:
            if t not in x:
                return finish(None, cp_status="missing_target", cp_values=len(V))
            add(x[t] == 1)

        for v in V:
            ys = []
            for r in rec_by_v[v]:
                op, a, b, _ = r
                if (a not in sset and a not in x_set) or (b not in sset and b not in x_set):
                    continue
                y = new_bool("")
                ys.append((r, y))
                for o in {a, b}:
                    if o in sset:
                        continue
                    add_imp(y, x[o])
                    add(lvl[v] >= lvl[o] + 1).OnlyEnforceIf(y)
            if not ys:
                add(x[v] == 0)
                continue
            add(sum(y for _, y in ys) == x[v])
            chosen_ys[v] = ys

        minimize(sum(x.values()))

        if need_hint:
            for v in V:
                add_hint(x[v], 1 if v in need_hint else 0)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit
        solver.parameters.num_workers = 1
        st = solver.Solve(m)
        status_name = solver.StatusName(st) if hasattr(solver, "StatusName") else str(st)
        try:
            obj = solver.ObjectiveValue()
        except Exception:
            obj = None
        try:
            bound = solver.BestObjectiveBound()
        except Exception:
            bound = None
        info = {
            "cp_status": status_name,
            "cp_objective": obj,
            "cp_best_bound": bound,
            "cp_values": len(V),
            "cp_optimal_for_encoded_pool": status_name == "OPTIMAL",
        }
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return finish(None, **info)

        value = getattr(solver, "value", None) or solver.Value
        chosen: Dict[int, Recipe] = {}
        for v in V:
            if value(x[v]):
                for r, y in chosen_ys.get(v, []):
                    if value(y):
                        chosen[v] = r
                        break
        prog = schedule_recipes(list(starts), chosen, nreg, vlim, diag=diag)
        if prog is None:
            info["cp_schedule"] = "failed"
        else:
            info["cp_schedule"] = "ok"
            info["cp_scheduled_len"] = len(prog)
        return finish(prog, **info)


def improve_puzzle(
    starts: List[int],
    targets: List[int],
    vlim: int,
    nreg: int,
    program: List[List],
    variant_programs: Sequence[List[List]],
    time_limit: float = 10.0,
) -> Tuple[Optional[List[List]], dict]:
    t0 = time.perf_counter()
    diag: Dict[str, int] = {}
    cp_logs: List[dict] = []
    cones = select_joint_groups(starts, targets, program, nreg)[:8]
    best_len = len(program)
    best: Optional[List[List]] = None
    inc = _pool_recipes(starts, [program], nreg)
    var = _pool_recipes(starts, list(variant_programs), nreg) if variant_programs else set()
    pool = inc | var
    cross = _cross_recipes(
        {r[3] for r in pool} | {r[1] for r in pool} | {r[2] for r in pool} | set(starts) | set(targets),
        vlim,
    )
    regions = []

    def consider(cand: Optional[List[List]]) -> None:
        nonlocal best, best_len
        if cand is None:
            return
        ok, _, length = verify_program(starts, targets, vlim, cand, nreg)
        if not ok:
            diag["replay_failures"] = diag.get("replay_failures", 0) + 1
            return
        if length < best_len:
            best, best_len = cand, length
            diag["accepted"] = diag.get("accepted", 0) + 1

    consider(
        greedy_rebuild(
            starts, set(targets), set(starts), pool | cross,
            nreg, vlim, budget=len(program) - 1, diag=diag,
        )
    )

    rem = time_limit - (time.perf_counter() - t0)
    if rem > 0.4 and HAS_ORTOOLS:
        cp_diag: Dict[str, object] = {}
        consider(
            cp_sat_recombine(
                starts, targets, pool, nreg, vlim, min(rem * 0.5, 3.0),
                hint_prog=program, diag=cp_diag,
            )
        )
        cp_logs.append(cp_diag)

    for cone in cones:
        if time.perf_counter() - t0 > time_limit:
            break
        values = set(cone.boundary_inputs) | set(cone.outputs) | set(starts)
        local_cross = _cross_recipes(values, vlim)
        recipes = set(pool) | local_cross
        regions.append(
            {
                "removable_ops": cone.cost,
                "boundary_outputs": len(cone.outputs),
                "alt_recipes": len((var | local_cross) - inc),
                "new_helpers": 0,
            }
        )
        consider(
            greedy_rebuild(
                starts, set(targets), set(starts), recipes,
                nreg, vlim, budget=best_len - 1, diag=diag,
            )
        )

    meta = {
        "regions_attempted": len(regions),
        "regions": regions,
        "removable_ops_sum": sum(r["removable_ops"] for r in regions),
        "boundary_outputs_sum": sum(r["boundary_outputs"] for r in regions),
        "alt_recipes": len(var - inc),
        "new_helpers": 0,
        "cheaper_before_schedule": diag.get("cheaper_before_schedule", 0),
        "not_cheaper": diag.get("not_cheaper", 0),
        "cycles_rejected": diag.get("cycles_rejected", 0),
        "register_failures": diag.get("register_failures", 0),
        "replay_failures": diag.get("replay_failures", 0),
        "accepted": diag.get("accepted", 0),
        "cp_sat": HAS_ORTOOLS,
        "cp_logs": cp_logs,
        "tried": len(regions),
        "wins": diag.get("accepted", 0),
        "regions": regions,
    }
    return best, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Region recipe recombination")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--solutions-dir", default="solutions")
    ap.add_argument("--archive", default="artifacts/variant_archive.json")
    ap.add_argument("--ids", default="")
    ap.add_argument("--pilot-n", type=int, default=40)
    ap.add_argument("--time", type=float, default=5.0)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--report", default="reports/recombine_region.json")
    args = ap.parse_args()

    from src.run_triwalk import stratified_pilot_ids

    warnings.filterwarnings("ignore", category=DeprecationWarning)

    mgr = SolutionManager(args.puzzles, args.solutions_dir)
    arch = VariantArchive(ROOT / args.archive)
    before, _, _ = mgr.total_score()
    ids = (
        [x.strip() for x in args.ids.split(",") if x.strip()]
        if args.ids
        else stratified_pilot_ids(mgr, args.pilot_n)
    )

    improved = 0
    ops = 0
    details = []
    print(f"ortools={HAS_ORTOOLS} puzzles={len(ids)} time/puzzle={args.time}s", flush=True)
    for i, pid in enumerate(ids):
        best = mgr.get_best(pid)
        if best is None:
            continue
        starts, targets, vlim, nreg = mgr.puzzles[pid]
        variants = [v["program"] for v in arch.variants(pid)]
        t0 = time.perf_counter()
        cand, meta = improve_puzzle(
            starts, targets, vlim, nreg, best["program"], variants, time_limit=args.time
        )
        elapsed = time.perf_counter() - t0
        row = {"id": pid, "meta": meta, "old": best["length"], "new": None, "secs": elapsed}
        if cand is not None and len(cand) < best["length"]:
            row["new"] = len(cand)
            if args.apply:
                ok, msg, old, new = mgr.submit_candidate(pid, cand, source="recombine_region")
                if ok:
                    improved += 1
                    ops += old - new  # type: ignore[operator]
                    print(f"  [{i+1}/{len(ids)}] {pid}: {old} -> {new} ({elapsed:.1f}s)", flush=True)
            else:
                improved += 1
                ops += best["length"] - len(cand)
                print(f"  [{i+1}/{len(ids)}] {pid}: would {best['length']} -> {len(cand)}", flush=True)
        elif (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(ids)}] … no gain yet (ops_saved={ops})", flush=True)
        details.append(row)

    after, _, _ = mgr.total_score()
    report = {
        "before": before,
        "after": after if args.apply else before,
        "ortools": HAS_ORTOOLS,
        "improved": improved,
        "ops_saved": ops,
        "puzzles": len(ids),
        "details": details,
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("before", "after", "improved", "ops_saved", "ortools")}, indent=2))


if __name__ == "__main__":
    main()
