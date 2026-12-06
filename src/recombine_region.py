"""Bounded-region recipe recombination (CP-SAT when available, greedy fallback).

Builds a recipe hypergraph from the best program + archived variants. Every selected
non-start computation is charged. Closure feasibility alone does not imply register
feasibility — candidates must schedule and pass exact replay.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.archive import VariantArchive
from src.joint_rebuild import (
    _cross_recipes,
    _pool_recipes,
    bridge_recipes,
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


def _recipe_key(r: Recipe) -> Tuple:
    return (r[0], r[1], r[2], r[3])


def _rank_recipes(recs: Sequence[Recipe], hint: Optional[Recipe]) -> List[Recipe]:
    """Deterministic order: incumbent recipe, then a different op, then cheaper operands."""

    def key(r: Recipe) -> Tuple:
        return (
            0 if hint is not None and r == hint else 1,
            0 if hint is not None and r[0] != hint[0] else 1,
            r[1] + r[2],
            _recipe_key(r),
        )

    return sorted(recs, key=key)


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
    max_recipes_per_value: int = MAX_RECIPES_PER_VALUE,
    max_values: int = MAX_CP_VALUES,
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
    generated = 0
    for r in sorted(recipes, key=_recipe_key):
        op, a, b, v = r
        if v in sset or v == a or v == b:
            continue
        if a < 1 or b < 1 or v < 1 or v > vlim:
            continue
        rec_by_v[v].append(r)
        generated += 1

    # Incumbent recipes in execution order. The first write of each value is the
    # construction we preserve; a later recompute is not substituted for it.
    hr: Dict[int, Recipe] = {}
    hint_order: List[int] = []
    if hint_prog is not None:
        regs: List[Optional[int]] = [None] * nreg
        for i, val in enumerate(starts):
            if i < nreg:
                regs[i] = val
        for op, i, j, d in hint_prog:
            a, b = regs[i], regs[j]
            if a is None or b is None:
                break
            if op == "+":
                v = a + b
            elif op == "-":
                v = a - b if a > b else None
            elif op == "*":
                v = a * b
            elif op == "/":
                v = a // b if b and a % b == 0 else None
            else:
                v = None
            if v is None:
                break
            regs[d] = v
            if v not in sset and v not in hr:
                aa, bb = (a, b)
                if op in ("+", "*") and aa > bb:
                    aa, bb = bb, aa
                hr[v] = (op, aa, bb, v)
                hint_order.append(v)

    need_hint: Set[int] = set()
    stack = list(T)
    while stack:
        v = stack.pop()
        if v in need_hint or v in sset:
            continue
        need_hint.add(v)
        if v in hr:
            _, a, b, _ = hr[v]
            stack.extend([a, b])
    # Stable execution order filtered to the target closure.
    hint_closure = [v for v in hint_order if v in need_hint]

    removed = 0
    for v in list(rec_by_v):
        hint = hr.get(v)
        ranked = _rank_recipes(rec_by_v[v], hint)
        # Keep the hint and any helper/consumer pair already adjacent in the ranking.
        if hint is not None and hint not in ranked:
            ranked = [hint] + ranked
        kept = ranked[: max(1, max_recipes_per_value)]
        removed += len(rec_by_v[v]) - len(kept)
        rec_by_v[v] = kept

    V = [v for v in hint_closure if v in rec_by_v]
    extras = sorted(v for v in rec_by_v if v not in set(V))
    room = max(0, max_values - len(V))
    V.extend(extras[:room])
    dropped_values = [v for v in extras[room:]]
    # Drop recipes whose operands were removed by the value cap, but never drop
    # the incumbent recipe if both of its operands are starts or retained.
    retained_recipes: List[Recipe] = []
    vset = set(V)
    for v in V:
        kept_r = []
        for r in rec_by_v[v]:
            _op, a, b, _vv = r
            if (a in sset or a in vset) and (b in sset or b in vset):
                kept_r.append(r)
            else:
                removed += 1
        if not kept_r and v in hr:
            kept_r = [hr[v]]
        rec_by_v[v] = kept_r
        retained_recipes.extend(kept_r)
    pool_blob = "\n".join(f"{op},{a},{b},{v}" for op, a, b, v in sorted(retained_recipes, key=_recipe_key))
    pool_hash = hashlib.sha256(pool_blob.encode()).hexdigest()[:16]
    if diag is not None:
        diag["recipes_generated"] = generated
        diag["recipes_retained"] = len(retained_recipes)
        diag["recipes_removed_by_cap"] = removed
        diag["values_removed_by_cap"] = len(dropped_values)
        diag["pool_hash"] = pool_hash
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
            "pool_hash": pool_hash,
            "recipes_generated": generated,
            "recipes_retained": len(retained_recipes),
            "recipes_removed_by_cap": removed,
        }
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            info["recipes_selected"] = 0
            info["new_recipes_selected"] = 0
            return finish(None, **info)

        value = getattr(solver, "value", None) or solver.Value
        chosen: Dict[int, Recipe] = {}
        for v in V:
            if value(x[v]):
                for r, y in chosen_ys.get(v, []):
                    if value(y):
                        chosen[v] = r
                        break
        new_selected = [r for v, r in chosen.items() if hr.get(v) != r]
        info["recipes_selected"] = len(chosen)
        info["new_recipes_selected"] = len(new_selected)
        # Objective counts values, which is not an executable instruction count
        # when a value must be recomputed or the schedule needs extra moves.
        info["objective_is_value_count"] = True
        prog = schedule_recipes(list(starts), chosen, nreg, vlim, diag=diag)
        if prog is None:
            info["cp_schedule"] = "heuristic_register_pressure"
            info["peak_live"] = diag.get("peak_live") if diag is not None else None
        else:
            info["cp_schedule"] = "ok"
            info["cp_scheduled_len"] = len(prog)
            info["peak_live"] = diag.get("peak_live") if diag is not None else None
        return finish(prog, **info)


def improve_puzzle(
    starts: List[int],
    targets: List[int],
    vlim: int,
    nreg: int,
    program: List[List],
    variant_programs: Sequence[List[List]],
    time_limit: float = 10.0,
    use_bridges: bool = True,
    max_recipes_per_value: int = MAX_RECIPES_PER_VALUE,
    max_values: int = MAX_CP_VALUES,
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
    value_universe = (
        {r[3] for r in pool} | {r[1] for r in pool} | {r[2] for r in pool} | set(starts) | set(targets)
    )
    cross = _cross_recipes(value_universe, vlim)
    bridges: Set[Recipe] = set()
    if use_bridges:
        bridges = bridge_recipes(value_universe, set(targets), vlim, max_new=24)
    pool = pool | cross | bridges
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
            starts, set(targets), set(starts), pool,
            nreg, vlim, budget=len(program) - 1, diag=diag,
        )
    )

    rem = time_limit - (time.perf_counter() - t0)
    if rem > 0.4 and HAS_ORTOOLS:
        cp_diag: Dict[str, object] = {}
        consider(
            cp_sat_recombine(
                starts, targets, pool, nreg, vlim, max(0.4, rem),
                hint_prog=program, diag=cp_diag,
                max_recipes_per_value=max_recipes_per_value,
                max_values=max_values,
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
        "new_helpers": len(bridges),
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
