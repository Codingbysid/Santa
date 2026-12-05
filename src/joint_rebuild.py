"""Joint multi-output rebuild: remove a shared replaceable cone and reconstruct together.

Selects groups of 2–6 outputs with shared ancestors / overlapping expensive regions,
preserves only targets and values consumed outside the cut, and rebuilds with shared
helpers charged once. Acceptance uses verified instruction count + register schedule.
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.archive import VariantArchive
from src.manager import SolutionManager
from src.program_graph import Recipe, apply_op, recipe_set, trace_program
from src.verify import verify_program

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Cone:
    remove: Set[int]          # instruction indices removed
    outputs: Set[int]         # values that must be produced (targets + external consumers)
    boundary_inputs: Set[int] # values available from retained prefix / starts
    cost: int                 # instructions removed


def _producer_map(
    starts: Sequence[int],
    program: Sequence[Sequence],
    nreg: int,
) -> Tuple[List[Optional[int]], Dict[int, int], List[Recipe]]:
    """For each instruction index: result value; map value->last producing step."""
    regs: List[Optional[int]] = [None] * nreg
    for i, v in enumerate(starts):
        regs[i] = v
    produced_at: Dict[int, int] = {}
    recipes: List[Recipe] = []
    for step, (op, i, j, d) in enumerate(program):
        a, b = regs[i], regs[j]
        assert a is not None and b is not None
        v = apply_op(op, a, b)
        assert v is not None
        regs[d] = v
        produced_at[v] = step
        recipes.append((op, a, b, v) if op not in ("+", "*") or a <= b else (op, b, a, v))
    return regs, produced_at, recipes


def _ancestors(step: int, program: Sequence[Sequence], starts: Sequence[int], nreg: int) -> Set[int]:
    """Instruction indices feeding `step` (inclusive)."""
    # Replay to get value sources per step
    regs: List[Optional[int]] = [None] * nreg
    for i, v in enumerate(starts):
        regs[i] = v
    val_src: Dict[int, int] = {}  # value -> producing step (-1 for starts)
    for i, v in enumerate(starts):
        val_src[v] = -1
    step_operands: List[Tuple[int, int]] = []
    for s, (op, i, j, d) in enumerate(program):
        a, b = regs[i], regs[j]
        assert a is not None and b is not None
        step_operands.append((a, b))
        v = apply_op(op, a, b)
        assert v is not None
        regs[d] = v
        val_src[v] = s

    need = {step}
    seen: Set[int] = set()
    while need:
        s = need.pop()
        if s in seen or s < 0:
            continue
        seen.add(s)
        a, b = step_operands[s]
        for x in (a, b):
            src = val_src.get(x, -1)
            if src >= 0:
                need.add(src)
    return seen


def _consumers_outside(
    remove: Set[int],
    program: Sequence[Sequence],
    starts: Sequence[int],
    targets: Sequence[int],
    nreg: int,
) -> Set[int]:
    """Values produced inside remove that are consumed by retained instructions or are targets."""
    regs: List[Optional[int]] = [None] * nreg
    for i, v in enumerate(starts):
        regs[i] = v
    step_val: List[int] = []
    for s, (op, i, j, d) in enumerate(program):
        a, b = regs[i], regs[j]
        v = apply_op(op, a, b)
        assert v is not None
        regs[d] = v
        step_val.append(v)

    inside_vals = {step_val[s] for s in remove}
    needed: Set[int] = set(targets) & inside_vals

    for s, (op, i, j, d) in enumerate(program):
        if s in remove:
            continue
        # Re-read operand values at this step via a full replay is expensive;
        # use cumulative: operands are whatever regs hold — re-simulate lightly
    # Accurate pass: replay and check retained steps' operands
    regs = [None] * nreg
    for i, v in enumerate(starts):
        regs[i] = v
    for s, (op, i, j, d) in enumerate(program):
        a, b = regs[i], regs[j]
        assert a is not None and b is not None
        if s not in remove:
            if a in inside_vals:
                needed.add(a)
            if b in inside_vals:
                needed.add(b)
        v = apply_op(op, a, b)
        assert v is not None
        regs[d] = v
    return needed


def select_joint_groups(
    starts: Sequence[int],
    targets: Sequence[int],
    program: Sequence[Sequence],
    nreg: int,
    min_k: int = 2,
    max_k: int = 6,
) -> List[Cone]:
    """Find overlapping target cones with shared ancestors."""
    tg = [t for t in sorted(set(targets)) if t not in set(starts)]
    if len(tg) < min_k:
        return []

    _, produced_at, _ = _producer_map(starts, program, nreg)
    target_steps = []
    for t in tg:
        if t not in produced_at:
            continue
        target_steps.append((t, produced_at[t], _ancestors(produced_at[t], program, starts, nreg)))

    cones: List[Cone] = []
    n = len(target_steps)
    for i in range(n):
        for k in range(min_k, min(max_k, n - i) + 1):
            group = target_steps[i : i + k]
            # Also try combinations with high ancestor overlap
            remove: Set[int] = set()
            for _, _, anc in group:
                remove |= anc
            if len(remove) < 4:
                continue
            outs = _consumers_outside(remove, program, starts, targets, nreg)
            # Boundary: values from starts + produced outside remove
            regs: List[Optional[int]] = [None] * nreg
            for si, v in enumerate(starts):
                regs[si] = v
            boundary = set(starts)
            for s, (op, a, b, d) in enumerate(program):
                va, vb = regs[a], regs[b]
                assert va is not None and vb is not None
                vv = apply_op(op, va, vb)
                assert vv is not None
                regs[d] = vv
                if s not in remove:
                    boundary.add(vv)
            # Boundary must not depend on removed nodes — filter outs that aren't reachable
            # Reject if any required output has no recipe path from boundary using pool later
            cones.append(
                Cone(
                    remove=set(remove),
                    outputs=set(outs),
                    boundary_inputs=set(boundary),
                    cost=len(remove),
                )
            )

    # Prefer high removable cost with modest output count
    cones.sort(key=lambda c: (-c.cost, len(c.outputs)))
    # Dedup by remove set
    seen = set()
    uniq: List[Cone] = []
    for c in cones:
        key = frozenset(c.remove)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
        if len(uniq) >= 24:
            break
    return uniq


def _pool_recipes(
    starts: Sequence[int],
    programs: Sequence[Sequence[Sequence]],
    nreg: int,
) -> Set[Recipe]:
    pool: Set[Recipe] = set()
    for prog in programs:
        rs = recipe_set(starts, prog, nreg)
        if rs:
            pool |= set(rs)
    return pool


def _cross_recipes(values: Set[int], vlim: int) -> Set[Recipe]:
    vs = sorted(values)
    S = set(vs)
    out: Set[Recipe] = set()
    for i, a in enumerate(vs):
        for b in vs[i:]:
            s = a + b
            if s in S:
                out.add(("+", a, b, s) if a <= b else ("+", b, a, s))
            m = a * b
            if m <= vlim and m in S:
                out.add(("*", a, b, m) if a <= b else ("*", b, a, m))
            if b > a and (b - a) in S:
                out.add(("-", b, a, b - a))
            if a > 0 and b % a == 0 and (b // a) in S and b != a:
                out.add(("/", b, a, b // a))
    return out


def bridge_recipes(
    values: Set[int],
    outputs: Set[int],
    vlim: int,
    max_new: int = 40,
) -> Set[Recipe]:
    """Propose a new helper w = a op b only when some required value is w op c.

    Unused helpers are not emitted. This is candidate generation, separate from
    selecting recipes already in the pool.
    """
    vs = [v for v in sorted(values) if 1 <= v <= vlim][:60]
    S = set(vs)
    goals = [g for g in outputs if g not in S or True]
    goals = [g for g in outputs if 1 <= g <= vlim]
    out: Set[Recipe] = set()
    # w = a+b or a*b, and goal = w+c, w*c, or w is itself produced and goal = w - c / etc.
    for i, a in enumerate(vs):
        for b in vs[i:]:
            proposals = []
            s = a + b
            if 1 <= s <= vlim and s not in S:
                aa, bb = (a, b) if a <= b else (b, a)
                proposals.append((("+", aa, bb, s), s))
            m = a * b
            if 1 <= m <= vlim and m not in S and m != a and m != b:
                aa, bb = (a, b) if a <= b else (b, a)
                proposals.append((("*", aa, bb, m), m))
            for helper, w in proposals:
                if len(out) >= max_new * 2:
                    return out
                for c in vs:
                    for op, res in (("+", w + c), ("*", w * c)):
                        if res in outputs and 1 <= res <= vlim:
                            ccw = (w, c) if w <= c else (c, w)
                            use = (op, ccw[0], ccw[1], res)
                            out.add(helper)
                            out.add(use)
                            break
                    else:
                        continue
                    break
    return out


def _bounded_helpers(values: Set[int], vlim: int, max_new: int = 200) -> Set[Recipe]:
    """Propose a few cheap helpers that bridge existing values."""
    vs = sorted(v for v in values if v <= vlim)
    out: Set[Recipe] = set()
    # Small products / sums as helpers when they unlock divisions
    candidates: List[Recipe] = []
    for i, a in enumerate(vs[:80]):
        for b in vs[i : i + 80]:
            for op, res in (("+", a + b), ("*", a * b)):
                if 1 <= res <= vlim and res not in values:
                    aa, bb = (a, b) if a <= b else (b, a)
                    candidates.append((op, aa, bb, res))
    # Prefer smaller helpers
    candidates.sort(key=lambda r: r[3])
    for r in candidates[:max_new]:
        out.add(r)
    return out


def _bump(diag: Optional[dict], key: str, n: int = 1) -> None:
    if diag is not None:
        diag[key] = int(diag.get(key, 0)) + n


def schedule_recipes(
    starts: Sequence[int],
    chosen: Dict[int, Recipe],
    nreg: int,
    vlim: int,
    diag: Optional[dict] = None,
) -> Optional[List[List]]:
    """List-schedule chosen value recipes into registers; reject cycles / pressure."""
    sset = set(starts)
    # Kahn topo
    indeg = {v: 0 for v in chosen}
    children: Dict[int, List[int]] = collections.defaultdict(list)
    for v, (op, a, b, _) in chosen.items():
        for o in {a, b}:
            if o not in sset and o in chosen:
                indeg[v] += 1
                children[o].append(v)
            elif o not in sset and o not in chosen:
                _bump(diag, "missing_deps")
                return None
    ready = [v for v, d in indeg.items() if d == 0]
    order: List[int] = []
    while ready:
        ready.sort()
        v = ready.pop(0)
        order.append(v)
        for u in children.get(v, []):
            indeg[u] -= 1
            if indeg[u] == 0:
                ready.append(u)
    if len(order) != len(chosen):
        _bump(diag, "cycles_rejected")
        return None  # cycle

    reg_of: Dict[int, int] = {}
    occ: List[Optional[int]] = [None] * nreg
    for i, s in enumerate(starts):
        if s not in reg_of:
            reg_of[s] = i
            occ[i] = s

    # Last-use for freeing
    last_use = {s: -1 for s in starts}
    for k, v in enumerate(order):
        _, a, b, _ = chosen[v]
        last_use[a] = k
        last_use[b] = k
        last_use[v] = k

    prog: List[List] = []
    for k, v in enumerate(order):
        op, a, b, _vv = chosen[v]
        if a not in reg_of or b not in reg_of:
            _bump(diag, "register_failures")
            return None
        ra, rb = reg_of[a], reg_of[b]
        if occ[ra] != a or occ[rb] != b:
            _bump(diag, "register_failures")
            return None
        if last_use.get(a) == k:
            occ[ra] = None
        if last_use.get(b) == k and rb != ra:
            occ[rb] = None
        try:
            d = occ.index(None)
        except ValueError:
            _bump(diag, "register_failures")
            return None
        # Exact arithmetic check
        res = apply_op(op, a, b)
        if res is None or res != v or res < 1 or res > vlim:
            return None
        prog.append([op, ra, rb, d])
        reg_of[v] = d
        occ[d] = v
    return prog


def greedy_rebuild(
    starts: Sequence[int],
    outputs: Set[int],
    boundary: Set[int],
    recipes: Set[Recipe],
    nreg: int,
    vlim: int,
    budget: int,
    diag: Optional[dict] = None,
) -> Optional[List[List]]:
    """Greedy closure: pick one recipe per needed value (shared helpers charged once)."""
    sset = set(starts)
    have = set(boundary) | sset
    need = set(outputs) - have
    if not need:
        return []

    by_v: Dict[int, List[Recipe]] = collections.defaultdict(list)
    for r in recipes:
        op, a, b, v = r
        if v in sset or v == a or v == b:
            continue
        by_v[v].append(r)
    for v in list(by_v):
        # Prefer operands already in boundary/starts; stable order
        by_v[v].sort(
            key=lambda r: (
                (0 if r[1] in have or r[1] in sset else 1)
                + (0 if r[2] in have or r[2] in sset else 1),
                r[0],
                r[1],
                r[2],
            )
        )
        by_v[v] = by_v[v][:3]

    chosen: Dict[int, Recipe] = {}
    failed: Set[int] = set()

    def pick(v: int, stack: Set[int]) -> bool:
        if v in have or v in chosen:
            return True
        if v in failed or v in stack or v not in by_v:
            return False
        stack.add(v)
        for rec in by_v[v]:
            op, a, b, vv = rec
            if pick(a, stack) and pick(b, stack):
                chosen[v] = rec
                stack.remove(v)
                return True
        stack.remove(v)
        failed.add(v)
        return False

    for t in sorted(need, key=lambda x: (x.bit_length(), x)):
        if not pick(t, set()):
            return None

    # Instruction count of the closure, before register assignment.
    if len(chosen) <= budget:
        _bump(diag, "cheaper_before_schedule")
    else:
        _bump(diag, "not_cheaper")
        return None
    prog = schedule_recipes(starts, chosen, nreg, vlim, diag=diag)
    if prog is not None:
        _bump(diag, "scheduled")
    return prog


def splice_program(
    program: Sequence[Sequence],
    remove: Set[int],
    replacement: List[List],
    starts: Sequence[int],
    targets: Sequence[int],
    vlim: int,
    nreg: int,
) -> Optional[List[List]]:
    """Replace removed cone with replacement, then append retained suffix rebuilt by values.

    Simpler reliable approach: rebuild the entire program from retained recipes + replacement
    recipes via greedy schedule of all needed target recipes.
    """
    # Collect recipes from kept instructions + replacement
    kept_prog = [inst for i, inst in enumerate(program) if i not in remove]
    pool = _pool_recipes(starts, [kept_prog, replacement, list(program)], nreg)
    pool |= _cross_recipes(
        {r[1] for r in pool} | {r[2] for r in pool} | {r[3] for r in pool} | set(starts) | set(targets),
        vlim,
    )
    outs = set(targets)
    rebuilt = greedy_rebuild(starts, outs, set(starts), pool, nreg, vlim, budget=len(program))
    if rebuilt is None:
        return None
    ok, _, _ = verify_program(list(starts), list(targets), vlim, rebuilt, nreg)
    if not ok:
        return None
    return rebuilt


def improve_puzzle(
    starts: List[int],
    targets: List[int],
    vlim: int,
    nreg: int,
    program: List[List],
    variant_programs: Sequence[List[List]],
    time_limit: float = 8.0,
) -> Tuple[Optional[List[List]], dict]:
    t0 = time.perf_counter()
    diag: Dict[str, int] = {}
    cones = select_joint_groups(starts, targets, program, nreg)[:8]
    best = program
    best_len = len(program)
    inc_recipes = _pool_recipes(starts, [program], nreg)
    var_recipes = _pool_recipes(starts, list(variant_programs), nreg) if variant_programs else set()
    pool_base = inc_recipes | var_recipes
    regions = []

    def consider(cand: Optional[List[List]]) -> None:
        nonlocal best, best_len
        if cand is None:
            return
        ok, _, length = verify_program(starts, targets, vlim, cand, nreg)
        if not ok:
            _bump(diag, "replay_failures")
            return
        if length < best_len:
            best, best_len = cand, length
            _bump(diag, "accepted")

    global_values = (
        {r[1] for r in pool_base}
        | {r[2] for r in pool_base}
        | {r[3] for r in pool_base}
        | set(starts)
        | set(targets)
    )
    if len(global_values) > 180:
        keep = set(starts) | set(targets)
        rest = sorted(global_values - keep)
        global_values = keep | set(rest[: max(0, 180 - len(keep))])
    cross0 = _cross_recipes(global_values, vlim)
    consider(
        greedy_rebuild(
            starts, set(targets), set(starts), set(pool_base) | cross0,
            nreg, vlim, budget=best_len - 1, diag=diag,
        )
    )

    for cone in cones:
        if time.perf_counter() - t0 > time_limit:
            break
        values = set(cone.boundary_inputs) | set(cone.outputs) | set(starts)
        if len(values) > 140:
            keep = set(starts) | set(cone.outputs)
            rest = sorted(values - keep)
            values = keep | set(rest[: max(0, 140 - len(keep))])
        cross = _cross_recipes(values, vlim)
        helpers = _bounded_helpers(values, vlim, max_new=60)
        new_helper_vals = {r[3] for r in helpers} - values
        alt = (var_recipes | cross) - inc_recipes
        regions.append(
            {
                "removable_ops": cone.cost,
                "boundary_outputs": len(cone.outputs),
                "boundary_inputs": len(cone.boundary_inputs),
                "alt_recipes": len(alt),
                "new_helpers": len(new_helper_vals),
            }
        )
        recipes = set(pool_base) | cross | helpers
        rebuild = greedy_rebuild(
            starts, cone.outputs, cone.boundary_inputs, recipes,
            nreg, vlim, budget=max(0, cone.cost - 1), diag=diag,
        )
        cand = greedy_rebuild(
            starts, set(targets), set(starts), recipes,
            nreg, vlim, budget=best_len - 1, diag=diag,
        )
        if cand is None and rebuild is not None:
            cand = splice_program(
                program, cone.remove, rebuild, starts, targets, vlim, nreg
            )
        consider(cand)

    meta = {
        "regions_attempted": len(regions),
        "regions": regions,
        "removable_ops_sum": sum(r["removable_ops"] for r in regions),
        "boundary_outputs_sum": sum(r["boundary_outputs"] for r in regions),
        "alt_recipes": len(var_recipes - inc_recipes),
        "new_helpers": sum(r["new_helpers"] for r in regions),
        "cheaper_before_schedule": diag.get("cheaper_before_schedule", 0),
        "not_cheaper": diag.get("not_cheaper", 0),
        "cycles_rejected": diag.get("cycles_rejected", 0),
        "register_failures": diag.get("register_failures", 0),
        "replay_failures": diag.get("replay_failures", 0),
        "accepted": diag.get("accepted", 0),
        "scheduled": diag.get("scheduled", 0),
        "cones": len(cones),
        "tried": len(regions),
    }
    if best_len < len(program):
        return best, meta
    return None, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Joint multi-output rebuild")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--solutions-dir", default="solutions")
    ap.add_argument("--archive", default="artifacts/variant_archive.json")
    ap.add_argument("--ids", default="")
    ap.add_argument("--pilot-n", type=int, default=60)
    ap.add_argument("--time", type=float, default=6.0, help="Seconds per puzzle")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--report", default="reports/joint_rebuild.json")
    args = ap.parse_args()

    from src.run_triwalk import stratified_pilot_ids

    mgr = SolutionManager(args.puzzles, args.solutions_dir)
    arch = VariantArchive(ROOT / args.archive)
    before, _, _ = mgr.total_score()

    if args.ids:
        ids = [x.strip() for x in args.ids.split(",") if x.strip()]
    else:
        ids = stratified_pilot_ids(mgr, args.pilot_n)

    improved = 0
    ops = 0
    details = []
    print(f"joint rebuild: {len(ids)} puzzles, {args.time}s each", flush=True)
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
        if cand is not None:
            row["new"] = len(cand)
            if args.apply:
                ok, msg, old, new = mgr.submit_candidate(pid, cand, source="joint_rebuild")
                if ok:
                    improved += 1
                    ops += old - new  # type: ignore[operator]
                    print(f"  [{i+1}/{len(ids)}] {pid}: {old} -> {new} ({elapsed:.1f}s)", flush=True)
            else:
                if len(cand) < best["length"]:
                    improved += 1
                    ops += best["length"] - len(cand)
                    print(f"  [{i+1}/{len(ids)}] {pid}: would {best['length']} -> {len(cand)}", flush=True)
        elif (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(ids)}] … no gain (ops_saved={ops})", flush=True)
        details.append(row)

    after, _, _ = mgr.total_score()
    report = {
        "before": before,
        "after": after if args.apply else before,
        "puzzles": len(ids),
        "improved": improved,
        "ops_saved": ops,
        "details": details,
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("before", "after", "improved", "ops_saved")}, indent=2))


if __name__ == "__main__":
    main()
