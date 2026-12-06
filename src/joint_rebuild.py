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
    boundary_inputs: Set[int] # values read from producers outside the cut (not free unless they are starts)
    cost: int                 # instructions removed


@dataclass
class DepInst:
    """One executed instruction and the producers stored in its source registers at that moment."""

    step: int
    op: str
    a: int
    b: int
    v: int
    src_a: int  # producing instruction, or -1 for a starting value
    src_b: int


def trace_deps(
    starts: Sequence[int],
    program: Sequence[Sequence],
    nreg: int,
) -> List[DepInst]:
    """Replay, recording each operand's producer before the destination is overwritten."""
    regs: List[Optional[int]] = [None] * nreg
    prod: List[int] = [-1] * nreg
    for i, v in enumerate(starts):
        if i >= nreg:
            break
        regs[i] = v
        prod[i] = -1
    out: List[DepInst] = []
    for step, inst in enumerate(program):
        op, i, j, d = inst
        a, b = regs[i], regs[j]
        if a is None or b is None:
            break
        src_a, src_b = prod[i], prod[j]
        v = apply_op(op, a, b)
        if v is None:
            break
        out.append(DepInst(step, op, a, b, v, src_a, src_b))
        regs[d] = v
        prod[d] = step
    return out


def _ancestors_from_deps(step: int, deps: Sequence[DepInst]) -> Set[int]:
    """Instruction indices feeding `step`, using the producer that was live at each read."""
    need = {step}
    seen: Set[int] = set()
    while need:
        s = need.pop()
        if s in seen or s < 0 or s >= len(deps):
            continue
        seen.add(s)
        e = deps[s]
        if e.src_a >= 0:
            need.add(e.src_a)
        if e.src_b >= 0:
            need.add(e.src_b)
    return seen


def _ancestors(step: int, program: Sequence[Sequence], starts: Sequence[int], nreg: int) -> Set[int]:
    deps = trace_deps(starts, program, nreg)
    return _ancestors_from_deps(step, deps)


def _cut_boundary(
    remove: Set[int],
    deps: Sequence[DepInst],
    targets: Sequence[int],
) -> Tuple[Set[int], Set[int]]:
    """Boundary inputs are values read from producers outside the cut.

    Outputs are targets written inside the cut and values that a retained
    instruction actually reads from a removed producer. Values computed outside
    the cut are not treated as free inputs.
    """
    target_set = set(targets)
    inputs: Set[int] = set()
    outputs: Set[int] = set()
    for e in deps:
        if e.step not in remove:
            continue
        if e.src_a not in remove:
            inputs.add(e.a)
        if e.src_b not in remove:
            inputs.add(e.b)
        if e.v in target_set:
            outputs.add(e.v)
    for e in deps:
        if e.step in remove:
            continue
        if e.src_a in remove:
            outputs.add(deps[e.src_a].v)
        if e.src_b in remove:
            outputs.add(deps[e.src_b].v)
    return inputs, outputs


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

    deps = trace_deps(starts, program, nreg)
    # First instruction that writes each target, in execution order.
    first_prod: Dict[int, int] = {}
    for e in deps:
        if e.v in tg and e.v not in first_prod:
            first_prod[e.v] = e.step
    target_steps = []
    for t in tg:
        if t not in first_prod:
            continue
        step = first_prod[t]
        target_steps.append((t, step, _ancestors_from_deps(step, deps)))

    cones: List[Cone] = []
    n = len(target_steps)
    for i in range(n):
        for k in range(min_k, min(max_k, n - i) + 1):
            group = target_steps[i : i + k]
            remove: Set[int] = set()
            for _, _, anc in group:
                remove |= anc
            if len(remove) < 4:
                continue
            inputs, outs = _cut_boundary(remove, deps, targets)
            cones.append(
                Cone(
                    remove=set(remove),
                    outputs=set(outs),
                    boundary_inputs=set(inputs),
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


def _norm_recipe(op: str, a: int, b: int, v: int) -> Recipe:
    if op in ("+", "*") and a > b:
        a, b = b, a
    return (op, a, b, v)


def _one_step_helper(w: int, vs: Sequence[int], present: Set[int], vlim: int) -> Optional[Recipe]:
    """Cheapest one-instruction construction of w from values already available."""
    if w < 1 or w > vlim or w in present:
        return None
    for a in vs:
        b = w - a
        if b in present and b >= 1 and a <= b:
            return ("+", a, b, w)
        if a > w and (a - w) in present:
            return ("-", a, a - w, w)
        if a >= 2 and w % a == 0:
            b = w // a
            if b in present and b >= a:
                return ("*", a, b, w)
        if a > w and w != 0 and a % w == 0:
            b = a // w
            if b in present and b != w:
                return ("/", a, b, w)
    return None


def bridge_recipes(
    values: Set[int],
    outputs: Set[int],
    vlim: int,
    max_new: int = 40,
) -> Set[Recipe]:
    """Helper-and-consumer bundles that reach a required output.

    A new value is emitted only together with a legal use that produces an
    output (or another kept value). Unused helpers are not returned.
    """
    vs = [v for v in sorted(values) if 1 <= v <= vlim][:48]
    present = set(vs)
    goals = [g for g in sorted(outputs) if 1 <= g <= vlim][:24]
    # Rank bundles by how many outputs share the helper, then by smaller helper.
    uses: Dict[int, List[Recipe]] = {}
    helpers: Dict[int, Recipe] = {}
    goal_hits: Dict[int, Set[int]] = collections.defaultdict(set)

    def add_use(w: int, helper: Recipe, use: Recipe, goal: int) -> None:
        if w in present or w < 1 or w > vlim:
            return
        helpers[w] = helper
        uses.setdefault(w, [])
        if use not in uses[w]:
            uses[w].append(use)
        goal_hits[w].add(goal)

    for goal in goals:
        for c in vs:
            specs: List[Tuple[int, Recipe]] = []
            if goal > c:
                w = goal - c
                specs.append((w, _norm_recipe("+", w, c, goal)))
            if c >= 2 and goal % c == 0:
                w = goal // c
                specs.append((w, _norm_recipe("*", w, c, goal)))
            if goal + c <= vlim:
                w = goal + c
                specs.append((w, ("-", w, c, goal)))
            if c > goal:
                w = c - goal
                specs.append((w, ("-", c, w, goal)))
            if c >= 2 and goal * c <= vlim:
                w = goal * c
                specs.append((w, ("/", w, c, goal)))
            if goal >= 2 and c % goal == 0:
                w = c // goal
                if w != goal:
                    specs.append((w, ("/", c, w, goal)))
            for w, use in specs:
                if w in present or w == goal or w == c:
                    continue
                helper = _one_step_helper(w, vs, present, vlim)
                if helper is None:
                    continue
                add_use(w, helper, use, goal)

    ranked = sorted(helpers, key=lambda w: (-len(goal_hits[w]), w))
    out: Set[Recipe] = set()
    for w in ranked[:max_new]:
        out.add(helpers[w])
        for use in uses.get(w, []):
            out.add(use)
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
    """List-schedule recipes. A failure is a heuristic miss, not a proof the graph needs more registers.

    Dead results, including completed targets with no later reader, are released
    after the instruction that produces them. The incumbent program is never
    modified here; callers keep it when this returns None.
    """
    if diag is not None:
        diag["schedule_is_proof"] = False
    sset = set(starts)
    indeg = {v: 0 for v in chosen}
    children: Dict[int, List[int]] = collections.defaultdict(list)
    for v, (op, a, b, _) in chosen.items():
        for o in {a, b}:
            if o not in sset and o in chosen:
                indeg[v] += 1
                children[o].append(v)
            elif o not in sset and o not in chosen:
                _bump(diag, "missing_deps")
                if diag is not None:
                    diag["schedule_failure"] = "missing_dependency"
                return None
    use_left: Dict[int, int] = collections.Counter()
    for v, (op, a, b, _) in chosen.items():
        use_left[a] += 1
        if b != a:
            use_left[b] += 1
    ready = [v for v, d in indeg.items() if d == 0]
    order: List[int] = []
    while ready:
        def score(v: int) -> Tuple[int, int, int]:
            _op, a, b, _ = chosen[v]
            frees = 1 if use_left[a] == 1 else 0
            if b != a and use_left[b] == 1:
                frees += 1
            return (-frees, -len(children[v]), v)

        ready.sort(key=score)
        v = ready.pop(0)
        order.append(v)
        _op, a, b, _ = chosen[v]
        use_left[a] -= 1
        if b != a:
            use_left[b] -= 1
        for u in children[v]:
            indeg[u] -= 1
            if indeg[u] == 0:
                ready.append(u)
    if len(order) != len(chosen):
        _bump(diag, "cycles_rejected")
        if diag is not None:
            diag["schedule_failure"] = "cycle"
        return None

    last_read: Dict[int, int] = {}
    for k, v in enumerate(order):
        _, a, b, _ = chosen[v]
        last_read[a] = k
        last_read[b] = k

    reg_of: Dict[int, int] = {}
    occ: List[Optional[int]] = [None] * nreg
    for i, s in enumerate(starts):
        if i >= nreg:
            break
        occ[i] = s
        if s not in reg_of:
            reg_of[s] = i

    def release_value(val: int) -> None:
        for r, occupant in enumerate(occ):
            if occupant == val:
                occ[r] = None
        reg_of.pop(val, None)

    for s in set(starts):
        if s not in last_read:
            release_value(s)

    def occupied() -> int:
        return sum(1 for x in occ if x is not None)

    peak = occupied()
    prog: List[List] = []

    def fail(kind: str) -> None:
        _bump(diag, "register_failures")
        if diag is not None:
            diag["schedule_failure"] = kind
            diag["peak_live"] = peak

    for k, v in enumerate(order):
        op, a, b, _vv = chosen[v]
        if a not in reg_of or b not in reg_of:
            fail("heuristic_register_pressure")
            return None
        ra, rb = reg_of[a], reg_of[b]
        if occ[ra] != a or occ[rb] != b:
            fail("heuristic_register_pressure")
            return None
        # Sources have been read. Free them only on their final use, including a==b.
        if last_read.get(a, -1) == k:
            release_value(a)
        if b != a and last_read.get(b, -1) == k:
            release_value(b)
        try:
            d = occ.index(None)
        except ValueError:
            fail("heuristic_register_pressure")
            return None
        res = apply_op(op, a, b)
        if res is None or res != v or res < 1 or res > vlim:
            if diag is not None:
                diag["schedule_failure"] = "arithmetic"
                diag["peak_live"] = peak
            return None
        prog.append([op, ra, rb, d])
        reg_of[v] = d
        occ[d] = v
        peak = max(peak, occupied())
        # A result with no later reader, including a finished target, does not stay live.
        if last_read.get(v, -1) <= k:
            release_value(v)
    if diag is not None:
        diag["peak_live"] = peak
        diag["schedule_failure"] = None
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
    for r in sorted(recipes, key=lambda rec: (rec[0], rec[1], rec[2], rec[3])):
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


def reconstruct_incumbent(
    starts: Sequence[int],
    targets: Sequence[int],
    vlim: int,
    nreg: int,
    program: Sequence[Sequence],
) -> Tuple[List[List], dict]:
    """Schedule the incumbent recipe DAG. On heuristic failure, return the original program."""
    diag: dict = {"schedule_is_proof": False, "kept_reference": False}
    deps = trace_deps(starts, program, nreg)
    sset = set(starts)
    first: Dict[int, Recipe] = {}
    for e in deps:
        if e.v in sset or e.v in first:
            continue
        first[e.v] = _norm_recipe(e.op, e.a, e.b, e.v)
    chosen: Dict[int, Recipe] = {}
    stack = [t for t in targets if t not in sset]
    seen: Set[int] = set()
    while stack:
        v = stack.pop()
        if v in seen or v in sset:
            continue
        seen.add(v)
        rec = first.get(v)
        if rec is None:
            diag["schedule_failure"] = "dependency_extraction"
            diag["kept_reference"] = True
            return [list(inst) for inst in program], diag
        chosen[v] = rec
        stack.extend([rec[1], rec[2]])
    prog = schedule_recipes(starts, chosen, nreg, vlim, diag=diag)
    if prog is None:
        diag["kept_reference"] = True
        return [list(inst) for inst in program], diag
    ok, _, length = verify_program(list(starts), list(targets), vlim, prog, nreg)
    if not ok:
        diag["schedule_failure"] = "replay"
        diag["kept_reference"] = True
        return [list(inst) for inst in program], diag
    diag["reconstructed_length"] = length
    diag["kept_reference"] = length > len(program)
    if length > len(program):
        return [list(inst) for inst in program], diag
    return prog, diag


def improve_puzzle(
    starts: List[int],
    targets: List[int],
    vlim: int,
    nreg: int,
    program: List[List],
    variant_programs: Sequence[List[List]],
    time_limit: float = 8.0,
    use_bridges: bool = True,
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
    bridges0: Set[Recipe] = set()
    if use_bridges:
        bridges0 = bridge_recipes(global_values, set(targets), vlim, max_new=24)
        _bump(diag, "bridge_recipes", len(bridges0))
    consider(
        greedy_rebuild(
            starts, set(targets), set(starts), set(pool_base) | cross0 | bridges0,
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
        helpers: Set[Recipe] = set()
        if use_bridges:
            helpers = bridge_recipes(
                values, set(cone.outputs) | set(targets), vlim, max_new=24
            )
        new_helper_vals = {r[3] for r in helpers if r[3] not in values}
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
        # Only starts are free. Boundary inputs that are not starts must be built.
        recipes = set(pool_base) | cross | helpers
        cand = greedy_rebuild(
            starts, set(targets) | set(cone.outputs), set(starts), recipes,
            nreg, vlim, budget=best_len - 1, diag=diag,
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
