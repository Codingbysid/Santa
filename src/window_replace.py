"""Local checks: helper-bundle net savings, and short instruction-window replacement.

A window keeps the incumbent prefix's register state, the suffix's live-out
registers, and any target covered inside the window. A candidate is accepted
only when the spliced program is strictly shorter and passes exact replay.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.joint_rebuild import DepInst, _cut_boundary, _norm_recipe, bridge_recipes, trace_deps
from src.program_graph import Recipe, apply_op
from src.verify import verify_program

RegState = List[Optional[int]]


def replay_states(
    starts: Sequence[int],
    program: Sequence[Sequence],
    nreg: int,
) -> Tuple[List[RegState], List[int], RegState]:
    regs: RegState = [None] * nreg
    for i, v in enumerate(starts):
        if i < nreg:
            regs[i] = v
    before: List[RegState] = []
    produced: List[int] = []
    for inst in program:
        before.append(list(regs))
        op, i, j, d = inst
        res = apply_op(op, regs[i], regs[j])
        if res is None:
            produced.append(0)
            break
        regs[d] = res
        produced.append(res)
    return before, produced, list(regs)


def _exit_state(
    before: List[RegState], produced: List[int], program: Sequence[Sequence], j: int, final: RegState
) -> RegState:
    if j <= 0:
        return list(before[0])
    if j >= len(program):
        return list(final)
    return list(before[j])


def live_out_registers(
    program: Sequence[Sequence],
    j: int,
    nreg: int,
) -> Set[int]:
    """Registers whose value at instruction j is read by the suffix before a later write."""
    live = [False] * nreg
    for k in range(len(program) - 1, j - 1, -1):
        _op, a, b, d = program[k]
        live[d] = False
        live[a] = True
        live[b] = True
    return {r for r in range(nreg) if live[r]}


def targets_covered_in_window(
    produced: Sequence[int],
    targets: Sequence[int],
    starts: Sequence[int],
    i: int,
    j: int,
) -> Set[int]:
    """Targets whose first appearance is inside [i, j)."""
    need = set(targets) - set(starts)
    seen: Set[int] = set()
    first: Dict[int, int] = {}
    for step, val in enumerate(produced):
        if val in need and val not in first:
            first[val] = step
    return {val for val, step in first.items() if i <= step < j}


def window_interface(
    starts: Sequence[int],
    targets: Sequence[int],
    program: Sequence[Sequence],
    nreg: int,
    i: int,
    j: int,
) -> Optional[dict]:
    if not (0 <= i < j <= len(program)):
        return None
    before, produced, final = replay_states(starts, program, nreg)
    if len(before) < j:
        return None
    entry = before[i]
    exit_state = _exit_state(before, produced, program, j, final)
    live = live_out_registers(program, j, nreg)
    required = {r: exit_state[r] for r in live if exit_state[r] is not None}
    covered = targets_covered_in_window(produced, targets, starts, i, j)
    writable = {program[k][3] for k in range(i, j)}
    frozen = {r for r, val in required.items() if val == entry[r]}
    return {
        "entry": entry,
        "required": required,
        "covered": covered,
        "writable": writable - frozen,
        "frozen": frozen,
        "allowed": set(v for v in entry if v is not None)
        | set(produced[i:j])
        | set(required.values())
        | covered,
    }


def _search_window(
    entry: RegState,
    required: Dict[int, int],
    covered: Set[int],
    writable: Set[int],
    allowed: Set[int],
    vlim: int,
    max_len: int,
    node_cap: int = 8000,
) -> Optional[List[List]]:
    """Find a shorter straight-line window. None if the cap is hit or no candidate exists."""
    if max_len < 0:
        return None
    writable = {r for r in writable if 0 <= r < len(entry)}
    if not writable and (required or covered):
        # May still succeed with zero instructions if entry already satisfies the window.
        writable = set()
    start = tuple(entry)
    stack = [(start, [])]
    seen = {start}
    nodes = 0
    ops = ("+", "-", "*", "/")
    while stack:
        state_t, prog = stack.pop()
        nodes += 1
        if nodes > node_cap:
            return None
        state = list(state_t)
        have_vals = {v for v in state if v is not None}
        if covered <= have_vals and all(state[r] == val for r, val in required.items()):
            if len(prog) <= max_len:
                return prog
        if len(prog) >= max_len:
            continue
        # Deterministic, small dest set: registers this window may write.
        dests = sorted(writable)
        if not dests:
            continue
        sources = [r for r, v in enumerate(state) if v is not None]
        for a in sources:
            for b in sources:
                va, vb = state[a], state[b]
                for op in ops:
                    res = apply_op(op, va, vb)
                    if res is None or res < 1 or res > vlim or res not in allowed:
                        continue
                    for d in dests:
                        if state[d] == res and not (d in required and required[d] == res):
                            continue
                        nxt = list(state)
                        nxt[d] = res
                        key = tuple(nxt)
                        if key in seen:
                            continue
                        seen.add(key)
                        stack.append((key, prog + [[op, a, b, d]]))
    return None


def try_replace_window(
    starts: Sequence[int],
    targets: Sequence[int],
    vlim: int,
    nreg: int,
    program: Sequence[Sequence],
    i: int,
    j: int,
) -> Optional[List[List]]:
    """Splice a strictly shorter window, or return None."""
    info = window_interface(starts, targets, program, nreg, i, j)
    if info is None:
        return None
    span = j - i
    repl = _search_window(
        info["entry"],
        info["required"],
        info["covered"],
        info["writable"],
        info["allowed"],
        vlim,
        max_len=span - 1,
    )
    if repl is None or len(repl) >= span:
        return None
    cand = [list(x) for x in program[:i]] + repl + [list(x) for x in program[j:]]
    ok, _, length = verify_program(list(starts), list(targets), vlim, cand, nreg)
    if not ok or length >= len(program):
        return None
    return cand


def scan_windows(
    starts: Sequence[int],
    targets: Sequence[int],
    vlim: int,
    nreg: int,
    program: Sequence[Sequence],
    *,
    max_span: int = 4,
    max_writable: int = 4,
    time_limit: float = 2.0,
) -> Optional[Tuple[List[List], Tuple[int, int]]]:
    """First verified shorter program from a small window, if any."""
    t0 = time.perf_counter()
    n = len(program)
    for span in range(1, max_span + 1):
        for i in range(0, n - span + 1):
            if time.perf_counter() - t0 > time_limit:
                return None
            j = i + span
            info = window_interface(starts, targets, program, nreg, i, j)
            if info is None:
                continue
            if span > 1 and len(info["writable"]) > max_writable:
                continue
            if span > 1 and not info["covered"] and not info["required"]:
                continue
            cand = try_replace_window(starts, targets, vlim, nreg, program, i, j)
            if cand is not None:
                return cand, (i, j)
    return None


def _closure_cost(value: int, first: Dict[int, Recipe], starts: Set[int], memo: Dict[int, int]) -> int:
    if value in starts:
        return 0
    if value in memo:
        return memo[value]
    rec = first.get(value)
    if rec is None:
        return 10**6
    _op, a, b, _v = rec
    memo[value] = 10**6  # break cycles
    cost = 1 + _closure_cost(a, first, starts, memo) + (
        0 if a == b else _closure_cost(b, first, starts, memo)
    )
    memo[value] = cost
    return cost


def bundle_net_savings(
    starts: Sequence[int],
    targets: Sequence[int],
    vlim: int,
    nreg: int,
    program: Sequence[Sequence],
    *,
    max_new: int = 16,
) -> Dict[str, object]:
    """Score helper bundles by whether their closure is a cheaper replacement of a real region.

    A connected helper is not counted as useful unless the new closure is shorter
    than the incumbent region it would replace, and every value that region
    exports is still produced.
    """
    deps = trace_deps(starts, program, nreg)
    sset = set(starts)
    first: Dict[int, Recipe] = {}
    for e in deps:
        if e.v not in sset and e.v not in first:
            first[e.v] = _norm_recipe(e.op, e.a, e.b, e.v)
    values = set(first) | sset
    bundles = bridge_recipes(values, set(targets), vlim, max_new=max_new)
    # Group uses by helper value.
    # A use may mention the new helper, so one operand is not in the incumbent values.
    uses = [r for r in bundles if r[3] in values or r[3] in set(targets)]
    # Every one-step construction of a helper, not only the first one bridge_recipes kept.
    helper_alts: Dict[int, List[Recipe]] = {}
    present_list = sorted(values)
    present = set(values)
    for r in bundles:
        if r[3] in values:
            continue
        w = r[3]
        alts = []
        seen_alt = set()
        for a in present_list:
            b = w - a
            if a <= b and b in present and b >= 1:
                alts.append(("+", a, b, w))
            if a > w and (a - w) in present:
                alts.append(("-", a, a - w, w))
            if a >= 2 and w % a == 0:
                b = w // a
                if b in present and b >= a:
                    alts.append(("*", a, b, w))
            if a > w and w and a % w == 0:
                b = a // w
                if b in present and b != w:
                    alts.append(("/", a, b, w))
        uniq = []
        for alt in alts:
            if alt not in seen_alt:
                seen_alt.add(alt)
                uniq.append(alt)
        if uniq:
            helper_alts[w] = uniq
    examined = 0
    positive: List[dict] = []
    for w, alts in sorted(helper_alts.items()):
      for helper in alts:
        for use in uses:
            if w not in (use[1], use[2]):
                continue
            goal = use[3]
            if goal not in first:
                continue
            examined += 1
            region = set()
            # Ancestors of the incumbent instruction that first builds goal.
            step = next(e.step for e in deps if e.v == goal and _norm_recipe(e.op, e.a, e.b, e.v) == first[goal])
            stack = [step]
            while stack:
                s = stack.pop()
                if s in region or s < 0:
                    continue
                region.add(s)
                e = deps[s]
                if e.src_a >= 0:
                    stack.append(e.src_a)
                if e.src_b >= 0:
                    stack.append(e.src_b)
            _inputs, outputs = _cut_boundary(region, deps, targets)
            produced_at = {}
            for e in deps:
                if e.v not in produced_at:
                    produced_at[e.v] = e.step

            def available(val: int) -> bool:
                if val in sset:
                    return True
                step_of = produced_at.get(val)
                return step_of is not None and step_of not in region

            # Helper operands must be built outside the region, not merely read by it.
            if not available(helper[1]) or not available(helper[2]):
                continue
            # Every value the region exports, other than the goal this use rebuilds,
            # has to remain available without the region.
            if any(out != goal and not available(out) for out in outputs):
                continue
            new_cost = 2  # helper + the one use
            net = len(region) - new_cost
            if net >= 1:
                positive.append(
                    {
                        "helper": list(helper),
                        "use": list(use),
                        "goal": goal,
                        "region_ops": len(region),
                        "new_ops": new_cost,
                        "net": net,
                    }
                )
    return {
        "bundles_emitted": len(helper_alts),
        "uses_examined": examined,
        "positive_net": len(positive),
        "best_net": max((p["net"] for p in positive), default=0),
        "examples": positive[:5],
    }
