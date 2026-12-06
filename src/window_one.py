"""Bounded window replacement that may introduce one new intermediate value.

The search walks executable register states. A value the original window never
held may be computed once; every instruction that builds or uses it counts.
Candidates are spliced into the incumbent and accepted only after a full replay
shows a strictly shorter program.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.program_graph import apply_op
from src.verify import verify_program
from src.window_replace import (
    live_out_registers,
    replay_states,
    targets_covered_in_window,
)

OPS = ("+", "-", "*", "/")
Template = Tuple[str, int, int, int]


def _distinct(vals: Iterable[Optional[int]]) -> List[int]:
    out: List[int] = []
    seen: Set[int] = set()
    for v in vals:
        if v is None or v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def _operand_pool(
    entry_vals: Sequence[int],
    produced: Sequence[int],
    goals: Sequence[int],
    limit: int = 24,
) -> List[int]:
    must = _distinct(list(produced) + list(goals))

    def rank(v: int) -> Tuple[int, int]:
        score = 0
        for g in goals:
            if v and v <= g and g % v == 0:
                score -= 3
            if v < g:
                score -= 1
        return (score, v)

    rest = sorted((v for v in entry_vals if v not in set(must)), key=rank)
    pool = must + rest
    if len(pool) <= limit:
        return pool
    # Keep every window-produced value, then the best of the rest.
    produced_set = set(produced)
    head = [v for v in pool if v in produced_set or v in set(goals)]
    tail = [v for v in pool if v not in set(head)]
    return (head + tail)[: max(limit, len(head))]


def _arith_index(pool: Sequence[int], vlim: int) -> Dict[int, List[Template]]:
    """One forward pass: every legal op on the operand pool, grouped by result."""
    by_res: Dict[int, List[Template]] = {}
    for a in pool:
        for b in pool:
            for op in OPS:
                res = apply_op(op, a, b)
                if res is None or res < 1 or res > vlim:
                    continue
                by_res.setdefault(res, []).append((op, a, b, res))
    return by_res


def _builds(target: int, pool: Sequence[int], vlim: int, cap: int = 4) -> List[Template]:
    """Legacy full scan. Prefer `_arith_index` in the production search."""
    out: List[Template] = []
    for a in pool:
        for b in pool:
            for op in OPS:
                res = apply_op(op, a, b)
                if res == target and res is not None and 1 <= res <= vlim:
                    out.append((op, a, b, target))
                    if len(out) >= cap:
                        return out
    return out


def _builds_using_novel(
    target: int,
    novel: int,
    pool: Sequence[int],
    vlim: int,
    cap: int = 4,
    entry_vals: Optional[Set[int]] = None,
) -> List[Template]:
    out: List[Template] = []
    if entry_vals is not None:
        ordered_pool = [c for c in pool if c in entry_vals] + [
            c for c in pool if c not in entry_vals
        ]
    else:
        ordered_pool = list(pool)
    for c in ordered_pool:
        for op in OPS:
            for va, vb in ((novel, c), (c, novel)):
                res = apply_op(op, va, vb)
                if res == target and 1 <= target <= vlim:
                    out.append((op, va, vb, target))
                    if len(out) >= cap:
                        return out
    return out


def _backward_ws(goal: int, c: int, vlim: int) -> List[int]:
    """Values w such that a legal op of w and c yields goal. w is not looked up in a table."""
    out: List[int] = []
    if goal > c:
        out.append(goal - c)
    if c >= 2 and goal % c == 0:
        out.append(goal // c)
    if goal + c <= vlim:
        out.append(goal + c)
    if c > goal:
        out.append(c - goal)
    if c >= 2 and goal * c <= vlim:
        out.append(goal * c)
    if goal >= 2 and c % goal == 0:
        w = c // goal
        if w != goal:
            out.append(w)
    return out


def _backward_novels(
    goals: Sequence[int],
    pool: Sequence[int],
    known: Set[int],
    vlim: int,
    cap: int,
    by_res: Optional[Dict[int, List[Template]]] = None,
    entry_vals: Optional[Set[int]] = None,
) -> List[int]:
    """New values one legal step from a needed output and one step from the operand pool.

    Rank is reuse across outputs, then whether both construction operands are
    already entry values (one instruction, no extra rebuild), then the value.
    The cap drops lower-ranked helpers; it is not a proof they cannot help.
    """
    if by_res is None:
        by_res = _arith_index(pool, vlim)
    entry_vals = entry_vals or set()
    hits: Dict[int, int] = {}
    entry_ops: Dict[int, int] = {}
    for g in goals:
        for c in pool:
            for w in _backward_ws(g, c, vlim):
                if w in known or w < 1 or w > vlim or w == c:
                    continue
                builds = by_res.get(w)
                if not builds:
                    continue
                hits[w] = hits.get(w, 0) + 1
                if any(a in entry_vals and b in entry_vals for _op, a, b, _r in builds):
                    entry_ops[w] = 1
    ranked = sorted(hits, key=lambda w: (-hits[w], -entry_ops.get(w, 0), w))
    return ranked[:cap]


def _exact_f1_b1_novels(
    needed_goals: Sequence[int],
    entry_pool: Sequence[int],
    known: Set[int],
    vlim: int,
    cap: Optional[int] = 64,
) -> Tuple[List[int], int, int, int]:
    """Exact F1 cap B1 novel intermediates.

    F1: all legal 1-op results from entry_pool not already in known.
    B1: all novel values z not in known that can directly produce a needed
        live-out y in 1 op using some entry_pool value e.
    Returns (selected_novels, |F1|, |B1|, |F1 cap B1|).
    """
    if not needed_goals or not entry_pool:
        return [], 0, 0, 0
    f1: Set[int] = set()
    for a in entry_pool:
        for b in entry_pool:
            for op in OPS:
                res = apply_op(op, a, b)
                if res is not None and 1 <= res <= vlim and res not in known:
                    f1.add(res)

    b1: Set[int] = set()
    touches: Dict[int, int] = {}
    for y in needed_goals:
        seen_y: Set[int] = set()
        for e in entry_pool:
            for z in _backward_ws(y, e, vlim):
                if 1 <= z <= vlim and z not in known and z != e:
                    b1.add(z)
                    seen_y.add(z)
        for z in seen_y:
            touches[z] = touches.get(z, 0) + 1

    c_set = f1 & b1
    ranked = sorted(c_set, key=lambda z: (-touches.get(z, 0), z))
    selected = ranked[:cap] if (cap is not None and len(ranked) > cap) else ranked
    return selected, len(f1), len(b1), len(c_set)


def _exact_f2_b1_chains(
    needed_goals: Sequence[int],
    entry_pool: Sequence[int],
    known: Set[int],
    vlim: int,
    cap: Optional[int] = 64,
) -> Tuple[List[Tuple[Optional[int], int]], int, int, int, int]:
    """Exact 1-step (F1 cap B1) plus 2-step (z1 in F1, z2 in (F2 \\ F1) cap B1) chains.

    Returns (selected_chains, |F1|, |B1|, |F1 cap B1|, |(F2\\F1) cap B1|).
    Each chain item is (novel_prev, novel).
    """
    if not needed_goals or not entry_pool:
        return [], 0, 0, 0, 0
    f1: Set[int] = set()
    for a in entry_pool:
        for b in entry_pool:
            for op in OPS:
                res = apply_op(op, a, b)
                if res is not None and 1 <= res <= vlim and res not in known:
                    f1.add(res)

    b1: Set[int] = set()
    touches: Dict[int, int] = {}
    for y in needed_goals:
        seen_y: Set[int] = set()
        for e in entry_pool:
            for z in _backward_ws(y, e, vlim):
                if 1 <= z <= vlim and z not in known and z != e:
                    b1.add(z)
                    seen_y.add(z)
        for z in seen_y:
            touches[z] = touches.get(z, 0) + 1

    f1_b1 = f1 & b1
    items: List[Tuple[Optional[int], int]] = [(None, z) for z in f1_b1]
    new_f2_b1 = 0
    for z2 in b1 - f1:
        best_z1: Optional[int] = None
        for e in entry_pool:
            for z1 in _backward_ws(z2, e, vlim):
                if z1 in f1 and z1 != z2:
                    if best_z1 is None or z1 < best_z1:
                        best_z1 = z1
        if best_z1 is not None:
            new_f2_b1 += 1
            items.append((best_z1, z2))

    ranked = sorted(
        items,
        key=lambda item: (
            -touches.get(item[1], 0),
            0 if item[0] is None else 1,
            item[1],
            item[0] or 0,
        ),
    )
    selected = ranked[:cap] if (cap is not None and len(ranked) > cap) else ranked
    return selected, len(f1), len(b1), len(f1_b1), new_f2_b1


def _templates(
    pool: Sequence[int],
    goals: Sequence[int],
    entry_vals: Set[int],
    novel: Optional[int],
    vlim: int,
    cap: int = 40,
) -> List[Template]:
    """Forward ops that meet a backward requirement: the novel, a goal, or a direct operand."""
    found: List[Template] = []
    seen = set()

    def add(items: Sequence[Template]) -> None:
        for t in items:
            if t not in seen:
                seen.add(t)
                found.append(t)

    if novel is not None:
        add(_builds(novel, pool, vlim, cap=4))
        for g in goals:
            add(_builds_using_novel(g, novel, pool, vlim, cap=4))
    for g in goals:
        add(_builds(g, pool, vlim, cap=4))
    operands = []
    for _op, a, b, _res in found:
        if a not in entry_vals:
            operands.append(a)
        if b not in entry_vals:
            operands.append(b)
    for value in _distinct(operands):
        if value == novel or value in entry_vals:
            continue
        add(_builds(value, pool, vlim, cap=3))
        if len(found) >= cap:
            break
    return found[:cap]


def _templates_cached(
    pool: Sequence[int],
    goals: Sequence[int],
    entry_vals: Set[int],
    novel: Optional[int],
    by_res: Dict[int, List[Template]],
    vlim: int,
    cap: int = 40,
    needed_goals: Optional[Sequence[int]] = None,
    novel_prev: Optional[int] = None,
) -> List[Template]:
    """Templates from the arithmetic index, plus ops that consume the one new value."""
    found: List[Template] = []
    seen = set()

    def add(items: Sequence[Template]) -> None:
        for t in items:
            if t not in seen:
                seen.add(t)
                found.append(t)

    def take(target: Optional[int], limit: int) -> List[Template]:
        if target is None:
            return []
        builds = list(by_res.get(target, []))
        if (target == novel or target == novel_prev) and builds:
            entry_first = [t for t in builds if t[1] in entry_vals and t[2] in entry_vals]
            rest = [t for t in builds if not (t[1] in entry_vals and t[2] in entry_vals)]
            builds = entry_first + rest
        return builds[:limit]

    if needed_goals is not None:
        ordered_goals = _distinct(list(needed_goals) + list(goals))
    else:
        ordered_goals = list(goals)

    if novel_prev is not None and novel is not None:
        entry_only_prev = [
            t for t in by_res.get(novel_prev, []) if t[1] in entry_vals and t[2] in entry_vals
        ]
        add(entry_only_prev[:2] if entry_only_prev else take(novel_prev, 2))
        entry_pool_list = [c for c in pool if c in entry_vals]
        add(_builds_using_novel(novel, novel_prev, entry_pool_list, vlim, cap=2, entry_vals=entry_vals))
        for g in ordered_goals:
            add(_builds_using_novel(g, novel, pool, vlim, cap=4, entry_vals=entry_vals))
    elif novel is not None:
        add(take(novel, 4))
        for g in ordered_goals:
            add(_builds_using_novel(g, novel, pool, vlim, cap=4, entry_vals=entry_vals))
    for g in ordered_goals:
        add(take(g, 4))
    operands = []
    for _op, a, b, _res in list(found):
        if a not in entry_vals:
            operands.append(a)
        if b not in entry_vals:
            operands.append(b)
    for value in _distinct(operands):
        if value == novel or value == novel_prev or value in entry_vals:
            continue
        add(take(value, 3))
        if len(found) >= cap:
            break
    return found[:cap]


def _search_states(
    entry: Sequence[Optional[int]],
    required: Dict[int, int],
    needed_targets: Set[int],
    writable: Sequence[int],
    templates: Sequence[Template],
    max_len: int,
    node_cap: int,
    deadline: float,
    novel: Optional[int] = None,
    novel_prev: Optional[int] = None,
) -> Tuple[Optional[List[List]], int, bool, int]:
    """BFS over the registers this window may change.

    Returns (program, states expanded, hit a limit, duplicate states rejected).

    A scratch register that the suffix does not read is not a distinct destination:
    the novel is written to one canonical scratch. A value the suffix reads is
    written only to that physical register. Longer paths to the same registers,
    coverage, and novel status are dropped because a shorter path dominates them.
    That dominance is safe; hitting the node cap is not an exhaustive proof.
    """
    nreg = len(entry)
    writable_set = {r for r in writable if 0 <= r < nreg}
    required_regs = {r for r in required if 0 <= r < nreg}
    scratch = sorted(writable_set - required_regs)
    relevant = tuple(sorted(writable_set | required_regs))
    init = tuple(entry)
    init_cov = frozenset(v for v in entry if v in needed_targets)

    def pack(state: Sequence[Optional[int]], cov: frozenset, novel_mask: int) -> tuple:
        return (
            tuple((r, state[r]) for r in relevant),
            cov,
            novel if (novel_mask & 1) else None,
            novel_prev if (novel_mask & 2) else None,
            novel_mask,
        )

    if _satisfied(init, init_cov, required, needed_targets) and max_len >= 0:
        return [], 1, False, 0

    queue: deque = deque([(init, init_cov, (), 0)])
    best: Dict[tuple, int] = {pack(init, init_cov, 0): 0}
    expanded = 0
    dup_rejected = 0
    while queue:
        if time.perf_counter() >= deadline or expanded >= node_cap:
            return None, expanded, True, dup_rejected
        state, cov, prog, novel_mask = queue.popleft()
        expanded += 1
        if _satisfied(state, cov, required, needed_targets) and len(prog) <= max_len:
            return [list(inst) for inst in prog], expanded, False, dup_rejected
        remain = max_len - len(prog)
        # Lower bound only: one instruction can fill at most one missing live-out
        # register. This does not prove a window has no shorter form when a cap hits.
        missing_regs = sum(1 for r, val in required.items() if state[r] != val)
        if remain < missing_regs:
            continue
        if len(prog) >= max_len:
            continue
        locs: Dict[int, int] = {}
        for i, v in enumerate(state):
            if v is not None and v not in locs:
                locs[v] = i
        for op, va, vb, res in templates:
            if novel is not None and res == novel and (novel_mask & 1):
                continue
            if novel_prev is not None and res == novel_prev and (novel_mask & 2):
                continue
            ra = locs.get(va)
            rb = locs.get(vb)
            if ra is None or rb is None:
                continue
            forced = [
                r for r, val in required.items()
                if val == res and r in writable_set and state[r] != res
            ]
            if forced:
                dests = forced
            else:
                # Scratch registers with the same contents are equivalent.
                # A register the suffix reads is never in `scratch`.
                dests = []
                seen_contents = set()
                for d in scratch:
                    marker = state[d]
                    if marker in seen_contents:
                        continue
                    seen_contents.add(marker)
                    if marker != res:
                        dests.append(d)
            for d in dests:
                nxt = state
                if state[d] != res:
                    nxt_list = list(state)
                    nxt_list[d] = res
                    nxt = tuple(nxt_list)
                ncov = cov
                if res in needed_targets and res not in cov:
                    ncov = frozenset(set(cov) | {res})
                new_mask = novel_mask
                if novel is not None and res == novel:
                    new_mask |= 1
                if novel_prev is not None and res == novel_prev:
                    new_mask |= 2
                key = pack(nxt, ncov, new_mask)
                nlen = len(prog) + 1
                if best.get(key, max_len + 1) <= nlen:
                    dup_rejected += 1
                    continue
                best[key] = nlen
                queue.append((nxt, ncov, prog + ((op, ra, rb, d),), new_mask))
    return None, expanded, False, dup_rejected


def _build_suffix_bijection(
    state: Sequence[Optional[int]],
    required: Dict[int, int],
    nreg: int,
) -> Optional[List[int]]:
    """Build a bijection perm[orig_reg] = new_reg so state[perm[r]] == required[r]."""
    perm: List[Optional[int]] = [None] * nreg
    used_dst: Set[int] = set()
    # First pass: keep fixed points where state[r] already holds required[r].
    for r in sorted(required):
        val = required[r]
        if 0 <= r < nreg and state[r] == val and r not in used_dst:
            perm[r] = r
            used_dst.add(r)
    # Second pass: assign remaining live-out registers to matching registers in state.
    for r in sorted(required):
        if perm[r] is not None:
            continue
        val = required[r]
        found_dst = None
        for dst in range(nreg):
            if dst not in used_dst and state[dst] == val:
                found_dst = dst
                break
        if found_dst is None:
            return None
        perm[r] = found_dst
        used_dst.add(found_dst)
    # Third pass: map remaining registers in ascending order to unused destinations.
    free_dsts = [dst for dst in range(nreg) if dst not in used_dst]
    it = iter(free_dsts)
    for r in range(nreg):
        if perm[r] is None:
            perm[r] = next(it)
    return [int(p) for p in perm]  # type: ignore[arg-type]


def _rename_suffix(suffix: Sequence[Sequence], perm: Sequence[int]) -> List[List]:
    return [[op, perm[a], perm[b], perm[d]] for op, a, b, d in suffix]


def _search_states_relaxed_boundary(
    entry: Sequence[Optional[int]],
    required: Dict[int, int],
    needed_targets: Set[int],
    templates: Sequence[Template],
    max_len: int,
    node_cap: int,
    deadline: float,
    novel: Optional[int] = None,
) -> Tuple[Optional[Tuple[List[List], List[int]]], int, bool, int]:
    """BFS allowing arbitrary physical register permutation at the suffix boundary."""
    nreg = len(entry)
    req_multiset = Counter(required.values())
    template_operands = {va for _, va, _, _ in templates} | {vb for _, _, vb, _ in templates}
    rel_vals = set(req_multiset.keys()) | template_operands | ({novel} if novel is not None else set())

    init = tuple(entry)
    init_cov = frozenset(v for v in entry if v in needed_targets)

    def _satisfied_relaxed(state_counts: Counter, cov: frozenset) -> bool:
        if not (needed_targets <= set(cov)):
            return False
        return all(state_counts.get(v, 0) >= cnt for v, cnt in req_multiset.items())

    def pack(state: Sequence[Optional[int]], cov: frozenset, novel_built: bool) -> tuple:
        rel_counts = Counter(v for v in state if v is not None and v in rel_vals)
        return (
            tuple(sorted(rel_counts.items())),
            cov,
            novel if novel_built else None,
            novel_built,
        )

    init_counts = Counter(v for v in init if v is not None)
    if _satisfied_relaxed(init_counts, init_cov) and max_len >= 0:
        perm = _build_suffix_bijection(init, required, nreg)
        if perm is not None:
            return ([], perm), 1, False, 0

    queue: deque = deque([(init, init_cov, (), False)])
    best: Dict[tuple, int] = {pack(init, init_cov, False): 0}
    expanded = 0
    dup_rejected = 0
    while queue:
        if time.perf_counter() >= deadline or expanded >= node_cap:
            return None, expanded, True, dup_rejected
        state, cov, prog, novel_built = queue.popleft()
        expanded += 1
        state_counts = Counter(v for v in state if v is not None)
        if _satisfied_relaxed(state_counts, cov) and len(prog) <= max_len:
            perm = _build_suffix_bijection(state, required, nreg)
            if perm is not None:
                return ([list(inst) for inst in prog], perm), expanded, False, dup_rejected
        remain = max_len - len(prog)
        missing_vals = sum(max(0, cnt - state_counts.get(v, 0)) for v, cnt in req_multiset.items())
        missing_tgts = len(needed_targets - cov)
        if remain < max(missing_vals, missing_tgts):
            continue
        if len(prog) >= max_len:
            continue

        locs: Dict[int, int] = {}
        for i, v in enumerate(state):
            if v is not None and v not in locs:
                locs[v] = i

        for op, va, vb, res in templates:
            if novel is not None and res == novel and novel_built:
                continue
            ra = locs.get(va)
            rb = locs.get(vb)
            if ra is None or rb is None:
                continue

            # Dominant destination: undefined slot or register holding neither a needed live-out nor template operand.
            free_d: Optional[int] = None
            for d in range(nreg):
                sd = state[d]
                if sd is None:
                    free_d = d
                    break
                if sd != res and sd not in req_multiset and sd not in template_operands:
                    free_d = d
                    break
            if free_d is not None:
                dests = [free_d]
            else:
                surplus_dests: List[int] = []
                other_dests: List[int] = []
                seen_contents: Set[Optional[int]] = set()
                for d in range(nreg):
                    marker = state[d]
                    if marker in seen_contents or marker == res:
                        continue
                    seen_contents.add(marker)
                    if state_counts.get(marker, 0) > req_multiset.get(marker, 0):
                        surplus_dests.append(d)
                    else:
                        other_dests.append(d)
                dests = surplus_dests + other_dests

            for d in dests:
                nxt = state
                if state[d] != res:
                    nxt_list = list(state)
                    nxt_list[d] = res
                    nxt = tuple(nxt_list)
                ncov = cov
                if res in needed_targets and res not in cov:
                    ncov = frozenset(set(cov) | {res})
                built = novel_built or (novel is not None and res == novel)
                key = pack(nxt, ncov, built)
                nlen = len(prog) + 1
                if best.get(key, max_len + 1) <= nlen:
                    dup_rejected += 1
                    continue
                best[key] = nlen
                queue.append((nxt, ncov, prog + ((op, ra, rb, d),), built))
    return None, expanded, False, dup_rejected


def _satisfied(
    state: Sequence[Optional[int]],
    cov: frozenset,
    required: Dict[int, int],
    needed_targets: Set[int],
) -> bool:
    for r, val in required.items():
        if r >= len(state) or state[r] != val:
            return False
    return needed_targets <= set(cov)


def search_window(
    entry: Sequence[Optional[int]],
    required: Dict[int, int],
    covered: Set[int],
    produced: Sequence[int],
    writable: Set[int],
    vlim: int,
    max_len: int,
    *,
    allow_novel: bool = True,
    novel_cap: int = 8,
    node_cap: int = 2500,
    template_cap: int = 40,
    novel_mode: str = "backward",
    f1_b1_cap: int = 64,
    boundary: str = "fixed",
    deadline: float,
) -> Tuple[Optional[List[List]], dict]:
    entry_vals = _distinct(entry)
    entry_set = set(entry_vals)
    known = entry_set | set(produced) | set(required.values()) | set(covered)
    goals = sorted(set(covered) | set(required.values()))
    needed_goals = sorted(
        {val for r, val in required.items() if entry[r] != val} | (set(covered) - entry_set)
    )
    pool = _operand_pool(entry_vals, list(produced), goals)
    by_res = _arith_index(pool, vlim)
    novels: List[Tuple[Optional[int], Optional[int]]] = [(None, None)]
    novel_truncated = 0
    f1_cnt = 0
    b1_cnt = 0
    c_cnt = 0
    f2_new_cnt = 0
    if allow_novel:
        if novel_mode == "f2_b1" and needed_goals:
            entry_pool = [v for v in pool if v in entry_set]
            chains, f1_cnt, b1_cnt, c_cnt, f2_new_cnt = _exact_f2_b1_chains(
                needed_goals, entry_pool, known, vlim, cap=f1_b1_cap
            )
            novel_truncated = max(0, (c_cnt + f2_new_cnt) - len(chains))
            for z1, z2 in chains:
                if z1 is not None and max_len < 3:
                    continue
                novels.append((z1, z2))
        elif novel_mode == "f1_b1" and needed_goals:
            entry_pool = [v for v in pool if v in entry_set]
            c_novels, f1_cnt, b1_cnt, c_cnt = _exact_f1_b1_novels(
                needed_goals, entry_pool, known, vlim, cap=f1_b1_cap
            )
            novel_truncated = max(0, c_cnt - len(c_novels))
            novels.extend((None, z) for z in c_novels)
        elif novel_mode == "backward" and goals:
            ranked = _backward_novels(
                goals, pool, known, vlim, 10**6, by_res=by_res, entry_vals=entry_set
            )
            novel_truncated = max(0, len(ranked) - novel_cap)
            novels.extend((None, z) for z in ranked[:novel_cap])
    best_prog: Optional[List[List]] = None
    best_perm: Optional[List[int]] = None
    expanded = 0
    generated = 0
    dup_rejected = 0
    limited = False
    time_limited = False
    node_limited = False
    for novel_prev, novel in novels:
        if time.perf_counter() >= deadline:
            limited = True
            time_limited = True
            break
        templates = _templates_cached(
            pool,
            goals,
            entry_set,
            novel,
            by_res,
            vlim,
            template_cap,
            needed_goals=needed_goals,
            novel_prev=novel_prev,
        )
        generated += len(templates)
        if boundary == "relaxed":
            res_relaxed, n_exp, hit, dups = _search_states_relaxed_boundary(
                entry,
                required,
                set(covered),
                templates,
                max_len,
                node_cap,
                deadline,
                novel=novel,
            )
            if res_relaxed is not None:
                prog, perm = res_relaxed
            else:
                prog, perm = None, None
        else:
            prog, n_exp, hit, dups = _search_states(
                entry,
                required,
                set(covered),
                sorted(writable),
                templates,
                max_len,
                node_cap,
                deadline,
                novel=novel,
                novel_prev=novel_prev,
            )
            perm = None
        expanded += n_exp
        dup_rejected += dups
        if hit:
            limited = True
            if time.perf_counter() >= deadline:
                time_limited = True
            else:
                node_limited = True
        if prog is not None and (best_prog is None or len(prog) < len(best_prog)):
            best_prog = prog
            best_perm = perm
            if len(best_prog) == 0:
                break
    return best_prog, {
        "templates": generated,
        "states": expanded,
        "novels": max(0, len(novels) - 1),
        "novels_truncated": novel_truncated,
        "f1_count": f1_cnt,
        "b1_count": b1_cnt,
        "c_count": c_cnt,
        "f2_b1_new_count": f2_new_cnt,
        "dup_rejected": dup_rejected,
        "limited": limited,
        "time_limited": time_limited,
        "node_limited": node_limited,
        "suffix_perm": best_perm,
    }


def _prepare_window(
    starts: Sequence[int],
    targets: Sequence[int],
    program: Sequence[Sequence],
    nreg: int,
    i: int,
    j: int,
) -> Optional[dict]:
    before, produced, final = replay_states(starts, program, nreg)
    if len(before) < j:
        return None
    entry = before[i]
    exit_state = before[j] if j < len(program) else final
    live = live_out_registers(program, j, nreg)
    required = {r: exit_state[r] for r in live if exit_state[r] is not None}
    covered = targets_covered_in_window(produced, targets, starts, i, j)
    written = {program[k][3] for k in range(i, j)}
    frozen = {r for r, val in required.items() if entry[r] == val}
    writable = set(written) - frozen
    for r, val in required.items():
        if entry[r] != val:
            writable.add(r)
    writable -= frozen
    return {
        "entry": entry,
        "required": required,
        "covered": covered,
        "produced": produced[i:j],
        "writable": writable,
    }


def _window_starts(n: int, span: int, max_windows: int) -> List[int]:
    last = n - span
    if last < 0:
        return []
    count = last + 1
    if max_windows <= 0 or count <= max_windows:
        return list(range(count))
    if max_windows == 1:
        return [0]
    step = last / (max_windows - 1)
    return sorted({int(round(k * step)) for k in range(max_windows)})


def optimize_windows(
    starts: Sequence[int],
    targets: Sequence[int],
    vlim: int,
    nreg: int,
    program: Sequence[Sequence],
    *,
    spans: Sequence[int] = (3, 4, 5, 6),
    allow_novel: bool = True,
    novel_cap: int = 8,
    node_cap: int = 2500,
    novel_mode: str = "backward",
    f1_b1_cap: int = 64,
    boundary: str = "fixed",
    per_window_sec: float = 0.03,
    overall_sec: float = 30.0,
    max_windows_per_span: int = 20,
) -> dict:
    """Production entry: first verified strictly shorter splice, plus search stats."""
    t0 = time.perf_counter()
    deadline = t0 + overall_sec
    stats = {
        "windows_attempted": 0,
        "windows_skipped": 0,
        "candidates_generated": 0,
        "states_expanded": 0,
        "windows_limited": 0,
        "overall_budget_hit": False,
        "windows_not_sampled": 0,
        "verified_improvements": 0,
        "gains": [],
    }
    n = len(program)
    prog = [list(x) for x in program]
    for span in spans:
        if span < 1 or span > n:
            continue
        starts_i = _window_starts(n, span, max_windows_per_span)
        stats["windows_not_sampled"] += max(0, (n - span + 1) - len(starts_i))
        for i in starts_i:
            if time.perf_counter() >= deadline:
                stats["overall_budget_hit"] = True
                stats["wall_sec"] = time.perf_counter() - t0
                return stats
            j = i + span
            info = _prepare_window(starts, targets, prog, nreg, i, j)
            if info is None or not info["writable"] and (info["covered"] or info["required"]):
                stats["windows_skipped"] += 1
                continue
            # Nothing the suffix reads and no new target: still try, deletion may be legal.
            stats["windows_attempted"] += 1
            window_deadline = min(deadline, time.perf_counter() + per_window_sec)
            repl, local = search_window(
                info["entry"],
                info["required"],
                info["covered"],
                info["produced"],
                info["writable"],
                vlim,
                max_len=span - 1,
                allow_novel=allow_novel,
                novel_cap=novel_cap,
                node_cap=node_cap,
                novel_mode=novel_mode,
                f1_b1_cap=f1_b1_cap,
                boundary=boundary,
                deadline=window_deadline,
            )
            stats["candidates_generated"] += local["templates"]
            stats["states_expanded"] += local["states"]
            if local["limited"]:
                stats["windows_limited"] += 1
            if repl is None or len(repl) >= span:
                continue
            if boundary == "relaxed" and local.get("suffix_perm") is not None:
                tail = _rename_suffix(prog[j:], local["suffix_perm"])
            else:
                tail = prog[j:]
            cand = prog[:i] + repl + tail
            ok, _, length = verify_program(list(starts), list(targets), vlim, cand, nreg)
            if not ok or length >= len(prog):
                continue
            stats["verified_improvements"] = 1
            stats["gains"].append(
                {
                    "window": [i, j],
                    "before_len": len(prog),
                    "after_len": length,
                    "before_program": prog,
                    "after_program": cand,
                }
            )
            stats["wall_sec"] = time.perf_counter() - t0
            return stats
    stats["wall_sec"] = time.perf_counter() - t0
    return stats


def try_one_window(
    starts: Sequence[int],
    targets: Sequence[int],
    vlim: int,
    nreg: int,
    program: Sequence[Sequence],
    i: int,
    j: int,
    *,
    allow_novel: bool = True,
    novel_cap: int = 4,
    node_cap: int = 800,
    novel_mode: str = "backward",
    f1_b1_cap: int = 64,
    boundary: str = "fixed",
    per_window_sec: float = 0.05,
) -> dict:
    """Search one window. The time limit covers candidate generation and the BFS."""
    t0 = time.perf_counter()
    info = _prepare_window(starts, targets, program, nreg, i, j)
    if info is None:
        return {"skipped": True, "wall_sec": time.perf_counter() - t0}
    repl, local = search_window(
        info["entry"],
        info["required"],
        info["covered"],
        info["produced"],
        info["writable"],
        vlim,
        max_len=(j - i) - 1,
        allow_novel=allow_novel,
        novel_cap=novel_cap,
        node_cap=node_cap,
        novel_mode=novel_mode,
        f1_b1_cap=f1_b1_cap,
        boundary=boundary,
        deadline=t0 + per_window_sec,
    )
    out = dict(local)
    out["wall_sec"] = time.perf_counter() - t0
    out["skipped"] = False
    out["improved"] = False
    if repl is not None and len(repl) < (j - i):
        if boundary == "relaxed" and local.get("suffix_perm") is not None:
            tail = _rename_suffix(program[j:], local["suffix_perm"])
        else:
            tail = [list(x) for x in program[j:]]
        cand = [list(x) for x in program[:i]] + repl + tail
        ok, _, length = verify_program(list(starts), list(targets), vlim, cand, nreg)
        if ok and length < len(program):
            out["improved"] = True
            out["after_program"] = cand
            out["after_len"] = length
    return out


def _legacy_novel_count(pool, goals, known, vlim, cap, deadline) -> tuple:
    """Previous novel generator: a full operand scan per candidate value."""
    hits = {}
    calls = 0
    limited = False
    for g in goals:
        for c in pool:
            if time.perf_counter() >= deadline:
                limited = True
                return sorted(hits, key=lambda w: (-hits[w], w))[:cap], calls, limited
            for w in _backward_ws(g, c, vlim):
                if w in known or w < 1 or w > vlim or w == c or w in hits:
                    continue
                calls += 1
                if _builds(w, pool, vlim, cap=1):
                    hits[w] = hits.get(w, 0) + 1
    return sorted(hits, key=lambda w: (-hits[w], w))[:cap], calls, limited


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse
    import json
    import resource
    from collections import Counter, deque
    from pathlib import Path

    from src.manager import SolutionManager

    parser = argparse.ArgumentParser(description="Bounded one-intermediate window search experiment.")
    parser.add_argument("--novel-mode", choices=("f1_b1", "f2_b1", "backward"), default="f1_b1")
    parser.add_argument("--boundary", choices=("fixed", "relaxed"), default="fixed")
    parser.add_argument("--f1-b1-cap", type=int, default=64)
    parser.add_argument("--novel-cap", type=int, default=4)
    parser.add_argument("--node-cap", type=int, default=800)
    parser.add_argument("--per-window-sec", type=float, default=0.50)
    parser.add_argument("--out", type=str, default="reports/window_f1_b1.json")
    args = parser.parse_args(argv)

    eight = [
        "scored_0010", "scored_0408", "scored_0158", "scored_0544",
        "scored_0552", "scored_0013", "scored_0214", "scored_0632",
    ]
    mgr = SolutionManager()
    rows = []
    for pid in mgr.puzzle_order:
        if pid in set(eight):
            continue
        best = mgr.get_best(pid)
        if best:
            rows.append((best["length"], pid))
    rows.sort()
    strat = [rows[int(round(i * (len(rows) - 1) / 7))][1] for i in range(8)]
    groups = [("diagnostic", eight), ("stratified", strat)]

    def cpu() -> float:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return ru.ru_utime + ru.ru_stime

    manifest = []
    for group, ids in groups:
        for pid in ids:
            nlen = len(mgr.get_best(pid)["program"])
            for span in (3, 4, 5, 6):
                if nlen < span:
                    continue
                last = nlen - span
                for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                    i = int(round(frac * last))
                    manifest.append({"group": group, "id": pid, "i": i, "j": i + span, "span": span})

    t0 = time.perf_counter()
    cpu0 = cpu()
    compare = []
    if args.novel_mode == "backward":
        for pid in eight:
            prog = mgr.get_best(pid)["program"]
            s, tgt, vl, nr = mgr.puzzles[pid]
            info = _prepare_window(s, tgt, prog, nr, 0, 3)
            if info is None:
                continue
            entry_vals = _distinct(info["entry"])
            known = set(entry_vals) | set(info["produced"]) | set(info["required"].values()) | set(info["covered"])
            goals = sorted(set(info["covered"]) | set(info["required"].values()))
            pool = _operand_pool(entry_vals, list(info["produced"]), goals)
            c0 = time.perf_counter()
            _legacy_novel_count(pool, goals, known, vl, args.novel_cap, c0 + 1.0)
            legacy_sec = time.perf_counter() - c0
            fast = try_one_window(
                s, tgt, vl, nr, prog, 0, 3,
                novel_cap=args.novel_cap, node_cap=args.node_cap,
                novel_mode=args.novel_mode, f1_b1_cap=args.f1_b1_cap,
                per_window_sec=args.per_window_sec,
            )
            compare.append({
                "id": pid,
                "legacy_novel_sec": round(legacy_sec, 4),
                "fast_wall_sec": round(fast.get("wall_sec", 0), 4),
                "fast_states": fast.get("states"),
                "fast_limited": fast.get("limited"),
                "fast_templates": fast.get("templates"),
                "dup_rejected": fast.get("dup_rejected"),
                "novels_truncated": fast.get("novels_truncated"),
            })
            print("compare", compare[-1], flush=True)

    queues = {"34": deque(), "56": deque()}
    for item in manifest:
        queues["34" if item["span"] <= 4 else "56"].append(item)
    order = [pid for _g, ids in groups for pid in ids]
    buckets = {pid: deque() for pid in order}
    for item in queues["34"]:
        buckets[item["id"]].append(item)
    totals = {
        name: {
            "attempted": 0,
            "limited": 0,
            "time_limited": 0,
            "node_limited": 0,
            "states": 0,
            "templates": 0,
            "dup": 0,
            "f1_total": 0,
            "b1_total": 0,
            "c_total": 0,
            "c_max": 0,
            "c_over_cap": 0,
            "f2_b1_new_total": 0,
            "novels_tried": 0,
            "truncated": 0,
            "improved": 0,
        }
        for name in ("diagnostic", "stratified")
    }
    gains = []
    phase = "34"
    if args.boundary == "relaxed":
        source_label = "window_one_relaxed"
    elif args.novel_mode == "f2_b1":
        source_label = "window_one_f2_b1"
    elif args.novel_mode == "f1_b1":
        source_label = "window_one_f1_b1"
    else:
        source_label = "window_one_fast"

    def run_item(item: dict) -> None:
        best = mgr.get_best(item["id"])
        s, tgt, vl, nr = mgr.puzzles[item["id"]]
        result = try_one_window(
            s, tgt, vl, nr, best["program"], item["i"], item["j"],
            novel_cap=args.novel_cap,
            node_cap=args.node_cap,
            novel_mode=args.novel_mode,
            f1_b1_cap=args.f1_b1_cap,
            boundary=args.boundary,
            per_window_sec=args.per_window_sec,
        )
        bucket = totals[item["group"]]
        if result.get("skipped"):
            return
        bucket["attempted"] += 1
        bucket["limited"] += int(bool(result.get("limited")))
        bucket["time_limited"] += int(bool(result.get("time_limited")))
        bucket["node_limited"] += int(bool(result.get("node_limited")))
        bucket["states"] += result.get("states") or 0
        bucket["templates"] += result.get("templates") or 0
        bucket["dup"] += result.get("dup_rejected") or 0
        bucket["f1_total"] += result.get("f1_count") or 0
        bucket["b1_total"] += result.get("b1_count") or 0
        c_cnt = result.get("c_count") or 0
        bucket["c_total"] += c_cnt
        if c_cnt > bucket["c_max"]:
            bucket["c_max"] = c_cnt
        if c_cnt > args.f1_b1_cap:
            bucket["c_over_cap"] += 1
        bucket["f2_b1_new_total"] += result.get("f2_b1_new_count") or 0
        bucket["novels_tried"] += result.get("novels") or 0
        bucket["truncated"] += result.get("novels_truncated") or 0
        if result.get("improved"):
            bucket["improved"] += 1
            ok, msg, old, new = mgr.submit_candidate(
                item["id"], result["after_program"], source=source_label
            )
            gains.append({
                "id": item["id"],
                "window": [item["i"], item["j"]],
                "accepted": ok,
                "msg": msg,
                "old": old,
                "new": new,
                "before_program": [list(x) for x in best["program"]],
                "after_program": result["after_program"],
            })
            print("GAIN", item["id"], old, new, ok, flush=True)

    while True:
        used = cpu() - cpu0
        if used >= 600 or time.perf_counter() - t0 >= 700:
            break
        if phase == "34" and used >= 480:
            phase = "56"
            for item in queues["56"]:
                buckets[item["id"]].append(item)
            queues["56"].clear()
        progressed = False
        for pid in order:
            if cpu() - cpu0 >= 600 or time.perf_counter() - t0 >= 700:
                break
            if not buckets[pid]:
                continue
            run_item(buckets[pid].popleft())
            progressed = True
        if not progressed:
            if phase == "34" and queues["56"]:
                phase = "56"
                for item in queues["56"]:
                    buckets[item["id"]].append(item)
                queues["56"].clear()
                continue
            break
    report = {
        "novel_mode": args.novel_mode,
        "boundary": args.boundary,
        "f1_b1_cap": args.f1_b1_cap,
        "novel_cap": args.novel_cap,
        "node_cap": args.node_cap,
        "per_window_sec": args.per_window_sec,
        "cpu_budget_sec": 600,
        "cpu_sec": cpu() - cpu0,
        "wall_sec": time.perf_counter() - t0,
        "compare": compare,
        "totals": totals,
        "gains": [{k: g[k] for k in g if k not in ("before_program", "after_program")} for g in gains],
        "instructions_saved": sum(
            (g["old"] - g["new"]) for g in gains if g.get("accepted") and g.get("old") and g.get("new")
        ),
        "manifest_windows": len(manifest),
        "stratified_ids": strat,
        "note": "A capped window is not proof that no shorter replacement exists.",
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({**report, "gain_programs": gains}, indent=2))
    print(json.dumps({k: report[k] for k in ("novel_mode", "boundary", "f1_b1_cap", "node_cap", "per_window_sec", "cpu_sec", "wall_sec", "totals", "instructions_saved", "manifest_windows")}, indent=2))


if __name__ == "__main__":
    main()
