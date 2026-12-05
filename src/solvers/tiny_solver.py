"""Solver 5: Exact IDA* & Bounded Multi-Target Beam Search for small puzzles."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.solvers.common import dead_code_cleanup
from src.verify import verify_program


def _is_one_op_away(vals: Tuple[int, ...], vals_set: Set[int], missing: Tuple[int, ...]) -> bool:
    for t in missing:
        for i, a in enumerate(vals):
            # t = a + b -> b = t - a
            if t > a and (t - a) in vals_set:
                return True
            # t = a - b -> b = a - t
            if a > t and (a - t) in vals_set:
                return True
            # t = a * b
            if t % a == 0 and (t // a) in vals_set:
                return True
            # t = a / b
            if a >= t and a % t == 0 and (a // t) in vals_set:
                return True
    return False


def _ida_star(
    starts: List[int],
    targets: List[int],
    value_limit: int,
    n_registers: int,
    max_depth: int = 16,
    node_budget_per_iter: int = 120000,
) -> Optional[List[List]]:
    target_set = set(targets)
    uncovered = sorted(target_set - set(starts))
    if not uncovered:
        return []
    if len(starts) + max_depth > n_registers:
        max_depth = max(0, n_registers - len(starts))

    t_idx = {t: idx for idx, t in enumerate(uncovered)}
    full_mask = (1 << len(uncovered)) - 1

    # Lower bound: at least len(uncovered) ops, +1 if none is 1-op away initially
    init_vals = tuple(starts)
    init_set = set(init_vals)
    lb = len(uncovered) + (0 if _is_one_op_away(init_vals, init_set, tuple(uncovered)) else 1)

    for bound in range(lb, max_depth + 1):
        nodes_visited = 0
        aborted = False
        best_g: Dict[Tuple[frozenset, int], int] = {}
        path: List[List] = []

        def dfs(vals: List[int], vals_set: Set[int], mask: int, g: int) -> bool:
            nonlocal nodes_visited, aborted
            if mask == full_mask:
                return True
            nodes_visited += 1
            if nodes_visited > node_budget_per_iter:
                aborted = True
                return False

            missing = tuple(t for idx, t in enumerate(uncovered) if not ((mask >> idx) & 1))
            rem = len(missing)
            h = rem if _is_one_op_away(tuple(vals), vals_set, missing) else rem + 1
            if g + h > bound:
                return False

            state_key = (frozenset(vals), mask)
            prev_g = best_g.get(state_key)
            if prev_g is not None and prev_g <= g:
                return False
            best_g[state_key] = g

            dest = len(starts) + g
            if dest >= n_registers:
                return False

            # Generate distinct next values prioritized by hitting targets or small/useful values
            cands: Dict[int, Tuple[str, int, int]] = {}
            n = len(vals)
            for i in range(n):
                vi = vals[i]
                for j in range(i, n):
                    vj = vals[j]
                    # +
                    s_val = vi + vj
                    if s_val <= value_limit and s_val not in vals_set and s_val not in cands:
                        cands[s_val] = ("+", i, j)
                    # *
                    p_val = vi * vj
                    if p_val <= value_limit and p_val not in vals_set and p_val not in cands:
                        cands[p_val] = ("*", i, j)
                    # -
                    if vi > vj:
                        d_val = vi - vj
                        if d_val not in vals_set and d_val not in cands:
                            cands[d_val] = ("-", i, j)
                    elif vj > vi:
                        d_val = vj - vi
                        if d_val not in vals_set and d_val not in cands:
                            cands[d_val] = ("-", j, i)
                    # /
                    if vi % vj == 0:
                        q_val = vi // vj
                        if q_val not in vals_set and q_val not in cands:
                            cands[q_val] = ("/", i, j)
                    elif vj % vi == 0:
                        q_val = vj // vi
                        if q_val not in vals_set and q_val not in cands:
                            cands[q_val] = ("/", j, i)

            # Order candidates: target hits first, then closeness to missing targets
            missing_set = set(missing)
            ordered = sorted(
                cands.items(),
                key=lambda kv: (
                    0 if kv[0] in missing_set else 1,
                    0 if kv[0] == 1 else 1,
                    min(abs(kv[0] - m) for m in missing),
                ),
            )

            for new_val, (op, ri, rj) in ordered:
                new_mask = mask
                if new_val in t_idx:
                    new_mask |= 1 << t_idx[new_val]
                vals.append(new_val)
                vals_set.add(new_val)
                path.append([op, ri, rj, dest])
                if dfs(vals, vals_set, new_mask, g + 1):
                    return True
                path.pop()
                vals_set.remove(new_val)
                vals.pop()
                if aborted:
                    return False
            return False

        if dfs(list(starts), set(starts), 0, 0):
            return list(path)
        if aborted:
            break

    return None


def _beam_small(
    starts: List[int],
    targets: List[int],
    value_limit: int,
    n_registers: int,
    beam_width: int = 96,
    max_steps: int = 44,
) -> Optional[List[List]]:
    """Bounded multi-target beam search for small-to-medium value puzzles."""
    uncovered = sorted(set(targets) - set(starts))
    if not uncovered:
        return []
    t_idx = {t: idx for idx, t in enumerate(uncovered)}
    full_mask = (1 << len(uncovered)) - 1
    max_steps = min(max_steps, n_registers - len(starts))
    if max_steps <= 0:
        return None

    def score_state(vals_set: Set[int], mask: int) -> Tuple[int, int]:
        cov = mask.bit_count()
        if mask == full_mask:
            return (cov, 0)
        rem_dist = 0
        for idx, t in enumerate(uncovered):
            if (mask >> idx) & 1:
                continue
            best_d = t
            for v in vals_set:
                d = abs(t - v)
                if d < best_d:
                    best_d = d
                if v > 1 and t % v == 0 and (t // v) < best_d:
                    best_d = t // v
            rem_dist += best_d.bit_length()
        return (cov, -rem_dist)

    # State: (score, vals_tuple, mask, ops_tuple)
    beam: List[Tuple[Tuple[int, float], Tuple[int, ...], int, Tuple]] = [
        (score_state(set(starts), 0), tuple(starts), 0, ())
    ]
    seen: Set[Tuple[frozenset, int]] = {(frozenset(starts), 0)}

    for step in range(max_steps):
        dest = len(starts) + step
        next_beam: List[Tuple[Tuple[int, float], Tuple[int, ...], int, Tuple]] = []
        for _, vals, mask, ops in beam:
            vals_set = set(vals)
            missing = [t for idx, t in enumerate(uncovered) if not ((mask >> idx) & 1)]
            missing_set = set(missing)

            cands: Dict[int, Tuple[str, int, int]] = {}
            n = len(vals)
            for i in range(n):
                vi = vals[i]
                for j in range(i, n):
                    vj = vals[j]
                    s_val = vi + vj
                    if s_val <= value_limit and s_val not in vals_set and s_val not in cands:
                        cands[s_val] = ("+", i, j)
                    p_val = vi * vj
                    if p_val <= value_limit and p_val not in vals_set and p_val not in cands:
                        cands[p_val] = ("*", i, j)
                    if vi > vj:
                        d_val = vi - vj
                        if d_val not in vals_set and d_val not in cands:
                            cands[d_val] = ("-", i, j)
                    elif vj > vi:
                        d_val = vj - vi
                        if d_val not in vals_set and d_val not in cands:
                            cands[d_val] = ("-", j, i)
                    if vi % vj == 0:
                        q_val = vi // vj
                        if q_val not in vals_set and q_val not in cands:
                            cands[q_val] = ("/", i, j)
                    elif vj % vi == 0:
                        q_val = vj // vi
                        if q_val not in vals_set and q_val not in cands:
                            cands[q_val] = ("/", j, i)

            # Keep top local moves to avoid blowing up branching
            local_scored = []
            for new_val, op_tup in cands.items():
                is_hit = 1 if new_val in missing_set else 0
                d_min = min(abs(new_val - m) for m in missing)
                local_scored.append((is_hit, -d_min.bit_length(), new_val, op_tup))
            local_scored.sort(reverse=True)

            for _, _, new_val, (op, ri, rj) in local_scored[:24]:
                new_mask = mask | ((1 << t_idx[new_val]) if new_val in t_idx else 0)
                new_vals = vals + (new_val,)
                new_ops = ops + ([op, ri, rj, dest],)
                if new_mask == full_mask:
                    prog = list(new_ops)
                    cleaned = dead_code_cleanup(starts, targets, value_limit, prog, n_registers)
                    ok, _, _ = verify_program(starts, targets, value_limit, cleaned, n_registers)
                    if ok:
                        return cleaned
                key = (frozenset(new_vals), new_mask)
                if key in seen:
                    continue
                seen.add(key)
                sc = score_state(vals_set | {new_val}, new_mask)
                next_beam.append((sc, new_vals, new_mask, new_ops))

        if not next_beam:
            break
        next_beam.sort(key=lambda x: x[0], reverse=True)
        beam = next_beam[:beam_width]

    return None


def solve_tiny(
    starting_values: Sequence[int],
    targets: Sequence[int],
    value_limit: int,
    n_registers: int = 48,
) -> Optional[List[List]]:
    """Exact IDA* / bounded beam search for tiny & small puzzles."""
    starts = list(starting_values)
    tgt_list = list(targets)
    uncovered = sorted(set(tgt_list) - set(starts))
    if not uncovered:
        return []

    max_t = max(uncovered)
    if max_t > 100000 and len(uncovered) > 10:
        return None

    best_prog: Optional[List[List]] = None

    if max_t <= 2048 and len(uncovered) <= 6:
        prog = _ida_star(starts, tgt_list, value_limit, n_registers, max_depth=16)
        if prog is not None:
            ok, _, _ = verify_program(starts, tgt_list, value_limit, prog, n_registers)
            if ok:
                best_prog = prog

    if best_prog is None and max_t <= 100000 and len(uncovered) <= 12:
        prog = _beam_small(starts, tgt_list, value_limit, n_registers)
        if prog is not None:
            ok, _, _ = verify_program(starts, tgt_list, value_limit, prog, n_registers)
            if ok:
                best_prog = prog

    return best_prog
