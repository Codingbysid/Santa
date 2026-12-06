"""Out-degree-0 target cone deletion and anywhere-in-program resynthesis."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.program_graph import apply_op
from src.verify import verify_program
from src.window_replace import replay_states

OPS: Tuple[str, ...] = ("+", "-", "*", "/")

# Inverse-step recipe: (z, op, z_is_left, other_val_or_None)
# Meaning: apply_op(op, z, e) == goal if z_is_left else apply_op(op, e, z) == goal;
# if other_val is None, self-op apply_op(op, z, z) == goal.
BackEdge = Tuple[int, str, bool, Optional[int]]


def extract_target_cones(
    starts: Sequence[int],
    targets: Sequence[int],
    program: Sequence[Sequence],
    nreg: int,
) -> List[Tuple[int, int, List[int]]]:
    """Return exclusive cones for unique-producer targets whose root has out-degree 0.

    Each returned item is (target_val, root_idx, sorted_cone_indices), sorted by
    descending cone size then ascending root_idx.
    """
    reg_def: List[Optional[int]] = [None] * nreg
    reg_val: List[Optional[int]] = [None] * nreg
    for r, v in enumerate(starts):
        if r < nreg:
            reg_def[r] = -1
            reg_val[r] = v

    n_inst = len(program)
    inst_val: List[int] = [0] * n_inst
    parents: List[List[int]] = [[] for _ in range(n_inst)]
    children: List[Set[int]] = [set() for _ in range(n_inst)]

    for idx, inst in enumerate(program):
        op, a, b, d = inst
        va, vb = reg_val[a], reg_val[b]
        if va is None or vb is None:
            return []
        res = apply_op(op, va, vb)
        if res is None:
            return []
        inst_val[idx] = res
        pa, pb = reg_def[a], reg_def[b]
        if pa is not None and pa >= 0:
            parents[idx].append(pa)
            children[pa].add(idx)
        if pb is not None and pb >= 0 and pb != pa:
            parents[idx].append(pb)
            children[pb].add(idx)
        reg_def[d] = idx
        reg_val[d] = res

    start_set = set(starts)
    target_set = set(targets) - start_set
    target_producers: Dict[int, List[int]] = {}
    for idx, v in enumerate(inst_val):
        if v in target_set:
            target_producers.setdefault(v, []).append(idx)

    cones: List[Tuple[int, int, List[int]]] = []
    for t_val, prod_list in target_producers.items():
        if len(prod_list) != 1:
            continue
        root = prod_list[0]
        if children[root]:
            continue

        # Never absorb a node that is another target's sole producer.
        sole_other_target: Set[int] = set()
        for t2, pl2 in target_producers.items():
            if t2 != t_val and len(pl2) == 1:
                sole_other_target.add(pl2[0])

        cone: Set[int] = {root}
        changed = True
        while changed:
            changed = False
            cand_parents: Set[int] = set()
            for u in cone:
                for p in parents[u]:
                    if p not in cone and p not in sole_other_target:
                        cand_parents.add(p)
            for p in cand_parents:
                if children[p] <= cone:
                    cone.add(p)
                    changed = True

        cones.append((t_val, root, sorted(cone)))

    cones.sort(key=lambda item: (-len(item[2]), item[1]))
    return cones


def _all_dead_regs(program: Sequence[Sequence], nreg: int) -> List[List[int]]:
    """Compute dead_regs[s] for every step s in 0..len(program) in O(N * nreg)."""
    n_inst = len(program)
    dead_by_step: List[List[int]] = [[] for _ in range(n_inst + 1)]
    live = [False] * nreg
    dead_by_step[n_inst] = list(range(nreg))
    for s in range(n_inst - 1, -1, -1):
        _op, a, b, d = program[s]
        live[d] = False
        live[a] = True
        live[b] = True
        dead_by_step[s] = [r for r in range(nreg) if not live[r]]
    return dead_by_step


def _backward_edges_with_e(goal: int, e: int, vlim: int) -> List[BackEdge]:
    """Return all (z, op, z_is_left, e) where applying op to z and e yields goal."""
    out: List[BackEdge] = []
    if goal > e:
        out.append((goal - e, "+", True, e))
    if e >= 2 and goal % e == 0:
        out.append((goal // e, "*", True, e))
    elif e == 1:
        out.append((goal, "*", True, 1))
        out.append((goal, "/", True, 1))
    if goal + e <= vlim:
        out.append((goal + e, "-", True, e))
    if e > goal:
        out.append((e - goal, "-", False, e))
    if e >= 2 and goal * e <= vlim:
        out.append((goal * e, "/", True, e))
    if goal >= 1 and e % goal == 0:
        z = e // goal
        if z >= 1:
            out.append((z, "/", False, e))
    return out


def _backward_self_edges(goal: int) -> List[BackEdge]:
    """Return self-op edges (z, op, True, None) where z op z == goal."""
    out: List[BackEdge] = []
    if goal % 2 == 0 and goal >= 2:
        out.append((goal // 2, "+", True, None))
    sq = math.isqrt(goal)
    if sq >= 1 and sq * sq == goal:
        out.append((sq, "*", True, None))
    return out


def _choose_dead_for_2op(
    dead: Sequence[int],
    val_regs: Dict[int, Set[int]],
    e_val: Optional[int],
) -> Optional[Tuple[int, Optional[int]]]:
    """Return (d0, re_or_None) so writing to d0 does not clobber e_val."""
    if not dead:
        return None
    if e_val is None:
        return dead[0], None
    e_regs = val_regs.get(e_val)
    if not e_regs:
        return None
    if len(e_regs) >= 2:
        d0 = dead[0]
        re = next(r for r in e_regs if r != d0)
        return d0, re
    only_e = next(iter(e_regs))
    for d0 in dead:
        if d0 != only_e:
            return d0, only_e
    return None


def _choose_dead_for_3op(
    dead: Sequence[int],
    val_regs: Dict[int, Set[int]],
    c_val: Optional[int],
    e_val: Optional[int],
) -> Optional[Tuple[int, int, Optional[int], Optional[int]]]:
    """Return (d0, d1, rc, re) where z1->d0, z2->d1, target->d1 preserves c_val and e_val."""
    if len(dead) < 2:
        return None
    c_regs = val_regs.get(c_val, set()) if c_val is not None else set()
    e_regs = val_regs.get(e_val, set()) if e_val is not None else set()
    if (c_val is not None and not c_regs) or (e_val is not None and not e_regs):
        return None

    # Prioritize dead regs that do not hold the only copy of c or e.
    d0_cands = sorted(
        dead,
        key=lambda d: (
            1 if (c_val is not None and len(c_regs) == 1 and d in c_regs) else 0,
            1 if (e_val is not None and len(e_regs) == 1 and d in e_regs) else 0,
            d,
        ),
    )
    for d0 in d0_cands[:4]:
        if c_val is not None and not (c_regs - {d0}):
            continue
        if e_val is not None and not (e_regs - {d0}):
            continue
        d1_cands = sorted(
            (d for d in dead if d != d0),
            key=lambda d: (
                1 if (e_val is not None and len(e_regs - {d0}) == 1 and d in e_regs) else 0,
                1 if (c_val is not None and d in c_regs) else 0,
                d,
            ),
        )
        for d1 in d1_cands[:4]:
            re: Optional[int] = None
            if e_val is not None:
                avail_e = e_regs - {d0, d1}
                if not avail_e:
                    continue
                re = min(avail_e)
            rc: Optional[int] = None
            if c_val is not None:
                avail_c = c_regs - {d0}
                if not avail_c:
                    continue
                diff_c = avail_c - {d1}
                rc = min(diff_c) if diff_c else min(avail_c)
            return d0, d1, rc, re
    return None


def find_best_relocation(
    starts: Sequence[int],
    vlim: int,
    nreg: int,
    short_prog: Sequence[Sequence],
    target_val: int,
    max_ops: int,
) -> Tuple[Optional[List[List]], int]:
    """Find shortest insertion (<= max_ops) synthesizing target_val at any step s in 0..len(short_prog)."""
    if max_ops <= 0 or target_val < 1 or target_val > vlim:
        return None, -1

    n_inst = len(short_prog)
    before, _, final = replay_states(starts, short_prog, nreg)
    if len(before) != n_inst:
        return None, -1
    states = before + [final]
    dead_by_step = _all_dead_regs(short_prog, nreg)

    # Incremental live register values at current step s.
    val_regs: Dict[int, Set[int]] = {}
    for r, v in enumerate(states[0]):
        if v is not None:
            val_regs.setdefault(v, set()).add(r)

    # Incremental F1: z -> set of (op, a_val, b_val) with a_val, b_val live.
    f1_recipes: Dict[int, Set[Tuple[str, int, int]]] = {}
    # Incremental B1/B2 for 3-op when max_ops >= 3:
    # b1_edges: z2 -> set of (z2, op3, z2_left, e_val)
    b1_edges: Dict[int, Set[BackEdge]] = {}
    # b2_links: z1 -> set of (z2, op2, z1_left, c_val)
    b2_links: Dict[int, Set[BackEdge]] = {}
    self_b1: List[BackEdge] = _backward_self_edges(target_val)

    def _add_val_f1(v: int, live_vals: Sequence[int]) -> None:
        for u in live_vals:
            pairs = ((v, u), (u, v)) if v != u else ((v, v),)
            for va, vb in pairs:
                for op in OPS:
                    if op in ("+", "*") and va > vb:
                        continue
                    res = apply_op(op, va, vb)
                    if res is not None and 1 <= res <= vlim:
                        f1_recipes.setdefault(res, set()).add((op, va, vb))

    def _remove_val_f1(v: int, remaining_vals: Sequence[int]) -> None:
        for u in remaining_vals:
            pairs = ((v, u), (u, v), (v, v))
            for va, vb in pairs:
                for op in OPS:
                    res = apply_op(op, va, vb)
                    if res is not None and 1 <= res <= vlim:
                        recs = f1_recipes.get(res)
                        if recs is not None:
                            recs.discard((op, va, vb))
                            if not recs:
                                del f1_recipes[res]
        # Self-pairs (v, v)
        for op in OPS:
            res = apply_op(op, v, v)
            if res is not None and 1 <= res <= vlim:
                recs = f1_recipes.get(res)
                if recs is not None:
                    recs.discard((op, v, v))
                    if not recs:
                        del f1_recipes[res]

    def _add_z2_to_b2(z2: int, live_vals: Sequence[int]) -> None:
        for c in live_vals:
            for z1, op2, z1_left, c_used in _backward_edges_with_e(z2, c, vlim):
                b2_links.setdefault(z1, set()).add((z2, op2, z1_left, c_used))
        for z1, op2, z1_left, _ in _backward_self_edges(z2):
            b2_links.setdefault(z1, set()).add((z2, op2, z1_left, None))

    def _remove_z2_from_b2(z2: int, live_vals: Sequence[int]) -> None:
        for c in live_vals:
            for z1, op2, z1_left, c_used in _backward_edges_with_e(z2, c, vlim):
                links = b2_links.get(z1)
                if links is not None:
                    links.discard((z2, op2, z1_left, c_used))
                    if not links:
                        del b2_links[z1]
        for z1, op2, z1_left, _ in _backward_self_edges(z2):
            links = b2_links.get(z1)
            if links is not None:
                links.discard((z2, op2, z1_left, None))
                if not links:
                    del b2_links[z1]

    def _add_val_b12(v: int, live_vals: Sequence[int]) -> None:
        # 1. Existing active z2 in b1_edges can now use c = v in step 2.
        for z2 in list(b1_edges):
            for z1, op2, z1_left, c_used in _backward_edges_with_e(z2, v, vlim):
                b2_links.setdefault(z1, set()).add((z2, op2, z1_left, c_used))
        # 2. v entering can create new z2 -> target_val edges in b1_edges.
        for z2, op3, z2_left, e_used in _backward_edges_with_e(target_val, v, vlim):
            was_empty = z2 not in b1_edges
            b1_edges.setdefault(z2, set()).add((z2, op3, z2_left, e_used))
            if was_empty:
                _add_z2_to_b2(z2, live_vals)

    def _remove_val_b12(v: int, remaining_vals: Sequence[int]) -> None:
        # 1. Remove b1_edges using e = v.
        for z2, op3, z2_left, e_used in _backward_edges_with_e(target_val, v, vlim):
            eset = b1_edges.get(z2)
            if eset is not None:
                eset.discard((z2, op3, z2_left, e_used))
                if not eset:
                    del b1_edges[z2]
                    _remove_z2_from_b2(z2, remaining_vals)
        # 2. Remove b2_links using c = v for remaining active z2.
        for z2 in list(b1_edges):
            for z1, op2, z1_left, c_used in _backward_edges_with_e(z2, v, vlim):
                links = b2_links.get(z1)
                if links is not None:
                    links.discard((z2, op2, z1_left, c_used))
                    if not links:
                        del b2_links[z1]

    init_vals = list(val_regs.keys())
    for idx_v, v in enumerate(init_vals):
        _add_val_f1(v, init_vals[: idx_v + 1])

    need_3op = max_ops >= 3
    if need_3op:
        for z2, op3, z2_left, _ in self_b1:
            b1_edges.setdefault(z2, set()).add((z2, op3, z2_left, None))
            _add_z2_to_b2(z2, init_vals)
        for idx_v, v in enumerate(init_vals):
            _add_val_b12(v, init_vals[: idx_v + 1])

    best_seq: Optional[List[List]] = None
    best_s = -1
    best_len = max_ops + 1

    for s in range(n_inst + 1):
        if target_val in val_regs:
            return [], s

        dead = dead_by_step[s]
        if dead:
            # 1-op check: exact target_val in f1_recipes
            recs_1 = f1_recipes.get(target_val)
            if recs_1:
                op, va, vb = min(recs_1)
                ra = min(val_regs[va])
                rb = min(val_regs[vb])
                return [[op, ra, rb, dead[0]]], s

            # 2-op check: target_val in F2 via z1 in f1_recipes & B1(target_val)
            if best_len > 2 and max_ops >= 2:
                b1_cands: List[BackEdge] = list(self_b1)
                for e in val_regs:
                    b1_cands.extend(_backward_edges_with_e(target_val, e, vlim))
                found_2: Optional[List[List]] = None
                for z1, op2, z1_left, e_val in sorted(b1_cands):
                    recs_z1 = f1_recipes.get(z1)
                    if not recs_z1:
                        continue
                    choice = _choose_dead_for_2op(dead, val_regs, e_val)
                    if choice is None:
                        continue
                    d0, re = choice
                    op1, va, vb = min(recs_z1)
                    ra = min(val_regs[va])
                    rb = min(val_regs[vb])
                    inst1 = [op1, ra, rb, d0]
                    if re is None:
                        inst2 = [op2, d0, d0, d0]
                    elif z1_left:
                        inst2 = [op2, d0, re, d0]
                    else:
                        inst2 = [op2, re, d0, d0]
                    found_2 = [inst1, inst2]
                    break
                if found_2 is not None:
                    best_seq = found_2
                    best_s = s
                    best_len = 2

            # 3-op check: z1 in f1_recipes & b2_links
            if best_len > 3 and max_ops >= 3 and len(dead) >= 2:
                common_z1 = f1_recipes.keys() & b2_links.keys()
                if common_z1:
                    found_3: Optional[List[List]] = None
                    for z1 in sorted(common_z1):
                        recs_z1 = f1_recipes[z1]
                        op1, va, vb = min(recs_z1)
                        ra = min(val_regs[va])
                        rb = min(val_regs[vb])
                        for z2, op2, z1_left, c_val in sorted(b2_links[z1]):
                            e_edges = b1_edges.get(z2)
                            if not e_edges:
                                continue
                            for _z2, op3, z2_left, e_val in sorted(e_edges):
                                choice3 = _choose_dead_for_3op(dead, val_regs, c_val, e_val)
                                if choice3 is None:
                                    continue
                                d0, d1, rc, re = choice3
                                inst1 = [op1, ra, rb, d0]
                                if rc is None:
                                    inst2 = [op2, d0, d0, d1]
                                elif z1_left:
                                    inst2 = [op2, d0, rc, d1]
                                else:
                                    inst2 = [op2, rc, d0, d1]
                                if re is None:
                                    inst3 = [op3, d1, d1, d1]
                                elif z2_left:
                                    inst3 = [op3, d1, re, d1]
                                else:
                                    inst3 = [op3, re, d1, d1]
                                found_3 = [inst1, inst2, inst3]
                                break
                            if found_3 is not None:
                                break
                        if found_3 is not None:
                            break
                    if found_3 is not None:
                        best_seq = found_3
                        best_s = s
                        best_len = 3

        if s == n_inst:
            break

        # Advance val_regs, f1_recipes, and (if needed) b12 from step s -> s+1.
        d = short_prog[s][3]
        v_old = states[s][d]
        v_new = states[s + 1][d]
        if v_old != v_new:
            if v_old is not None:
                regs_old = val_regs[v_old]
                regs_old.remove(d)
                if not regs_old:
                    del val_regs[v_old]
                    rem_vals = list(val_regs.keys())
                    _remove_val_f1(v_old, rem_vals)
                    if need_3op:
                        _remove_val_b12(v_old, rem_vals)
            if v_new is not None:
                is_new = v_new not in val_regs
                val_regs.setdefault(v_new, set()).add(d)
                if is_new:
                    cur_vals = list(val_regs.keys())
                    _add_val_f1(v_new, cur_vals)
                    if need_3op:
                        _add_val_b12(v_new, cur_vals)

    return best_seq, best_s


# Node in a deep synthesized expression: (op, left_ref, right_ref, val)
# where ref is ("val", live_value) or ("node", node_index).
DeepExprNode = Tuple[str, Tuple[str, int], Tuple[str, int], int]


def _dedup_expr_nodes(nodes: Sequence[DeepExprNode]) -> List[DeepExprNode]:
    """Deduplicate identical value sub-expressions within a small expression DAG."""
    val_to_idx: Dict[int, int] = {}
    idx_map: Dict[int, int] = {}
    out: List[DeepExprNode] = []

    def remap(ref: Tuple[str, int]) -> Tuple[str, int]:
        if ref[0] == "val":
            return ref
        return ("node", idx_map[ref[1]])

    for old_idx, (op, rl, rr, val) in enumerate(nodes):
        if val in val_to_idx:
            idx_map[old_idx] = val_to_idx[val]
            continue
        n_idx = len(out)
        idx_map[old_idx] = n_idx
        val_to_idx[val] = n_idx
        out.append((op, remap(rl), remap(rr), val))
    return out


def _schedule_expr_in_dead(
    expr_nodes: Sequence[DeepExprNode],
    entry_state: Sequence[Optional[int]],
    dead: Sequence[int],
) -> Optional[List[List]]:
    """Allocate expr_nodes cleanly into dead registers without clobbering needed leaves."""
    if not expr_nodes:
        return []
    if not dead:
        return None

    dead_set = set(dead)
    val_regs: Dict[int, Set[int]] = {}
    regs = list(entry_state)
    for r, v in enumerate(regs):
        if v is not None:
            val_regs.setdefault(v, set()).add(r)

    last_leaf_use: Dict[int, int] = {}
    last_node_use: Dict[int, int] = {}
    for idx, (_op, rl, rr, _val) in enumerate(expr_nodes):
        for kind, ref_v in (rl, rr):
            if kind == "val":
                last_leaf_use[ref_v] = idx
            else:
                last_node_use[ref_v] = idx

    node_reg: List[int] = [-1] * len(expr_nodes)
    insts: List[List] = []

    for idx, (op, rl, rr, val) in enumerate(expr_nodes):
        if rl[0] == "val":
            l_regs = val_regs.get(rl[1])
            if not l_regs:
                return None
            reg_l = min(l_regs)
        else:
            reg_l = node_reg[rl[1]]

        if rr[0] == "val":
            r_regs = val_regs.get(rr[1])
            if not r_regs:
                return None
            reg_r = min(r_regs)
        else:
            reg_r = node_reg[rr[1]]

        # Registers holding still-live intermediates cannot be overwritten at this step.
        busy_nodes = {
            node_reg[j]
            for j in range(idx)
            if last_node_use.get(j, -1) > idx
        }
        # Dead regs holding the sole copy of a leaf still needed AFTER this step cannot be overwritten.
        protected_leaves = {
            next(iter(val_regs[v]))
            for v, last_idx in last_leaf_use.items()
            if last_idx > idx and v in val_regs and len(val_regs[v]) == 1
        }
        candidates = [d for d in dead if d not in busy_nodes and d not in protected_leaves]
        if not candidates:
            return None

        # Prefer empty registers, then recyclable intermediates, then duplicate leaves, then dead leaves.
        recyclable = {node_reg[j] for j in range(idx) if last_node_use.get(j, -1) == idx}
        candidates.sort(
            key=lambda d: (
                0
                if regs[d] is None
                else (
                    1
                    if d in recyclable
                    else (
                        2
                        if regs[d] not in last_leaf_use or last_leaf_use[regs[d]] <= idx
                        else 3
                    )
                ),
                d,
            )
        )
        dest = candidates[0]
        old_v = regs[dest]
        if old_v is not None and old_v in val_regs:
            val_regs[old_v].discard(dest)
            if not val_regs[old_v]:
                del val_regs[old_v]
        regs[dest] = val
        node_reg[idx] = dest
        insts.append([op, reg_l, reg_r, dest])

    return insts


def synth_target_deep(
    target_val: int,
    live_vals: Sequence[int],
    vlim: int,
    max_ops: int,
    beam_width: int = 48,
) -> Optional[List[DeepExprNode]]:
    """Reverse-Horner + factor/quotient 1..max_ops synthesizer seeded from live_vals."""
    if max_ops <= 0 or target_val < 1 or target_val > vlim:
        return None
    live_set = set(live_vals)
    if target_val in live_set:
        return []

    # Build 1-op map f1_map: res -> (op, a, b)
    f1_map: Dict[int, Tuple[str, int, int]] = {}
    n_live = len(live_vals)
    for i in range(n_live):
        a = live_vals[i]
        for j in range(i, n_live):
            b = live_vals[j]
            pairs = ((a, b), (b, a)) if a != b else ((a, b),)
            for va, vb in pairs:
                for op in OPS:
                    if op in ("+", "*") and va > vb:
                        continue
                    res = apply_op(op, va, vb)
                    if res is not None and 1 <= res <= vlim and res not in live_set and res not in f1_map:
                        f1_map[res] = (op, va, vb)

    f1_vals_small = sorted(f1_map.keys())[:400]

    # Precompute Reverse-Horner residue tables for m in live_vals (m >= 2).
    rev_pos: Dict[int, Dict[int, List[int]]] = {}
    rev_neg: Dict[int, Dict[int, List[int]]] = {}
    mults = [m for m in live_vals if m >= 2]
    for m in mults:
        rp: Dict[int, List[int]] = {}
        rn: Dict[int, List[int]] = {}
        for d in live_vals:
            rem = d % m
            rp.setdefault(rem, []).append(d)
            rn_key = 0 if rem == 0 else (m - rem)
            rn.setdefault(rn_key, []).append(d)
        rev_pos[m] = rp
        rev_neg[m] = rn

    def _emit_01(v: int) -> Tuple[List[DeepExprNode], Tuple[str, int]]:
        if v in live_set:
            return [], ("val", v)
        op, a, b = f1_map[v]
        return [(op, ("val", a), ("val", b), v)], ("node", 0)

    def _combine_01_op(u: int, v: int, op: str, res_val: int) -> List[DeepExprNode]:
        nl, rl = _emit_01(u)
        if u == v:
            nodes = list(nl) + [(op, rl, rl, res_val)]
            return _dedup_expr_nodes(nodes)
        nr, rr = _emit_01(v)
        off = len(nl)
        rr_shifted = rr if rr[0] == "val" else ("node", rr[1] + off)
        nr_shifted = [
            (
                nop,
                lref if lref[0] == "val" else ("node", lref[1] + off),
                rref if rref[0] == "val" else ("node", rref[1] + off),
                nval,
            )
            for nop, lref, rref, nval in nr
        ]
        return _dedup_expr_nodes(list(nl) + nr_shifted + [(op, rl, rr_shifted, res_val)])

    def _combine_qr(q: int, m: int, d: int, sgn: str, res_val: int) -> List[DeepExprNode]:
        qm = q * m
        base = _combine_01_op(q, m, "*", qm)
        if d == 0:
            return base
        nd, rd = _emit_01(d)
        off = len(base)
        rd_shifted = rd if rd[0] == "val" else ("node", rd[1] + off)
        nd_shifted = [
            (
                nop,
                lref if lref[0] == "val" else ("node", lref[1] + off),
                rref if rref[0] == "val" else ("node", rref[1] + off),
                nval,
            )
            for nop, lref, rref, nval in nd
        ]
        return _dedup_expr_nodes(base + nd_shifted + [(sgn, ("node", off - 1), rd_shifted, res_val)])

    def _check_close(x: int, rem_budget: int) -> Optional[List[DeepExprNode]]:
        if rem_budget < 0:
            return None
        if x in live_set:
            return []
        if rem_budget >= 1 and x in f1_map:
            op, a, b = f1_map[x]
            return [(op, ("val", a), ("val", b), x)]
        if rem_budget >= 2:
            # x = w op e or e op w or w op w with w in f1_map, e in live_set
            for e in live_vals:
                for z, op, z_left, _ in _backward_edges_with_e(x, e, vlim):
                    if z in f1_map:
                        return _combine_01_op(z, e, op, x) if z_left else _combine_01_op(e, z, op, x)
            for z, op, _, _ in _backward_self_edges(x):
                if z in f1_map:
                    return _combine_01_op(z, z, op, x)
        if rem_budget >= 3:
            # Exact 3-op quotient/remainder: q*m +- r with one of {q,r} in live_set, other in f1_map.
            for m in mults:
                if m > x:
                    continue
                q, r = divmod(x, m)
                if r > 0:
                    if (q in live_set and r in f1_map) or (q in f1_map and r in live_set):
                        return _combine_qr(q, m, r, "+", x)
                    qp = q + 1
                    rm = m - r
                    if qp * m <= vlim and ((qp in live_set and rm in f1_map) or (qp in f1_map and rm in live_set)):
                        return _combine_qr(qp, m, rm, "-", x)
            # Balanced 3-op: x = u op v with u, v in f1_map.
            for u in f1_vals_small:
                for v, op, u_left, _ in _backward_edges_with_e(x, u, vlim):
                    if v in f1_map:
                        return _combine_01_op(v, u, op, x) if u_left else _combine_01_op(u, v, op, x)
        if rem_budget >= 4:
            # 4-op quotient/remainder: q*m +- r with both q in f1_map and r in f1_map.
            for m in mults:
                if m > x:
                    continue
                q, r = divmod(x, m)
                if r > 0:
                    if q in f1_map and r in f1_map:
                        return _combine_qr(q, m, r, "+", x)
                    qp = q + 1
                    rm = m - r
                    if qp * m <= vlim and qp in f1_map and rm in f1_map:
                        return _combine_qr(qp, m, rm, "-", x)
        return None

    # Forward reconstruction from beam steps ((op_tag, m, d), ...), where op_tag in ('*', 'Q', '+', '-', 'd-', 's-')
    best_cost = max_ops + 1
    best_close_nodes: Optional[List[DeepExprNode]] = None
    best_steps: Tuple[Tuple[str, int, int], ...] = ()

    beam: List[Tuple[int, int, Tuple[Tuple[str, int, int], ...]]] = [(target_val, 0, ())]

    for _round in range(max_ops):
        if not beam:
            break
        next_cands: Dict[int, Tuple[int, Tuple[Tuple[str, int, int], ...]]] = {}

        for x, cur_cost, steps in beam:
            if cur_cost >= best_cost:
                continue
            rem_b = best_cost - 1 - cur_cost
            close_nodes = _check_close(x, rem_b)
            if close_nodes is not None:
                tot_c = cur_cost + len(close_nodes)
                if tot_c < best_cost:
                    best_cost = tot_c
                    best_close_nodes = close_nodes
                    best_steps = steps

            if cur_cost + 1 >= best_cost:
                continue

            def push(nx: int, ncost: int, step_rec: Tuple[str, int, int]) -> None:
                if nx < 1 or ncost >= best_cost:
                    return
                prev = next_cands.get(nx)
                if prev is None or ncost < prev[0]:
                    next_cands[nx] = (ncost, steps + (step_rec,))

            # 1-op transitions: exact div by m, square root, and bit-shrinking add/sub.
            if x > 1:
                sq = math.isqrt(x)
                if sq > 1 and sq * sq == x:
                    push(sq, cur_cost + 1, ("Q", 0, 0))
            xbits = x.bit_length()
            for m in mults:
                if x > m and x % m == 0:
                    push(x // m, cur_cost + 1, ("*", m, 0))
                if x > m:
                    diff = x - m
                    if diff.bit_length() <= xbits - 2 or diff <= 65536:
                        push(diff, cur_cost + 1, ("s-", m, 0))

            if cur_cost + 2 >= best_cost:
                continue

            # 2-op Reverse-Horner transitions: x = q*m + d or x = q*m - d.
            for m in mults:
                if m > x:
                    continue
                rem = x % m
                for d in rev_pos[m].get(rem, ()):
                    if x > d:
                        q = (x - d) // m
                        if q >= 1:
                            push(q, cur_cost + 2, ("+", m, d))
                for d in rev_neg[m].get(rem, ()):
                    if x + d <= vlim:
                        q = (x + d) // m
                        if q >= 1:
                            push(q, cur_cost + 2, ("-", m, d))

        if not next_cands:
            break
        ranked_next = sorted(
            ((nx, c, st) for nx, (c, st) in next_cands.items()),
            key=lambda item: (item[0].bit_length() + 6.5 * item[1], item[1], item[0]),
        )
        beam = ranked_next[:beam_width]

    if best_close_nodes is None:
        return None

    # Reconstruct forward expression from best_close_nodes followed by reversed best_steps.
    nodes: List[DeepExprNode] = list(best_close_nodes)
    cur_ref: Tuple[str, int] = ("node", len(nodes) - 1) if nodes else ("val", target_val)
    cur_val = nodes[-1][3] if nodes else None
    # If best_close_nodes had length 0, beam state x was already in live_set; compute its value by replaying backwards or storing.
    if cur_val is None:
        # Derive base value by inverting steps from target_val.
        cur_val = target_val
        for tag, m, d in best_steps:
            if tag == "Q":
                cur_val = math.isqrt(cur_val)
            elif tag == "*":
                cur_val //= m
            elif tag == "s-":
                cur_val -= m
            elif tag == "+":
                cur_val = (cur_val - d) // m
            elif tag == "-":
                cur_val = (cur_val + d) // m
        cur_ref = ("val", cur_val)

    for tag, m, d in reversed(best_steps):
        if tag == "Q":
            cur_val = cur_val * cur_val
            if cur_val < 1 or cur_val > vlim:
                return None
            nodes.append(("*", cur_ref, cur_ref, cur_val))
            cur_ref = ("node", len(nodes) - 1)
        elif tag == "*":
            cur_val = cur_val * m
            if cur_val < 1 or cur_val > vlim:
                return None
            nodes.append(("*", cur_ref, ("val", m), cur_val))
            cur_ref = ("node", len(nodes) - 1)
        elif tag == "s-":
            cur_val = cur_val + m
            if cur_val < 1 or cur_val > vlim:
                return None
            nodes.append(("+", cur_ref, ("val", m), cur_val))
            cur_ref = ("node", len(nodes) - 1)
        elif tag == "+":
            cur_val = cur_val * m
            if cur_val < 1 or cur_val > vlim:
                return None
            nodes.append(("*", cur_ref, ("val", m), cur_val))
            cur_ref = ("node", len(nodes) - 1)
            cur_val = cur_val + d
            if cur_val < 1 or cur_val > vlim:
                return None
            nodes.append(("+", cur_ref, ("val", d), cur_val))
            cur_ref = ("node", len(nodes) - 1)
        elif tag == "-":
            cur_val = cur_val * m
            if cur_val < 1 or cur_val > vlim:
                return None
            nodes.append(("*", cur_ref, ("val", m), cur_val))
            cur_ref = ("node", len(nodes) - 1)
            if cur_val <= d:
                return None
            cur_val = cur_val - d
            nodes.append(("-", cur_ref, ("val", d), cur_val))
            cur_ref = ("node", len(nodes) - 1)

    if cur_val != target_val or len(nodes) > max_ops:
        return None
    return nodes


def find_best_deep_relocation(
    starts: Sequence[int],
    vlim: int,
    nreg: int,
    short_prog: Sequence[Sequence],
    target_val: int,
    max_ops: int,
    max_steps: int = 24,
    beam_width: int = 48,
) -> Tuple[Optional[List[List]], int]:
    """Search up to max_ops resynthesis for target_val across rich steps of short_prog."""
    if max_ops <= 0 or target_val < 1 or target_val > vlim:
        return None, -1

    n_inst = len(short_prog)
    before, produced, final = replay_states(starts, short_prog, nreg)
    if len(before) != n_inst:
        return None, -1
    states = before + [final]
    dead_by_step = _all_dead_regs(short_prog, nreg)

    rich_steps: List[int] = []
    for s in range(n_inst):
        if len(dead_by_step[s]) < 2:
            continue
        if s == 0 or produced[s - 1] >= 256:
            rich_steps.append(s)

    if len(rich_steps) > max_steps - 1:
        stride = len(rich_steps) / (max_steps - 1)
        sampled = sorted({rich_steps[int(i * stride)] for i in range(max_steps - 1)})
    else:
        sampled = rich_steps
    if n_inst not in sampled and len(dead_by_step[n_inst]) >= 1:
        sampled.append(n_inst)

    best_seq: Optional[List[List]] = None
    best_s = -1
    best_len = max_ops + 1

    for s in sampled:
        if best_len <= 1:
            break
        live_vals = sorted({v for v in states[s] if v is not None})
        expr_nodes = synth_target_deep(
            target_val, live_vals, vlim, min(max_ops, best_len - 1), beam_width=beam_width
        )
        if expr_nodes is None:
            continue
        seq = _schedule_expr_in_dead(expr_nodes, states[s], dead_by_step[s])
        if seq is not None and len(seq) < best_len:
            best_seq = seq
            best_s = s
            best_len = len(seq)

    return best_seq, best_s


def optimize_puzzle_cones(
    starts: Sequence[int],
    targets: Sequence[int],
    vlim: int,
    nreg: int,
    program: Sequence[Sequence],
    *,
    max_resynth_ops: int = 3,
    deep: bool = False,
    min_cone_k: int = 2,
    beam_width: int = 48,
    max_deep_steps: int = 24,
) -> Tuple[List[List], dict]:
    """Greedily relocate out-degree-0 target cones anywhere in the program."""
    cur_prog = [list(x) for x in program]
    relocations: List[dict] = []
    cones_checked = 0
    passes = 0

    while True:
        passes += 1
        cones = extract_target_cones(starts, targets, cur_prog, nreg)
        improved = False
        for t_val, root, cone_indices in cones:
            k = len(cone_indices)
            if k < min_cone_k or k < 2:
                continue
            cones_checked += 1
            cone_set = set(cone_indices)
            short_prog = [inst for idx, inst in enumerate(cur_prog) if idx not in cone_set]
            budget = min(max_resynth_ops, k - 1)
            seq: Optional[List[List]] = None
            ins_s = -1

            if min(3, budget) >= 1 and (not deep or min_cone_k < 5):
                seq, ins_s = find_best_relocation(
                    starts, vlim, nreg, short_prog, t_val, max_ops=min(3, budget)
                )
            if deep and (seq is None or len(seq) >= k) and budget >= 1:
                d_seq, d_s = find_best_deep_relocation(
                    starts,
                    vlim,
                    nreg,
                    short_prog,
                    t_val,
                    max_ops=budget,
                    max_steps=max_deep_steps,
                    beam_width=beam_width,
                )
                if d_seq is not None and (seq is None or len(d_seq) < len(seq)):
                    seq, ins_s = d_seq, d_s

            if seq is None or len(seq) >= k:
                continue
            cand = short_prog[:ins_s] + seq + short_prog[ins_s:]
            ok, _msg, length = verify_program(list(starts), list(targets), vlim, cand, nreg)
            if not ok or length >= len(cur_prog):
                continue
            saved = len(cur_prog) - length
            relocations.append(
                {
                    "target": t_val,
                    "root": root,
                    "cone_size": k,
                    "new_ops": len(seq),
                    "insert_step": ins_s,
                    "saved": saved,
                }
            )
            cur_prog = cand
            improved = True
            break
        if not improved:
            break

    return cur_prog, {
        "passes": passes,
        "cones_checked": cones_checked,
        "relocations": relocations,
        "saved": len(program) - len(cur_prog),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse
    import json
    import resource
    from collections import Counter
    from pathlib import Path

    from src.manager import SolutionManager

    parser = argparse.ArgumentParser(description="Out-degree-0 target cone relocation optimizer.")
    parser.add_argument("--scope", choices=("manifest16", "all1000"), default="manifest16")
    parser.add_argument("--apply", action="store_true", help="Commit verified improvements via SolutionManager.")
    parser.add_argument("--max-ops", type=int, default=3)
    parser.add_argument("--deep", action="store_true", help="Enable deeper 4-6 op beam/horner resynthesis.")
    parser.add_argument("--min-k", type=int, default=2)
    parser.add_argument("--beam-width", type=int, default=48)
    parser.add_argument("--max-deep-steps", type=int, default=24)
    parser.add_argument("--out", type=str, default="reports/cone_relocate_16.json")
    args = parser.parse_args(argv)

    mgr = SolutionManager()
    if args.scope == "manifest16":
        eight = [
            "scored_0010", "scored_0408", "scored_0158", "scored_0544",
            "scored_0552", "scored_0013", "scored_0214", "scored_0632",
        ]
        rows = []
        for pid in mgr.puzzle_order:
            if pid in set(eight):
                continue
            best = mgr.get_best(pid)
            if best:
                rows.append((best["length"], pid))
        rows.sort()
        strat = [rows[int(round(i * (len(rows) - 1) / 7))][1] for i in range(8)]
        puzzle_ids = eight + strat
    else:
        puzzle_ids = list(mgr.puzzle_order)

    def cpu() -> float:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return ru.ru_utime + ru.ru_stime

    t0 = time.perf_counter()
    cpu0 = cpu()

    k_hist: Counter = Counter()
    total_non_start_targets = 0
    total_cones_checked = 0
    total_saved = 0
    gains: List[dict] = []
    source_label = "cone_relocate_deep" if args.deep else "cone_relocate"

    for pid in puzzle_ids:
        best = mgr.get_best(pid)
        if best is None:
            continue
        starts, targets, vlim, nreg = mgr.puzzles[pid]
        prog = best["program"]
        total_non_start_targets += len(set(targets) - set(starts))
        for _t, _root, cone_indices in extract_target_cones(starts, targets, prog, nreg):
            k_hist[len(cone_indices)] += 1

        new_prog, st = optimize_puzzle_cones(
            starts,
            targets,
            vlim,
            nreg,
            prog,
            max_resynth_ops=args.max_ops,
            deep=args.deep,
            min_cone_k=args.min_k,
            beam_width=args.beam_width,
            max_deep_steps=args.max_deep_steps,
        )
        total_cones_checked += st["cones_checked"]
        if st["saved"] > 0:
            accepted = False
            msg = "DRY_RUN"
            old_len = len(prog)
            new_len = len(new_prog)
            if args.apply:
                accepted, msg, old_l, new_l = mgr.submit_candidate(
                    pid, new_prog, source=source_label
                )
                old_len = old_l if old_l is not None else old_len
                new_len = new_l
            total_saved += st["saved"]
            gains.append(
                {
                    "id": pid,
                    "old": old_len,
                    "new": new_len,
                    "saved": st["saved"],
                    "accepted": accepted,
                    "msg": msg,
                    "relocations": st["relocations"],
                }
            )
            print(f"GAIN {pid}: {old_len} -> {new_len} (-{st['saved']}, accepted={accepted})", flush=True)

    summary = {
        "scope": args.scope,
        "puzzles": len(puzzle_ids),
        "apply": bool(args.apply),
        "deep": bool(args.deep),
        "min_cone_k": args.min_k,
        "max_resynth_ops": args.max_ops,
        "beam_width": args.beam_width,
        "max_deep_steps": args.max_deep_steps,
        "cpu_sec": cpu() - cpu0,
        "wall_sec": time.perf_counter() - t0,
        "total_non_start_targets": total_non_start_targets,
        "out0_targets": sum(k_hist.values()),
        "k_ge_2": sum(v for k, v in k_hist.items() if k >= 2),
        "k_ge_3": sum(v for k, v in k_hist.items() if k >= 3),
        "k_ge_4": sum(v for k, v in k_hist.items() if k >= 4),
        "k_ge_5": sum(v for k, v in k_hist.items() if k >= 5),
        "k_distribution": {str(k): v for k, v in sorted(k_hist.items())},
        "cones_checked": total_cones_checked,
        "puzzles_improved": len(gains),
        "verified_instructions_saved": total_saved,
        "gains": gains,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "gains"}, indent=2))


if __name__ == "__main__":
    main()
