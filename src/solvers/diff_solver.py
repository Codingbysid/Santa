"""Solver 2: Near-Multiple, Affine, Exact-Division & Rational-GCD Arborescence Solver."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.solvers.common import (
    BasisSpec,
    ProgramBuilder,
    RegisterExhaustedError,
    ValuePlan,
    dead_code_cleanup,
    edmonds_arborescence,
    execute_plan,
    materialize_basis,
    plan_value,
)
from src.verify import verify_program


def _diff_specs(value_limit: int) -> List[BasisSpec]:
    specs: List[BasisSpec] = []
    if 2 <= value_limit < 16:
        specs.append(BasisSpec("B2", "fixed", 2, 1))
    if 8 <= value_limit < 64:
        specs.append(BasisSpec("B8_s", "fixed", 8, 4))
    for B in (16, 32, 64):
        if B <= value_limit:
            specs.append(BasisSpec(f"B{B}_s", "fixed", B, B // 2))
    if 256 <= value_limit:
        specs.append(BasisSpec("B256_2s", "fixed", 256, 128, two_step_M=16))
    max_k = min(12, max(1, value_limit.bit_length() - 1))
    for w in (5, 6):
        specs.append(BasisSpec(f"WNAF{w}", "wnaf", 2, (1 << (w - 1)) - 1, w=w, K=max_k))
    return specs


def solve_diff(
    starting_values: Sequence[int],
    targets: Sequence[int],
    value_limit: int,
    n_registers: int = 48,
) -> Optional[List[List]]:
    """Build minimum-cost dependency arborescence over starts U targets."""
    starts = list(starting_values)
    start_set = set(starts)
    uncovered = sorted({t for t in targets if t not in start_set})
    if not uncovered:
        return []

    uniq_starts: List[int] = []
    seen_s: Set[int] = set()
    for s in starts:
        if s not in seen_s:
            seen_s.add(s)
            uniq_starts.append(s)

    ROOT = 0
    start_nodes = [(1 + i, s) for i, s in enumerate(uniq_starts)]
    target_offset = 1 + len(uniq_starts)
    target_nodes = [(target_offset + j, t) for j, t in enumerate(uncovered)]
    all_nodes = [ROOT] + [nid for nid, _ in start_nodes] + [nid for nid, _ in target_nodes]
    all_val_nodes = start_nodes + target_nodes
    node_val: Dict[int, int] = {nid: v for nid, v in all_val_nodes}

    best_prog: Optional[List[List]] = None
    free_starts = frozenset(starts)

    for spec in _diff_specs(value_limit):
        plan_cache: Dict[int, ValuePlan] = {}

        def get_plan(x: int) -> ValuePlan:
            pl = plan_cache.get(x)
            if pl is None:
                pl = plan_value(x, spec, value_limit, free_starts=free_starts)
                plan_cache[x] = pl
            return pl

        edges: List[Tuple[int, int, float, Tuple]] = []

        # Root -> starts (0 cost)
        for sid, sval in start_nodes:
            edges.append((ROOT, sid, 0.0, ("start_node", sval)))

        # Root -> targets (direct build from basis)
        root_cost: Dict[int, int] = {}
        for tid, tval in target_nodes:
            pl = get_plan(tval)
            root_cost[tid] = pl.cost
            edges.append((ROOT, tid, float(pl.cost), ("root", pl)))

        # Pairwise edges u -> tid
        for uid, uval in all_val_nodes:
            for tid, tval in target_nodes:
                if uid == tid or uval == tval:
                    continue

                rc = root_cost[tid]
                if rc <= 1:
                    continue
                best_w: Optional[float] = None
                best_payload: Optional[Tuple] = None

                def consider(w: float, payload: Tuple) -> None:
                    nonlocal best_w, best_payload
                    if w < rc and (best_w is None or w < best_w):
                        best_w = w
                        best_payload = payload

                # 1. Direct delta: tval = uval + d or uval - d
                d = abs(tval - uval)
                if (
                    d.bit_length() <= tval.bit_length() - 2
                    or d.bit_count() <= 6
                    or (d + 1).bit_count() <= 6
                ):
                    pl_d = get_plan(d)
                    sgn = "+" if tval > uval else "-"
                    consider(pl_d.cost + 1.0, ("delta", sgn, pl_d))

                # 2. Near-multiple: tval = k * uval +- d (for uval < tval)
                if uval < tval:
                    q, rem = divmod(tval, uval)
                    if rem == 0:
                        pl_k = get_plan(q)
                        consider(pl_k.cost + 1.0, ("mul", pl_k))
                    else:
                        if q >= 2 and (rem.bit_length() <= tval.bit_length() - 2 or rem.bit_count() <= 6):
                            pl_k = get_plan(q)
                            if pl_k.cost + 2 < rc:
                                pl_d = get_plan(rem)
                                consider(pl_k.cost + pl_d.cost + 2.0, ("affine", q, pl_k, "+", pl_d))
                        kp = q + 1
                        if kp * uval <= value_limit:
                            rem2 = kp * uval - tval
                            if rem2 < tval and (
                                rem2.bit_length() <= tval.bit_length() - 2 or rem2.bit_count() <= 6
                            ):
                                if kp == 1:
                                    pl_d = get_plan(rem2)
                                    consider(pl_d.cost + 1.0, ("delta", "-", pl_d))
                                else:
                                    pl_k = get_plan(kp)
                                    if pl_k.cost + 2 < rc:
                                        pl_d = get_plan(rem2)
                                        consider(
                                            pl_k.cost + pl_d.cost + 2.0,
                                            ("affine", kp, pl_k, "-", pl_d),
                                        )

                # 3. Exact division: tval = uval / k
                elif uval % tval == 0:
                    k = uval // tval
                    pl_k = get_plan(k)
                    consider(pl_k.cost + 1.0, ("div", pl_k))

                # 4. Rational GCD: tval = (uval / a) * b
                if uval != tval:
                    g = math.gcd(uval, tval)
                    if g >= 16 or tval <= 4096:
                        a = uval // g
                        b = tval // g
                        if a > 1 and b > 1:
                            pl_a = get_plan(a)
                            if pl_a.cost + 2 < rc:
                                pl_b = get_plan(b)
                                consider(pl_a.cost + pl_b.cost + 2.0, ("rat", pl_a, pl_b))

                if best_payload is not None and best_w is not None:
                    # Tiny tie-breaker preferring smaller depth / smaller parent
                    edges.append((uid, tid, best_w + 1e-4, best_payload))

        tree = edmonds_arborescence(ROOT, all_nodes, edges)

        children: Dict[int, List[int]] = {nid: [] for nid in all_nodes}
        used_consts: Set[int] = set()
        used_starts: Set[int] = set()

        for v, edge in tree.items():
            u, _, _, payload = edge
            children[u].append(v)
            kind = payload[0]
            if kind == "root":
                pl: ValuePlan = payload[1]
                used_consts.update(pl.used_consts)
                used_starts.update(pl.used_starts)
            elif kind == "delta":
                pl_d: ValuePlan = payload[2]
                used_consts.update(pl_d.used_consts)
                used_starts.update(pl_d.used_starts)
            elif kind in ("mul", "div"):
                pl_k: ValuePlan = payload[1]
                used_consts.update(pl_k.used_consts)
                used_starts.update(pl_k.used_starts)
            elif kind == "affine":
                pl_k, pl_d = payload[2], payload[4]
                used_consts.update(pl_k.used_consts)
                used_consts.update(pl_d.used_consts)
                used_starts.update(pl_k.used_starts)
                used_starts.update(pl_d.used_starts)
            elif kind == "rat":
                pl_a, pl_b = payload[1], payload[2]
                used_consts.update(pl_a.used_consts)
                used_consts.update(pl_b.used_consts)
                used_starts.update(pl_a.used_starts)
                used_starts.update(pl_b.used_starts)

        if len(used_consts | used_starts) >= n_registers - 1:
            continue

        # Compute Sethi-Ullman register demand to order children optimally
        su_cost: Dict[int, int] = {nid: 0 for nid in all_nodes}

        def compute_su(u: int) -> int:
            ch = children[u]
            if not ch:
                su_cost[u] = 0
                return 0
            for c in ch:
                compute_su(c)
            non_leaves = [c for c in ch if children[c]]
            if not non_leaves:
                su_cost[u] = 1
                return 1
            vals = sorted(su_cost[c] for c in non_leaves)
            m = len(vals)
            demand = max(v + (m - 1 - idx) for idx, v in enumerate(vals))
            su_cost[u] = max(1, demand)
            return su_cost[u]

        compute_su(ROOT)

        try:
            pb = ProgramBuilder(starts, targets, value_limit, n_registers)
            basis_regs = materialize_basis(pb, used_consts, used_starts)
            node_reg: Dict[int, int] = {}

            # Pin starting-value nodes that have children in the arborescence
            for sid, sval in start_nodes:
                if children[sid]:
                    r_s = pb.find_reg(sval)
                    assert r_s is not None
                    pb.pin(r_s, len(children[sid]))
                    node_reg[sid] = r_s

            def resolve_const_plan(pl: ValuePlan) -> Tuple[int, bool]:
                """Return (reg, is_temp_unpinned)."""
                if len(pl.steps) == 1:
                    kind0, val0 = pl.steps[0]
                    r = basis_regs[val0] if kind0 == "const" else pb.find_reg(val0)
                    assert r is not None
                    return r, False
                r = execute_plan(pb, pl, basis_regs)
                return r, True

            def emit_subtree(u: int) -> None:
                # Order: leaf children first, then non-leaf children by ascending Sethi-Ullman demand
                ordered_ch = sorted(children[u], key=lambda c: (0 if not children[c] else 1, su_cost[c]))
                for v in ordered_ch:
                    _, _, _, payload = tree[v]
                    kind = payload[0]
                    n_ch = len(children[v])

                    if kind == "start_node":
                        # Already pinned above if it has children
                        if n_ch > 0:
                            emit_subtree(v)
                        continue

                    tval = node_val[v]
                    # Skip leaf target if already accidentally covered
                    if n_ch == 0 and tval in pb.covered:
                        if u != ROOT:
                            pb.unpin(node_reg[u], 1)
                        continue

                    if kind == "root":
                        pl = payload[1]
                        r_v = execute_plan(pb, pl, basis_regs, pin_dest=False)
                        if n_ch > 0:
                            pb.pin(r_v, n_ch)
                    elif kind == "delta":
                        _, sgn, pl_d = payload
                        r_u = node_reg[u]
                        r_d, d_tmp = resolve_const_plan(pl_d)
                        r_v = pb.emit(sgn, r_u, r_d, r_dest=(r_d if d_tmp else None))
                        if n_ch > 0:
                            pb.pin(r_v, n_ch)
                    elif kind == "mul":
                        _, pl_k = payload
                        r_u = node_reg[u]
                        r_k, k_tmp = resolve_const_plan(pl_k)
                        r_v = pb.emit("*", r_u, r_k, r_dest=(r_k if k_tmp else None))
                        if n_ch > 0:
                            pb.pin(r_v, n_ch)
                    elif kind == "div":
                        _, pl_k = payload
                        r_u = node_reg[u]
                        r_k, k_tmp = resolve_const_plan(pl_k)
                        r_v = pb.emit("/", r_u, r_k, r_dest=(r_k if k_tmp else None))
                        if n_ch > 0:
                            pb.pin(r_v, n_ch)
                    elif kind == "affine":
                        _, _, pl_k, sgn, pl_d = payload
                        r_u = node_reg[u]
                        r_k, k_tmp = resolve_const_plan(pl_k)
                        r_prod = pb.emit("*", r_u, r_k, r_dest=(r_k if k_tmp else None))
                        if len(pl_d.steps) == 1:
                            r_d, _ = resolve_const_plan(pl_d)
                            r_v = pb.emit(sgn, r_prod, r_d, r_dest=r_prod)
                        else:
                            pb.pin(r_prod, 1)
                            r_d = execute_plan(pb, pl_d, basis_regs)
                            pb.unpin(r_prod, 1)
                            r_v = pb.emit(sgn, r_prod, r_d, r_dest=r_prod)
                        if n_ch > 0:
                            pb.pin(r_v, n_ch)
                    elif kind == "rat":
                        _, pl_a, pl_b = payload
                        r_u = node_reg[u]
                        r_a, a_tmp = resolve_const_plan(pl_a)
                        r_g = pb.emit("/", r_u, r_a, r_dest=(r_a if a_tmp else None))
                        if len(pl_b.steps) == 1:
                            r_b, _ = resolve_const_plan(pl_b)
                            r_v = pb.emit("*", r_g, r_b, r_dest=r_g)
                        else:
                            pb.pin(r_g, 1)
                            r_b = execute_plan(pb, pl_b, basis_regs)
                            pb.unpin(r_g, 1)
                            r_v = pb.emit("*", r_g, r_b, r_dest=r_g)
                        if n_ch > 0:
                            pb.pin(r_v, n_ch)
                    else:
                        raise ValueError(f"Unknown edge kind: {kind}")

                    if u != ROOT:
                        pb.unpin(node_reg[u], 1)

                    if n_ch > 0:
                        node_reg[v] = r_v
                        emit_subtree(v)

            emit_subtree(ROOT)

            cleaned = dead_code_cleanup(starts, targets, value_limit, pb.ops, n_registers)
            ok, _, _ = verify_program(starts, list(targets), value_limit, cleaned, n_registers)
            if ok and (best_prog is None or len(cleaned) < len(best_prog)):
                best_prog = cleaned
        except (RegisterExhaustedError, ValueError):
            continue

    return best_prog
