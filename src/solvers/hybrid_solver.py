"""Solver 4: Hybrid Joint Basis + Live-Register Affine/Product/Helper Solver."""

from __future__ import annotations

import collections
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.solvers.common import (
    BasisSpec,
    ProgramBuilder,
    RegisterExhaustedError,
    ValuePlan,
    dead_code_cleanup,
    execute_plan,
    factorize,
    materialize_basis,
    plan_value,
)
from src.verify import verify_program


def _hybrid_specs(value_limit: int) -> List[BasisSpec]:
    specs: List[BasisSpec] = []
    for B in (16, 32):
        if B <= value_limit:
            specs.append(BasisSpec(f"B{B}_s", "fixed", B, B // 2))
    max_k = min(12, max(1, value_limit.bit_length() - 1))
    for w in (5, 6):
        specs.append(BasisSpec(f"WNAF{w}", "wnaf", 2, (1 << (w - 1)) - 1, w=w, K=max_k))
    return specs


def _discover_helpers(
    uncovered: List[int],
    start_set: Set[int],
    value_limit: int,
) -> List[int]:
    """Find up to 6 high-utility non-target intermediate values (GCDs & smooth subproducts)."""
    tgt_set = set(uncovered)
    gcd_counts: Dict[int, int] = collections.Counter()
    n = len(uncovered)
    for i in range(n):
        ti = uncovered[i]
        for j in range(i + 1, n):
            g = math.gcd(ti, uncovered[j])
            if g > 64 and g not in tgt_set and g not in start_set and g <= value_limit:
                gcd_counts[g] += 1

    # Also check frequent prime products from smooth parts
    prod_counts: Dict[int, int] = collections.Counter()
    for t in uncovered:
        fs = factorize(t)
        small_primes = sorted(p for p in fs if p <= 1000)
        if len(small_primes) >= 2:
            # Take product of smallest 2 and 3 prime powers capped at 2^30
            p_acc = 1
            for p in small_primes[:4]:
                p_acc *= p ** min(fs[p], 3)
                if 64 < p_acc < t and p_acc not in tgt_set and p_acc not in start_set:
                    prod_counts[p_acc] += 1

    scored: List[Tuple[int, int]] = []
    for val, _ in list(gcd_counts.most_common(12)) + list(prod_counts.most_common(12)):
        div_cnt = sum(1 for t in uncovered if t % val == 0)
        if div_cnt >= 2:
            scored.append(((div_cnt - 1) * val.bit_length(), val))

    scored.sort(reverse=True)
    helpers: List[int] = []
    seen: Set[int] = set()
    for _, v in scored:
        if v not in seen:
            seen.add(v)
            helpers.append(v)
            if len(helpers) >= 6:
                break
    return helpers


def solve_hybrid(
    starting_values: Sequence[int],
    targets: Sequence[int],
    value_limit: int,
    n_registers: int = 48,
) -> Optional[List[List]]:
    """Joint live-register greedy scheduler combining basis, affine, GCD, and product edges."""
    starts = list(starting_values)
    start_set = set(starts)
    uncovered = sorted({t for t in targets if t not in start_set})
    if not uncovered:
        return []

    helpers = _discover_helpers(uncovered, start_set, value_limit)
    free_starts = frozenset(starts)
    best_prog: Optional[List[List]] = None

    for spec in _hybrid_specs(value_limit):
        plan_cache: Dict[int, ValuePlan] = {}

        def get_plan(x: int) -> ValuePlan:
            pl = plan_cache.get(x)
            if pl is None:
                pl = plan_value(x, spec, value_limit, free_starts=free_starts)
                plan_cache[x] = pl
            return pl

        # Phase A: Virtual scheduling
        rem_targets: Set[int] = set(uncovered)
        cand_helpers: Set[int] = set(helpers)
        live_vals: Set[int] = set(starts)
        used_consts: Set[int] = set()
        used_starts: Set[int] = set()
        # Each schedule entry: (val, recipe_tuple)
        schedule: List[Tuple[int, Tuple]] = []

        def best_recipe_for(x: int, live_list: List[int]) -> Tuple[int, Tuple, Set[int], Set[int]]:
            pl_root = get_plan(x)
            best_c = pl_root.cost
            best_rec: Tuple = ("root", pl_root)
            best_uc = set(pl_root.used_consts)
            best_us = set(pl_root.used_starts)

            def consider(c: int, rec: Tuple, uc: Set[int], us: Set[int]) -> None:
                nonlocal best_c, best_rec, best_uc, best_us
                if c < best_c:
                    best_c = c
                    best_rec = rec
                    best_uc = uc
                    best_us = us

            # 1. Single-parent operations from live values
            for u in live_list:
                if u == x:
                    continue
                d = abs(x - u)
                if (
                    d.bit_length() <= x.bit_length() - 2
                    or d.bit_count() <= 6
                    or (d + 1).bit_count() <= 6
                ):
                    pl_d = get_plan(d)
                    sgn = "+" if x > u else "-"
                    consider(
                        pl_d.cost + 1,
                        ("delta", u, sgn, pl_d),
                        set(pl_d.used_consts),
                        set(pl_d.used_starts),
                    )
                if u < x:
                    q, rem = divmod(x, u)
                    if rem == 0:
                        pl_k = get_plan(q)
                        consider(
                            pl_k.cost + 1,
                            ("mul", u, pl_k),
                            set(pl_k.used_consts),
                            set(pl_k.used_starts),
                        )
                    else:
                        if q >= 2 and (rem.bit_length() <= x.bit_length() - 2 or rem.bit_count() <= 6):
                            pl_k = get_plan(q)
                            if pl_k.cost + 2 < best_c:
                                pl_d = get_plan(rem)
                                consider(
                                    pl_k.cost + pl_d.cost + 2,
                                    ("affine", u, pl_k, "+", pl_d),
                                    set(pl_k.used_consts) | set(pl_d.used_consts),
                                    set(pl_k.used_starts) | set(pl_d.used_starts),
                                )
                        kp = q + 1
                        if kp * u <= value_limit:
                            rem2 = kp * u - x
                            if rem2 < x and kp >= 2 and (
                                rem2.bit_length() <= x.bit_length() - 2 or rem2.bit_count() <= 6
                            ):
                                pl_k = get_plan(kp)
                                if pl_k.cost + 2 < best_c:
                                    pl_d = get_plan(rem2)
                                    consider(
                                        pl_k.cost + pl_d.cost + 2,
                                        ("affine", u, pl_k, "-", pl_d),
                                        set(pl_k.used_consts) | set(pl_d.used_consts),
                                        set(pl_k.used_starts) | set(pl_d.used_starts),
                                    )
                elif u % x == 0:
                    k = u // x
                    pl_k = get_plan(k)
                    consider(
                        pl_k.cost + 1,
                        ("div", u, pl_k),
                        set(pl_k.used_consts),
                        set(pl_k.used_starts),
                    )
                g = math.gcd(u, x)
                if g >= 16 or x <= 4096:
                    a = u // g
                    b = x // g
                    if a > 1 and b > 1:
                        pl_a = get_plan(a)
                        if pl_a.cost + 2 < best_c:
                            pl_b = get_plan(b)
                            consider(
                                pl_a.cost + pl_b.cost + 2,
                                ("rat", u, pl_a, pl_b),
                                set(pl_a.used_consts) | set(pl_b.used_consts),
                                set(pl_a.used_starts) | set(pl_b.used_starts),
                            )

            # 2. Pairwise product +- delta from live values
            n_live = len(live_list)
            for idx_a in range(n_live):
                ua = live_list[idx_a]
                if ua <= 1 or ua > x:
                    continue
                if ua * ua > value_limit:
                    break
                for idx_b in range(idx_a, n_live):
                    ub = live_list[idx_b]
                    if ub <= 1:
                        continue
                    prod = ua * ub
                    if prod > value_limit:
                        break
                    if prod == x:
                        consider(1, ("prod", ua, ub), set(), set())
                    else:
                        diff = abs(x - prod)
                        if diff.bit_length() <= max(12, x.bit_length() - 10):
                            pl_d = get_plan(diff)
                            sgn = "+" if x > prod else "-"
                            consider(
                                pl_d.cost + 2,
                                ("prod_delta", ua, ub, sgn, pl_d),
                                set(pl_d.used_consts),
                                set(pl_d.used_starts),
                            )

            return best_c, best_rec, best_uc, best_us

        def future_utility(val: int, remaining: Set[int]) -> float:
            # Estimate how many remaining targets can derive from val cheaply
            score = 0.0
            for t in remaining:
                if t == val:
                    continue
                if t > val:
                    q, rem = divmod(t, val)
                    if rem == 0:
                        score += 4.0
                    else:
                        min_r = min(rem, val - rem) if (q + 1) * val <= value_limit else rem
                        if min_r.bit_length() + 10 <= t.bit_length():
                            score += 2.0
                elif val % t == 0:
                    score += 3.0
                elif abs(t - val).bit_length() + 10 <= t.bit_length():
                    score += 2.0
            return score

        while rem_targets:
            live_list = sorted(live_vals)
            best_choice = None
            best_score = None

            # Evaluate uncovered targets
            cands_now = list(rem_targets)
            # Only consider helpers that still divide >= 2 remaining targets
            active_helpers = [
                h for h in cand_helpers if sum(1 for t in rem_targets if t % h == 0) >= 2
            ]
            cand_helpers = set(active_helpers)

            for x in cands_now + active_helpers:
                c, rec, uc, us = best_recipe_for(x, live_list)
                is_helper = x not in rem_targets
                fut = future_utility(x, rem_targets)
                if is_helper:
                    # Only pick a helper if its net saving looks clearly positive
                    est_saving = sum(
                        max(0, get_plan(t).cost - (get_plan(t // x).cost + 1))
                        for t in rem_targets
                        if t % x == 0
                    ) - c
                    if est_saving < 4:
                        continue
                # Lower score is better; prefer helpful/smaller parents early
                sc = (c - 1.2 * min(fut, 8.0), 0 if is_helper else 1, x)
                if best_score is None or sc < best_score:
                    best_score = sc
                    best_choice = (x, c, rec, uc, us)

            if best_choice is None:
                break

            x, _, rec, uc, us = best_choice
            schedule.append((x, rec))
            used_consts.update(uc)
            used_starts.update(us)
            rem_targets.discard(x)
            cand_helpers.discard(x)
            live_vals.add(x)

            # Evict low-utility non-start live values if approaching register cap
            max_live = max(4, n_registers - len(used_consts | used_starts) - 4)
            while len(live_vals) > max_live:
                evictable = [v for v in live_vals if v not in start_set]
                if not evictable:
                    evictable = list(live_vals)
                victim = min(evictable, key=lambda v: (future_utility(v, rem_targets), -v))
                live_vals.remove(victim)

        if len(used_consts | used_starts) >= n_registers - 3:
            continue

        # Phase B: Exact liveness & ProgramBuilder execution
        # Determine last step index each value is read as an operand
        last_use: Dict[int, int] = {}
        for step_idx, (x, rec) in enumerate(schedule):
            kind = rec[0]
            if kind in ("delta", "mul", "div", "affine", "rat"):
                last_use[rec[1]] = step_idx
            elif kind in ("prod", "prod_delta"):
                last_use[rec[1]] = step_idx
                last_use[rec[2]] = step_idx

        try:
            pb = ProgramBuilder(starts, targets, value_limit, n_registers)
            basis_regs = materialize_basis(pb, used_consts, used_starts)

            # Map live values -> register, and track which ones we pinned
            val_reg: Dict[int, int] = {}
            pinned_vals: Set[int] = set()

            for s in starts:
                rs = pb.find_reg(s)
                if rs is not None:
                    val_reg[s] = rs
                    if last_use.get(s, -1) >= 0 and s not in basis_regs and s not in used_starts:
                        pb.pin(rs, 1)
                        pinned_vals.add(s)

            def get_const_reg(pl: ValuePlan) -> Tuple[int, bool]:
                if len(pl.steps) == 1:
                    k0, v0 = pl.steps[0]
                    r = basis_regs[v0] if k0 == "const" else pb.find_reg(v0)
                    assert r is not None
                    return r, False
                return execute_plan(pb, pl, basis_regs), True

            for step_idx, (x, rec) in enumerate(schedule):
                kind = rec[0]
                if x in pb.covered and last_use.get(x, -1) <= step_idx:
                    # Unpin any operand whose last use was here
                    for op_v in (
                        (rec[1],) if kind in ("delta", "mul", "div", "affine", "rat")
                        else ((rec[1], rec[2]) if kind in ("prod", "prod_delta") else ())
                    ):
                        if op_v in pinned_vals and last_use.get(op_v, -1) <= step_idx:
                            pb.unpin(val_reg[op_v], 1)
                            pinned_vals.remove(op_v)
                    continue

                need_keep = last_use.get(x, -1) > step_idx

                if kind == "root":
                    r_x = execute_plan(pb, rec[1], basis_regs, pin_dest=False)
                elif kind == "delta":
                    _, u, sgn, pl_d = rec
                    ru = val_reg[u]
                    rd, d_tmp = get_const_reg(pl_d)
                    r_x = pb.emit(sgn, ru, rd, r_dest=(rd if d_tmp else None))
                elif kind == "mul":
                    _, u, pl_k = rec
                    ru = val_reg[u]
                    rk, k_tmp = get_const_reg(pl_k)
                    r_x = pb.emit("*", ru, rk, r_dest=(rk if k_tmp else None))
                elif kind == "div":
                    _, u, pl_k = rec
                    ru = val_reg[u]
                    rk, k_tmp = get_const_reg(pl_k)
                    r_x = pb.emit("/", ru, rk, r_dest=(rk if k_tmp else None))
                elif kind == "affine":
                    _, u, pl_k, sgn, pl_d = rec
                    ru = val_reg[u]
                    rk, k_tmp = get_const_reg(pl_k)
                    r_prod = pb.emit("*", ru, rk, r_dest=(rk if k_tmp else None))
                    if len(pl_d.steps) == 1:
                        rd, _ = get_const_reg(pl_d)
                        r_x = pb.emit(sgn, r_prod, rd, r_dest=r_prod)
                    else:
                        pb.pin(r_prod, 1)
                        rd = execute_plan(pb, pl_d, basis_regs)
                        pb.unpin(r_prod, 1)
                        r_x = pb.emit(sgn, r_prod, rd, r_dest=r_prod)
                elif kind == "rat":
                    _, u, pl_a, pl_b = rec
                    ru = val_reg[u]
                    ra, a_tmp = get_const_reg(pl_a)
                    r_g = pb.emit("/", ru, ra, r_dest=(ra if a_tmp else None))
                    if len(pl_b.steps) == 1:
                        rb, _ = get_const_reg(pl_b)
                        r_x = pb.emit("*", r_g, rb, r_dest=r_g)
                    else:
                        pb.pin(r_g, 1)
                        rb = execute_plan(pb, pl_b, basis_regs)
                        pb.unpin(r_g, 1)
                        r_x = pb.emit("*", r_g, rb, r_dest=r_g)
                elif kind == "prod":
                    _, ua, ub = rec
                    r_x = pb.emit("*", val_reg[ua], val_reg[ub])
                elif kind == "prod_delta":
                    _, ua, ub, sgn, pl_d = rec
                    r_prod = pb.emit("*", val_reg[ua], val_reg[ub])
                    if len(pl_d.steps) == 1:
                        rd, _ = get_const_reg(pl_d)
                        r_x = pb.emit(sgn, r_prod, rd, r_dest=r_prod)
                    else:
                        pb.pin(r_prod, 1)
                        rd = execute_plan(pb, pl_d, basis_regs)
                        pb.unpin(r_prod, 1)
                        r_x = pb.emit(sgn, r_prod, rd, r_dest=r_prod)
                else:
                    raise ValueError(f"Unknown recipe kind: {kind}")

                # Unpin operands whose last use was this step
                for op_v in (
                    (rec[1],) if kind in ("delta", "mul", "div", "affine", "rat")
                    else ((rec[1], rec[2]) if kind in ("prod", "prod_delta") else ())
                ):
                    if op_v in pinned_vals and last_use.get(op_v, -1) <= step_idx:
                        pb.unpin(val_reg[op_v], 1)
                        pinned_vals.remove(op_v)

                val_reg[x] = r_x
                if need_keep and pb.pin_count[r_x] == 0:
                    pb.pin(r_x, 1)
                    pinned_vals.add(x)

            for v in list(pinned_vals):
                pb.unpin(val_reg[v], 1)

            cleaned = dead_code_cleanup(starts, targets, value_limit, pb.ops, n_registers)
            ok, _, _ = verify_program(starts, list(targets), value_limit, cleaned, n_registers)
            if ok and (best_prog is None or len(cleaned) < len(best_prog)):
                best_prog = cleaned
        except (RegisterExhaustedError, ValueError, KeyError):
            continue

    return best_prog
