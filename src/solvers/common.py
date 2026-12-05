"""Shared utilities, planners, register manager, number theory, and graph tools."""

from __future__ import annotations

import collections
import math
import random
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from src.verify import verify_program


class RegisterExhaustedError(Exception):
    """Raised when all registers are pinned and a new register is required."""


class ProgramBuilder:
    """Register-safe, value_limit-checked instruction emitter."""

    def __init__(
        self,
        starting_values: Sequence[int],
        targets: Sequence[int],
        value_limit: int,
        n_registers: int = 48,
    ) -> None:
        self.starting_values = list(starting_values)
        self.targets = list(targets)
        self.target_set = set(targets)
        self.value_limit = int(value_limit)
        self.n_registers = int(n_registers)

        self.regs: List[Optional[int]] = [None] * self.n_registers
        self.pin_count: List[int] = [0] * self.n_registers
        for idx, val in enumerate(self.starting_values):
            self.regs[idx] = val

        self.covered: Set[int] = set(self.starting_values) & self.target_set
        self.ops: List[List] = []

    def find_reg(self, val: int) -> Optional[int]:
        """Return register holding val (preferring pinned registers), or None."""
        fallback: Optional[int] = None
        for idx, rval in enumerate(self.regs):
            if rval == val:
                if self.pin_count[idx] > 0:
                    return idx
                if fallback is None:
                    fallback = idx
        return fallback

    def free_reg_count(self) -> int:
        return sum(1 for p in self.pin_count if p == 0)

    def pin(self, reg: int, count: int = 1) -> None:
        self.pin_count[reg] += count

    def unpin(self, reg: int, count: int = 1) -> None:
        self.pin_count[reg] = max(0, self.pin_count[reg] - count)

    def alloc_reg(self, exclude: Iterable[int] = ()) -> int:
        excl = set(exclude)
        for idx in range(self.n_registers):
            if self.regs[idx] is None and self.pin_count[idx] == 0 and idx not in excl:
                return idx
        for idx in range(self.n_registers - 1, -1, -1):
            if self.pin_count[idx] == 0 and idx not in excl:
                return idx
        raise RegisterExhaustedError("No unpinned registers available")

    def emit(self, op: str, ri: int, rj: int, r_dest: Optional[int] = None) -> int:
        vi = self.regs[ri]
        vj = self.regs[rj]
        if vi is None or vj is None:
            raise ValueError(f"Undefined source register ({ri}={vi}, {rj}={vj})")

        if op == "+":
            res = vi + vj
        elif op == "-":
            if vi <= vj:
                raise ValueError(f"Non-positive subtraction: {vi} - {vj}")
            res = vi - vj
        elif op == "*":
            res = vi * vj
        elif op == "/":
            if vi % vj != 0:
                raise ValueError(f"Inexact division: {vi} / {vj}")
            res = vi // vj
        else:
            raise ValueError(f"Unknown op {op}")

        if res < 1 or res > self.value_limit:
            raise ValueError(f"Value {res} out of [1, {self.value_limit}]")

        if r_dest is None:
            r_dest = self.alloc_reg()
        elif self.pin_count[r_dest] > 0:
            raise ValueError(f"Attempted to overwrite pinned register {r_dest}")

        self.ops.append([op, ri, rj, r_dest])
        self.regs[r_dest] = res
        if res in self.target_set:
            self.covered.add(res)
        return r_dest


# ---------------------------------------------------------------------------
# Basis Specification & Exact Value Planners (Base-B Horner & Windowed-NAF)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BasisSpec:
    name: str
    mode: str  # "fixed" or "wnaf"
    base: int  # B for fixed, 2 for wnaf
    max_d: int
    two_step_M: Optional[int] = None  # stride for 2-step fixed/wnaf
    w: int = 0
    K: int = 12
    two_step: bool = False

    def direct_digits(self, value_limit: int) -> Set[int]:
        if self.mode == "fixed":
            if self.two_step_M is None:
                return {d for d in range(1, self.max_d + 1) if d <= value_limit}
            M = self.two_step_M
            low = set(range(1, M))
            high = set(range(M, self.max_d + 1, M))
            return {d for d in (low | high) if d <= value_limit}
        else:
            if not self.two_step:
                return {d for d in range(1, 1 << (self.w - 1), 2) if d <= value_limit}
            low = set(range(1, 32, 2))
            high = set(range(32, 1 << (self.w - 1), 32))
            return {d for d in (low | high) if d <= value_limit}

    def multipliers(self, value_limit: int) -> Set[int]:
        if self.mode == "fixed":
            return {self.base} if self.base <= value_limit else set()
        return {1 << s for s in range(1, self.K + 1) if (1 << s) <= value_limit}

    def all_candidates(self, value_limit: int) -> Set[int]:
        return self.direct_digits(value_limit) | self.multipliers(value_limit)


_SPEC_SETS_CACHE: Dict[Tuple[BasisSpec, int], Tuple[FrozenSet[int], FrozenSet[int]]] = {}


def _get_spec_sets(spec: BasisSpec, value_limit: int) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    key = (spec, value_limit)
    cached = _SPEC_SETS_CACHE.get(key)
    if cached is None:
        cached = (
            frozenset(spec.direct_digits(value_limit)),
            frozenset(spec.multipliers(value_limit)),
        )
        _SPEC_SETS_CACHE[key] = cached
    return cached


@dataclass(frozen=True)
class ValuePlan:
    cost: int
    # First tuple ("const", val) or ("start", val) initializes acc;
    # subsequent tuples are ("*", m) or ("+", d) or ("-", d)
    steps: Tuple[Tuple, ...]
    used_consts: FrozenSet[int]
    used_starts: FrozenSet[int]


def _append_digit_ops(
    ops: List[Tuple],
    sgn: str,
    d: int,
    direct: FrozenSet[int],
    two_step_M: Optional[int],
    max_d: int,
    odd_only: bool = False,
) -> bool:
    """Append 1 or 2 ops for +/- d, returning False if impossible."""
    if d == 0:
        return True
    if d in direct:
        ops.append((sgn, d))
        return True
    if two_step_M is not None and d <= max_d:
        if odd_only and d % 2 == 0:
            return False
        d_hi = (d // two_step_M) * two_step_M
        d_lo = d % two_step_M
        if d_hi in direct and (d_lo == 0 or d_lo in direct):
            ops.append((sgn, d_hi))
            if d_lo > 0:
                ops.append((sgn, d_lo))
            return True
    return False


def _reconstruct_plan(dp: Dict[Tuple[int, int], Tuple]) -> ValuePlan:
    cost = dp[(0, 0)][0]
    chunks: List[Tuple[Tuple, ...]] = []
    cur: Optional[Tuple[int, int]] = (0, 0)
    while cur is not None:
        _, prev, local_steps = dp[cur]
        chunks.append(local_steps)
        cur = prev
    chunks.reverse()
    steps: List[Tuple] = []
    for ch in chunks:
        steps.extend(ch)
    used_consts: Set[int] = set()
    used_starts: Set[int] = set()
    for kind, val in steps:
        if kind == "start":
            used_starts.add(val)
        else:
            used_consts.add(val)
    return ValuePlan(cost, tuple(steps), frozenset(used_consts), frozenset(used_starts))


def plan_horner(
    val: int,
    spec: BasisSpec,
    value_limit: int,
    free_starts: FrozenSet[int] = frozenset(),
) -> ValuePlan:
    """Exact value_limit-safe DP for Horner construction in fixed Base B."""
    assert 1 <= val <= value_limit
    direct, _ = _get_spec_sets(spec, value_limit)
    B = spec.base
    max_d = spec.max_d
    M = spec.two_step_M

    if val in free_starts:
        return ValuePlan(0, (("start", val),), frozenset(), frozenset((val,)))
    if val in direct or (B == val and B <= value_limit):
        return ValuePlan(0, (("const", val),), frozenset((val,)), frozenset())

    L = 0
    tmp = val
    while tmp > 0:
        tmp //= B
        L += 1

    powB = [1] * (L + 1)
    for i in range(1, L + 1):
        powB[i] = powB[i - 1] * B

    dp: Dict[Tuple[int, int], Tuple[int, Optional[Tuple[int, int]], Tuple[Tuple, ...]]] = {}

    def try_init(i: int, c: int) -> None:
        P = (val // powB[i]) + c
        if P < 1 or P > value_limit:
            return
        if P in free_starts:
            dp[(i, c)] = (0, None, (("start", P),))
            return
        if P in direct or P == B:
            dp[(i, c)] = (0, None, (("const", P),))
            return
        if M is not None and P <= max_d:
            d_hi = (P // M) * M
            d_lo = P % M
            if d_hi in direct and d_lo in direct:
                dp[(i, c)] = (1, None, (("const", d_hi), ("+", d_lo)))
                return
        if P < B and P > max_d:
            rem = P - max_d
            if max_d in direct:
                st: List[Tuple] = [("const", max_d)]
                if _append_digit_ops(st, "+", rem, direct, M, max_d):
                    dp[(i, c)] = (len(st) - 1, None, tuple(st))

    for c in (0, 1):
        try_init(L, c)
    if L >= 1:
        for c in (0, 1):
            try_init(L - 1, c)

    for i in range(L - 1, -1, -1):
        c_lo_choices = (0,) if i == 0 else (0, 1)
        for c_hi in (0, 1):
            st_hi = dp.get((i + 1, c_hi))
            if st_hi is None:
                continue
            P_hi = (val // powB[i + 1]) + c_hi
            M_val = P_hi * B
            if M_val > value_limit or B > value_limit:
                continue

            cost_hi = st_hi[0]
            for c_lo in c_lo_choices:
                P_lo = (val // powB[i]) + c_lo
                if P_lo < 1 or P_lo > value_limit:
                    continue
                delta = P_lo - M_val
                new_steps: List[Tuple] = [("*", B)]

                ok = True
                if delta == 0:
                    pass
                elif -max_d <= delta <= max_d:
                    sgn = "+" if delta > 0 else "-"
                    ok = _append_digit_ops(
                        new_steps, sgn, delta if delta > 0 else -delta, direct, M, max_d
                    )
                elif 0 < delta <= 2 * max_d:
                    ok = _append_digit_ops(
                        new_steps, "+", max_d, direct, M, max_d
                    ) and _append_digit_ops(
                        new_steps, "+", delta - max_d, direct, M, max_d
                    )
                else:
                    ok = False

                if not ok:
                    continue
                cand_cost = cost_hi + len(new_steps)
                key = (i, c_lo)
                prev = dp.get(key)
                if prev is None or cand_cost < prev[0]:
                    dp[key] = (cand_cost, (i + 1, c_hi), tuple(new_steps))

        if i > 0:
            for c in (0, 1):
                if (i, c) not in dp:
                    try_init(i, c)

    return _reconstruct_plan(dp)


def plan_wnaf(
    val: int,
    spec: BasisSpec,
    value_limit: int,
    free_starts: FrozenSet[int] = frozenset(),
) -> ValuePlan:
    """Exact value_limit-safe DP for windowed-NAF / odd-digit + power-of-2 shifts."""
    assert 1 <= val <= value_limit
    direct, pow2s = _get_spec_sets(spec, value_limit)
    max_d = spec.max_d
    two_step_M = 32 if spec.two_step else None
    K = min(spec.K, max(1, value_limit.bit_length() - 1))

    if val in free_starts:
        return ValuePlan(0, (("start", val),), frozenset(), frozenset((val,)))
    if val in direct or val in pow2s:
        return ValuePlan(0, (("const", val),), frozenset((val,)), frozenset())

    L = val.bit_length()
    dp: Dict[Tuple[int, int], Tuple[int, Optional[Tuple[int, int]], Tuple[Tuple, ...]]] = {}

    for b in range(L, -1, -1):
        for c in (0,) if b == 0 else (0, 1):
            V = (val >> b) + c
            if V < 1 or V > value_limit:
                continue
            if V in free_starts:
                dp[(b, c)] = (0, None, (("start", V),))
            elif V in direct or V in pow2s:
                dp[(b, c)] = (0, None, (("const", V),))
            elif spec.two_step and (V & 1) and V <= max_d:
                d_hi = (V >> 5) << 5
                d_lo = V & 31
                if d_hi in direct and d_lo in direct:
                    dp[(b, c)] = (1, None, (("const", d_hi), ("+", d_lo)))

    two_max_d = 2 * max_d
    for b_hi in range(L, 0, -1):
        max_s = b_hi if b_hi < K else K
        for c_hi in (0, 1):
            st_hi = dp.get((b_hi, c_hi))
            if st_hi is None:
                continue
            V_hi = (val >> b_hi) + c_hi
            cost_hi = st_hi[0]

            for s in range(1, max_s + 1):
                p2 = 1 << s
                if p2 > value_limit:
                    break
                M_val = V_hi << s
                if M_val > value_limit:
                    break
                b_lo = b_hi - s
                rem_s = (val >> b_lo) & (p2 - 1)
                if c_hi == 0:
                    if rem_s > two_max_d:
                        break
                else:
                    if p2 - rem_s - 1 > max_d:
                        break

                for c_lo in (0,) if b_lo == 0 else (0, 1):
                    V_lo = (val >> b_lo) + c_lo
                    if V_lo < 1 or V_lo > value_limit:
                        continue
                    delta = V_lo - M_val
                    new_steps: List[Tuple] = [("*", p2)]

                    ok = True
                    if delta == 0:
                        pass
                    else:
                        ad = delta if delta > 0 else -delta
                        if ad <= max_d and (ad & 1):
                            sgn = "+" if delta > 0 else "-"
                            ok = _append_digit_ops(
                                new_steps, sgn, ad, direct, two_step_M, max_d, odd_only=True
                            )
                        elif b_lo == 0 and 0 < delta <= two_max_d and (delta & 1) == 0:
                            if delta - 1 <= max_d and (delta - 1) > 0:
                                ok = _append_digit_ops(
                                    new_steps, "+", delta - 1, direct, two_step_M, max_d, odd_only=True
                                ) and _append_digit_ops(
                                    new_steps, "+", 1, direct, two_step_M, max_d, odd_only=True
                                )
                            else:
                                d1 = max_d
                                d2 = delta - d1
                                if (d2 & 1) and d2 <= max_d:
                                    ok = _append_digit_ops(
                                        new_steps, "+", d1, direct, two_step_M, max_d, odd_only=True
                                    ) and _append_digit_ops(
                                        new_steps, "+", d2, direct, two_step_M, max_d, odd_only=True
                                    )
                                else:
                                    ok = False
                        else:
                            ok = False

                    if not ok:
                        continue

                    cand_cost = cost_hi + len(new_steps)
                    key = (b_lo, c_lo)
                    prev = dp.get(key)
                    if prev is None or cand_cost < prev[0]:
                        dp[key] = (cand_cost, (b_hi, c_hi), tuple(new_steps))

    return _reconstruct_plan(dp)


def plan_value(
    val: int,
    spec: BasisSpec,
    value_limit: int,
    free_starts: FrozenSet[int] = frozenset(),
) -> ValuePlan:
    if spec.mode == "fixed":
        return plan_horner(val, spec, value_limit, free_starts=free_starts)
    return plan_wnaf(val, spec, value_limit, free_starts=free_starts)


# ---------------------------------------------------------------------------
# Pruned Basis Materialization & Value Execution
# ---------------------------------------------------------------------------


def _ensure_one(pb: ProgramBuilder, keep_vals: Set[int]) -> int:
    r = pb.find_reg(1)
    if r is not None:
        if pb.pin_count[r] == 0:
            pb.pin(r)
        return r
    # Check 1-op pairs among currently live registers
    live = [(idx, v) for idx, v in enumerate(pb.regs) if v is not None]
    for i in range(len(live)):
        ri, vi = live[i]
        for j in range(len(live)):
            rj, vj = live[j]
            if vi - vj == 1:
                r1 = pb.emit("-", ri, rj)
                pb.pin(r1)
                return r1
            if vi == vj:
                r1 = pb.emit("/", ri, rj)
                pb.pin(r1)
                return r1
    r0 = live[0][0]
    r1 = pb.emit("/", r0, r0)
    pb.pin(r1)
    return r1


def materialize_basis(
    pb: ProgramBuilder,
    needed_consts: Iterable[int],
    keep_start_vals: Iterable[int] = (),
) -> Dict[int, int]:
    """
    Build every constant in needed_consts and pin its register (once).
    Also pins one register per value in keep_start_vals (if present in starts).
    Returns mapping value -> pinned register index.
    """
    needed = sorted(set(needed_consts))
    keep_set = set(keep_start_vals)
    val_to_reg: Dict[int, int] = {}

    # Pin any start values that are in needed or keep_set
    for idx, v in enumerate(pb.regs):
        if v is not None and (v in needed or v in keep_set) and v not in val_to_reg:
            pb.pin(idx)
            val_to_reg[v] = idx

    remaining = [c for c in needed if c not in val_to_reg]
    if not remaining:
        return val_to_reg

    # Check if 1-op pairs of ALL initial start registers can create any needed constant (including 1)
    start_regs = [(idx, v) for idx, v in enumerate(pb.regs) if v is not None]
    if 1 in remaining or any(c not in val_to_reg for c in remaining):
        rem_set = set(remaining)
        for i in range(len(start_regs)):
            ri, vi = start_regs[i]
            for j in range(len(start_regs)):
                rj, vj = start_regs[j]
                cands = [("+", vi + vj), ("*", vi * vj)]
                if vi > vj:
                    cands.append(("-", vi - vj))
                if vi % vj == 0:
                    cands.append(("/", vi // vj))
                for op, res in cands:
                    if res in rem_set and res not in val_to_reg and 1 <= res <= pb.value_limit:
                        dest = pb.alloc_reg()
                        pb.emit(op, ri, rj, r_dest=dest)
                        pb.pin(dest)
                        val_to_reg[res] = dest
                        rem_set.remove(res)
        remaining = [c for c in needed if c not in val_to_reg]
        if not remaining:
            return val_to_reg

    # Ensure 1 and 2 (helpful step-2 generator for odd digits) are available if needed
    temp_regs: List[Tuple[int, int]] = []
    if 1 not in val_to_reg:
        r1 = pb.find_reg(1)
        if r1 is not None:
            pb.pin(r1)
        else:
            r1 = _ensure_one(pb, keep_set)
        val_to_reg[1] = r1
        temp_regs.append((1, r1))

    remaining_set = {c for c in remaining if c not in val_to_reg}
    if 2 not in val_to_reg and len(remaining_set) >= 2 and pb.free_reg_count() > len(remaining_set) + 2:
        r2 = pb.find_reg(2)
        if r2 is not None:
            pb.pin(r2)
        else:
            r1 = val_to_reg[1]
            if 2 <= pb.value_limit:
                r2 = pb.emit("+", r1, r1)
                pb.pin(r2)
            else:
                r2 = None
        if r2 is not None:
            val_to_reg[2] = r2
            if 2 in remaining_set:
                remaining_set.remove(2)
            else:
                temp_regs.append((2, r2))

    def try_one_op(target_set: Set[int]) -> bool:
        """Build any c in target_set reachable in 1 op from val_to_reg."""
        built_any = False
        vals = list(val_to_reg.items())
        # Prioritize smaller targets first
        for c in sorted(target_set):
            if c in val_to_reg:
                continue
            found = None
            for a, ra in vals:
                b_add = c - a
                if b_add in val_to_reg:
                    found = ("+", ra, val_to_reg[b_add])
                    break
                if c % a == 0:
                    b_mul = c // a
                    if b_mul in val_to_reg:
                        found = ("*", ra, val_to_reg[b_mul])
                        break
                if a > c and (a - c) in val_to_reg:
                    found = ("-", ra, val_to_reg[a - c])
                    break
            if found is not None:
                op, ra, rb = found
                dest = pb.emit(op, ra, rb)
                pb.pin(dest)
                val_to_reg[c] = dest
                target_set.remove(c)
                vals.append((c, dest))
                built_any = True
        return built_any

    while remaining_set:
        if try_one_op(remaining_set):
            continue

        # Need an intermediate toward the smallest remaining constant
        target = min(remaining_set)
        # Try 1-step bridge: find intermediate m reachable in 1 op from val_to_reg
        # such that target is 1 op from (val_to_reg U {m}), OR step toward target greedily.
        vals_list = sorted(val_to_reg.keys())

        # Quick check: can target be reached via (a op1 b) op2 c?
        bridge_step = None
        for i in range(len(vals_list)):
            a = vals_list[i]
            for j in range(i, len(vals_list)):
                b = vals_list[j]
                for op1, m in (("+", a + b), ("*", a * b)):
                    if m <= 1 or m > pb.value_limit or m in val_to_reg:
                        continue
                    # Check if target is 1 op from m and existing values (or m+m, m*m)
                    if (
                        m + m == target
                        or m * m == target
                        or (target - m) in val_to_reg
                        or (m > target and (m - target) in val_to_reg)
                        or (target % m == 0 and (target // m) in val_to_reg)
                    ):
                        bridge_step = (op1, val_to_reg[a], val_to_reg[b], m)
                        break
                if bridge_step is not None:
                    break
            if bridge_step is not None:
                break

        if bridge_step is not None:
            op1, ra, rb, m = bridge_step
            # Keep m pinned only if spare registers allow; actually if we immediately
            # use m to build target, we only need m for 1 op!
            rm = pb.emit(op1, ra, rb)
            # Determine second op to reach target
            if m + m == target:
                rd = pb.emit("+", rm, rm, r_dest=rm)
            elif m * m == target:
                rd = pb.emit("*", rm, rm, r_dest=rm)
            elif (target - m) in val_to_reg:
                rd = pb.emit("+", rm, val_to_reg[target - m], r_dest=rm)
            elif m > target and (m - target) in val_to_reg:
                rd = pb.emit("-", rm, val_to_reg[m - target], r_dest=rm)
            else:
                rd = pb.emit("*", rm, val_to_reg[target // m], r_dest=rm)
            pb.pin(rd)
            val_to_reg[target] = rd
            remaining_set.remove(target)
            continue

        # Start from best existing bit-prefix of target without any dummy *1 copy
        bits = target.bit_length()
        best_prefix_b = bits - 1
        best_prefix_val = 1
        for b in range(bits - 1, -1, -1):
            pref = target >> b
            if pref in val_to_reg:
                best_prefix_b = b
                best_prefix_val = pref
                break

        if best_prefix_b == 0:
            remaining_set.discard(target)
            continue

        r_pref = val_to_reg[best_prefix_val]
        r_one = val_to_reg[1]
        cur_reg = pb.alloc_reg()
        cur_val = best_prefix_val
        started = False

        for b in range(best_prefix_b - 1, -1, -1):
            if not started:
                cur_reg = pb.emit("+", r_pref, r_pref, r_dest=cur_reg)
                started = True
            else:
                cur_reg = pb.emit("+", cur_reg, cur_reg, r_dest=cur_reg)
            cur_val *= 2
            if cur_val in remaining_set:
                pb.pin(cur_reg)
                val_to_reg[cur_val] = cur_reg
                remaining_set.remove(cur_val)
                if b > 0 or ((target >> b) & 1):
                    r_pref = cur_reg
                    cur_reg = pb.alloc_reg()
                    started = False
                    # If bit b is 1, add 1 directly to r_pref into cur_reg
                    if (target >> b) & 1:
                        cur_reg = pb.emit("+", r_pref, r_one, r_dest=cur_reg)
                        cur_val += 1
                        started = True
                        if cur_val in remaining_set:
                            pb.pin(cur_reg)
                            val_to_reg[cur_val] = cur_reg
                            remaining_set.remove(cur_val)
                            if b > 0:
                                r_pref = cur_reg
                                cur_reg = pb.alloc_reg()
                                started = False
                    continue
                else:
                    break
            if (target >> b) & 1:
                if not started:
                    cur_reg = pb.emit("+", r_pref, r_one, r_dest=cur_reg)
                    started = True
                else:
                    cur_reg = pb.emit("+", cur_reg, r_one, r_dest=cur_reg)
                cur_val += 1
                if cur_val in remaining_set:
                    pb.pin(cur_reg)
                    val_to_reg[cur_val] = cur_reg
                    remaining_set.remove(cur_val)
                    if b > 0:
                        r_pref = cur_reg
                        cur_reg = pb.alloc_reg()
                        started = False

        if target not in val_to_reg:
            pb.pin(cur_reg)
            val_to_reg[target] = cur_reg
            remaining_set.discard(target)

    # Unpin temporary helpers (1, 2) if not requested in needed or keep_set
    for tval, treg in temp_regs:
        if tval not in needed and tval not in keep_set:
            pb.unpin(treg)
            if val_to_reg.get(tval) == treg:
                val_to_reg.pop(tval, None)

    return val_to_reg


def execute_plan(
    pb: ProgramBuilder,
    plan: ValuePlan,
    basis_regs: Dict[int, int],
    r_dest: Optional[int] = None,
    pin_dest: bool = False,
) -> int:
    """
    Execute a ValuePlan into pb.
    If plan has >= 1 op, allocates (or uses r_dest) once and updates it in-place.
    If plan has 0 ops, returns the existing register directly (or copies if r_dest given).
    """
    steps = plan.steps
    init_kind, init_val = steps[0]
    src_reg = basis_regs[init_val] if init_kind == "const" else pb.find_reg(init_val)
    if src_reg is None:
        src_reg = basis_regs.get(init_val)
    assert src_reg is not None, f"Missing basis/start register for {init_val}"

    if len(steps) == 1:
        if pin_dest and pb.pin_count[src_reg] == 0:
            pb.pin(src_reg)
        return src_reg

    scratch = pb.alloc_reg() if r_dest is None else r_dest
    op1, c1 = steps[1]
    rc1 = basis_regs[c1]
    cur = pb.emit(op1, src_reg, rc1, r_dest=scratch)
    for op, c in steps[2:]:
        rc = basis_regs[c]
        cur = pb.emit(op, cur, rc, r_dest=cur)

    if pin_dest:
        pb.pin(cur)
    return cur


# ---------------------------------------------------------------------------
# Number Theory: Miller-Rabin + Pollard-Brent Rho Factorization
# ---------------------------------------------------------------------------


def _sieve_primes(limit: int) -> List[int]:
    is_prime = bytearray([1]) * (limit + 1)
    is_prime[0] = is_prime[1] = 0
    for p in range(2, int(limit**0.5) + 1):
        if is_prime[p]:
            is_prime[p * p : limit + 1 : p] = bytearray(len(range(p * p, limit + 1, p)))
    return [i for i in range(2, limit + 1) if is_prime[i]]


PRIMES_10K: List[int] = _sieve_primes(10000)

_MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin primality test for all 64-bit unsigned integers."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in _MR_BASES:
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_rho(n: int, rng: random.Random) -> int:
    if n % 2 == 0:
        return 2
    while True:
        c = rng.randrange(1, n)
        y = rng.randrange(1, n)
        m = 128
        g = 1
        r = 1
        q = 1
        ys = y
        x = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = (q * abs(x - y)) % n
                g = math.gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
                if g > 1:
                    break
        if g != n:
            return g


_FACTOR_CACHE: Dict[int, Dict[int, int]] = {}


def factorize(n: int) -> Dict[int, int]:
    """Return prime factorization {prime: exponent} for n >= 1 (up to 64-bit)."""
    if n <= 1:
        return {}
    cached = _FACTOR_CACHE.get(n)
    if cached is not None:
        return dict(cached)

    orig = n
    factors: Dict[int, int] = {}
    for p in PRIMES_10K:
        if p * p > n:
            break
        if n % p == 0:
            cnt = 0
            while n % p == 0:
                n //= p
                cnt += 1
            factors[p] = cnt

    if n > 1:
        rng = random.Random(0x9E3779B97F4A7C15 ^ n)
        stack = [n]
        while stack:
            m = stack.pop()
            if m <= 1:
                continue
            if is_prime(m):
                factors[m] = factors.get(m, 0) + 1
            else:
                d = _pollard_rho(m, rng)
                stack.append(d)
                stack.append(m // d)

    _FACTOR_CACHE[orig] = dict(factors)
    return factors


# ---------------------------------------------------------------------------
# Chu-Liu / Edmonds Minimum Spanning Arborescence
# ---------------------------------------------------------------------------


def edmonds_arborescence(
    root: int,
    nodes: Sequence[int],
    edges: Sequence[Tuple[int, int, float, object]],
) -> Dict[int, Tuple[int, int, float, object]]:
    """
    Find minimum-weight directed spanning arborescence rooted at `root`.
    Each edge is (u, v, weight, payload). Returns {v: winning_original_edge}.
    """
    best_by_pair: Dict[Tuple[int, int], Tuple[int, int, float, object]] = {}
    for e in edges:
        u, v, w, _ = e
        if v == root or u == v:
            continue
        prev = best_by_pair.get((u, v))
        if prev is None or w < prev[2]:
            best_by_pair[(u, v)] = e

    orig_edges = list(best_by_pair.values())
    indexed_edges = [(u, v, float(w), idx) for idx, (u, v, w, _) in enumerate(orig_edges)]
    next_super = max(nodes) + 1

    def solve(
        cur_nodes: List[int],
        cur_edges: List[Tuple[int, int, float, int]],
    ) -> Dict[int, int]:
        nonlocal next_super
        # Deduplicate parallel edges on contracted graph keeping min weight
        best_uv: Dict[Tuple[int, int], Tuple[int, int, float, int]] = {}
        in_best: Dict[int, Tuple[int, int, float, int]] = {}
        for u, v, w, eid in cur_edges:
            if v == root or u == v:
                continue
            prev = best_uv.get((u, v))
            if prev is None or w < prev[2]:
                best_uv[(u, v)] = (u, v, w, eid)
        dedup = list(best_uv.values())

        for e in dedup:
            u, v, w, eid = e
            prev = in_best.get(v)
            if prev is None or w < prev[2]:
                in_best[v] = e

        # Detect a cycle among chosen incoming edges
        state: Dict[int, int] = {}  # 0=visiting, 1=done
        cycle_nodes: Optional[List[int]] = None
        for start in cur_nodes:
            if start == root or start in state:
                continue
            path: List[int] = []
            pos: Dict[int, int] = {}
            cur = start
            while cur != root and state.get(cur) != 1:
                if cur in pos:
                    cycle_nodes = path[pos[cur] :]
                    break
                pos[cur] = len(path)
                path.append(cur)
                cur = in_best[cur][0]
            for x in path:
                state[x] = 1
            if cycle_nodes is not None:
                break

        if cycle_nodes is None:
            return {v: in_best[v][3] for v in cur_nodes if v != root}

        c_set = set(cycle_nodes)
        s_node = next_super
        next_super += 1

        new_nodes = [v for v in cur_nodes if v not in c_set] + [s_node]
        new_edges: List[Tuple[int, int, float, int]] = []
        edge_to_v_in_cycle: Dict[int, int] = {}

        for u, v, w, eid in dedup:
            u_in = u in c_set
            v_in = v in c_set
            if u_in and v_in:
                continue
            if not u_in and v_in:
                edge_to_v_in_cycle[eid] = v
                new_edges.append((u, s_node, w - in_best[v][2], eid))
            elif u_in and not v_in:
                new_edges.append((s_node, v, w, eid))
            else:
                new_edges.append((u, v, w, eid))

        sub = solve(new_nodes, new_edges)
        enter_eid = sub[s_node]
        enter_v = edge_to_v_in_cycle[enter_eid]

        res: Dict[int, int] = {}
        for v in cur_nodes:
            if v == root or v in c_set:
                continue
            res[v] = sub[v]
        for v in cycle_nodes:
            res[v] = enter_eid if v == enter_v else in_best[v][3]
        return res

    chosen_eids = solve(list(nodes), indexed_edges)
    return {v: orig_edges[eid] for v, eid in chosen_eids.items()}


# ---------------------------------------------------------------------------
# Dead-Code & Early-Cover Cleanup
# ---------------------------------------------------------------------------


def dead_code_cleanup(
    starting_values: Sequence[int],
    targets: Sequence[int],
    value_limit: int,
    program: List[List],
    n_registers: int = 48,
) -> List[List]:
    """Remove unused instructions and trailing steps after all targets are covered."""
    if not program:
        return []

    target_set = set(targets)
    covered = set(starting_values) & target_set
    if len(covered) == len(target_set):
        return []

    regs: List[Optional[int]] = [None] * n_registers
    # Track which instruction index produced current value in each register (-1 for start)
    prod_step: List[Optional[int]] = [None] * n_registers
    for idx, val in enumerate(starting_values):
        regs[idx] = val
        prod_step[idx] = -1

    # Step 1: truncate as soon as all targets are covered and record parent DAG
    n_steps = len(program)
    parents: List[Tuple[Optional[int], Optional[int]]] = [(-1, -1)] * n_steps
    first_cover_step: List[int] = []
    trunc_len = n_steps

    for step, (op, i, j, d) in enumerate(program):
        vi = regs[i]
        vj = regs[j]
        assert vi is not None and vj is not None
        if op == "+":
            res = vi + vj
        elif op == "-":
            res = vi - vj
        elif op == "*":
            res = vi * vj
        else:
            res = vi // vj

        parents[step] = (prod_step[i], prod_step[j])
        regs[d] = res
        prod_step[d] = step
        if res in target_set and res not in covered:
            covered.add(res)
            first_cover_step.append(step)
            if len(covered) == len(target_set):
                trunc_len = step + 1
                break

    # Step 2: backward liveness from all first_cover_step instructions
    keep = [False] * trunc_len
    stack = list(first_cover_step)
    while stack:
        s = stack.pop()
        if s < 0 or keep[s]:
            continue
        keep[s] = True
        p1, p2 = parents[s]
        if p1 is not None and p1 >= 0:
            stack.append(p1)
        if p2 is not None and p2 >= 0:
            stack.append(p2)

    cleaned = [program[s] for s in range(trunc_len) if keep[s]]
    if len(cleaned) == len(program):
        return program

    ok, _, _ = verify_program(list(starting_values), list(targets), value_limit, cleaned, n_registers)
    return cleaned if ok else program
