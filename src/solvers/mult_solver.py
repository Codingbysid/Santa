"""Solver 3: Multiplicative & BPE Factor-DAG Solver."""

from __future__ import annotations

import collections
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


def _mult_specs(value_limit: int) -> List[BasisSpec]:
    specs: List[BasisSpec] = []
    if 2 <= value_limit < 16:
        specs.append(BasisSpec("B2", "fixed", 2, 1))
    for B in (16, 32, 64):
        if B <= value_limit:
            specs.append(BasisSpec(f"B{B}_s", "fixed", B, B // 2))
    max_k = min(12, max(1, value_limit.bit_length() - 1))
    for w in (5, 6):
        specs.append(BasisSpec(f"WNAF{w}", "wnaf", 2, (1 << (w - 1)) - 1, w=w, K=max_k))
    return specs


def _build_token_multiset(
    n: int,
    factors: Dict[int, int],
    prime_freq: Dict[int, int],
    smooth_limit: int,
    get_plan,
) -> List[int]:
    if n == 1:
        return [1]
    tokens: List[int] = []
    cofactor = 1
    for p, e in sorted(factors.items()):
        if p == 2 and e >= 2:
            pow2 = 1 << e
            if get_plan(pow2).cost <= 1:
                tokens.append(pow2)
                continue
        if p <= smooth_limit or prime_freq.get(p, 0) >= 2:
            tokens.extend([p] * e)
        else:
            cofactor *= p ** e
    if cofactor > 1:
        tokens.append(cofactor)
    return tokens


def solve_mult(
    starting_values: Sequence[int],
    targets: Sequence[int],
    value_limit: int,
    n_registers: int = 48,
) -> Optional[List[List]]:
    """Factor targets and build a shared prime-power & BPE subproduct DAG."""
    starts = list(starting_values)
    start_set = set(starts)
    uncovered = sorted({t for t in targets if t not in start_set})
    if not uncovered:
        return []

    target_factors: Dict[int, Dict[int, int]] = {t: factorize(t) for t in uncovered}
    prime_freq: Dict[int, int] = collections.Counter()
    for t, fs in target_factors.items():
        for p in fs:
            prime_freq[p] += 1

    free_starts = frozenset(starts)
    best_prog: Optional[List[List]] = None

    for spec in _mult_specs(value_limit):
        plan_cache: Dict[int, ValuePlan] = {}

        def get_plan(x: int) -> ValuePlan:
            pl = plan_cache.get(x)
            if pl is None:
                pl = plan_value(x, spec, value_limit, free_starts=free_starts)
                plan_cache[x] = pl
            return pl

        for smooth_limit in (256, 4096, 100000):
            # 1. Choose token multiset per target (direct vs start-divided vs whole-target)
            target_tokens: Dict[int, List[int]] = {}
            for t in uncovered:
                toks = _build_token_multiset(t, target_factors[t], prime_freq, smooth_limit, get_plan)
                best_toks = toks
                best_est = sum(get_plan(x).cost for x in toks) + max(0, len(toks) - 1)

                # Direct whole-target baseline
                direct_cost = get_plan(t).cost
                if direct_cost <= best_est:
                    best_toks = [t]
                    best_est = direct_cost

                # Try dividing by a starting value > 1
                for s in starts:
                    if s > 1 and t % s == 0:
                        rem = t // s
                        if rem == 1:
                            cand = [s]
                        else:
                            cand = [s] + _build_token_multiset(
                                rem, factorize(rem), prime_freq, smooth_limit, get_plan
                            )
                        est = sum(get_plan(x).cost for x in cand) + max(0, len(cand) - 1)
                        if est < best_est:
                            best_est = est
                            best_toks = cand

                target_tokens[t] = sorted(best_toks)

            # 2. Greedy BPE / Re-Pair merging on target_tokens multisets
            recipe: Dict[int, Tuple[int, int]] = {}
            for _ in range(28):
                pair_counts: Dict[Tuple[int, int], int] = collections.Counter()
                for t in uncovered:
                    toks = target_tokens[t]
                    if len(toks) < 2:
                        continue
                    cnt = collections.Counter(toks)
                    uniq = sorted(cnt.keys())
                    for idx_a, a in enumerate(uniq):
                        if cnt[a] >= 2 and a * a <= value_limit:
                            pair_counts[(a, a)] += cnt[a] // 2
                        for b in uniq[idx_a + 1 :]:
                            if a * b <= value_limit:
                                pair_counts[(a, b)] += min(cnt[a], cnt[b])

                if not pair_counts:
                    break
                # Break ties by preferring products that already match a target or smaller product
                target_set_unc = set(uncovered)
                best_pair, best_freq = max(
                    pair_counts.items(),
                    key=lambda kv: (kv[1], 1 if kv[0][0] * kv[0][1] in target_set_unc else 0, -(kv[0][0] * kv[0][1])),
                )
                if best_freq < 2:
                    break

                a, b = best_pair
                prod = a * b
                if prod in recipe:
                    # Already merged earlier; still replace remaining pairs if any
                    pass
                else:
                    if a >= 2 and b >= 2:
                        recipe[prod] = (a, b)
                    else:
                        break

                for t in uncovered:
                    toks = target_tokens[t]
                    if len(toks) < 2:
                        continue
                    if a == b:
                        n_a = toks.count(a)
                        pairs_to_do = n_a // 2
                        if pairs_to_do > 0:
                            new_toks = [x for x in toks if x != a]
                            if n_a % 2 == 1:
                                new_toks.append(a)
                            new_toks.extend([prod] * pairs_to_do)
                            new_toks.sort()
                            target_tokens[t] = new_toks
                    else:
                        n_a = toks.count(a)
                        n_b = toks.count(b)
                        pairs_to_do = min(n_a, n_b)
                        if pairs_to_do > 0:
                            rem_a = pairs_to_do
                            rem_b = pairs_to_do
                            new_toks = []
                            for x in toks:
                                if x == a and rem_a > 0:
                                    rem_a -= 1
                                elif x == b and rem_b > 0:
                                    rem_b -= 1
                                else:
                                    new_toks.append(x)
                            new_toks.extend([prod] * pairs_to_do)
                            new_toks.sort()
                            target_tokens[t] = new_toks

            # 3. Collect all atomic leaves reachable from target_tokens + recipe
            atomic_vals: Set[int] = set()
            seen_nodes: Set[int] = set()

            def collect_leaves(val: int) -> None:
                if val in seen_nodes:
                    return
                seen_nodes.add(val)
                if val in recipe:
                    a, b = recipe[val]
                    collect_leaves(a)
                    collect_leaves(b)
                else:
                    atomic_vals.add(val)

            for t in uncovered:
                for tok in target_tokens[t]:
                    collect_leaves(tok)

            used_consts: Set[int] = set()
            used_starts: Set[int] = set()
            atomic_plans: Dict[int, ValuePlan] = {}
            for x in atomic_vals:
                pl = get_plan(x)
                atomic_plans[x] = pl
                used_consts.update(pl.used_consts)
                used_starts.update(pl.used_starts)

            if len(used_consts | used_starts) >= n_registers - 3:
                continue

            # Compute exact demand counts for caching
            # First order targets greedily by smallest number of tokens / size
            remaining_tgts = list(uncovered)
            ordered_tgts: List[int] = []
            built_sim: Set[int] = set(starts) | used_consts
            while remaining_tgts:
                best_idx = 0
                best_key = None
                for idx, t in enumerate(remaining_tgts):
                    # Count unbuilt tokens
                    unbuilt = sum(1 for tok in target_tokens[t] if tok not in built_sim)
                    key = (unbuilt, len(target_tokens[t]), t)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_idx = idx
                chosen = remaining_tgts.pop(best_idx)
                ordered_tgts.append(chosen)
                for tok in target_tokens[chosen]:
                    built_sim.add(tok)
                built_sim.add(chosen)

            # Count total consumer occurrences of each value (both in targets and in recipe expansions)
            # Only count consumers that will actually evaluate a node once if cached.
            demand: Dict[int, int] = collections.Counter()
            for t in ordered_tgts:
                for tok in target_tokens[t]:
                    demand[tok] += 1
            for p, (a, b) in recipe.items():
                if p in seen_nodes:
                    demand[a] += 1
                    demand[b] += 1

            try:
                pb = ProgramBuilder(starts, targets, value_limit, n_registers)
                basis_regs = materialize_basis(pb, used_consts, used_starts)

                # Track cached registers for multi-use values (excluding basis/starts)
                pinned_cache: Dict[int, int] = {}

                def release_if_done(val: int, reg: int, was_cached: bool) -> None:
                    if val in pinned_cache and demand[val] <= 0:
                        r = pinned_cache.pop(val)
                        pb.unpin(r, 1)

                def eval_node(val: int, consume_demand: bool = True) -> Tuple[int, bool]:
                    """
                    Ensure `val` is in a register and return (reg, should_unpin_temp).
                    If `val` is cached or basis, caller doesn't own a scratch reg.
                    """
                    if consume_demand:
                        demand[val] -= 1

                    # Check pinned cache first
                    if val in pinned_cache:
                        r = pinned_cache[val]
                        return r, False

                    # Check basis or starts already in pb.regs
                    r_existing = pb.find_reg(val)
                    if r_existing is not None:
                        return r_existing, False

                    if val in recipe:
                        a, b = recipe[val]
                        r_a, _ = eval_node(a, consume_demand=True)
                        pb.pin(r_a, 1)
                        r_b, _ = eval_node(b, consume_demand=True)
                        pb.unpin(r_a, 1)
                        # If r_a or r_b became dead cached values, release after emit!
                        r_res = pb.emit("*", r_a, r_b)
                        release_if_done(a, r_a, True)
                        release_if_done(b, r_b, True)
                    else:
                        pl = atomic_plans[val]
                        r_res = execute_plan(pb, pl, basis_regs)

                    if demand[val] > 0 and pb.free_reg_count() >= 5 and val not in basis_regs:
                        pb.pin(r_res, 1)
                        pinned_cache[val] = r_res
                        return r_res, False
                    return r_res, True

                for t in ordered_tgts:
                    if t in pb.covered:
                        # Decrement demand for its tokens? No, skip safely without corrupting cache
                        continue
                    toks = target_tokens[t]
                    if len(toks) == 1:
                        r_t, _ = eval_node(toks[0], consume_demand=True)
                        release_if_done(toks[0], r_t, True)
                        continue

                    # Multiply tokens left-to-right (smallest first)
                    cur_tok = toks[0]
                    r_acc, acc_is_tmp = eval_node(cur_tok, consume_demand=True)
                    pb.pin(r_acc, 1)
                    acc_owns_pin = True
                    # Note: if cur_tok is in pinned_cache, pinning r_acc once more ensures
                    # cur_tok isn't overwritten during the loop; we unpin once at the end!
                    for next_tok in toks[1:]:
                        r_next, _ = eval_node(next_tok, consume_demand=True)
                        # Put product into a fresh register or reuse r_acc only if r_acc is not pinned elsewhere
                        pb.unpin(r_acc, 1)
                        if cur_tok is not None:
                            release_if_done(cur_tok, r_acc, True)
                            cur_tok = None
                        if pb.pin_count[r_acc] == 0:
                            r_acc = pb.emit("*", r_acc, r_next, r_dest=r_acc)
                        else:
                            r_acc = pb.emit("*", r_acc, r_next)
                        release_if_done(next_tok, r_next, True)
                        pb.pin(r_acc, 1)

                    if acc_owns_pin:
                        pb.unpin(r_acc, 1)

                # Unpin any leftover cached regs
                for v, r in list(pinned_cache.items()):
                    pb.unpin(r, 1)

                cleaned = dead_code_cleanup(starts, targets, value_limit, pb.ops, n_registers)
                ok, _, _ = verify_program(starts, list(targets), value_limit, cleaned, n_registers)
                if ok and (best_prog is None or len(cleaned) < len(best_prog)):
                    best_prog = cleaned
            except (RegisterExhaustedError, ValueError):
                continue

    return best_prog
