"""Solver 1: Shared Signed Base-B, 2-Step Base-B, and Windowed-NAF Solver."""

from __future__ import annotations

from typing import List, Optional, Sequence

from src.solvers.common import (
    BasisSpec,
    ProgramBuilder,
    RegisterExhaustedError,
    dead_code_cleanup,
    execute_plan,
    materialize_basis,
    plan_value,
)
from src.verify import verify_program


def _candidate_specs(value_limit: int) -> List[BasisSpec]:
    specs: List[BasisSpec] = []
    # Base 2 fallback guarantees completeness for tiny value_limits
    if value_limit >= 2:
        specs.append(BasisSpec("B2", "fixed", 2, 1))
    # 1-step fixed bases (unsigned and signed)
    for B in (4, 8, 16, 32, 64, 128):
        if B > value_limit:
            continue
        specs.append(BasisSpec(f"B{B}_u", "fixed", B, B - 1))
        specs.append(BasisSpec(f"B{B}_s", "fixed", B, B // 2))
    # 2-step signed fixed bases
    for B, M in ((128, 8), (256, 16), (512, 16)):
        if B <= value_limit:
            specs.append(BasisSpec(f"B{B}_2s", "fixed", B, B // 2, two_step_M=M))
    # 1-step windowed-NAF (odd digits + powers of 2)
    max_k = min(14, max(1, value_limit.bit_length() - 1))
    for w in (4, 5, 6, 7):
        specs.append(BasisSpec(f"WNAF{w}", "wnaf", 2, (1 << (w - 1)) - 1, w=w, K=max_k))
    # 2-step windowed-NAF
    for w in (8, 9):
        specs.append(
            BasisSpec(f"WNAF{w}_2s", "wnaf", 2, (1 << (w - 1)) - 1, w=w, K=max_k, two_step=True)
        )
    return specs


def solve_base(
    starting_values: Sequence[int],
    targets: Sequence[int],
    value_limit: int,
    n_registers: int = 48,
) -> Optional[List[List]]:
    """Construct all targets using a shared precomputed base/digit table."""
    starts = list(starting_values)
    start_set = set(starts)
    uncovered = sorted({t for t in targets if t not in start_set})
    if not uncovered:
        return []

    best_prog: Optional[List[List]] = None

    for spec in _candidate_specs(value_limit):
        for free_starts in (frozenset(starts), frozenset()):
            try:
                plans = [
                    (t, plan_value(t, spec, value_limit, free_starts=free_starts))
                    for t in uncovered
                ]
            except KeyError:
                continue

            used_consts = set()
            used_starts = set()
            for _, pl in plans:
                used_consts.update(pl.used_consts)
                used_starts.update(pl.used_starts)

            # Need at least 1 scratch register beyond pinned basis + kept starts
            unique_pinned_est = len(used_consts | used_starts)
            if unique_pinned_est >= n_registers:
                continue

            # Quick lower-bound prune against best_prog
            est_ops = max(0, len(used_consts - start_set)) + sum(pl.cost for _, pl in plans)
            if best_prog is not None and est_ops >= len(best_prog):
                # Still could tie/win if intermediates overlap, only skip if clearly worse
                if est_ops - len(uncovered) >= len(best_prog):
                    continue

            try:
                pb = ProgramBuilder(starts, targets, value_limit, n_registers)
                basis_regs = materialize_basis(pb, used_consts, used_starts)
                for t, pl in plans:
                    if t in pb.covered:
                        continue
                    execute_plan(pb, pl, basis_regs)
                cleaned = dead_code_cleanup(starts, targets, value_limit, pb.ops, n_registers)
                ok, _, _ = verify_program(starts, list(targets), value_limit, cleaned, n_registers)
                if ok and (best_prog is None or len(cleaned) < len(best_prog)):
                    best_prog = cleaned
            except (RegisterExhaustedError, ValueError):
                continue

            # If free_starts=starts succeeded, no need to retry without starts unless
            # register pressure failed (handled above)
            break

    return best_prog
