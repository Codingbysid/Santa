"""One new intermediate inside a short window, through the production optimizer."""

from __future__ import annotations

from src.program_graph import apply_op
from src.verify import verify_program
from src.window_one import _backward_novels, _prepare_window, optimize_windows


def _program_values(starts, program, nreg):
    regs = [None] * nreg
    for i, v in enumerate(starts):
        regs[i] = v
    seen = set(starts)
    for op, i, j, d in program:
        res = apply_op(op, regs[i], regs[j])
        regs[d] = res
        seen.add(res)
    return seen


def test_one_new_intermediate_shortens_when_closed_values_cannot():
    # 24 via 4, 8, 16 takes four adds. 6 is not in that value set, and
    # 4 = 2+2, 6 = 4+2, 24 = 6*4 is three instructions.
    starts = [2]
    targets = [24]
    program = [
        ["+", 0, 0, 1],  # 4
        ["+", 1, 1, 2],  # 8
        ["+", 2, 2, 3],  # 16
        ["+", 3, 2, 4],  # 24
    ]
    closed = optimize_windows(
        starts, targets, 1000, 8, program,
        spans=(4,), allow_novel=False, per_window_sec=1.0, overall_sec=2.0,
    )
    assert closed["verified_improvements"] == 0

    found = optimize_windows(
        starts, targets, 1000, 8, program,
        spans=(3, 4, 5, 6), allow_novel=True, per_window_sec=1.0, overall_sec=2.0,
    )
    assert found["verified_improvements"] == 1
    gain = found["gains"][0]
    assert gain["after_len"] < gain["before_len"]
    ok, msg, n = verify_program(starts, targets, 1000, gain["after_program"], 8)
    assert ok, msg
    assert n == gain["after_len"]
    assert 6 in _program_values(starts, gain["after_program"], 8)
    assert 6 not in _program_values(starts, program, 8)


def test_suffix_register_is_a_required_live_out():
    starts = [2]
    targets = [8]
    # Window [0, 2) writes r1. The suffix reads r1, so that register must keep 4? 
    # Instruction 2 reads r1 (value 4) and r1 again.
    program = [
        ["+", 0, 0, 1],  # 4
        ["+", 1, 0, 1],  # 6
        ["+", 1, 1, 2],  # 12, reads r1
    ]
    info = _prepare_window(starts, targets, program, 8, 0, 2)
    assert info is not None
    assert 1 in info["required"]
    assert info["required"][1] == 6


def test_novel_ranking_is_deterministic():
    goals = [24]
    pool = [2, 4, 8, 16]
    known = set(pool)
    a = _backward_novels(goals, pool, known, 1000, 5)
    b = _backward_novels(goals, pool, known, 1000, 5)
    assert a == b
    assert a
