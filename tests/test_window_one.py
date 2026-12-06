"""One new intermediate inside a short window, through the production optimizer."""

from __future__ import annotations

from src.program_graph import apply_op
from src.verify import verify_program
from src.window_one import (
    _backward_novels,
    _exact_f1_b1_novels,
    _prepare_window,
    optimize_windows,
    try_one_window,
)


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


def test_exact_f1_b1_novels_intersects_and_counts_outputs():
    # entry_pool = [2, 5, 11].
    # F1 contains e.g. 2*5=10, 5+2=7, 11-2=9, 11+5=16, 11*2=22, 5*5=25, etc.
    # Needed outputs: y1 = 100 (= 10*10? no, 1-op from entry_pool: y1=35=7*5 and y2=14=7*2).
    # z = 7 = 5 + 2 is in F1 and produces BOTH 35 (=7*5) and 14 (=7*2) -> touches = 2.
    # z = 4 = 2 + 2 produces 14? (no 4*e=14); 4 produces y3=20 (=4*5) -> touches = 1.
    # z = 999 cannot be built in 1 op from entry_pool -> excluded from F1 cap B1.
    entry_pool = [2, 5, 11]
    known = {2, 5, 11, 35, 14, 20}
    selected, f1_cnt, b1_cnt, c_cnt = _exact_f1_b1_novels(
        [35, 14, 20], entry_pool, known, vlim=1000, cap=64
    )
    assert f1_cnt > 0 and b1_cnt >= c_cnt and c_cnt == len(selected)
    assert 7 in selected
    assert 4 in selected
    assert 999 not in selected
    # 7 touches two outputs (35 and 14), so it ranks ahead of 4 (which touches 20 only).
    assert selected.index(7) < selected.index(4)


def test_f1_b1_recovers_helper_evicted_by_backward_novel_cap():
    # Entry holds r0=2, r1=5, and two unchanged frozen live-out registers r2=100, r3=300.
    # Window [0, 4) computes:
    #   r4 = 2 + 2 = 4   (4)
    #   r4 = 4 + 5 = 9   (9)
    #   r4 = 9 + 5 = 14  (14)  -- wait, can be done with 7=2+5 then 14=7*2 (2 ops) vs 3+ ops!
    # Make a 4-op window producing live-out r4=14 and r5=35 while reading frozen r2, r3 in suffix:
    #   0: 2 + 2 = 4 (r4)
    #   1: 4 + 5 = 9 (r4)
    #   2: 9 + 5 = 14 (r4)
    #   3: 14 * 2 + ... wait, 35 = 7*5. Let original window be:
    #   0: r4 = 2 + 2 = 4
    #   1: r4 = 4 + 5 = 9
    #   2: r4 = 9 + 5 = 14
    #   3: r5 = 14 + 5 + ... no, 4 ops: 2*5=10 (r5), 10+4=14 (r4), 14+5=19, etc.
    # Actually 14 = 7*2 and 35 = 7*5 can be built in 3 ops total using novel z=7=2+5:
    #   7 = 2 + 5 (r6 scratch or r4)
    #   r4 = 7 * 2 = 14
    #   r5 = 7 * 5 = 35
    # Original 4-op window:
    #   r4 = 5 + 5 = 10
    #   r4 = 10 + 2 = 12
    #   r4 = 12 + 2 = 14
    #   r5 = 5 * 5 = 25 -> wait 35 needs 25+10 (5 ops). What if r5=25 (= 5*5) wait then 25 doesn't need 7!
    # What if targets only require 35 (single output) or two outputs:
    # Original 4-op window without 7:
    #   0: r4 = 5 + 5 = 10
    #   1: r6 = 10 + 5 = 15
    #   2: r6 = 15 + 10 = 25
    #   3: r5 = 25 + 10 = 35
    # Suffix reads r2 (100), r3 (300), r5 (35).
    # Replacement using novel z=7 = 2 + 5 (then r5 = 7 * 5 = 35) takes 2 ops (< 4 ops)!
    # Meanwhile frozen r2=100, r3=300 and window value 10 create 2-touch backward helpers
    # like 200 = 300 - 100 = 100 + 100, which evict 7 under backward mode with novel_cap=1!
    starts = [2, 5, 100, 300]
    targets = [35, 400]
    program = [
        ["+", 1, 1, 4],   # 10 (r4)
        ["+", 4, 1, 6],   # 15 (r6)
        ["+", 6, 4, 6],   # 25 (r6)
        ["+", 6, 4, 5],   # 35 (r5)  -- window [0, 4)
        ["+", 2, 3, 7],   # 400 (r7), reads r2 & r3 (so r2, r3 are frozen live-outs!)
        ["+", 5, 7, 7],   # reads r5
    ]
    assert verify_program(starts, targets, 10000, program, 8)[0]

    # Distractor check: backward mode with novel_cap=1 misses the 2-op novel=7 splice
    # because frozen live-outs r2=100, r3=300 yield 2-touch candidate 200=100+100=300-100.
    backward_res = try_one_window(
        starts, targets, 10000, 8, program, 0, 4,
        novel_mode="backward", novel_cap=1, node_cap=800, per_window_sec=0.5,
    )
    assert not backward_res["improved"]

    f1_b1_res = try_one_window(
        starts, targets, 10000, 8, program, 0, 4,
        novel_mode="f1_b1", f1_b1_cap=64, node_cap=800, per_window_sec=0.5,
    )
    assert f1_b1_res["improved"]
    assert f1_b1_res["after_len"] == 4
    ok, msg, n = verify_program(starts, targets, 10000, f1_b1_res["after_program"], 8)
    assert ok and n == 4, msg


def test_relaxed_boundary_resolves_war_hazard_via_suffix_bijection():
    # nreg=3: entry = [100, 3, 5].
    # Original 4-op window [0, 4) sets r0=15, r1=100; suffix reads r0 and r1 -> 115.
    # Under fixed boundary, shuffling {r0:15, r1:100} across only 3 registers needs >1..3 ops,
    # whereas under relaxed boundary 1 op (r2 = r1 * r2 = 15) gives [100, 3, 15],
    # and suffix bijection maps {r0->r2, r1->r0} so full program shrinks from 5 to 2 ops.
    starts = [100, 3, 5]
    targets = [115]
    program = [
        ["+", 0, 1, 1],  # r1 = 103
        ["-", 1, 0, 0],  # r0 = 3
        ["-", 1, 0, 1],  # r1 = 100
        ["*", 0, 2, 0],  # r0 = 15  -- window [0, 4) ends with {r0:15, r1:100}
        ["+", 0, 1, 0],  # r0 = 115 -- suffix reads r0, r1
    ]
    assert verify_program(starts, targets, 10000, program, 3)[0]

    fixed_res = try_one_window(
        starts, targets, 10000, 3, program, 0, 4,
        novel_mode="f1_b1", boundary="fixed", f1_b1_cap=64, node_cap=800, per_window_sec=0.5,
    )
    assert not fixed_res["improved"]

    relaxed_res = try_one_window(
        starts, targets, 10000, 3, program, 0, 4,
        novel_mode="f1_b1", boundary="relaxed", f1_b1_cap=64, node_cap=800, per_window_sec=0.5,
    )
    assert relaxed_res["improved"]
    assert relaxed_res["after_len"] == 2
    ok, msg, n = verify_program(starts, targets, 10000, relaxed_res["after_program"], 3)
    assert ok and n == 2, msg


def test_f2_b1_finds_two_step_novel_chain_missed_by_f1_b1():
    # Entry = [2, 3, 5, 7]. Max value in F1 is 7*7=49, and 107 is prime > 49+7,
    # so 107 cannot be reached via any 1-step F1 cap B1 intermediate in <= 3 ops.
    # In F2 cap B1: z1 = 3*5 = 15 (F1), z2 = 15*7 = 105 (F2\F1), y = 105+2 = 107 (B1) -> 3 ops.
    starts = [2, 3, 5, 7]
    targets = [107]
    program = [
        ["*", 3, 3, 5],  # 49
        ["+", 5, 1, 5],  # 52
        ["*", 5, 0, 5],  # 104
        ["+", 5, 1, 4],  # 107 -- window [0, 4)
        ["+", 4, 0, 4],  # suffix reads r4
    ]
    assert verify_program(starts, targets, 10000, program, 8)[0]

    f1_res = try_one_window(
        starts, targets, 10000, 8, program, 0, 4,
        novel_mode="f1_b1", boundary="fixed", f1_b1_cap=64, node_cap=800, per_window_sec=0.5,
    )
    assert not f1_res["improved"]

    f2_res = try_one_window(
        starts, targets, 10000, 8, program, 0, 4,
        novel_mode="f2_b1", boundary="fixed", f1_b1_cap=64, node_cap=800, per_window_sec=0.5,
    )
    assert f2_res["improved"]
    assert f2_res["after_len"] == 4
    ok, msg, n = verify_program(starts, targets, 10000, f2_res["after_program"], 8)
    assert ok and n == 4, msg
