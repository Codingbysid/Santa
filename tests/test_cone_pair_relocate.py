"""Tests for 2-target cone pair extraction and co-synthesis."""

from __future__ import annotations

from src.cone_pair_relocate import extract_pair_cones, optimize_puzzle_cone_pairs
from src.cone_relocate import optimize_puzzle_cones
from src.verify import verify_program


def test_extract_pair_cones_captures_shared_exclusive_subcone():
    # r0=2, r1=3.
    # 0: r2 = 2*3 = 6  (exclusive ancestor ONLY of t1 and t2 -> k_shared=1!)
    # 1: r3 = 6*6 = 36 (t1, single k1=1)
    # 2: r4 = 6+2 = 8  (t2's branch)
    # 3: r5 = 8*3 = 24 (t2, single k2=2)
    # 4: r6 = 3+3 = 6? No, 4: r6 = 2+3 = 5 (t3, independent, k_shared with t1/t2 = 0)
    starts = [2, 3]
    targets = [36, 24, 5]
    program = [
        ["*", 0, 1, 2],  # 0: 6 (shared by t1 and t2 ONLY)
        ["*", 2, 2, 3],  # 1: 36 (t1)
        ["+", 2, 0, 4],  # 2: 8
        ["*", 4, 1, 5],  # 3: 24 (t2)
        ["+", 0, 1, 6],  # 4: 5 (t3)
    ]
    assert verify_program(starts, targets, 1000, program, 8)[0]

    pairs = extract_pair_cones(starts, targets, program, 8)
    by_pair = {tuple(sorted((t1, t2))): (cp, k1, k2, k_sh) for t1, t2, cp, k1, k2, k_sh in pairs}
    cp, k1, k2, k_sh = by_pair[(24, 36)]
    assert k_sh == 1
    assert cp == [0, 1, 2, 3]
    assert 4 not in cp
    # Pairs involving t3=5 have k_shared == 0.
    assert by_pair[(5, 36)][3] == 0
    assert by_pair[(5, 24)][3] == 0


def test_cone_pair_shared_latent_ancestor_shortens_program():
    # starts = [2, 3, 5, 7].
    # T1 = 100 = 98 + 2 (or 49*2 + 2 -> no, make X = 98 = 7*7*2 = 2 ops!
    # Wait: if X=98 takes 2 ops, then T1 = 98+3 = 101 and T2 = 98+5 = 103 take 4 ops total (X + T1 + T2)!
    # Original program builds T1=101 in 3 ops (5*5=25, 25*4? no 25*3=75? Try 7*5=35, 35*3=105, 105-4?):
    # Simpler: T1 = 101 via 3*3=9, 9*11? Instead use starts = [2, 5, 11, 13], X = 11*13 + 2 = 145? Wait:
    # starts = [2, 3, 5, 7], T1 = 212 = 210+2 (X=210 = 7*5*3*2 takes 3 ops!), T2 = 215 = 210+5:
    # Make X = 11*13 = 143 in 2 ops? Look: starts = [2, 3, 5, 7, 11].
    # X = 11*13? No, X = (11+2) * 7 = 91 (2 ops!).
    #   T1 = 91 * 5 = 455 (1 op from X, total 3 ops with X)
    #   T2 = 91 * 3 = 273 (1 op from X, total 3 ops with X)
    #   Combined with shared X: X (2 ops) + T1 (1 op) + T2 (1 op) = 4 ops!
    # Original independent cones (disjoint, k1=3, k2=3 -> k_pair=6):
    #   T1 = 455 = 5 * 7 * 13: 11+2=13, 13*5=65, 65*7=455 (k1=3)
    #   T2 = 273 = 3 * 7 * 13: 11+2=13, 13*3=39, 39*7=273 (k2=3)
    # Single-target cones each take k=3 -> neither can drop below 3 independently!
    # Pair co-synthesis discovers shared X = 91 = (11+2)*7 -> 4 ops (< 6)!
    starts = [2, 3, 5, 7, 11]
    targets = [455, 273]
    program = [
        ["+", 4, 0, 5],  # 0: 13
        ["*", 5, 2, 5],  # 1: 65
        ["*", 5, 3, 5],  # 2: 455 (T1, k1=3)
        ["+", 4, 0, 6],  # 3: 13
        ["*", 6, 1, 6],  # 4: 39
        ["*", 6, 3, 6],  # 5: 273 (T2, k2=3)
    ]
    assert verify_program(starts, targets, 10000, program, 12)[0]

    # Single-target cone relocation cannot shorten either k=3 cone on its own?
    # Wait: step 2 ends with 455 in r5, and 13 was overwritten by 65 then 455! Wait r5 was overwritten,
    # so at step 3, 13 is NOT live; at step 3, 455 IS live, and 455 * 3 / 5 = 273 (2 ops: 455*3, /5) -> 3+2=5 ops!
    # With pair co-synthesis: finds 4-op shared-ancestor plan (6 -> 4)!
    opt_p, st = optimize_puzzle_cone_pairs(starts, targets, 10000, 12, program)
    assert st["saved"] >= 2
    assert len(opt_p) <= 4
    ok, msg, n = verify_program(starts, targets, 10000, opt_p, 12)
    assert ok and n == len(opt_p), msg


def test_cone_pair_sequential_co_synthesis_shortens_program():
    # starts = [2, 3, 5].
    # T1 = 125 = 5*5*5 (k1=2 ops).
    # T2 = 127 = 125 + 2 (built independently in k2=4 ops: 5*5=25, 25*5=125, 125+2=127 -> wait that's 3 ops: 2+3=5 ops!).
    # Because T1's final node leaves 125 in a register, actually 125 is in r3 after inst 1!
    # Make T1 overwrite a DIFFERENT path or make T1 = 27 (3*3*3, k1=2),
    # T2 = 135 (= 27 * 5) built early BEFORE T1 via 5*5=25, 25*5=125, 125+5=130, 130+5=135 (k2=4)!
    # Wait: if T2 comes BEFORE T1, T2's cone is k2=4, and deleting T2 alone would STILL save 1 op at end via T1*5?
    # Yes! So put T2 BEFORE T1, AND make T1 ONLY useful when both cones are deleted together, e.g.
    # T1 = 27 (0: 3*3=9, 1: 9*3=27) -> overwrites? No, T2 = 5*3=15, 15*3=45, 45*3=135 (k2=3),
    # and T1 = 135 / 5 = 27 (1 op from T2)!
    starts = [3, 5, 7]
    targets = [135, 27]
    program = [
        ["*", 0, 0, 3],  # 0: 9
        ["*", 3, 0, 3],  # 1: 27  (T1, k1=2, overwritten? No, r3=27!)
        ["+", 1, 1, 4],  # 2: 10
        ["*", 4, 0, 4],  # 3: 30
        ["*", 4, 0, 4],  # 4: 90
        ["+", 4, 4, 4],  # 5: 180? Wait: build 135: 30*4+? Easier: 5*3=15, 15+15=30, 30+30=60, 60+60=120, 120+15=135 (k2=5)
    ]
    program = [
        ["*", 1, 0, 3],  # 0: 15 (T2 branch)
        ["+", 3, 3, 4],  # 1: 30
        ["+", 4, 4, 4],  # 2: 60
        ["+", 4, 4, 4],  # 3: 120
        ["+", 4, 3, 4],  # 4: 135 (T2, k2=5)
        ["*", 0, 0, 5],  # 5: 9
        ["*", 5, 0, 5],  # 6: 27  (T1, k1=2)
    ]
    assert verify_program(starts, targets, 10000, program, 12)[0]
    opt_p, st = optimize_puzzle_cone_pairs(starts, targets, 10000, 12, program)
    # T1=27 (2 ops) -> T2=27*5=135 (1 op) = 3 ops total (7 -> 3)!
    assert st["saved"] == 4
    assert len(opt_p) == 3
    ok, msg, n = verify_program(starts, targets, 10000, opt_p, 12)
    assert ok and n == 3, msg
