"""Tests for out-degree-0 target cone extraction and relocation."""

from __future__ import annotations

from src.cone_relocate import (
    extract_target_cones,
    find_best_relocation,
    optimize_puzzle_cones,
)
from src.verify import verify_program


def test_extract_target_cones_excludes_shared_ancestors_and_other_targets():
    # r0=2, r1=3.
    # 0: r2 = 2*3 = 6      (shared ancestor of both targets 12 and 36!)
    # 1: r3 = 6+6 = 12     (target1, out-degree 0, exclusive cone = {1})
    # 2: r4 = 6+2 = 8      (used only by target2)
    # 3: r5 = 6*6 = 36     (target2, out-degree 0? Wait: read by 4 if r6 = 36+8)
    # Instead: 3: r4 = 8+2 = 10, 4: r5 = 10*6 = 60 (target2, exclusive cone = {2, 3, 4}).
    starts = [2, 3]
    targets = [12, 60]
    program = [
        ["*", 0, 1, 2],  # 0: r2 = 6 (shared by inst 1, 2, 4)
        ["+", 2, 2, 3],  # 1: r3 = 12 (target1, cone={1})
        ["+", 2, 0, 4],  # 2: r4 = 8
        ["+", 4, 0, 4],  # 3: r4 = 10
        ["*", 4, 2, 5],  # 4: r5 = 60 (target2, cone={2, 3, 4})
    ]
    assert verify_program(starts, targets, 1000, program, 8)[0]

    cones = extract_target_cones(starts, targets, program, 8)
    by_target = {t: cone for t, _root, cone in cones}
    assert by_target[60] == [2, 3, 4]
    assert by_target[12] == [1]
    # Shared node 0 must NOT appear in either exclusive cone.
    assert 0 not in by_target[60]
    assert 0 not in by_target[12]


def test_cone_relocate_1op_and_2op_and_3op():
    # Case A (k=2 -> 1 op): target1=12 built in 2 ops early (6+6=12 after 2*3=6),
    # while later target2 creates 6 -> actually let target2 create 10, so 12=10+2 (1 op).
    starts_1 = [2, 5]
    targets_1 = [12, 50]
    prog_1 = [
        ["+", 0, 1, 2],  # 0: r2 = 7
        ["+", 2, 1, 2],  # 1: r2 = 12 (target1, k=2)
        ["*", 1, 1, 3],  # 2: r3 = 25
        ["+", 3, 3, 3],  # 3: r3 = 50 (target2) -- Wait 12 from 50? 10 = 5*2!
    ]
    # Use r3 = 5*2 = 10 first so 12 = 10 + 2 in 1 op!
    prog_1 = [
        ["+", 0, 1, 2],  # 0: r2 = 7
        ["+", 2, 1, 2],  # 1: r2 = 12 (target1, k=2)
        ["*", 0, 1, 3],  # 2: r3 = 10
        ["*", 3, 1, 4],  # 3: r4 = 50 (target2)
    ]
    assert verify_program(starts_1, targets_1, 1000, prog_1, 8)[0]
    opt_1, st_1 = optimize_puzzle_cones(starts_1, targets_1, 1000, 8, prog_1)
    assert st_1["saved"] == 1
    assert len(opt_1) == 3
    assert verify_program(starts_1, targets_1, 1000, opt_1, 8)[0]

    # Case B (k=3 -> 2 ops): target1=107 built early in 3 ops?
    # Let starts=[2, 3, 5, 7], target1=353?
    # Build target2 = 50 = (5*5)*2 (2 ops, leaving r4=50 live).
    # Build target1 = 50*7 + 3 = 353 in 2 ops after target2, vs 3 ops early without 50:
    # Early k=3: 7*7=49, 49*7=343 (or 49+2=51, 51*7=357?): try 103 = 50*2 + 3!
    # Early for 103 (3 ops): 7*7=49, 49*2=98, 98+5=103! (k=3!)
    # Later for target2 = 50: 5*5=25, 25*2=50 (r5=50). Then 103 = 50*2 + 3 (2 ops < 3)!
    starts_2 = [2, 3, 5, 7]
    targets_2 = [103, 50]
    prog_2 = [
        ["*", 3, 3, 4],  # 0: 49
        ["*", 4, 0, 4],  # 1: 98
        ["+", 4, 2, 4],  # 2: 103 (target1, k=3)
        ["*", 2, 2, 5],  # 3: 25
        ["*", 5, 0, 5],  # 4: 50 (target2)
    ]
    assert verify_program(starts_2, targets_2, 1000, prog_2, 8)[0]
    opt_2, st_2 = optimize_puzzle_cones(starts_2, targets_2, 1000, 8, prog_2)
    assert st_2["saved"] >= 1
    assert verify_program(starts_2, targets_2, 1000, opt_2, 8)[0]

    # Case C (k=4 -> 3 ops): starts=[2, 3, 5].
    # target2 uses 2 ops to create r3 = 100 = (5*5)*(2+2) -> say 5*5=25, 25+25=50, 50+50=100 (r3=100).
    # Early for target1 = 107 built in k=4 ops via 5*5=25 -> wait keep independent from target2:
    # Early for target1 = 307 in k=4 ops: 5*5=25, 25*5=125, 125+125=250? No, 305=61*5.
    # Let target2 create r3 = 1000 (3 ops: 5*2=10, 10*10=100, 100*10=1000? Wait 1000 doesn't need cone).
    # Then target1 = (1000 * 3) + 5 + 2 = 3007 in 3 ops: z1=1000*3=3000 (F1), z2=3000+5=3005 (F2), 3005+2=3007 (B1)!
    # Whereas early without r3=1000, building target1 = 3007 in k=4 ops:
    #   3*3=9, 9+2=11? No, 3000 = 5*5*5*2*2*2*3 (too many).
    # What about 5*2=10? Can't build 1000 in 1 op. Build 3007 in 4 ops using 5 and 3:
    #   Wait: 1000 = 10*100 takes 3 ops. Instead, target2 builds r3 = 100 = (5+5)*(5+5) in 2 ops:
    #     r4 = 5+5 = 10, r3 = 10*10 = 100.
    #   From r3=100, target1 = 507 = (100*5) + (5+2) -> 3 ops: z1=5+2=7 (F1), z2=100*5=500 (F1)... wait that uses two F1!
    #   Use a 2-step chain: target1 = ((100 * 5) * 3) + 2 = 1502!
    #     From r3=100: z1 = 100*5 = 500 (F1), z2 = 500*3 = 1500 (F2), target1 = 1500+2 = 1502 (B1) -> 3 ops!
    #   Early k=4 (or k=5) without r3=100:
    #     r5 = 5*5 = 25
    #     r5 = 25*5 = 125
    #     r5 = 125*3 = 375
    #     r5 = 375*2 = 750
    #     r5 = 750+750 = 1500
    #     r6 = 1500+2 = 1502 (k=6 ops!)
    #   Verify target1=1502 cannot be built in 1 or 2 ops after target2 ([2, 3, 5, 10, 100]):
    #     max F1 <= 100*100 = 10000; 1502 = 2*751 (751 prime, not in F1!), 1502 +- 100 = 1402, 1602 (neither in F1!),
    #     1502 = 3*500 + 2 -> 500 IS in F1 (=100*5)!! Wait 1502 / 3 is 500 rem 2, wait that's 2 ops: z1=500=100*5, 1502=500*3+2 (needs 500*3=1500 and 1500+2=1502, which IS 3 ops!).
    starts_3 = [2, 3, 5]
    targets_3 = [1502, 100]
    prog_3 = [
        ["*", 2, 2, 5],  # 0: 25
        ["*", 5, 2, 5],  # 1: 125
        ["*", 5, 1, 5],  # 2: 375
        ["*", 5, 0, 5],  # 3: 750
        ["+", 5, 5, 5],  # 4: 1500
        ["+", 5, 0, 6],  # 5: 1502 (target1, k=6)
        ["+", 2, 2, 4],  # 6: 10
        ["*", 4, 4, 3],  # 7: 100 (target2)
    ]
    assert verify_program(starts_3, targets_3, 100000, prog_3, 8)[0]
    opt_3, st_3 = optimize_puzzle_cones(starts_3, targets_3, 100000, 8, prog_3)
    assert st_3["saved"] == 3
    assert len(opt_3) == 5
    assert verify_program(starts_3, targets_3, 100000, opt_3, 8)[0]


def test_cone_relocate_preserves_live_register_when_only_one_dead_reg():
    # nreg = 3: r0=2, r1=3, r2=10 at step 0, and suffix reads ALL THREE registers!
    # So at step 0, dead_regs = [] (cannot splice anything).
    # At step 1 (after suffix overwrites r2 or has only 1 dead reg r2 holding e=10 needed by step 2):
    # Ensure find_best_relocation never emits an invalid 2-op sequence clobbering the sole copy of e.
    starts = [2, 3, 10]
    targets = [100, 14]
    program = [
        ["*", 0, 2, 2],  # r2 = 20 (reads old r2=10, overwrites r2; before this r2 is LIVE!)
        ["+", 1, 2, 2],  # r2 = 23
        ["*", 0, 0, 2],  # r2 = 4 -- Wait: build target 14 safely
    ]
    # Simpler: nreg=3, r0=2 (live forever), r1=3 (live forever), r2=10 (ONLY copy of 10, dead after? Wait if r2 is dead then suffix doesn't read r2!)
    # If r2 IS read by suffix after step s, r2 is NOT in dead_regs[s]!
    # And if r2 is NOT read by suffix (dead!), then can step 2 of the relocated sequence need e=10 (which is ONLY in dead r2)?
    # YES! Step 2 of the relocated sequence itself reads e=10 (from r2)!
    # Test that when |dead|=1 (only r2 is dead) and val_regs[10]={2}, trying to compute 14 = (2+2) + 10
    # using d0=r2 would clobber 10 before Step 2 reads 10, so find_best_relocation MUST reject it (not clobber)!
    short_prog = [
        ["+", 0, 1, 0],  # 0: r0 = 5, reads r0(2), r1(3), overwrites r0; r2(10) NEVER read -> dead at step 0 = [2] ONLY!
        ["+", 0, 1, 1],  # 1: r1 = 8
    ]
    # At step 0: states[0] = [2, 3, 10], dead[0] = [2] (r0 & r1 read by inst 0).
    # Target 14 = (2 + 2) + 10 = 4 + 10 (needs e=10, which is ONLY in r2 = dead[0]!).
    # Wait at step 1: states[1] = [5, 3, 10], dead[1] = [2] (r0, r1 read by inst 1), 14 = 5+5? no, 14 = (3+3)+8? Wait 8 not built yet!
    # At step 2: dead[2] = [0, 1, 2] -> 3 dead regs, so (d0=0, re=2) succeeds at step 2!
    # So test step 0 directly by restricting short_prog to [inst 0] and suffix reading r0 and r1:
    short_only = [
        ["+", 0, 1, 0],  # reads r0, r1
        ["*", 0, 1, 0],  # reads r0, r1 (so dead[0] == [2] ONLY, dead[1] == [0, 2]!)
    ]
    seq, ins_s = find_best_relocation(starts, 1000, 3, short_only, 14, max_ops=2)
    # Must NOT pick ins_s=0 with d0=2 clobbering r2=10; if found, full verify_program MUST pass!
    assert seq is not None
    cand = short_only[:ins_s] + seq + short_only[ins_s:]
    ok, msg, _ = verify_program(starts, [14, 15], 1000, cand, 3)
    assert ok, msg


def test_deep_cone_relocate_4op_f1_mul_plus_f1():
    # starts = [2, 3, 5, 7].
    # Later target2 builds M = 149 (49 -> 147 -> 149, 3 ops) without duplicating any sub-op of target1.
    # target1 = 1201 (prime!) = (3 + 5) * 149 + (2 + 7) = 8 * 149 + 9 takes 4 ops (F1 * M + F1),
    # whereas no <= 3-op sequence builds 1201 from [2, 3, 5, 7, 49, 147, 149].
    starts = [2, 3, 5, 7]
    targets = [1201, 149]
    program = [
        ["*", 2, 2, 4],  # 0: 25
        ["*", 4, 2, 4],  # 1: 125
        ["*", 4, 2, 4],  # 2: 625
        ["+", 4, 4, 4],  # 3: 1250
        ["*", 2, 3, 5],  # 4: 35
        ["-", 4, 5, 4],  # 5: 1215
        ["-", 4, 3, 4],  # 6: 1208
        ["-", 4, 3, 4],  # 7: 1201 (target1, k=8)
        ["*", 3, 3, 6],  # 8: 49
        ["*", 6, 1, 6],  # 9: 147
        ["+", 6, 0, 6],  # 10: 149 (target2, k=3)
    ]
    assert verify_program(starts, targets, 100000, program, 12)[0]

    shallow_prog, shallow_st = optimize_puzzle_cones(
        starts, targets, 100000, 12, program, max_resynth_ops=3, deep=False
    )
    assert shallow_st["saved"] == 0 and len(shallow_prog) == 11

    deep_prog, deep_st = optimize_puzzle_cones(
        starts, targets, 100000, 12, program, max_resynth_ops=6, deep=True, min_cone_k=5
    )
    assert deep_st["saved"] == 4
    assert len(deep_prog) == 7
    ok, msg, n = verify_program(starts, targets, 100000, deep_prog, 12)
    assert ok and n == 7, msg
