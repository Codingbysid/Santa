"""Window replacement and helper-bundle net-saving checks."""

from __future__ import annotations

from src.verify import verify_program
from src.window_replace import bundle_net_savings, scan_windows, try_replace_window


def test_window_replaces_three_adds_with_a_square():
    starts = [2]
    targets = [16]
    program = [
        ["+", 0, 0, 1],  # 4
        ["+", 1, 1, 2],  # 8
        ["+", 2, 2, 3],  # 16
    ]
    cand = try_replace_window(starts, targets, 1000, 8, program, 1, 3)
    assert cand is not None
    assert len(cand) < len(program)
    ok, msg, n = verify_program(starts, targets, 1000, cand, 8)
    assert ok, msg
    assert n == len(cand)


def test_dead_instruction_window_is_deleted():
    starts = [2]
    targets = [4]
    program = [
        ["+", 0, 0, 1],  # 4, the target
        ["+", 0, 0, 2],  # dead recompute
    ]
    found = scan_windows(starts, targets, 100, 8, program, max_span=1, time_limit=1.0)
    assert found is not None
    cand, _span = found
    ok, msg, n = verify_program(starts, targets, 100, cand, 8)
    assert ok, msg
    assert n == 1


def test_helper_closure_can_replace_a_longer_region():
    # 4 = 2+2 sits outside the chain that builds 36. 9 = 3*3 and 36 = 9*4
    # replace that chain (6, 12, 24, 36) with two instructions.
    starts = [2, 3]
    targets = [36]
    program = [
        ["+", 0, 0, 2],  # 4, outside the 36-chain
        ["+", 1, 1, 3],  # 6
        ["+", 3, 3, 4],  # 12
        ["+", 4, 4, 5],  # 24
        ["+", 5, 4, 6],  # 36 = 24+12
    ]
    report = bundle_net_savings(starts, targets, 1000, 8, program, max_new=16)
    assert report["positive_net"] >= 1, report
    assert report["best_net"] >= 1


def test_connected_helper_is_not_counted_without_a_net_saving():
    # 8 = 4+4 and 4 = 2+2. No new helper replaces that cone more cheaply.
    starts = [2]
    targets = [8]
    program = [
        ["+", 0, 0, 1],
        ["+", 1, 1, 2],
    ]
    report = bundle_net_savings(starts, targets, 1000, 8, program, max_new=8)
    assert report["positive_net"] == 0
    assert report["best_net"] == 0
