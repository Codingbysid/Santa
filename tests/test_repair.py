"""Regression tests for scheduler, ancestor edges, helper wiring, and submission checks."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.joint_rebuild import (
    _ancestors,
    reconstruct_incumbent,
    schedule_recipes,
)
from src.recombine_region import improve_puzzle
from src.verify import score_submission, verify_program


def test_ancestors_use_the_producer_live_at_the_read():
    starts = [1]
    program = [
        ["+", 0, 0, 1],
        ["+", 1, 0, 2],
        ["+", 0, 0, 3],
    ]
    assert _ancestors(1, program, starts, 8) == {0, 1}


def test_dead_targets_do_not_accumulate():
    # Two starts occupy two registers. Four independent targets must reuse the third.
    starts = [2, 3]
    chosen = {
        4: ("+", 2, 2, 4),
        6: ("+", 3, 3, 6),
        9: ("*", 3, 3, 9),
        5: ("+", 2, 3, 5),
    }
    diag = {}
    prog = schedule_recipes(starts, chosen, nreg=3, vlim=100, diag=diag)
    assert prog is not None, diag
    assert diag.get("schedule_failure") is None
    assert diag.get("schedule_is_proof") is False
    ok, msg, n = verify_program(starts, [4, 6, 9, 5], 100, prog, 3)
    assert ok, msg
    assert n == 4
    assert diag["peak_live"] <= 3


def test_last_use_may_overwrite_and_repeated_operand_is_one_register():
    starts = [2]
    # 2+2=4, then 4+4=8 using the same register twice, overwriting 4 on its last use.
    chosen = {
        4: ("+", 2, 2, 4),
        8: ("+", 4, 4, 8),
    }
    diag = {}
    prog = schedule_recipes(starts, chosen, nreg=2, vlim=100, diag=diag)
    assert prog is not None, diag
    ok, msg, _ = verify_program(starts, [8], 100, prog, 2)
    assert ok, msg
    # The second instruction reads one register twice.
    assert prog[1][1] == prog[1][2]


def test_chain_needs_only_a_few_live_registers():
    starts = [2]
    chosen = {}
    prev = 2
    targets = []
    for _ in range(6):
        nxt = prev + 2
        chosen[nxt] = ("+", prev, 2, nxt)
        targets.append(nxt)
        prev = nxt
    diag = {}
    prog = schedule_recipes(starts, chosen, nreg=2, vlim=100, diag=diag)
    assert prog is not None, diag
    ok, msg, n = verify_program(starts, targets, 100, prog, 2)
    assert ok, msg
    assert n == 6
    assert diag["peak_live"] <= 2


def test_schedule_failure_does_not_drop_the_incumbent_reference():
    starts = [2]
    program = [["+", 0, 0, 1]]
    # Force a missing dependency so scheduling cannot replace the reference.
    prog, diag = reconstruct_incumbent(starts, [99], 100, 4, program)
    assert prog == program
    assert diag["kept_reference"] is True
    assert diag["schedule_failure"] == "dependency_extraction"


def test_production_path_recovers_a_new_helper():
    starts = [2]
    targets = [24]
    long = [
        ["+", 0, 0, 1],
        ["+", 1, 1, 2],
        ["+", 2, 2, 3],
        ["+", 3, 2, 4],
    ]
    assert verify_program(starts, targets, 1000, long, 8)[0]
    cand, meta = improve_puzzle(
        starts, targets, 1000, 8, long, [], time_limit=4.0, use_bridges=True
    )
    assert cand is not None and len(cand) < len(long), meta
    ok, msg, n = verify_program(starts, targets, 1000, cand, 8)
    assert ok, msg
    assert n == 3
    assert meta.get("new_helpers", 0) > 0


def test_submission_rejects_duplicate_ids_and_bad_header(tmp_path: Path):
    puzzles = tmp_path / "puzzles.csv"
    puzzles.write_text(
        "id,starting_values,targets,value_limit,registers\n"
        'p1,"[2]","[4]",100,4\n',
        encoding="utf-8",
    )
    good = json.dumps([["+", 0, 0, 1]])
    dup = tmp_path / "dup.csv"
    with open(dup, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        w.writerow(["p1", good])
        w.writerow(["p1", good])
    with pytest.raises(ValueError, match="duplicate"):
        score_submission(str(puzzles), str(dup))

    bad_header = tmp_path / "hdr.csv"
    with open(bad_header, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["program", "id"])
        w.writerow([good, "p1"])
    with pytest.raises(ValueError, match="header"):
        score_submission(str(puzzles), str(bad_header))

    missing = tmp_path / "miss.csv"
    missing.write_text("id,program\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        score_submission(str(puzzles), str(missing))


def test_boolean_register_index_is_rejected():
    ok, msg, _ = verify_program([2], [4], 100, [["+", True, False, 1]], 4)
    assert not ok
    assert "boolean" in msg
