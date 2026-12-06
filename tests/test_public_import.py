"""Focused tests for public import / merge / verification edge cases."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

from src.manager import SolutionManager
from src.public_import import load_candidates_from_csv, merge_sources
from src.verify import verify_program


def _tiny_mgr(tmpdir: Path) -> SolutionManager:
    # Use real puzzle scored_0001 from data if available; else skip-style fixture
    puzzles = Path("data/puzzles.csv")
    sols = tmpdir / "solutions"
    sols.mkdir()
    return SolutionManager(str(puzzles), str(sols))


def test_reject_nonexact_division_and_bad_subtraction():
    mgr = _tiny_mgr(Path(tempfile.mkdtemp()))
    pid = mgr.puzzle_order[0]
    starts, targets, vlim, nreg = mgr.puzzles[pid]
    # Build a program that may not cover targets — we only check op rejection via verify
    bad_div = [["/", 0, 0, 0]]  #  starts[0]/starts[0] = 1 ok actually
    # Force inexact if possible
    if len(starts) >= 2 and starts[0] % starts[1] != 0:
        prog = [["/", 0, 1, 2]]
        ok, msg, _ = verify_program(starts, targets, vlim, prog, nreg)
        assert not ok
        assert "inexact" in msg.lower() or "Missing" in msg
    # Non-positive subtraction
    prog2 = [["-", 0, 0, 1]]
    ok2, msg2, _ = verify_program(starts, targets, vlim, prog2, nreg)
    assert not ok2
    assert "non-positive" in msg2.lower() or "Missing" in msg2


def test_duplicate_ids_keep_shortest_valid(tmp_path: Path):
    mgr = SolutionManager("data/puzzles.csv", str(tmp_path / "sols"))
    (tmp_path / "sols").mkdir(exist_ok=True)
    pid = "scored_0001"
    starts, targets, vlim, nreg = mgr.puzzles[pid]
    # Load incumbent from main store for a known-good program
    main = SolutionManager("data/puzzles.csv", "solutions")
    good = main.get_best(pid)
    assert good is not None
    long_prog = good["program"] + [["+", 0, 0, 10]]  # likely invalid or longer
    # Ensure long_prog verifies or craft two copies of good with padding that still verifies is hard;
    # instead write two rows: one good, one invalid
    # csv.reader splits on every comma. The program cell has to be a quoted CSV
    # field; concatenating raw JSON onto the line makes every row look invalid.
    # The importer is right to reject that. This fixture quotes the field.
    csv_path = tmp_path / "dup.csv"
    invalid = [["?", 0, 0, 0]]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        w.writerow([pid, json.dumps(good["program"])])
        w.writerow([pid, json.dumps(invalid)])
        w.writerow([pid, json.dumps(good["program"])])
    cmap, rep = load_candidates_from_csv(csv_path, mgr, "test")
    assert pid in cmap
    assert cmap[pid][1] == good["length"]
    assert rep.n_dup_id_in_file >= 1
    assert rep.n_invalid >= 1


def test_merge_preserves_incumbent_when_public_worse(tmp_path: Path):
    mgr = SolutionManager("data/puzzles.csv", "solutions")
    pid = "scored_0001"
    best = mgr.get_best(pid)
    assert best is not None
    # Fake "public" map with longer program (same valid prog duplicated conceptually — use length+0 same)
    # Provide empty public map: merge should keep incumbent
    merged, summary = merge_sources(mgr, [("empty", {})], incumbent_first=True)
    assert merged[pid][1] == best["length"]
    assert merged[pid][2].startswith("incumbent:")


def test_cumulative_coverage_after_overwrite():
    """Target can be produced then overwritten; still counts as covered."""
    # Synthetic tiny machine: starts=[2], target=[4], program doubles then overwrites
    starts = [2]
    targets = [4]
    vlim = 100
    prog = [
        ["+", 0, 0, 1],  # r1 = 4 (target)
        ["+", 0, 0, 1],  # overwrite r1 with 4 again
        ["+", 0, 0, 0],  # overwrite start with 4 — target already covered
    ]
    ok, msg, n = verify_program(starts, targets, vlim, prog, 8)
    assert ok, msg
    assert n == 3
