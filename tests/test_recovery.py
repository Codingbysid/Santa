"""Known-improvement recovery. Fixtures stay out of the competition solution store."""

from __future__ import annotations

from src.joint_rebuild import bridge_recipes, greedy_rebuild
from src.program_graph import recipe_set
from src.recombine_region import cp_sat_recombine
from src.verify import verify_program


STARTS = [2, 3]
TARGETS = [12, 18]
VLIM = 1000
NREG = 8
# Shared helper 6 = 2*3, then 12 and 18.
SHORT = [["*", 0, 1, 2], ["*", 2, 0, 3], ["*", 2, 1, 4]]
# Builds 6 as 4+2, never as 2*3. One instruction longer than SHORT.
LONG = [
    ["+", 0, 0, 2],
    ["+", 2, 0, 3],
    ["*", 3, 0, 4],
    ["*", 3, 1, 5],
]


def _recipes(prog):
    rs = recipe_set(STARTS, prog, NREG)
    assert rs is not None
    return set(rs)


def setup_module(_):
    ok, msg, n = verify_program(STARTS, TARGETS, VLIM, SHORT, NREG)
    assert ok and n == 3, msg
    ok, msg, n = verify_program(STARTS, TARGETS, VLIM, LONG, NREG)
    assert ok and n == 4, msg


def test_a_original_recipes_in_pool_recovers_short():
    pool = _recipes(SHORT) | _recipes(LONG)
    diag = {}
    prog = cp_sat_recombine(
        STARTS, TARGETS, pool, NREG, VLIM, 3.0, hint_prog=LONG, diag=diag
    )
    assert prog is not None and len(prog) == 3
    assert diag["cp_status"] in ("OPTIMAL", "FEASIBLE")
    assert diag["cp_optimal_for_encoded_pool"] or diag["cp_status"] == "FEASIBLE"
    ok, _, n = verify_program(STARTS, TARGETS, VLIM, prog, NREG)
    assert ok and n == 3
    # Greedy also sees the start-aligned multiply first.
    g = greedy_rebuild(STARTS, set(TARGETS), set(STARTS), pool, NREG, VLIM, budget=4)
    assert g is not None and len(g) == 3


def test_b_withheld_recipes_need_generation():
    long_only = _recipes(LONG)
    # No cross: the duplicated 6 can be shared, but 2*3 stays withheld.
    diag = {}
    prog = cp_sat_recombine(
        STARTS, TARGETS, long_only, NREG, VLIM, 3.0,
        hint_prog=LONG, diag=diag, cross=False,
    )
    assert prog is not None
    assert len(prog) == 4
    assert len(prog) == len(LONG)
    assert len(prog) > len(SHORT)

    # Cross among values the long program already computed invents 2*3=6.
    prog2 = cp_sat_recombine(
        STARTS, TARGETS, long_only, NREG, VLIM, 3.0, hint_prog=LONG, cross=True
    )
    assert prog2 is not None and len(prog2) == 3


def test_b_new_helper_must_be_tied_to_an_output():
    """A short chain uses helper 6, which the long addition chain never builds."""
    starts = [2]
    targets = [24]
    short = [["*", 0, 0, 1], ["+", 1, 0, 2], ["*", 2, 1, 3]]  # 4, 6, 24
    long = [["+", 0, 0, 1], ["+", 1, 1, 2], ["+", 2, 2, 3], ["+", 3, 2, 4]]  # 4, 8, 16, 24
    assert verify_program(starts, targets, 1000, short, 8)[0]
    assert verify_program(starts, targets, 1000, long, 8)[0]
    long_r = recipe_set(starts, long, 8)
    assert long_r is not None
    values = {2} | {r[3] for r in long_r}
    assert 6 not in values
    # Cross cannot see 6. Bare helpers that are not consumed do not rebuild 24 in 3.
    bare = set()
    from src.joint_rebuild import _bounded_helpers

    bare |= _bounded_helpers(values, 1000, max_new=30)
    prog = cp_sat_recombine(
        starts, targets, set(long_r) | bare, 8, 1000, 3.0, hint_prog=long, cross=False
    )
    assert prog is None or len(prog) > 3
    bridged = bridge_recipes(values, set(targets), 1000, max_new=40)
    prog2 = cp_sat_recombine(
        starts, targets, set(long_r) | bridged, 8, 1000, 3.0, hint_prog=long, cross=False
    )
    assert prog2 is not None and len(prog2) == 3
