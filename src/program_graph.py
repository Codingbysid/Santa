"""Value/recipe graph extraction and structural fingerprints for programs."""

from __future__ import annotations

import hashlib
import json
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

Recipe = Tuple[str, int, int, int]  # (op, a, b, v) with a,b value-normalized


def _norm_recipe(op: str, a: int, b: int, v: int) -> Recipe:
    if op in ("+", "*") and a > b:
        a, b = b, a
    return (op, a, b, v)


def apply_op(op: str, a: int, b: int) -> Optional[int]:
    if op == "+":
        return a + b
    if op == "-":
        if a <= b:
            return None
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        if b == 0 or a % b != 0:
            return None
        return a // b
    return None


def trace_program(
    starts: Sequence[int],
    program: Sequence[Sequence],
    n_registers: int,
) -> Tuple[Optional[List[Recipe]], Set[int], List[Optional[int]]]:
    """Replay program; return (recipes, value_set, final_regs) or (None, …) on failure."""
    regs: List[Optional[int]] = [None] * n_registers
    for i, v in enumerate(starts):
        regs[i] = v
    recipes: List[Recipe] = []
    values: Set[int] = set(starts)
    for inst in program:
        if not isinstance(inst, list) or len(inst) != 4:
            return None, values, regs
        op, i, j, d = inst
        if not (isinstance(i, int) and isinstance(j, int) and isinstance(d, int)):
            return None, values, regs
        if not (0 <= i < n_registers and 0 <= j < n_registers and 0 <= d < n_registers):
            return None, values, regs
        a, b = regs[i], regs[j]
        if a is None or b is None:
            return None, values, regs
        res = apply_op(op, a, b)
        if res is None:
            return None, values, regs
        regs[d] = res
        values.add(res)
        recipes.append(_norm_recipe(op, a, b, res))
    return recipes, values, regs


def recipe_set(
    starts: Sequence[int],
    program: Sequence[Sequence],
    n_registers: int,
) -> Optional[FrozenSet[Recipe]]:
    recipes, _, _ = trace_program(starts, program, n_registers)
    if recipes is None:
        return None
    return frozenset(recipes)


def value_set(
    starts: Sequence[int],
    program: Sequence[Sequence],
    n_registers: int,
) -> Optional[FrozenSet[int]]:
    recipes, vals, _ = trace_program(starts, program, n_registers)
    if recipes is None:
        return None
    return frozenset(vals)


def structural_fingerprint(
    starts: Sequence[int],
    program: Sequence[Sequence],
    n_registers: int,
) -> Optional[Dict[str, object]]:
    recipes, vals, _ = trace_program(starts, program, n_registers)
    if recipes is None:
        return None
    rec = frozenset(recipes)
    return {
        "length": len(program),
        "n_values": len(vals),
        "n_recipes": len(rec),
        "value_hash": _hash_int_set(vals - set(starts)),
        "recipe_hash": _hash_recipes(rec),
        "values": vals,
        "recipes": rec,
    }


def structural_key(
    starts: Sequence[int],
    program: Sequence[Sequence],
    n_registers: int,
) -> Optional[str]:
    """Dedup key: normalized recipe graph + intermediate value set (not register layout)."""
    fp = structural_fingerprint(starts, program, n_registers)
    if fp is None:
        return None
    payload = {
        "vh": fp["value_hash"],
        "rh": fp["recipe_hash"],
        "L": fp["length"],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:24]


def diversity_distance(fp_a: Dict[str, object], fp_b: Dict[str, object]) -> float:
    """Jaccard distance on recipes and intermediate values (higher = more diverse)."""
    ra: FrozenSet[Recipe] = fp_a["recipes"]  # type: ignore[assignment]
    rb: FrozenSet[Recipe] = fp_b["recipes"]  # type: ignore[assignment]
    va: FrozenSet[int] = fp_a["values"]  # type: ignore[assignment]
    vb: FrozenSet[int] = fp_b["values"]  # type: ignore[assignment]
    rec_u = len(ra | rb) or 1
    val_u = len(va | vb) or 1
    rec_j = len(ra & rb) / rec_u
    val_j = len(va & vb) / val_u
    return 1.0 - 0.6 * rec_j - 0.4 * val_j


def _hash_int_set(vals: Set[int]) -> str:
    h = hashlib.sha256()
    for v in sorted(vals):
        h.update(str(v).encode())
        h.update(b",")
    return h.hexdigest()[:16]


def _hash_recipes(recipes: FrozenSet[Recipe]) -> str:
    h = hashlib.sha256()
    for r in sorted(recipes):
        h.update(f"{r[0]}:{r[1]}:{r[2]}:{r[3]};".encode())
    return h.hexdigest()[:16]


def program_hash(program: Sequence[Sequence]) -> str:
    raw = json.dumps(program, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def input_hash(
    starts: Sequence[int],
    targets: Sequence[int],
    value_limit: int,
    n_registers: int,
) -> str:
    payload = {
        "s": list(starts),
        "t": sorted(set(targets)),
        "L": int(value_limit),
        "r": int(n_registers),
    }
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode()
    ).hexdigest()[:16]
