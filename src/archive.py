"""Structurally diverse per-puzzle variant archive.

Deduplicates by normalized arithmetic value/recipe graphs, not register renaming.
Best incumbent stays in SolutionManager; equal-length and near-best variants live here.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.program_graph import (
    diversity_distance,
    program_hash,
    structural_fingerprint,
    structural_key,
)
from src.verify import verify_program

DEFAULT_MAX_VARIANTS = 8
DEFAULT_MAX_SLACK = 2


class VariantArchive:
    def __init__(
        self,
        path: str | Path,
        max_variants: int = DEFAULT_MAX_VARIANTS,
        max_slack: int = DEFAULT_MAX_SLACK,
    ) -> None:
        self.path = Path(path)
        self.max_variants = max_variants
        self.max_slack = max_slack
        self._lock = threading.Lock()
        self._data: Dict[str, Dict[str, Any]] = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raw = self.path.read_text(encoding="utf-8").strip()
            if raw:
                self._data = json.loads(raw)

    def _atomic_save(self) -> None:
        tmp = self.path.with_suffix(self.path.suffix + f".{os.getpid()}.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, separators=(",", ":"))
        os.replace(tmp, self.path)

    def variants(self, puzzle_id: str) -> List[Dict[str, Any]]:
        return list(self._data.get(puzzle_id, {}).get("variants", []))

    def count(self, puzzle_id: str | None = None) -> int:
        if puzzle_id is not None:
            return len(self.variants(puzzle_id))
        return sum(len(v.get("variants", [])) for v in self._data.values())

    def _fp_of(self, entry: Dict[str, Any], starts: Sequence[int], n_registers: int):
        return structural_fingerprint(starts, entry["program"], n_registers)

    def _min_div(
        self,
        fp: Dict[str, object],
        others: List[Dict[str, Any]],
        starts: Sequence[int],
        n_registers: int,
    ) -> float:
        if not others:
            return 1.0
        dists = []
        for o in others:
            ofp = self._fp_of(o, starts, n_registers)
            if ofp is None:
                continue
            dists.append(diversity_distance(fp, ofp))
        return min(dists) if dists else 1.0

    def consider(
        self,
        puzzle_id: str,
        program: List[List],
        starts: Sequence[int],
        targets: Sequence[int],
        value_limit: int,
        n_registers: int,
        *,
        source: str,
        seed: Optional[int] = None,
        config: Optional[str] = None,
        parent_hash: Optional[str] = None,
        kind: str = "R",
        best_length: Optional[int] = None,
    ) -> Tuple[bool, str]:
        ok, msg, length = verify_program(
            list(starts), list(targets), value_limit, program, n_registers
        )
        if not ok:
            return False, f"invalid:{msg}"

        fp = structural_fingerprint(starts, program, n_registers)
        if fp is None:
            return False, "trace_failed"
        key = structural_key(starts, program, n_registers)
        assert key is not None
        ph = program_hash(program)

        if best_length is not None and length > best_length + 2:
            return False, "too_long"

        is_slack = best_length is not None and length > best_length

        entry = {
            "program": program,
            "length": length,
            "kind": kind,
            "source": source,
            "seed": seed,
            "config": config,
            "parent_hash": parent_hash,
            "program_hash": ph,
            "structural_key": key,
            "value_hash": fp["value_hash"],
            "recipe_hash": fp["recipe_hash"],
            "n_values": fp["n_values"],
            "n_recipes": fp["n_recipes"],
            "verified": True,
        }

        with self._lock:
            slot = self._data.setdefault(puzzle_id, {"variants": []})
            variants: List[Dict[str, Any]] = list(slot["variants"])

            for existing in variants:
                if existing.get("structural_key") == key:
                    return False, "duplicate_structure"
                if existing.get("program_hash") == ph:
                    return False, "duplicate_program"

            if self._min_div(fp, variants, starts, n_registers) < 0.05:
                return False, "near_duplicate"

            useful = [v for v in variants if not (
                best_length is not None and int(v["length"]) > best_length
            )]
            slack = [v for v in variants if best_length is not None and int(v["length"]) > best_length]

            if is_slack:
                pool = slack
                limit = self.max_slack
            else:
                pool = useful
                limit = self.max_variants

            if len(pool) < limit:
                variants.append(entry)
            else:
                # Drop the least-diverse member of the pool if the newcomer is better.
                worst_i = None
                worst_score = None
                for i, v in enumerate(pool):
                    others = [x for j, x in enumerate(pool) if j != i]
                    vfp = self._fp_of(v, starts, n_registers)
                    if vfp is None:
                        score = (-1.0, int(v["length"]))
                    else:
                        score = (self._min_div(vfp, others, starts, n_registers), int(v["length"]))
                    if worst_score is None or score < worst_score:
                        worst_score = score
                        worst_i = i
                assert worst_i is not None and worst_score is not None
                new_div = self._min_div(
                    fp, [x for j, x in enumerate(pool) if j != worst_i], starts, n_registers
                )
                new_score = (new_div, length)
                if new_score <= worst_score:
                    return False, "archive_full"
                drop = pool[worst_i]
                variants = [v for v in variants if v is not drop]
                variants.append(entry)

            slot["variants"] = variants
            self._atomic_save()
            return True, "archived"

    def seed_from_best(
        self,
        puzzle_id: str,
        program: List[List],
        starts: Sequence[int],
        targets: Sequence[int],
        value_limit: int,
        n_registers: int,
        source: str = "incumbent",
    ) -> None:
        self.consider(
            puzzle_id,
            program,
            starts,
            targets,
            value_limit,
            n_registers,
            source=source,
            kind="incumbent",
            best_length=len(program),
        )

    def diversity_stats(self) -> Dict[str, Any]:
        puzzles = 0
        total = 0
        unique_keys = 0
        lengths: List[int] = []
        for slot in self._data.values():
            vs = slot.get("variants", [])
            if not vs:
                continue
            puzzles += 1
            total += len(vs)
            unique_keys += len({v["structural_key"] for v in vs})
            lengths.extend(int(v["length"]) for v in vs)
        return {
            "puzzles_with_variants": puzzles,
            "total_variants": total,
            "unique_structural_keys": unique_keys,
            "mean_variants_per_puzzle": (total / puzzles) if puzzles else 0.0,
            "mean_length": (sum(lengths) / len(lengths)) if lengths else 0.0,
        }
