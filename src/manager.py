"""Best-solution store and submission exporter for Santa 2026 - The Elf Calculator."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from src.verify import score_submission, verify_program
except ImportError:
    _SRC_DIR = Path(__file__).resolve().parent
    if str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))
    from verify import score_submission, verify_program

CELL_BYTE_LIMIT = 131072


class SolutionManager:
    """Manages per-puzzle best verified programs under solutions/<puzzle_id>.json."""

    def __init__(
        self,
        puzzles_csv: str = "data/puzzles.csv",
        solutions_dir: str = "solutions",
    ) -> None:
        self.puzzles_csv = str(puzzles_csv)
        self.solutions_dir = Path(solutions_dir)
        self.solutions_dir.mkdir(parents=True, exist_ok=True)
        self.puzzle_order: List[str] = []
        self.puzzles: Dict[str, Tuple[List[int], List[int], int, int]] = {}
        self._load_puzzles()

    def _load_puzzles(self) -> None:
        with open(self.puzzles_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pid = row["id"]
                self.puzzle_order.append(pid)
                self.puzzles[pid] = (
                    json.loads(row["starting_values"]),
                    json.loads(row["targets"]),
                    int(row["value_limit"]),
                    int(row["registers"]),
                )

    def _solution_path(self, puzzle_id: str) -> Path:
        return self.solutions_dir / f"{puzzle_id}.json"

    def get_best(self, puzzle_id: str) -> Optional[Dict]:
        """Return stored best solution dict for puzzle_id, or None if not stored."""
        path = self._solution_path(puzzle_id)
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def submit_candidate(
        self,
        puzzle_id: str,
        program: List[List],
        source: str = "unknown",
    ) -> Tuple[bool, str, Optional[int], int]:
        """
        Validate candidate program and store it iff valid and strictly shorter
        than any existing solution.

        Returns (accepted, status_msg, old_length, new_length).
        """
        if puzzle_id not in self.puzzles:
            return False, f"Unknown puzzle_id: {puzzle_id}", None, -1

        existing = self.get_best(puzzle_id)
        old_len: Optional[int] = existing["length"] if existing is not None else None

        try:
            prog_str = json.dumps(program, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            return False, f"JSON serialization error: {exc}", old_len, -1

        if len(prog_str.encode("utf-8")) > CELL_BYTE_LIMIT:
            return False, "Exceeds 128 KiB cell limit", old_len, -1

        starts, targets, vlim, nreg = self.puzzles[puzzle_id]
        ok, msg, new_len = verify_program(starts, targets, vlim, program, nreg)
        if not ok:
            return False, msg, old_len, -1

        if old_len is not None and new_len >= old_len:
            return False, "NOT_SHORTER", old_len, new_len

        payload = {
            "id": puzzle_id,
            "length": new_len,
            "source": source,
            "program": program,
        }
        target_path = self._solution_path(puzzle_id)
        tmp_path = self.solutions_dir / f".{puzzle_id}.{os.getpid()}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp_path, target_path)

        status = "INITIALIZED" if old_len is None else "IMPROVED"
        return True, status, old_len, new_len

    def init_from_submission(
        self,
        sub_csv: str = "data/sample_submission.csv",
        source: str = "sample_submission",
    ) -> Dict[str, int]:
        """Initialize solutions/ from an existing submission CSV without overwriting better ones."""
        counts = {"initialized": 0, "improved": 0, "kept_existing": 0, "invalid": 0}
        with open(sub_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pid = row["id"]
                prog = json.loads(row["program"])
                accepted, msg, _, _ = self.submit_candidate(pid, prog, source=source)
                if accepted:
                    if msg == "INITIALIZED":
                        counts["initialized"] += 1
                    else:
                        counts["improved"] += 1
                elif msg == "NOT_SHORTER":
                    counts["kept_existing"] += 1
                else:
                    counts["invalid"] += 1
                    raise ValueError(f"{pid} invalid in {sub_csv}: {msg}")
        return counts

    def total_score(self) -> Tuple[int, int, Dict[str, int]]:
        """Return (total_length, solved_count, lengths_by_id)."""
        lengths: Dict[str, int] = {}
        total = 0
        for pid in self.puzzle_order:
            best = self.get_best(pid)
            if best is not None:
                length = int(best["length"])
                lengths[pid] = length
                total += length
        return total, len(lengths), lengths

    def export_submission(self, out_csv: str = "submission.csv") -> int:
        """Write a strictly valid Kaggle submission CSV and re-verify every row."""
        missing = [pid for pid in self.puzzle_order if self.get_best(pid) is None]
        if missing:
            raise RuntimeError(
                f"Cannot export submission: missing {len(missing)} puzzle(s), e.g. {missing[:5]}"
            )

        out_path = Path(out_csv)
        tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp"
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "program"])
            for pid in self.puzzle_order:
                best = self.get_best(pid)
                assert best is not None
                prog_str = json.dumps(best["program"], separators=(",", ":"))
                writer.writerow([pid, prog_str])
        os.replace(tmp_path, out_path)

        return score_submission(self.puzzles_csv, str(out_path))


_DEFAULT_MANAGER: Optional[SolutionManager] = None


def get_default_manager() -> SolutionManager:
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        _DEFAULT_MANAGER = SolutionManager()
    return _DEFAULT_MANAGER


def init_from_submission(
    sub_csv: str = "data/sample_submission.csv",
    source: str = "sample_submission",
) -> Dict[str, int]:
    return get_default_manager().init_from_submission(sub_csv=sub_csv, source=source)


def submit_candidate(
    puzzle_id: str,
    program: List[List],
    source: str = "unknown",
) -> Tuple[bool, str, Optional[int], int]:
    return get_default_manager().submit_candidate(puzzle_id, program, source=source)


def get_best(puzzle_id: str) -> Optional[Dict]:
    return get_default_manager().get_best(puzzle_id)


def get_stats() -> Tuple[int, int, Dict[str, int]]:
    return get_default_manager().total_score()


def export_submission(out_csv: str = "submission.csv") -> int:
    return get_default_manager().export_submission(out_csv=out_csv)


def main() -> None:
    parser = argparse.ArgumentParser(description="Santa 2026 Best-Solution Manager")
    parser.add_argument(
        "--init",
        nargs="?",
        const="data/sample_submission.csv",
        default=None,
        help="Initialize solutions/ from a submission CSV (default: data/sample_submission.csv)",
    )
    parser.add_argument("--stats", action="store_true", help="Print current solution store stats")
    parser.add_argument("--export", default=None, help="Export and verify submission CSV path")
    parser.add_argument("--puzzles", default="data/puzzles.csv", help="Path to puzzles.csv")
    parser.add_argument("--solutions-dir", default="solutions", help="Solutions directory")
    args = parser.parse_args()

    mgr = SolutionManager(puzzles_csv=args.puzzles, solutions_dir=args.solutions_dir)

    if args.init is not None:
        counts = mgr.init_from_submission(args.init)
        print(f"Init from {args.init}: {counts}")

    if args.stats or (args.init is None and args.export is None):
        total, solved, lengths = mgr.total_score()
        avg = (total / solved) if solved else 0.0
        print(
            f"Solutions store: {solved}/{len(mgr.puzzle_order)} puzzles | "
            f"Total score: {total:,} | Mean: {avg:.2f}"
        )

    if args.export is not None:
        score = mgr.export_submission(args.export)
        print(f"Exported {args.export} | Verified score: {score:,}")


if __name__ == "__main__":
    main()
