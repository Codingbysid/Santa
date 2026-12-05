"""Phase 1: freeze and verify the current incumbent solution store."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from src.manager import SolutionManager
from src.verify import verify_program


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_commit(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
    except Exception:
        return "UNKNOWN"


def freeze_baseline(
    puzzles_csv: str = "data/puzzles.csv",
    solutions_dir: str = "solutions",
    out_dir: str = "baselines",
) -> Dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    mgr = SolutionManager(puzzles_csv=puzzles_csv, solutions_dir=solutions_dir)
    out = root / out_dir
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snap_dir = out / f"baseline_{stamp}"
    snap_dir.mkdir(parents=True, exist_ok=False)

    puzzles_path = root / puzzles_csv
    puzzle_hash = _sha256_file(puzzles_path)
    commit = _git_commit(root)

    missing: List[str] = []
    invalid: List[Dict[str, str]] = []
    rows: List[Dict[str, Any]] = []
    total = 0

    for pid in mgr.puzzle_order:
        best = mgr.get_best(pid)
        if best is None:
            missing.append(pid)
            continue
        starts, targets, vlim, nreg = mgr.puzzles[pid]
        prog = best["program"]
        ok, msg, length = verify_program(starts, targets, vlim, prog, nreg)
        prog_bytes = json.dumps(prog, separators=(",", ":"), sort_keys=False).encode()
        ph = _sha256_bytes(prog_bytes)
        if not ok:
            invalid.append({"id": pid, "reason": msg})
            continue
        if length != int(best["length"]):
            invalid.append(
                {
                    "id": pid,
                    "reason": f"stored length {best['length']} != verified {length}",
                }
            )
            continue
        total += length
        rows.append(
            {
                "id": pid,
                "length": length,
                "source": best.get("source", "unknown"),
                "program_sha256": ph,
            }
        )
        # Immutable per-puzzle copy
        with open(snap_dir / f"{pid}.json", "w", encoding="utf-8") as f:
            json.dump(best, f, separators=(",", ":"))

    manifest = {
        "created_utc": stamp,
        "git_commit": commit,
        "puzzles_csv": str(puzzles_csv),
        "puzzles_sha256": puzzle_hash,
        "solutions_dir": solutions_dir,
        "n_puzzles_expected": len(mgr.puzzle_order),
        "n_valid": len(rows),
        "n_missing": len(missing),
        "n_invalid": len(invalid),
        "missing_ids": missing,
        "invalid": invalid,
        "total_instructions": total,
        "puzzles": rows,
    }
    man_path = snap_dir / "manifest.json"
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    # Pointer to latest
    with open(out / "LATEST", "w", encoding="utf-8") as f:
        f.write(str(snap_dir.relative_to(root)) + "\n")

    print(
        f"BASELINE {snap_dir.name}: valid={len(rows)}/{len(mgr.puzzle_order)} "
        f"missing={len(missing)} invalid={len(invalid)} total={total:,} "
        f"commit={commit[:12]} puzzles_sha={puzzle_hash[:12]}"
    )
    if missing:
        print(f"  missing e.g. {missing[:5]}")
    if invalid:
        print(f"  invalid e.g. {invalid[:3]}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Freeze verified incumbent baseline")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--solutions-dir", default="solutions")
    ap.add_argument("--out-dir", default="baselines")
    args = ap.parse_args()
    freeze_baseline(args.puzzles, args.solutions_dir, args.out_dir)


if __name__ == "__main__":
    main()
