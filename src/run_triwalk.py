"""Phase 3: resumable Triwalk (goodpjw2008) runner with our verification + store.

Triwalk binary: third_party/goodpjw2008/triwalk (Apache-2.0; see NOTICE.md / PINNED.md).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.manager import SolutionManager
from src.pfmt import parse_r_blocks, write_p_block
from src.verify import verify_program

ROOT = Path(__file__).resolve().parent.parent
TRIWALK_BIN = ROOT / "third_party" / "goodpjw2008" / "triwalk"

# Author defaults referenced in NOTICE / tri_driver.py, plus the exploratory config.
TW_CFGS = [
    "--cap 1 --T 0.2 --rb 0.6 --deep 0.1",
    "--cap 1 --T 0.2 --rb 0.85 --deep 0.4",
    "--cap 2 --T 0.2 --rb 0.6 --deep 0.1",
    "--cap 2 --T 0.2 --rb 0.85 --deep 0.4",
    "--cap 3 --T 0.2 --rb 0.85 --deep 0.2",
    "--cap 2 --T 0.2 --rb 0.85 --deep 0",
    "--cap 3 --T 0.35 --rb 0.2 --deep 0.2",  # exploratory config from prompt
]


def ensure_triwalk_built() -> Path:
    if TRIWALK_BIN.exists():
        return TRIWALK_BIN
    shim_inc = ROOT / "third_party" / "goodpjw2008"
    src = shim_inc / "triwalk.cpp"
    subprocess.check_call(
        [
            "g++",
            "-O3",
            "-std=c++17",
            f"-I{shim_inc}",
            str(src),
            "-o",
            str(TRIWALK_BIN),
        ]
    )
    return TRIWALK_BIN


def _run_one(
    puzzle_id: str,
    starts: List[int],
    targets: List[int],
    vlim: int,
    nreg: int,
    program: List[List],
    secs: float,
    seed: int,
    cfg_idx: int,
) -> Tuple[str, Optional[List[List]], str, float]:
    """Worker: run Triwalk once; return (id, improved_or_none, status, elapsed)."""
    t0 = time.perf_counter()
    case = write_p_block(puzzle_id, starts, targets, vlim, nreg, program)
    cfg = TW_CFGS[cfg_idx % len(TW_CFGS)].split()
    argv = [
        str(TRIWALK_BIN),
        "--time",
        str(secs),
        "--seed",
        str(seed),
        *cfg,
    ]
    try:
        r = subprocess.run(
            argv,
            input=case,
            capture_output=True,
            text=True,
            timeout=max(30.0, secs * 4 + 60),
        )
    except Exception as exc:
        return puzzle_id, None, f"fail:{type(exc).__name__}", time.perf_counter() - t0

    blocks = parse_r_blocks(r.stdout, puzzle_id)
    best_prog = None
    best_len = len(program)
    for kind, prog in blocks:
        if kind != "R":
            continue
        ok, _, length = verify_program(starts, targets, vlim, prog, nreg)
        if ok and length < best_len:
            best_prog = prog
            best_len = length
    status = "improved" if best_prog is not None else "same"
    return puzzle_id, best_prog, status, time.perf_counter() - t0


def stratified_pilot_ids(mgr: SolutionManager, n: int = 20) -> List[str]:
    """Pick a stratified sample by length quartiles (first 20 scored ids as secondary)."""
    rows = []
    for pid in mgr.puzzle_order:
        best = mgr.get_best(pid)
        if best is None:
            continue
        rows.append((int(best["length"]), pid))
    rows.sort()
    if len(rows) <= n:
        return [pid for _, pid in rows]
    # Always include scored_0001..0020 when present
    forced = [f"scored_{i:04d}" for i in range(1, 21) if f"scored_{i:04d}" in mgr.puzzles]
    picked = list(dict.fromkeys(forced))
    # Fill with quartile samples
    for q in (0.1, 0.3, 0.5, 0.7, 0.9):
        idx = int(q * (len(rows) - 1))
        picked.append(rows[idx][1])
    # Spread remaining
    step = max(1, len(rows) // n)
    for i in range(0, len(rows), step):
        if len(picked) >= n:
            break
        picked.append(rows[i][1])
    return picked[:n]


def run_batch(
    ids: Sequence[str],
    mgr: SolutionManager,
    secs: float,
    seed0: int,
    jobs: int,
    state_path: Path,
    archive_path: Path,
    apply: bool,
) -> Dict[str, int]:
    ensure_triwalk_built()
    state: Dict[str, dict] = {}
    if state_path.exists():
        state = json.loads(state_path.read_text())

    tasks = []
    for i, pid in enumerate(ids):
        if state.get(pid, {}).get("done"):
            continue
        best = mgr.get_best(pid)
        if best is None:
            continue
        starts, targets, vlim, nreg = mgr.puzzles[pid]
        cfg_idx = (seed0 + i) % len(TW_CFGS)
        seed = seed0 + 17 * i
        tasks.append((pid, starts, targets, vlim, nreg, best["program"], secs, seed, cfg_idx))

    stats = {"improved": 0, "same": 0, "fail": 0, "ops_saved": 0}
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    def handle(pid, prog, status, elapsed, cfg_seed_note=""):
        st = state.setdefault(pid, {})
        st["done"] = True
        st["status"] = status
        st["elapsed"] = elapsed
        if prog is not None:
            old = mgr.get_best(pid)
            old_len = int(old["length"]) if old else None
            if apply:
                accepted, msg, _, new_len = mgr.submit_candidate(
                    pid, prog, source=f"triwalk:{secs}s"
                )
                if accepted:
                    stats["improved"] += 1
                    if old_len is not None:
                        stats["ops_saved"] += old_len - new_len
                    print(f"  {pid}: IMPROVED {old_len} -> {new_len} ({elapsed:.1f}s)")
                else:
                    stats["same"] += 1
            else:
                starts, targets, vlim, nreg = mgr.puzzles[pid]
                ok, _, length = verify_program(starts, targets, vlim, prog, nreg)
                if ok and old_len is not None and length < old_len:
                    stats["improved"] += 1
                    stats["ops_saved"] += old_len - length
                    print(f"  {pid}: would improve {old_len} -> {length} ({elapsed:.1f}s)")
                    with open(archive_path, "a", encoding="utf-8") as af:
                        af.write(
                            json.dumps({"k": pid, "p": prog, "src": "triwalk"})
                            + "\n"
                        )
                else:
                    stats["same"] += 1
        elif status.startswith("fail"):
            stats["fail"] += 1
            st["done"] = False  # allow resume retry
        else:
            stats["same"] += 1

    if jobs <= 1:
        for args in tasks:
            pid, prog, status, elapsed = _run_one(*args)
            handle(pid, prog, status, elapsed)
            state_path.write_text(json.dumps(state, indent=2))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_run_one, *t): t[0] for t in tasks}
            for fut in as_completed(futs):
                pid, prog, status, elapsed = fut.result()
                handle(pid, prog, status, elapsed)
                state_path.write_text(json.dumps(state, indent=2))

    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable Triwalk runner")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--solutions-dir", default="solutions")
    ap.add_argument("--pilot", action="store_true", help="Stratified ~20 puzzle pilot")
    ap.add_argument("--ids", default="", help="Comma-separated puzzle ids")
    ap.add_argument("--all", action="store_true", help="All 1000 puzzles")
    ap.add_argument("--time", type=float, default=40.0, help="Seconds per Triwalk call")
    ap.add_argument("--seed", type=int, default=2605)
    ap.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 4) // 2)))
    ap.add_argument("--apply", action="store_true", help="Write improvements into solutions/")
    ap.add_argument("--state", default="artifacts/triwalk_state.json")
    ap.add_argument("--archive", default="artifacts/triwalk_archive.jsonl")
    args = ap.parse_args()

    mgr = SolutionManager(args.puzzles, args.solutions_dir)
    before, _, _ = mgr.total_score()
    print(f"Store before Triwalk: {before:,}")

    if args.ids:
        ids = [x.strip() for x in args.ids.split(",") if x.strip()]
    elif args.pilot:
        ids = stratified_pilot_ids(mgr, 20)
        # Prefer scored_0001..0020 for reproduction of exploratory evidence
        ids = list(
            dict.fromkeys(
                [f"scored_{i:04d}" for i in range(1, 21)] + ids
            )
        )[:20]
    elif args.all:
        ids = list(mgr.puzzle_order)
    else:
        ap.error("Specify --pilot, --all, or --ids")

    print(f"Running Triwalk on {len(ids)} puzzles; time={args.time}s jobs={args.jobs}")
    stats = run_batch(
        ids,
        mgr,
        secs=args.time,
        seed0=args.seed,
        jobs=args.jobs,
        state_path=ROOT / args.state,
        archive_path=ROOT / args.archive,
        apply=args.apply,
    )
    after, _, _ = mgr.total_score()
    print(f"Triwalk stats: {stats}")
    print(f"Store after: {after:,} (Δ {after - before:+,})")
    if args.apply:
        exp = mgr.export_submission(str(ROOT / "artifacts" / "submission_after_triwalk.csv"))
        print(f"Exported artifacts/submission_after_triwalk.csv score={exp:,}")


if __name__ == "__main__":
    main()
