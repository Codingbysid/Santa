"""Phase 2: download/import public Santa 2026 programs and merge per puzzle.

Treats imported CSVs as data only (csv + json.loads). Never eval/exec.
Validates every candidate against OUR puzzle instance via src.verify.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.manager import SolutionManager
from src.verify import score_submission, verify_program

PUBLIC_SOURCES = [
    {
        "slug": "goodpjw2008/santa-2026-dag-lns-programs",
        "url": "https://www.kaggle.com/datasets/goodpjw2008/santa-2026-dag-lns-programs",
        "dir": "data/public/goodpjw2008",
        "license_note": "Upstream NOTICE claims Apache-2.0 for Triwalk; verify CSV assets independently.",
    },
    {
        "slug": "ishankarnick/santa-2026-frontier-programs",
        "url": "https://www.kaggle.com/datasets/ishankarnick/santa-2026-frontier-programs",
        "dir": "data/public/ishankarnick",
        "license_note": "Verify dataset license on Kaggle page before redistributing.",
    },
]

SKIP_CSV_NAMES = {
    "puzzles.csv",
    "practice_puzzles.csv",
    "sample_submission.csv",
}


@dataclass
class QuarantineEntry:
    source_file: str
    puzzle_id: str
    reason: str


@dataclass
class SourceReport:
    name: str
    path: str
    n_rows: int = 0
    n_valid: int = 0
    n_invalid: int = 0
    n_unknown_id: int = 0
    n_dup_id_in_file: int = 0
    coverage: int = 0
    score_if_complete: Optional[int] = None
    quarantine: List[QuarantineEntry] = field(default_factory=list)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def try_kaggle_download(slug: str, dest: Path) -> Tuple[bool, str]:
    """Attempt `kaggle datasets download`. Returns (ok, message). Never fabricates."""
    dest.mkdir(parents=True, exist_ok=True)
    kaggle = shutil.which("kaggle")
    if kaggle is None:
        # common user install path
        cand = Path.home() / "Library/Python/3.15/bin/kaggle"
        if cand.exists():
            kaggle = str(cand)
    if kaggle is None:
        return False, "kaggle CLI not found on PATH"
    cred = Path.home() / ".kaggle" / "kaggle.json"
    if not cred.exists() and not (
        os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
    ):
        return (
            False,
            f"Kaggle credentials missing ({cred} absent; KAGGLE_USERNAME/KEY unset)",
        )
    try:
        r = subprocess.run(
            [kaggle, "datasets", "download", "-d", slug, "-p", str(dest), "--unzip"],
            capture_output=True,
            text=True,
            timeout=600,
        )
    except Exception as exc:
        return False, f"download failed: {type(exc).__name__}: {exc}"
    if r.returncode != 0:
        msg = (r.stderr or r.stdout or "").strip()[:500]
        return False, f"kaggle exit {r.returncode}: {msg}"
    return True, "ok"


def iter_program_csvs(path: Path) -> Iterable[Path]:
    if path.is_file():
        if path.suffix.lower() == ".csv":
            yield path
        return
    for p in sorted(path.rglob("*.csv")):
        if p.name in SKIP_CSV_NAMES:
            continue
        yield p


def _detect_format(header: List[str]) -> Optional[str]:
    h = [c.strip().lower() for c in header]
    if h[:2] == ["id", "program"]:
        return "id_program"
    if "id" in h and "program" in h:
        return "id_program_named"
    return None


def load_candidates_from_csv(
    csv_path: Path,
    mgr: SolutionManager,
    source_label: str,
) -> Tuple[Dict[str, Tuple[List[List], int, str]], SourceReport]:
    """Parse one CSV; return best valid program per id from this file + report."""
    report = SourceReport(name=source_label, path=str(csv_path))
    best: Dict[str, Tuple[List[List], int, str]] = {}
    seen_in_file: Dict[str, int] = {}

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return best, report
        fmt = _detect_format(header)
        if fmt is None:
            report.quarantine.append(
                QuarantineEntry(str(csv_path), "*", f"unrecognized header {header}")
            )
            return best, report
        if fmt == "id_program":
            id_idx, prog_idx = 0, 1
        else:
            h = [c.strip().lower() for c in header]
            id_idx, prog_idx = h.index("id"), h.index("program")

        for row in reader:
            report.n_rows += 1
            if len(row) <= max(id_idx, prog_idx):
                report.n_invalid += 1
                report.quarantine.append(
                    QuarantineEntry(str(csv_path), "?", "short row")
                )
                continue
            pid = row[id_idx].strip()
            if pid not in mgr.puzzles:
                report.n_unknown_id += 1
                continue
            seen_in_file[pid] = seen_in_file.get(pid, 0) + 1
            if seen_in_file[pid] > 1:
                report.n_dup_id_in_file += 1
                # Ambiguous duplicates: keep shortest valid among them below.
            try:
                prog = json.loads(row[prog_idx])
            except Exception as exc:
                report.n_invalid += 1
                report.quarantine.append(
                    QuarantineEntry(str(csv_path), pid, f"json: {exc}")
                )
                continue
            if not isinstance(prog, list):
                report.n_invalid += 1
                report.quarantine.append(
                    QuarantineEntry(str(csv_path), pid, "program not a list")
                )
                continue
            # Exact integer preservation: require JSON ints (reject floats)
            bad = False
            for inst in prog:
                if (
                    not isinstance(inst, list)
                    or len(inst) != 4
                    or not isinstance(inst[0], str)
                    or not all(isinstance(x, int) and not isinstance(x, bool) for x in inst[1:])
                ):
                    bad = True
                    break
            if bad:
                report.n_invalid += 1
                report.quarantine.append(
                    QuarantineEntry(str(csv_path), pid, "non-int registers or bad inst")
                )
                continue
            starts, targets, vlim, nreg = mgr.puzzles[pid]
            ok, msg, length = verify_program(starts, targets, vlim, prog, nreg)
            if not ok:
                report.n_invalid += 1
                report.quarantine.append(
                    QuarantineEntry(str(csv_path), pid, msg)
                )
                continue
            report.n_valid += 1
            label = f"{source_label}:{csv_path.name}"
            if pid not in best or length < best[pid][1]:
                best[pid] = (prog, length, label)
            elif length == best[pid][1] and seen_in_file[pid] > 1:
                # Equal-length duplicate ID in same file: quarantine ambiguity note
                report.quarantine.append(
                    QuarantineEntry(
                        str(csv_path),
                        pid,
                        "duplicate equal-length programs; kept first shortest",
                    )
                )

    report.coverage = len(best)
    if report.coverage == len(mgr.puzzle_order):
        report.score_if_complete = sum(v[1] for v in best.values())
    return best, report


def merge_sources(
    mgr: SolutionManager,
    source_maps: List[Tuple[str, Dict[str, Tuple[List[List], int, str]]]],
    incumbent_first: bool = True,
) -> Tuple[Dict[str, Tuple[List[List], int, str]], Dict[str, Any]]:
    """Merge: shortest independently validated program wins. Incumbent preferred on ties if first."""
    merged: Dict[str, Tuple[List[List], int, str]] = {}
    if incumbent_first:
        for pid in mgr.puzzle_order:
            best = mgr.get_best(pid)
            if best is None:
                continue
            merged[pid] = (best["program"], int(best["length"]), f"incumbent:{best.get('source', '?')}")

    for name, cmap in source_maps:
        for pid, (prog, length, label) in cmap.items():
            if pid not in merged or length < merged[pid][1]:
                merged[pid] = (prog, length, label)

    missing = [pid for pid in mgr.puzzle_order if pid not in merged]
    total = sum(merged[pid][1] for pid in mgr.puzzle_order if pid in merged)
    by_source: Dict[str, int] = {}
    for pid in mgr.puzzle_order:
        if pid not in merged:
            continue
        src = merged[pid][2].split(":")[0]
        by_source[src] = by_source.get(src, 0) + 1

    summary = {
        "n_merged": len(merged),
        "n_expected": len(mgr.puzzle_order),
        "missing": missing,
        "complete": len(missing) == 0,
        "merged_score_partial": total,
        "merged_score_if_complete": total if not missing else None,
        "winners_by_source_prefix": by_source,
    }
    return merged, summary


def apply_merge_to_store(
    mgr: SolutionManager,
    merged: Dict[str, Tuple[List[List], int, str]],
    source_tag: str = "public_merge",
) -> Dict[str, int]:
    """Strictly non-regressing: submit only shorter validated programs."""
    counts = {"improved": 0, "kept": 0, "rejected": 0}
    for pid in mgr.puzzle_order:
        if pid not in merged:
            continue
        prog, length, label = merged[pid]
        accepted, msg, old, new = mgr.submit_candidate(
            pid, prog, source=f"{source_tag}:{label}"
        )
        if accepted:
            counts["improved"] += 1
        elif msg == "NOT_SHORTER":
            counts["kept"] += 1
        else:
            counts["rejected"] += 1
    return counts


def write_merged_submission(
    mgr: SolutionManager,
    merged: Dict[str, Tuple[List[List], int, str]],
    out_csv: Path,
) -> int:
    if any(pid not in merged for pid in mgr.puzzle_order):
        missing = [pid for pid in mgr.puzzle_order if pid not in merged]
        raise RuntimeError(f"incomplete merge, missing {len(missing)} e.g. {missing[:5]}")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.parent / f".{out_csv.name}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in mgr.puzzle_order:
            prog, _, _ = merged[pid]
            w.writerow([pid, json.dumps(prog, separators=(",", ":"))])
    os.replace(tmp, out_csv)
    return score_submission(mgr.puzzles_csv, str(out_csv))


def download_all_public(root: Path) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "attempted_utc": datetime.now(timezone.utc).isoformat(),
        "sources": [],
    }
    for src in PUBLIC_SOURCES:
        dest = root / src["dir"]
        ok, msg = try_kaggle_download(src["slug"], dest)
        entry = {
            **src,
            "download_ok": ok,
            "message": msg,
            "dest": str(dest),
        }
        if ok:
            files = list(dest.rglob("*"))
            entry["files"] = [
                {
                    "path": str(p.relative_to(root)),
                    "sha256": _sha256_file(p),
                    "bytes": p.stat().st_size,
                }
                for p in files
                if p.is_file()
            ]
        meta["sources"].append(entry)
        print(f"DOWNLOAD {src['slug']}: {'OK' if ok else 'BLOCKED'} — {msg}")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Import/merge public Santa programs")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--solutions-dir", default="solutions")
    ap.add_argument("--download", action="store_true", help="Attempt Kaggle dataset downloads")
    ap.add_argument(
        "--inputs",
        nargs="*",
        default=[],
        help="Extra CSV files or directories to merge (after incumbent)",
    )
    ap.add_argument("--apply", action="store_true", help="Write improvements into solutions/")
    ap.add_argument("--out-csv", default="artifacts/merged_public.csv")
    ap.add_argument("--report", default="reports/public_merge_report.json")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    mgr = SolutionManager(args.puzzles, args.solutions_dir)
    local_total, local_n, _ = mgr.total_score()
    print(f"A. original local score: {local_total:,} ({local_n}/{len(mgr.puzzle_order)})")

    dl_meta = None
    if args.download:
        dl_meta = download_all_public(root)
        (root / "reports").mkdir(parents=True, exist_ok=True)
        with open(root / "reports/public_download_meta.json", "w") as f:
            json.dump(dl_meta, f, indent=2)

    # Default public dirs + user inputs
    paths: List[Path] = []
    for src in PUBLIC_SOURCES:
        d = root / src["dir"]
        if d.exists():
            paths.append(d)
    for p in args.inputs:
        paths.append(Path(p))

    source_maps: List[Tuple[str, Dict[str, Tuple[List[List], int, str]]]] = []
    reports: List[Dict[str, Any]] = []
    print("B. independently validated public/local sources:")
    for path in paths:
        for csv_path in iter_program_csvs(path):
            cmap, rep = load_candidates_from_csv(csv_path, mgr, path.name)
            source_maps.append((rep.name, cmap))
            score_s = (
                f"{rep.score_if_complete:,}"
                if rep.score_if_complete is not None
                else f"(partial coverage {rep.coverage}/{len(mgr.puzzle_order)})"
            )
            print(
                f"  {csv_path}: valid={rep.n_valid} invalid={rep.n_invalid} "
                f"unknown_id={rep.n_unknown_id} dups={rep.n_dup_id_in_file} score={score_s}"
            )
            reports.append(
                {
                    **rep.__dict__,
                    "quarantine": [q.__dict__ for q in rep.quarantine[:50]],
                    "quarantine_truncated": len(rep.quarantine) > 50,
                }
            )

    merged, summary = merge_sources(mgr, source_maps, incumbent_first=True)
    print(
        f"C. merged score: {summary['merged_score_if_complete'] if summary['complete'] else summary['merged_score_partial']:,}"
        + ("" if summary["complete"] else f" (INCOMPLETE, missing {len(summary['missing'])})")
    )

    # D: improvement vs local from public only
    public_better = 0
    public_saved = 0
    for pid in mgr.puzzle_order:
        loc = mgr.get_best(pid)
        if loc is None or pid not in merged:
            continue
        if merged[pid][1] < int(loc["length"]) and not merged[pid][2].startswith("incumbent:"):
            public_better += 1
            public_saved += int(loc["length"]) - merged[pid][1]
    print(f"D. public-inherited improvements: {public_better} puzzles, −{public_saved} ops")

    if args.apply and summary["complete"]:
        counts = apply_merge_to_store(mgr, merged)
        new_total, _, _ = mgr.total_score()
        print(f"Applied to store: {counts}; store now {new_total:,}")
        exp = mgr.export_submission(str(root / "artifacts" / "submission_after_public.csv"))
        print(f"Exported artifacts/submission_after_public.csv score={exp:,}")
    elif summary["complete"]:
        score = write_merged_submission(mgr, merged, root / args.out_csv)
        print(f"Wrote {args.out_csv} verified score={score:,} (store unchanged)")

    out_report = {
        "A_local_score": local_total,
        "B_sources": reports,
        "C_merge_summary": summary,
        "D_public_better_puzzles": public_better,
        "D_public_ops_saved": public_saved,
        "download_meta": dl_meta,
        "provenance": [
            {"id": pid, "length": merged[pid][1], "source": merged[pid][2]}
            for pid in mgr.puzzle_order
            if pid in merged
        ],
    }
    report_path = root / args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(out_report, f, indent=2)
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
