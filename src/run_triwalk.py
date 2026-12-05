"""Resumable Triwalk runner with full run identity, R/V archival, and status taxonomy.

Triwalk binary: third_party/goodpjw2008/triwalk (Apache-2.0; see NOTICE.md / PINNED.md).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.archive import VariantArchive
from src.manager import SolutionManager
from src.pfmt import parse_r_blocks, write_p_block
from src.program_graph import input_hash, program_hash, structural_key
from src.verify import verify_program

ROOT = Path(__file__).resolve().parent.parent
TRIWALK_BIN = ROOT / "third_party" / "goodpjw2008" / "triwalk"
TRIWALK_SRC = ROOT / "third_party" / "goodpjw2008" / "triwalk.cpp"

# Author defaults + exploratory config
TW_CFGS = [
    "--cap 1 --T 0.2 --rb 0.6 --deep 0.1",
    "--cap 1 --T 0.2 --rb 0.85 --deep 0.4",
    "--cap 2 --T 0.2 --rb 0.6 --deep 0.1",
    "--cap 2 --T 0.2 --rb 0.85 --deep 0.4",
    "--cap 3 --T 0.2 --rb 0.85 --deep 0.2",
    "--cap 2 --T 0.2 --rb 0.85 --deep 0",
    "--cap 3 --T 0.35 --rb 0.2 --deep 0.2",
]

# Status taxonomy (never label errors as successful no-gain)
STATUS_IMPROVED = "improved"
STATUS_NO_GAIN = "no_gain"
STATUS_SKIPPED = "skipped"
STATUS_ENGINE_ERROR = "engine_error"
STATUS_TIMEOUT = "timeout"
STATUS_MALFORMED = "malformed"
STATUS_INVALID = "invalid"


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


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def engine_hash() -> str:
    """Prefer binary hash; fall back to source hash."""
    if TRIWALK_BIN.exists():
        return "bin:" + file_sha256(TRIWALK_BIN)[:16]
    if TRIWALK_SRC.exists():
        return "src:" + file_sha256(TRIWALK_SRC)[:16]
    return "missing"


def stable_seed(puzzle_id: str, seed0: int, cfg_idx: int = 0) -> int:
    """Derive seed from puzzle ID (not batch position) + global seed0 + config."""
    base = zlib.adler32(puzzle_id.encode("utf-8")) & 0xFFFFFFFF
    return int((seed0 ^ base ^ (cfg_idx * 0x9E3779B9)) & 0x7FFFFFFF)


def make_run_identity(
    puzzle_id: str,
    starts: Sequence[int],
    targets: Sequence[int],
    value_limit: int,
    n_registers: int,
    program: Sequence[Sequence],
    *,
    seed: int,
    cfg: str,
    budget_secs: float,
    eng_hash: str,
) -> str:
    payload = {
        "puzzle_id": puzzle_id,
        "input_hash": input_hash(starts, targets, value_limit, n_registers),
        "incumbent_hash": program_hash(program),
        "engine_hash": eng_hash,
        "seed": int(seed),
        "config": cfg.strip(),
        "budget_secs": float(budget_secs),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:32]


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _classify_and_collect(
    stdout: str,
    puzzle_id: str,
    starts: List[int],
    targets: List[int],
    vlim: int,
    nreg: int,
    incumbent: List[List],
) -> Dict[str, Any]:
    """Parse stdout; verify R and V independently; never treat unverified as gains."""
    blocks = parse_r_blocks(stdout, puzzle_id, salvage_incomplete=True)
    if not blocks and not stdout.strip():
        return {
            "status": STATUS_MALFORMED,
            "improved": None,
            "equals": [],
            "n_blocks": 0,
        }

    best_prog = None
    best_len = len(incumbent)
    equals: List[List[List]] = []
    any_valid = False
    any_invalid = False

    for kind, prog in blocks:
        ok, _, length = verify_program(starts, targets, vlim, prog, nreg)
        if not ok:
            any_invalid = True
            continue
        any_valid = True
        if length < best_len:
            best_prog = prog
            best_len = length
        elif length == len(incumbent):
            equals.append(prog)
        # V means equal-length alternative by convention; still archive if valid equal
        if kind == "V" and length == len(incumbent):
            if prog not in equals:
                equals.append(prog)

    if best_prog is not None:
        status = STATUS_IMPROVED
    elif any_valid:
        status = STATUS_NO_GAIN
    elif any_invalid and blocks:
        status = STATUS_INVALID
    elif blocks:
        status = STATUS_INVALID
    else:
        status = STATUS_MALFORMED

    return {
        "status": status,
        "improved": best_prog,
        "equals": equals,
        "n_blocks": len(blocks),
    }


_SUMMARY_RE = re.compile(r"(\S+)\s+(\d+)\s+->\s+(\d+)")
_TIME_RE = re.compile(r"^(real|user|sys)\s+([0-9.]+)\s*$", re.M)


def parse_engine_stderr(stderr: str) -> Dict[str, Any]:
    """Split POSIX `/usr/bin/time -p` lines from Triwalk stderr."""
    cpu = {"cpu_user": None, "cpu_sys": None, "time_real": None}
    kept = []
    for line in (stderr or "").splitlines():
        m = re.match(r"^(real|user|sys)\s+([0-9.]+)\s*$", line.strip())
        if m:
            cpu[{"real": "time_real", "user": "cpu_user", "sys": "cpu_sys"}[m.group(1)]] = float(m.group(2))
        else:
            kept.append(line)
    text = "\n".join(kept)
    summary = None
    sm = _SUMMARY_RE.search(text)
    if sm:
        summary = {"id": sm.group(1), "before": int(sm.group(2)), "after": int(sm.group(3))}
    reason_tag = None
    if "closure-fail" in text:
        reason_tag = "closure-fail"
    elif re.search(r"\bskipped\b", text):
        reason_tag = "skipped"
    elif "no-sched-fallback" in text:
        reason_tag = "no-sched-fallback"
    elif "no-block" in text:
        reason_tag = "no-block"
    return {"text": text, "summary": summary, "tag": reason_tag, **cpu}


def finalize_status(
    parsed: Dict[str, Any],
    rc: Optional[int],
    timed_out: bool,
    stderr_info: Dict[str, Any],
) -> Tuple[str, str]:
    """Map process outcome to a status. Empty equal-length runs are no-gain, not success-labeled failures."""
    summary = stderr_info.get("summary")
    tag = stderr_info.get("tag")
    if tag in ("closure-fail", "skipped"):
        return STATUS_SKIPPED, tag or "skipped"
    if timed_out:
        if parsed["improved"] is not None:
            return STATUS_IMPROVED, "timeout_salvaged"
        if parsed["equals"]:
            return STATUS_NO_GAIN, "timeout_salvaged"
        return STATUS_TIMEOUT, "timeout"
    if rc not in (None, 0):
        if parsed["improved"] is not None:
            return STATUS_IMPROVED, "nonzero_rc_salvaged"
        if parsed["equals"]:
            return STATUS_NO_GAIN, "nonzero_rc_salvaged"
        return STATUS_ENGINE_ERROR, f"rc_{rc}"
    if parsed["improved"] is not None:
        return STATUS_IMPROVED, "verified_shorter"
    if parsed["equals"]:
        return STATUS_NO_GAIN, "verified_equal"
    if summary and summary["after"] < summary["before"] and parsed["n_blocks"] == 0:
        return STATUS_MALFORMED, "claimed_shorter_without_block"
    if parsed["n_blocks"] == 0 and (
        tag in ("no-block", "no-sched-fallback")
        or (summary and summary["after"] >= summary["before"])
    ):
        return STATUS_NO_GAIN, tag or "no_variant_scheduled"
    if parsed["status"] == STATUS_INVALID:
        return STATUS_INVALID, "invalid_program"
    if parsed["n_blocks"] == 0:
        return STATUS_MALFORMED, "empty_output"
    return parsed["status"], "parsed"


def _run_one(
    puzzle_id: str,
    starts: List[int],
    targets: List[int],
    vlim: int,
    nreg: int,
    program: List[List],
    secs: float,
    seed: int,
    cfg: str,
    run_id: str,
) -> Dict[str, Any]:
    """Worker: one Triwalk call. Distinguishes timeout / engine error / success."""
    t0 = time.perf_counter()
    case = write_p_block(puzzle_id, starts, targets, vlim, nreg, program)
    # /usr/bin/time -p reports measured user/sys CPU. Requested --time is a budget, not CPU.
    argv = [
        "/usr/bin/time",
        "-p",
        str(TRIWALK_BIN),
        "--time",
        str(secs),
        "--seed",
        str(seed),
        *cfg.split(),
    ]
    wall = 0.0
    stdout = ""
    stderr = ""
    rc: Optional[int] = None
    timed_out = False

    try:
        r = subprocess.run(
            argv,
            input=case,
            capture_output=True,
            text=True,
            timeout=max(30.0, secs * 4 + 60),
        )
        wall = time.perf_counter() - t0
        stdout = r.stdout or ""
        stderr = r.stderr or ""
        rc = r.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        wall = time.perf_counter() - t0
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else (
            exc.stdout.decode("utf-8", errors="replace") if exc.stdout else ""
        )
        stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else (
            exc.stderr.decode("utf-8", errors="replace") if exc.stderr else ""
        )
        rc = None
    except Exception as exc:
        wall = time.perf_counter() - t0
        return {
            "puzzle_id": puzzle_id,
            "run_id": run_id,
            "status": STATUS_ENGINE_ERROR,
            "reason": "spawn_failed",
            "improved": None,
            "equals": [],
            "wall": wall,
            "engine_time": secs,
            "cpu_user": None,
            "cpu_sys": None,
            "rc": rc,
            "stderr": f"{type(exc).__name__}: {exc}",
            "seed": seed,
            "config": cfg,
            "n_blocks": 0,
        }

    info = parse_engine_stderr(stderr)
    # time -p exits 0 when the child does; a child crash still surfaces as non-zero.
    parsed = _classify_and_collect(stdout, puzzle_id, starts, targets, vlim, nreg, program)
    status, reason = finalize_status(parsed, rc, timed_out, info)
    cpu_user = info.get("cpu_user")
    cpu_sys = info.get("cpu_sys")

    return {
        "puzzle_id": puzzle_id,
        "run_id": run_id,
        "status": status,
        "reason": reason,
        "improved": parsed["improved"],
        "equals": parsed["equals"],
        "wall": wall,
        "engine_time": secs,
        "cpu_user": cpu_user,
        "cpu_sys": cpu_sys,
        "cpu_total": (None if cpu_user is None else cpu_user + (cpu_sys or 0.0)),
        "rc": rc,
        "stderr": (info.get("text") or "")[-4000:],
        "seed": seed,
        "config": cfg,
        "n_blocks": parsed["n_blocks"],
        "timed_out": timed_out,
        "summary": info.get("summary"),
    }


def _load_family_labels(mgr: SolutionManager) -> Dict[str, str]:
    """kNN-estimated family labels from practice_puzzles.csv when available."""
    practice = ROOT / "data" / "practice_puzzles.csv"
    if not practice.exists():
        return {}
    try:
        from src.eda import extract_features
    except Exception:
        return {}

    train_vecs: List[List[float]] = []
    train_labels: List[str] = []
    with open(practice, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            starts = json.loads(row["starting_values"])
            targets = json.loads(row["targets"])
            vlim = int(row["value_limit"])
            feat = extract_features(starts, targets, vlim)
            keys = sorted(feat.keys())
            train_vecs.append([float(feat[k]) for k in keys])
            train_labels.append(row["family"])
            feat_keys = keys
    if not train_vecs:
        return {}

    def knn(vec: List[float], k: int = 5) -> str:
        dists = []
        for i, tv in enumerate(train_vecs):
            d = sum((a - b) ** 2 for a, b in zip(vec, tv))
            dists.append((d, train_labels[i]))
        dists.sort()
        votes: Dict[str, int] = {}
        for _, lab in dists[:k]:
            votes[lab] = votes.get(lab, 0) + 1
        return max(votes, key=votes.get)  # type: ignore[arg-type]

    out: Dict[str, str] = {}
    for pid in mgr.puzzle_order:
        starts, targets, vlim, _ = mgr.puzzles[pid]
        feat = extract_features(starts, targets, vlim)
        vec = [float(feat[k]) for k in feat_keys]
        out[pid] = knn(vec)
    return out


def stratified_pilot_ids(
    mgr: SolutionManager,
    n: int = 60,
    family_labels: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Genuinely stratified by length, target count, target magnitude (+ family)."""
    rows = []
    for pid in mgr.puzzle_order:
        best = mgr.get_best(pid)
        if best is None:
            continue
        starts, targets, vlim, _ = mgr.puzzles[pid]
        tg = list(set(targets))
        rows.append(
            {
                "id": pid,
                "length": int(best["length"]),
                "n_targets": len(tg),
                "mag_bits": max(t.bit_length() for t in tg) if tg else 0,
                "family": (family_labels or {}).get(pid, "unknown"),
            }
        )
    if len(rows) <= n:
        return [r["id"] for r in rows]

    def quartile_bins(key: str) -> List[List[dict]]:
        ordered = sorted(rows, key=lambda r: r[key])
        bins = []
        for q in range(4):
            lo = int(q * len(ordered) / 4)
            hi = int((q + 1) * len(ordered) / 4)
            bins.append(ordered[lo:hi] or ordered[-1:])
        return bins

    picked: List[str] = []
    seen = set()

    def take(pid: str) -> None:
        if pid not in seen and len(picked) < n:
            seen.add(pid)
            picked.append(pid)

    # Cross product of length × n_targets × magnitude quartile representatives
    lb = quartile_bins("length")
    tb = quartile_bins("n_targets")
    mb = quartile_bins("mag_bits")
    for i in range(4):
        for j in range(4):
            for k in range(4):
                # Prefer ids that appear in matching tgt/mag bins when possible
                cand_ids = {r["id"] for r in lb[i]}
                prefer = [
                    r["id"]
                    for r in tb[j]
                    if r["id"] in cand_ids and r["id"] in {x["id"] for x in mb[k]}
                ]
                pool = prefer or [r["id"] for r in lb[i]]
                if pool:
                    take(pool[(i * 5 + j * 3 + k) % len(pool)])
                if len(picked) >= n:
                    return picked

    # Family coverage
    by_fam: Dict[str, List[str]] = {}
    for r in rows:
        by_fam.setdefault(r["family"], []).append(r["id"])
    for fam, ids in sorted(by_fam.items()):
        take(ids[len(ids) // 2])

    # Fill evenly across length-sorted list
    ordered = [r["id"] for r in sorted(rows, key=lambda r: r["length"])]
    step = max(1, len(ordered) // n)
    for i in range(0, len(ordered), step):
        take(ordered[i])
        if len(picked) >= n:
            break
    for pid in ordered:
        take(pid)
        if len(picked) >= n:
            break
    return picked[:n]


def first20_ids(mgr: SolutionManager) -> List[str]:
    """Explicit reproduction mode: scored_0001..0020 only."""
    return [f"scored_{i:04d}" for i in range(1, 21) if f"scored_{i:04d}" in mgr.puzzles]


def run_batch(
    ids: Sequence[str],
    mgr: SolutionManager,
    secs: float,
    seed0: int,
    jobs: int,
    state_path: Path,
    archive: VariantArchive,
    apply: bool,
    cfg_indices: Optional[Sequence[int]] = None,
    start_programs: Optional[Dict[str, List[List]]] = None,
) -> Dict[str, int]:
    ensure_triwalk_built()
    eng = engine_hash()
    state: Dict[str, dict] = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {}

    cfgs = list(cfg_indices) if cfg_indices is not None else [0]
    tasks = []
    skipped = 0
    for pid in ids:
        best = mgr.get_best(pid)
        if best is None:
            continue
        starts, targets, vlim, nreg = mgr.puzzles[pid]
        prog = (start_programs or {}).get(pid, best["program"])
        for cfg_idx in cfgs:
            cfg = TW_CFGS[cfg_idx % len(TW_CFGS)]
            seed = stable_seed(pid, seed0, cfg_idx)
            run_id = make_run_identity(
                pid, starts, targets, vlim, nreg, prog,
                seed=seed, cfg=cfg, budget_secs=secs, eng_hash=eng,
            )
            prev = state.get(run_id)
            if prev and prev.get("complete") and prev.get("status") in (
                STATUS_IMPROVED, STATUS_NO_GAIN
            ):
                skipped += 1
                continue
            tasks.append(
                (pid, starts, targets, vlim, nreg, prog, secs, seed, cfg, run_id)
            )

    stats = {
        "improved": 0,
        "no_gain": 0,
        "fail": 0,
        "timeout": 0,
        "malformed": 0,
        "invalid": 0,
        "skipped": skipped,
        "ops_saved": 0,
        "archived_v": 0,
        "archived_r": 0,
        "successful_searches": 0,
        "engine_errors": 0,
    }

    def handle(result: Dict[str, Any]) -> None:
        pid = result["puzzle_id"]
        run_id = result["run_id"]
        status = result["status"]
        starts, targets, vlim, nreg = mgr.puzzles[pid]
        best = mgr.get_best(pid)
        best_len = int(best["length"]) if best else None
        parent = program_hash(best["program"]) if best else None

        st = {
            "complete": status in (STATUS_IMPROVED, STATUS_NO_GAIN),
            "status": status,
            "reason": result.get("reason"),
            "wall": result["wall"],
            "engine_time": result["engine_time"],
            "cpu_user": result.get("cpu_user"),
            "cpu_sys": result.get("cpu_sys"),
            "cpu_total": result.get("cpu_total"),
            "rc": result.get("rc"),
            "stderr_tail": (result.get("stderr") or "")[-800:],
            "seed": result["seed"],
            "config": result["config"],
            "n_blocks": result.get("n_blocks", 0),
            "puzzle_id": pid,
            "summary": result.get("summary"),
        }
        prog0 = (start_programs or {}).get(pid) if start_programs else None
        if prog0 is None and best is not None:
            prog0 = best["program"]
        if prog0 is not None:
            st["start_program_hash"] = program_hash(prog0)
            st["start_graph_hash"] = structural_key(starts, prog0, nreg)
        # Errors / timeouts / malformed are NOT successful completed searches
        if status == STATUS_IMPROVED:
            stats["successful_searches"] += 1
            prog = result["improved"]
            assert prog is not None
            if apply:
                accepted, msg, old_len, new_len = mgr.submit_candidate(
                    pid, prog, source=f"triwalk:{result['engine_time']}s"
                )
                if accepted:
                    stats["improved"] += 1
                    if old_len is not None:
                        stats["ops_saved"] += old_len - new_len
                    print(f"  {pid}: IMPROVED {old_len} -> {new_len} ({result['wall']:.1f}s)")
                else:
                    stats["no_gain"] += 1
            else:
                ok, _, length = verify_program(starts, targets, vlim, prog, nreg)
                if ok and best_len is not None and length < best_len:
                    stats["improved"] += 1
                    stats["ops_saved"] += best_len - length
                    print(f"  {pid}: would improve {best_len} -> {length}")
                else:
                    stats["no_gain"] += 1
            # Always archive verified improvement candidate
            ok_a, _ = archive.consider(
                pid, prog, starts, targets, vlim, nreg,
                source="triwalk:R",
                seed=result["seed"],
                config=result["config"],
                parent_hash=parent,
                kind="R",
                best_length=best_len,
            )
            if ok_a:
                stats["archived_r"] += 1
        elif status == STATUS_NO_GAIN:
            stats["successful_searches"] += 1
            stats["no_gain"] += 1
        elif status == STATUS_TIMEOUT:
            stats["timeout"] += 1
            stats["fail"] += 1
            st["complete"] = False
        elif status == STATUS_ENGINE_ERROR:
            stats["engine_errors"] += 1
            stats["fail"] += 1
            st["complete"] = False
        elif status == STATUS_MALFORMED:
            stats["malformed"] += 1
            stats["fail"] += 1
            st["complete"] = False
        elif status == STATUS_INVALID:
            stats["invalid"] += 1
            stats["fail"] += 1
            st["complete"] = False
        else:
            stats["fail"] += 1
            st["complete"] = False

        # Archive equal-length V/R alternatives with or without --apply
        for eq in result.get("equals") or []:
            ok_a, reason = archive.consider(
                pid, eq, starts, targets, vlim, nreg,
                source="triwalk:V",
                seed=result["seed"],
                config=result["config"],
                parent_hash=parent,
                kind="V",
                best_length=best_len,
            )
            if ok_a:
                stats["archived_v"] += 1

        state[run_id] = st
        atomic_write_json(state_path, state)

    if jobs <= 1:
        for args in tasks:
            handle(_run_one(*args))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_run_one, *t): t[0] for t in tasks}
            for fut in as_completed(futs):
                handle(fut.result())

    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable Triwalk runner")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--solutions-dir", default="solutions")
    ap.add_argument("--pilot", action="store_true", help="Stratified pilot (default 60)")
    ap.add_argument("--pilot-n", type=int, default=60)
    ap.add_argument(
        "--first20",
        action="store_true",
        help="Explicit scored_0001..0020 reproduction mode",
    )
    ap.add_argument("--ids", default="", help="Comma-separated puzzle ids")
    ap.add_argument("--all", action="store_true", help="All 1000 puzzles")
    ap.add_argument("--time", type=float, default=40.0, help="Seconds per Triwalk call")
    ap.add_argument("--seed", type=int, default=2605)
    ap.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 4) // 2)))
    ap.add_argument("--apply", action="store_true", help="Write improvements into solutions/")
    ap.add_argument("--state", default="artifacts/triwalk_state.json")
    ap.add_argument("--archive", default="artifacts/variant_archive.json")
    ap.add_argument(
        "--cfgs",
        default="0",
        help="Comma-separated TW_CFGS indices to run per puzzle",
    )
    args = ap.parse_args()

    mgr = SolutionManager(args.puzzles, args.solutions_dir)
    before, _, _ = mgr.total_score()
    print(f"Store before Triwalk: {before:,}")

    if args.ids:
        ids = [x.strip() for x in args.ids.split(",") if x.strip()]
    elif args.first20:
        ids = first20_ids(mgr)
    elif args.pilot:
        fams = _load_family_labels(mgr)
        ids = stratified_pilot_ids(mgr, args.pilot_n, fams)
    elif args.all:
        ids = list(mgr.puzzle_order)
    else:
        ap.error("Specify --pilot, --first20, --all, or --ids")

    cfg_indices = [int(x) for x in args.cfgs.split(",") if x.strip() != ""]
    archive = VariantArchive(ROOT / args.archive)

    # Seed archive with incumbents for selected ids
    for pid in ids:
        best = mgr.get_best(pid)
        if best is None:
            continue
        starts, targets, vlim, nreg = mgr.puzzles[pid]
        archive.seed_from_best(pid, best["program"], starts, targets, vlim, nreg)

    print(
        f"Running Triwalk on {len(ids)} puzzles; time={args.time}s "
        f"jobs={args.jobs} cfgs={cfg_indices}"
    )
    stats = run_batch(
        ids,
        mgr,
        secs=args.time,
        seed0=args.seed,
        jobs=args.jobs,
        state_path=ROOT / args.state,
        archive=archive,
        apply=args.apply,
        cfg_indices=cfg_indices,
    )
    after, _, _ = mgr.total_score()
    print(f"Triwalk stats: {stats}")
    print(f"Archive: {archive.diversity_stats()}")
    print(f"Store after: {after:,} (Δ {after - before:+,})")
    if args.apply:
        exp = mgr.export_submission(str(ROOT / "artifacts" / "submission_after_triwalk.csv"))
        print(f"Exported artifacts/submission_after_triwalk.csv score={exp:,}")


if __name__ == "__main__":
    main()
