"""Restart comparison restricted to puzzles with a genuine alternative graph.

Measures child CPU via /usr/bin/time -p. The --time budget is not CPU time.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from src.archive import VariantArchive
from src.manager import SolutionManager
from src.program_graph import program_hash, structural_fingerprint, structural_key
from src.run_restart_pilot import pick_alternative
from src.run_triwalk import ROOT, run_batch


def main() -> None:
    mgr = SolutionManager()
    arch = VariantArchive(ROOT / "artifacts" / "variant_archive.json")
    notes = []
    ids = []
    for pid in arch._data:
        best = mgr.get_best(pid)
        if best is None:
            continue
        starts, _t, _vl, nreg = mgr.puzzles[pid]
        alt = pick_alternative(arch, pid, best["program"])
        if alt is None:
            continue
        inc_fp = structural_fingerprint(starts, best["program"], nreg)
        alt_fp = structural_fingerprint(starts, alt, nreg)
        if inc_fp is None or alt_fp is None:
            continue
        if alt_fp["value_hash"] == inc_fp["value_hash"] and alt_fp["recipe_hash"] == inc_fp["recipe_hash"]:
            continue
        ids.append(pid)
        notes.append(
            {
                "id": pid,
                "incumbent_graph": structural_key(starts, best["program"], nreg),
                "incumbent_program": program_hash(best["program"]),
                "alt_graph": structural_key(starts, alt, nreg),
                "alt_program": program_hash(alt),
                "same_values": alt_fp["value_hash"] == inc_fp["value_hash"],
                "incumbent_len": len(best["program"]),
                "alt_len": len(alt),
            }
        )

    secs = 2.0
    start_A = {pid: mgr.get_best(pid)["program"] for pid in ids}
    start_B = {n["id"]: pick_alternative(arch, n["id"], start_A[n["id"]]) for n in notes}
    print(f"matched puzzles {len(ids)} secs {secs}", flush=True)
    t0 = time.perf_counter()
    sa = run_batch(
        ids, mgr, secs=secs, seed0=9001, jobs=4,
        state_path=ROOT / "artifacts" / "triwalk_state_matchedA.json",
        archive=arch, apply=False, cfg_indices=[0], start_programs=start_A,
    )
    sb = run_batch(
        ids, mgr, secs=secs, seed0=9002, jobs=4,
        state_path=ROOT / "artifacts" / "triwalk_state_matchedB.json",
        archive=arch, apply=False, cfg_indices=[0], start_programs=start_B,
    )
    wall = time.perf_counter() - t0

    def pack(stats, name):
        st = json.loads((ROOT / "artifacts" / name).read_text())
        return {
            "stats": stats,
            "measured_cpu_sec": sum(v.get("cpu_total") or 0 for v in st.values()),
            "sum_of_process_wall_sec": sum(v.get("wall") or 0 for v in st.values()),
            "n": len(st),
            "by_status": _count(st, "status"),
            "by_reason": _count(st, "reason"),
            "by_rc": _count(st, "rc"),
        }

    report = {
        "puzzles": len(ids),
        "graph_hashes": notes,
        "requested_sec_per_call": secs,
        "wall_sec": wall,
        "arm_A_incumbent": pack(sa, "triwalk_state_matchedA.json"),
        "arm_B_alternative": pack(sb, "triwalk_state_matchedB.json"),
        "ops_saved": sa["ops_saved"] + sb["ops_saved"],
        "note": "measured_cpu_sec is user+sys from /usr/bin/time -p. requested_sec_per_call is the engine budget.",
    }
    out = ROOT / "reports" / "restart_matched.json"
    out.write_text(json.dumps(report, indent=2))
    print(
        f"ops {report['ops_saved']} wall {wall:.1f}s "
        f"cpuA {report['arm_A_incumbent']['measured_cpu_sec']:.1f} "
        f"cpuB {report['arm_B_alternative']['measured_cpu_sec']:.1f}",
        flush=True,
    )
    print("A", report["arm_A_incumbent"]["by_status"], report["arm_A_incumbent"]["by_reason"])
    print("B", report["arm_B_alternative"]["by_status"], report["arm_B_alternative"]["by_reason"])


def _count(st, key):
    out = {}
    for v in st.values():
        k = str(v.get(key))
        out[k] = out.get(k, 0) + 1
    return out


if __name__ == "__main__":
    main()
