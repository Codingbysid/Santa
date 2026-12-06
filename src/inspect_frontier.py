"""Read-only forensic analysis of the 125,190 solutions/ frontier."""

from __future__ import annotations

import collections
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.manager import SolutionManager
from src.program_graph import apply_op

FAMILIES = ["independent", "shared", "mixed", "multiplicative", "tiny"]

MANIFEST_16 = [
    "scored_0010",
    "scored_0408",
    "scored_0158",
    "scored_0544",
    "scored_0552",
    "scored_0013",
    "scored_0214",
    "scored_0632",
    "scored_0485",
    "scored_0253",
    "scored_0738",
    "scored_0669",
    "scored_0185",
    "scored_0670",
    "scored_0725",
    "scored_0183",
]


def sieve_primes(limit: int) -> List[int]:
    is_prime = bytearray([1]) * (limit + 1)
    is_prime[0] = is_prime[1] = 0
    for p in range(2, int(limit**0.5) + 1):
        if is_prime[p]:
            is_prime[p * p : limit + 1 : p] = bytearray(len(range(p * p, limit + 1, p)))
    return [i for i in range(2, limit + 1) if is_prime[i]]


PRIMES_10K = sieve_primes(10000)

CLASSIFIER_FEATURES = [
    "n_targets",
    "max_bits",
    "bit_spread",
    "med_bits",
    "frac_pairs_gcd_gt_1",
    "frac_pairs_gcd_gt_100",
    "med_max_gcd_ratio",
    "frac_10000_smooth",
    "mean_smooth_bit_frac",
    "med_cofactor_bits",
    "med_diff_savings",
    "frac_diff_saved_15",
    "frac_div_by_other",
    "frac_div_by_start",
    "frac_near_mult_15",
    "frac_small_ratio",
    "med_xor_savings",
]


def extract_features(starts: List[int], targets: List[int], value_limit: int) -> Dict[str, float]:
    """Exact puzzle feature extractor matching 522ec10:src/eda.py."""
    n_starts = len(starts)
    n_targets = len(targets)
    ts = sorted(targets)
    bits = [t.bit_length() for t in ts]
    min_bits = min(bits)
    max_bits = max(bits)
    med_bits = float(statistics.median(bits))
    bit_spread = float(max_bits - min_bits)
    sum_bits = sum(bits)
    sum_pop = sum(t.bit_count() for t in ts)
    naive_cost = 1 + sum(((t.bit_length() - 1) + (t.bit_count() - 1)) if t > 1 else 0 for t in ts)

    pair_gcd_gt_1 = 0
    pair_gcd_gt_100 = 0
    total_pairs = n_targets * (n_targets - 1) // 2
    max_pair_gcd_bits = 0
    max_gcd_bits_per_t: List[int] = [0] * n_targets

    all_gcd = ts[0]
    for t in ts[1:]:
        all_gcd = math.gcd(all_gcd, t)

    for i in range(n_targets):
        ti = ts[i]
        for j in range(i + 1, n_targets):
            g = math.gcd(ti, ts[j])
            if g > 1:
                pair_gcd_gt_1 += 1
                if g > 100:
                    pair_gcd_gt_100 += 1
                gb = g.bit_length()
                if gb > max_pair_gcd_bits:
                    max_pair_gcd_bits = gb
                if gb > max_gcd_bits_per_t[i]:
                    max_gcd_bits_per_t[i] = gb
                if gb > max_gcd_bits_per_t[j]:
                    max_gcd_bits_per_t[j] = gb

    frac_pairs_gcd_gt_1 = (pair_gcd_gt_1 / total_pairs) if total_pairs > 0 else 0.0
    frac_pairs_gcd_gt_100 = (pair_gcd_gt_100 / total_pairs) if total_pairs > 0 else 0.0
    med_max_gcd_bits = float(statistics.median(max_gcd_bits_per_t)) if n_targets > 1 else 0.0
    med_max_gcd_ratio = (
        float(statistics.median(g / max(1, b) for g, b in zip(max_gcd_bits_per_t, bits)))
        if n_targets > 1
        else 0.0
    )

    smooth_100 = 0
    smooth_1000 = 0
    smooth_10000 = 0
    smooth_bit_fracs: List[float] = []
    cofactor_bits: List[int] = []

    for t in ts:
        rem = t
        for p in PRIMES_10K:
            if p * p > rem:
                break
            if rem % p == 0:
                while rem % p == 0:
                    rem //= p
                if rem == 1:
                    break
        if rem == 1:
            smooth_10000 += 1
            r2 = t
            for p in PRIMES_10K:
                if p > 1000:
                    break
                while r2 % p == 0:
                    r2 //= p
            if r2 == 1:
                smooth_1000 += 1
                r3 = t
                for p in PRIMES_10K:
                    if p > 100:
                        break
                    while r3 % p == 0:
                        r3 //= p
                if r3 == 1:
                    smooth_100 += 1
        elif rem <= 100:
            smooth_100 += 1
            smooth_1000 += 1
            smooth_10000 += 1
        elif rem <= 1000:
            smooth_1000 += 1
            smooth_10000 += 1
        elif rem <= 10000:
            smooth_10000 += 1

        cof_b = 0 if rem == 1 else rem.bit_length()
        if rem <= 10000:
            cof_b = 0
        cofactor_bits.append(cof_b)
        tb = t.bit_length()
        smooth_bit_fracs.append((tb - cof_b) / tb if tb > 0 else 1.0)

    if n_targets > 1:
        diffs = [ts[k + 1] - ts[k] for k in range(n_targets - 1)]
        diff_bits = [d.bit_length() for d in diffs]
        diff_savings = [ts[k + 1].bit_length() - diffs[k].bit_length() for k in range(n_targets - 1)]
        med_diff_bits = float(statistics.median(diff_bits))
        min_diff_bits = float(min(diff_bits))
        med_diff_savings = float(statistics.median(diff_savings))
        frac_diff_lt_2p16 = sum(1 for d in diffs if d < (1 << 16)) / len(diffs)
        frac_diff_lt_2p24 = sum(1 for d in diffs if d < (1 << 24)) / len(diffs)
        frac_diff_saved_15 = sum(1 for s in diff_savings if s >= 15) / len(diffs)
    else:
        med_diff_bits = float(max_bits)
        min_diff_bits = float(max_bits)
        med_diff_savings = 0.0
        frac_diff_lt_2p16 = 0.0
        frac_diff_lt_2p24 = 0.0
        frac_diff_saved_15 = 0.0

    div_by_other = 0
    div_by_start = 0
    near_mult_15 = 0
    small_ratio = 0
    min_xor_savings: List[int] = []

    for j in range(n_targets):
        tj = ts[j]
        if any(tj % s == 0 for s in starts):
            div_by_start += 1
        is_div = False
        best_rem_bits = tj.bit_length()
        has_small_ratio = False
        best_xor_bits = tj.bit_length()
        for i in range(n_targets):
            if i == j:
                continue
            ti = ts[i]
            xb = (tj ^ ti).bit_length()
            if xb < best_xor_bits:
                best_xor_bits = xb
            if i < j:
                if tj % ti == 0:
                    is_div = True
                q, r = divmod(tj, ti)
                if q <= 1000:
                    has_small_ratio = True
                rem = min(r, ti - r)
                rb = 0 if rem == 0 else rem.bit_length()
                if rb < best_rem_bits:
                    best_rem_bits = rb
        min_xor_savings.append(tj.bit_length() - best_xor_bits)
        if is_div:
            div_by_other += 1
        if has_small_ratio:
            small_ratio += 1
        if tj.bit_length() - best_rem_bits >= 15:
            near_mult_15 += 1

    headroom = value_limit / max(1, ts[-1])

    return {
        "n_starts": float(n_starts),
        "n_targets": float(n_targets),
        "min_start": float(min(starts)),
        "max_start": float(max(starts)),
        "min_bits": float(min_bits),
        "med_bits": med_bits,
        "max_bits": float(max_bits),
        "bit_spread": bit_spread,
        "sum_bits": float(sum_bits),
        "sum_pop": float(sum_pop),
        "naive_cost": float(naive_cost),
        "headroom": float(headroom),
        "all_gcd_gt_1": 1.0 if all_gcd > 1 else 0.0,
        "frac_pairs_gcd_gt_1": frac_pairs_gcd_gt_1,
        "frac_pairs_gcd_gt_100": frac_pairs_gcd_gt_100,
        "max_pair_gcd_bits": float(max_pair_gcd_bits),
        "med_max_gcd_bits": med_max_gcd_bits,
        "med_max_gcd_ratio": med_max_gcd_ratio,
        "frac_100_smooth": smooth_100 / n_targets,
        "frac_1000_smooth": smooth_1000 / n_targets,
        "frac_10000_smooth": smooth_10000 / n_targets,
        "mean_smooth_bit_frac": float(statistics.mean(smooth_bit_fracs)),
        "med_cofactor_bits": float(statistics.median(cofactor_bits)),
        "med_diff_bits": med_diff_bits,
        "min_diff_bits": min_diff_bits,
        "med_diff_savings": med_diff_savings,
        "frac_diff_lt_2p16": frac_diff_lt_2p16,
        "frac_diff_lt_2p24": frac_diff_lt_2p24,
        "frac_diff_saved_15": frac_diff_saved_15,
        "frac_div_by_other": div_by_other / n_targets,
        "frac_div_by_start": div_by_start / n_targets,
        "frac_near_mult_15": near_mult_15 / n_targets,
        "frac_small_ratio": small_ratio / n_targets,
        "med_xor_savings": float(statistics.median(min_xor_savings)),
    }


def standardize(
    rows: List[Dict[str, float]],
    cols: Sequence[str],
    stats: Optional[Tuple[List[float], List[float]]] = None,
) -> Tuple[List[List[float]], Tuple[List[float], List[float]]]:
    if stats is None:
        means = []
        stds = []
        for c in cols:
            vals = [r[c] for r in rows]
            m = statistics.mean(vals)
            s = statistics.pstdev(vals)
            means.append(m)
            stds.append(s if s > 1e-9 else 1.0)
        stats = (means, stds)
    means, stds = stats
    vecs = [[(r[c] - m) / s for c, m, s in zip(cols, means, stds)] for r in rows]
    return vecs, stats


def knn_predict_one(
    query_vec: List[float],
    train_vecs: List[List[float]],
    train_labels: List[str],
    skip_idx: int = -1,
    k: int = 5,
) -> str:
    dists: List[Tuple[float, str]] = []
    for idx, (vec, lbl) in enumerate(zip(train_vecs, train_labels)):
        if idx == skip_idx:
            continue
        d2 = sum((a - b) ** 2 for a, b in zip(query_vec, vec))
        dists.append((d2, lbl))
    dists.sort(key=lambda x: x[0])
    votes: Dict[str, float] = collections.defaultdict(float)
    for d2, lbl in dists[:k]:
        votes[lbl] += 1.0 / (math.sqrt(d2) + 1e-6)
    return max(votes.items(), key=lambda x: x[1])[0]


def classify_puzzles(
    puzzles: Dict[str, Tuple[List[int], List[int], int, int]],
    puzzle_order: List[str],
    practice_csv: Path,
) -> Dict[str, str]:
    """Train 5-NN on practice_puzzles.csv and classify all scored puzzles."""
    practice_rows: List[Dict] = []
    with open(practice_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            starts = json.loads(row["starting_values"])
            targets = json.loads(row["targets"])
            vlim = int(row["value_limit"])
            feat = extract_features(starts, targets, vlim)
            feat["family"] = row["family"]
            practice_rows.append(feat)

    train_vecs, std_stats = standardize(practice_rows, CLASSIFIER_FEATURES)
    train_labels = [r["family"] for r in practice_rows]

    scored_rows: List[Dict] = []
    for pid in puzzle_order:
        starts, targets, vlim, _ = puzzles[pid]
        feat = extract_features(starts, targets, vlim)
        scored_rows.append(feat)

    scored_vecs, _ = standardize(scored_rows, CLASSIFIER_FEATURES, stats=std_stats)
    return {
        pid: knn_predict_one(vec, train_vecs, train_labels, k=5)
        for pid, vec in zip(puzzle_order, scored_vecs)
    }


def quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def analyze_program(
    pid: str,
    starts: List[int],
    targets: List[int],
    vlim: int,
    nreg: int,
    program: List[List],
) -> Dict:
    """Replay a single program and extract op, prefix, spacing, fanout, and register stats."""
    n = len(program)
    regs: List[Optional[int]] = [None] * nreg
    # Source IDs in SSA DAG: start values are -1, -2, ...; instruction s defines node s
    reg_node: List[Optional[int]] = [None] * nreg
    for idx, v in enumerate(starts):
        regs[idx] = v
        reg_node[idx] = -1 - idx

    target_set = set(targets)
    start_targets = [t for t in targets if t in set(starts)]
    seen_targets: Set[int] = set(start_targets)

    op_counts = collections.Counter()
    defined_counts: List[int] = [sum(r is not None for r in regs)]  # before step 0..n
    first_target_step: Optional[int] = None
    target_hits: List[Tuple[int, int]] = []  # (step, value) for first hit of each non-start target

    step_vals: List[Tuple[int, int, int]] = []  # (a, b, res)
    step_parents: List[Tuple[int, int]] = []  # (nodeA, nodeB)
    edge_fanout: List[int] = [0] * n
    consumer_fanout: List[int] = [0] * n
    start_edge_fanout: List[int] = [0] * len(starts)
    start_consumer_fanout: List[int] = [0] * len(starts)

    for step, (op, i, j, d) in enumerate(program):
        a = regs[i]
        b = regs[j]
        na = reg_node[i]
        nb = reg_node[j]
        if a is None or b is None or na is None or nb is None:
            raise ValueError(f"{pid} step {step}: read uninitialized register ({i}, {j})")
        res = apply_op(op, a, b)
        if res is None or res < 1 or res > vlim:
            raise ValueError(f"{pid} step {step}: illegal op {a} {op} {b} -> {res}")

        op_counts[op] += 1
        step_vals.append((a, b, res))
        step_parents.append((na, nb))

        # Edge and unique-consumer fanout updates
        for parent in (na, nb):
            if parent >= 0:
                edge_fanout[parent] += 1
            else:
                start_edge_fanout[-1 - parent] += 1
        for parent in ({na} if na == nb else {na, nb}):
            if parent >= 0:
                consumer_fanout[parent] += 1
            else:
                start_consumer_fanout[-1 - parent] += 1

        regs[d] = res
        reg_node[d] = step
        defined_counts.append(sum(r is not None for r in regs))

        if res in target_set and res not in seen_targets:
            seen_targets.add(res)
            target_hits.append((step, res))
            if first_target_step is None:
                first_target_step = step

    # Exact backward register liveness at boundaries 0..n:
    # live[s] = registers live right before step s (live[n] = empty set).
    live_set: Set[int] = set()
    live_counts: List[int] = [0] * (n + 1)
    for step in range(n - 1, -1, -1):
        _, i, j, d = program[step]
        live_set.discard(d)
        live_set.add(i)
        live_set.add(j)
        live_counts[step] = len(live_set)

    prefix_len = first_target_step if first_target_step is not None else 0
    # After prefix_len instructions execute, state is boundary index prefix_len
    # (or if prefix_len is the first target hit step index s, s instructions 0..s-1 ran before it;
    # boundary prefix_len + 1 is immediately after that first target instruction).
    live_before_first_hit = live_counts[prefix_len] if target_hits else 0
    live_after_first_hit = live_counts[prefix_len + 1] if target_hits else 0
    defined_before_first_hit = defined_counts[prefix_len] if target_hits else defined_counts[0]
    defined_after_first_hit = defined_counts[prefix_len + 1] if target_hits else defined_counts[0]

    hit_steps = [s for s, _ in target_hits]
    gaps = [hit_steps[k + 1] - hit_steps[k] for k in range(len(hit_steps) - 1)]

    max_edge_fanout = max(edge_fanout) if edge_fanout else 0
    max_cons_fanout = max(consumer_fanout) if consumer_fanout else 0
    max_edge_idx = edge_fanout.index(max_edge_fanout) if edge_fanout else -1
    max_cons_idx = consumer_fanout.index(max_cons_fanout) if consumer_fanout else -1

    peak_live = max(live_counts)
    peak_defined = max(defined_counts)
    steps_live_48 = sum(1 for c in live_counts[:-1] if c == nreg)
    steps_def_48 = sum(1 for c in defined_counts[:-1] if c == nreg)

    return {
        "id": pid,
        "len": n,
        "n_targets": len(targets),
        "n_start_targets": len(start_targets),
        "op_counts": op_counts,
        "prefix_len": prefix_len,
        "live_before_first_hit": live_before_first_hit,
        "live_after_first_hit": live_after_first_hit,
        "defined_before_first_hit": defined_before_first_hit,
        "defined_after_first_hit": defined_after_first_hit,
        "target_hits": target_hits,
        "gaps": gaps,
        "mean_gap": statistics.mean(gaps) if gaps else 0.0,
        "edge_fanout": edge_fanout,
        "consumer_fanout": consumer_fanout,
        "start_edge_fanout": start_edge_fanout,
        "start_consumer_fanout": start_consumer_fanout,
        "max_edge_fanout": max_edge_fanout,
        "max_cons_fanout": max_cons_fanout,
        "max_edge_step": max_edge_idx,
        "max_edge_val": step_vals[max_edge_idx][2] if max_edge_idx >= 0 else 0,
        "max_cons_step": max_cons_idx,
        "max_cons_val": step_vals[max_cons_idx][2] if max_cons_idx >= 0 else 0,
        "peak_live": peak_live,
        "peak_defined": peak_defined,
        "steps_live_48": steps_live_48,
        "steps_def_48": steps_def_48,
        "live_counts": live_counts,
        "defined_counts": defined_counts,
        "step_vals": step_vals,
        "step_parents": step_parents,
    }


def extract_cone(target_step: int, step_parents: Sequence[Tuple[int, int]]) -> List[int]:
    """Return sorted SSA instruction indices in backward cone of target_step."""
    visited: Set[int] = set()
    stack = [target_step]
    while stack:
        cur = stack.pop()
        if cur < 0 or cur in visited:
            continue
        visited.add(cur)
        pa, pb = step_parents[cur]
        if pa >= 0 and pa not in visited:
            stack.append(pa)
        if pb >= 0 and pb not in visited:
            stack.append(pb)
    return sorted(visited)


def format_src(node: int, reg: int, starts: Sequence[int]) -> str:
    if node < 0:
        idx = -1 - node
        return f"s{idx}[r{reg}]={starts[idx]}"
    return f"@{node}[r{reg}]"


def print_annotated_trace(
    pid: str,
    family: str,
    starts: List[int],
    targets: List[int],
    vlim: int,
    nreg: int,
    program: List[List],
    st: Dict,
) -> None:
    print("=" * 96)
    print(
        f"TRACE: {pid} | family={family} | len={st['len']} | targets={len(targets)} "
        f"({st['len']/len(targets):.2f} ops/tgt) | nreg={nreg} | vlim={vlim:,} ({vlim.bit_length()}b)"
    )
    print(f"Starts ({len(starts)}): {starts}")
    print(
        f"Anatomy: prefix_before_1st_hit={st['prefix_len']} ops | "
        f"live_before_hit={st['live_before_first_hit']}, live_after_hit={st['live_after_first_hit']} | "
        f"def_before_hit={st['defined_before_first_hit']} | "
        f"peak_live={st['peak_live']}/{nreg} | peak_def={st['peak_defined']}/{nreg} | "
        f"max_interm_fanout={st['max_cons_fanout']} cons ({st['max_edge_fanout']} edges)"
    )

    hit_step_to_rank = {step: idx + 1 for idx, (step, _) in enumerate(st["target_hits"])}
    step_vals = st["step_vals"]
    cons_fanout = st["consumer_fanout"]
    edge_fanout = st["edge_fanout"]

    print(f"\nFirst {min(35, len(program))} instructions:")
    for step in range(min(35, len(program))):
        op, i, j, d = program[step]
        a, b, res = step_vals[step]
        tgt_tag = f"  <== TARGET #{hit_step_to_rank[step]}" if step in hit_step_to_rank else ""
        fan_tag = (
            f"fan={cons_fanout[step]}"
            if cons_fanout[step] == edge_fanout[step]
            else f"fan={cons_fanout[step]}({edge_fanout[step]}e)"
        )
        print(
            f"  {step:3d}: r{d:<2d} = r{i:<2d} {op} r{j:<2d} | "
            f"{a} {op} {b} = {res} ({res.bit_length()}b, {fan_tag}){tgt_tag}"
        )

    print("\nFirst 3 non-start target derivations (SSA backward cones):")
    shown_nodes: Dict[int, int] = {}  # node -> first target rank that built it
    for rank, (t_step, t_val) in enumerate(st["target_hits"][:3], start=1):
        cone = extract_cone(t_step, st["step_parents"])
        novel_nodes = [u for u in cone if u not in shown_nodes]
        reused_nodes = [u for u in cone if u in shown_nodes]
        print(
            f"  Target #{rank}: val={t_val} ({t_val.bit_length()}b) at step {t_step} | "
            f"total_cone={len(cone)} ops (new={len(novel_nodes)}, reused_from_earlier={len(reused_nodes)})"
        )
        if reused_nodes:
            reused_preview = ", ".join(
                f"@{u}={step_vals[u][2]}(T#{shown_nodes[u]})" for u in reused_nodes[:12]
            )
            if len(reused_nodes) > 12:
                reused_preview += f", ... (+{len(reused_nodes) - 12} more)"
            print(f"    Reused nodes: {reused_preview}")
        for u in novel_nodes:
            op, i, j, d = program[u]
            a, b, res = step_vals[u]
            na, nb = st["step_parents"][u]
            sa = format_src(na, i, starts)
            sb = format_src(nb, j, starts)
            marker = " [TARGET]" if u == t_step else (f" [also T#{hit_step_to_rank[u]}]" if u in hit_step_to_rank else "")
            print(
                f"    @{u:3d}: r{d:<2d} = {sa} {op} {sb} -> {res} "
                f"({a} {op} {b} = {res}, {res.bit_length()}b){marker}"
            )
            shown_nodes[u] = rank


def main() -> None:
    mgr = SolutionManager(
        puzzles_csv=str(_REPO_ROOT / "data" / "puzzles.csv"),
        solutions_dir=str(_REPO_ROOT / "solutions"),
    )
    practice_csv = _REPO_ROOT / "data" / "practice_puzzles.csv"
    families_by_pid = classify_puzzles(mgr.puzzles, mgr.puzzle_order, practice_csv)

    stats_by_pid: Dict[str, Dict] = {}
    for pid in mgr.puzzle_order:
        best = mgr.get_best(pid)
        if best is None:
            raise RuntimeError(f"Missing solution for {pid} in solutions/")
        starts, targets, vlim, nreg = mgr.puzzles[pid]
        prog = best["program"]
        if len(prog) != best["length"]:
            raise RuntimeError(f"Length mismatch in {pid}: {len(prog)} vs {best['length']}")
        stats_by_pid[pid] = analyze_program(pid, starts, targets, vlim, nreg, prog)

    total_ops = sum(s["len"] for s in stats_by_pid.values())
    total_tgts = sum(s["n_targets"] for s in stats_by_pid.values())

    pids_by_fam: Dict[str, List[str]] = {f: [] for f in FAMILIES}
    for pid in mgr.puzzle_order:
        pids_by_fam[families_by_pid[pid]].append(pid)

    print("=" * 96)
    print(f"1. PER-FAMILY BREAKDOWN OF FRONTIER STORE (solutions/: {len(mgr.puzzle_order)} puzzles, {total_ops:,} ops)")
    print("=" * 96)
    print(
        f"{'family':<15} {'count':>6} {'total_ops':>11} {'share%':>8} "
        f"{'mean_len':>10} {'total_tgts':>11} {'ops/tgt':>9}"
    )
    print("-" * 76)
    for fam in FAMILIES:
        pids = pids_by_fam[fam]
        f_ops = sum(stats_by_pid[p]["len"] for p in pids)
        f_tgts = sum(stats_by_pid[p]["n_targets"] for p in pids)
        print(
            f"{fam:<15} {len(pids):>6d} {f_ops:>11,} {100*f_ops/total_ops:>7.2f}% "
            f"{f_ops/len(pids):>10.2f} {f_tgts:>11,} {f_ops/f_tgts:>9.3f}"
        )
    print("-" * 76)
    print(
        f"{'OVERALL':<15} {len(mgr.puzzle_order):>6d} {total_ops:>11,} {'100.00%':>8} "
        f"{total_ops/len(mgr.puzzle_order):>10.2f} {total_tgts:>11,} {total_ops/total_tgts:>9.3f}"
    )

    # Section 2: Global Program Anatomy
    print("\n" + "=" * 96)
    print("2. GLOBAL PROGRAM ANATOMY ACROSS ALL 1,000 PUZZLES")
    print("=" * 96)

    groups = [(fam, pids_by_fam[fam]) for fam in FAMILIES] + [("OVERALL", mgr.puzzle_order)]

    print("\n2a. Operation Mix (+, -, *, /):")
    print(f"{'family':<15} {'total_ops':>10} {'+':>15} {'-':>15} {'*':>15} {'/':>15}")
    print("-" * 90)
    for name, pids in groups:
        oc = collections.Counter()
        for p in pids:
            oc.update(stats_by_pid[p]["op_counts"])
        tot = sum(oc.values())
        cells = [f"{oc[op]:,} ({100*oc[op]/tot:4.1f}%)" for op in ("+", "-", "*", "/")]
        print(f"{name:<15} {tot:>10,} " + " ".join(c.rjust(15) for c in cells))

    print("\n2b. Setup / Basis Prefix Length (ops before 1st non-start target hit) & Prefix-End Registers:")
    print(
        f"{'family':<15} {'mean_pfx':>9} {'med_pfx':>8} {'p90_pfx':>8} {'min/max':>10} "
        f"{'live_bef':>9} {'live_aft':>9} {'def_aft':>8}"
    )
    print("-" * 84)
    for name, pids in groups:
        pfxs = sorted(stats_by_pid[p]["prefix_len"] for p in pids)
        lb = statistics.mean(stats_by_pid[p]["live_before_first_hit"] for p in pids)
        la = statistics.mean(stats_by_pid[p]["live_after_first_hit"] for p in pids)
        da = statistics.mean(stats_by_pid[p]["defined_after_first_hit"] for p in pids)
        print(
            f"{name:<15} {statistics.mean(pfxs):>9.2f} {quantile(pfxs, 0.5):>8.1f} "
            f"{quantile(pfxs, 0.9):>8.1f} {f'{pfxs[0]}/{pfxs[-1]}':>10} "
            f"{lb:>9.2f} {la:>9.2f} {da:>8.2f}"
        )

    print("\n2c. Instructions Between Consecutive Distinct Target Hits (pooled gaps & puzzle means):")
    print(
        f"{'family':<15} {'n_gaps':>8} {'pool_mean':>10} {'puzz_mean':>10} "
        f"{'med_gap':>8} {'p90_gap':>8} {'max_gap':>8}"
    )
    print("-" * 74)
    for name, pids in groups:
        all_gaps = sorted(g for p in pids for g in stats_by_pid[p]["gaps"])
        puzz_means = [stats_by_pid[p]["mean_gap"] for p in pids if stats_by_pid[p]["gaps"]]
        print(
            f"{name:<15} {len(all_gaps):>8,} {statistics.mean(all_gaps):>10.2f} "
            f"{statistics.mean(puzz_means):>10.2f} {quantile(all_gaps, 0.5):>8.1f} "
            f"{quantile(all_gaps, 0.9):>8.1f} {all_gaps[-1]:>8d}"
        )

    print("\n2d. Max Intermediate Fanout Distribution per Puzzle (unique consumers; edge fanout in parentheses if different):")
    print(
        f"{'family':<15} {'mean':>7} {'min':>5} {'p25':>6} {'p50':>6} {'p75':>6} "
        f"{'p90':>6} {'p95':>6} {'max':>6} {'edge_mean':>10} {'start_max_med':>14}"
    )
    print("-" * 96)
    for name, pids in groups:
        cf = sorted(stats_by_pid[p]["max_cons_fanout"] for p in pids)
        ef = sorted(stats_by_pid[p]["max_edge_fanout"] for p in pids)
        sf = sorted(max(stats_by_pid[p]["start_consumer_fanout"]) for p in pids)
        print(
            f"{name:<15} {statistics.mean(cf):>7.2f} {cf[0]:>5d} {quantile(cf, 0.25):>6.1f} "
            f"{quantile(cf, 0.5):>6.1f} {quantile(cf, 0.75):>6.1f} {quantile(cf, 0.9):>6.1f} "
            f"{quantile(cf, 0.95):>6.1f} {cf[-1]:>6d} {statistics.mean(ef):>10.2f} "
            f"{quantile(sf, 0.5):>14.1f}"
        )

    all_max_cf = [stats_by_pid[p]["max_cons_fanout"] for p in mgr.puzzle_order]
    buckets = [
        ("0-2", lambda x: x <= 2),
        ("3-5", lambda x: 3 <= x <= 5),
        ("6-10", lambda x: 6 <= x <= 10),
        ("11-20", lambda x: 11 <= x <= 20),
        ("21-40", lambda x: 21 <= x <= 40),
        ("41+", lambda x: x >= 41),
    ]
    b_str = ", ".join(
        f"{label}: {sum(1 for x in all_max_cf if pred(x))}" for label, pred in buckets
    )
    print(f"  Max consumer fanout buckets (1,000 puzzles): {b_str}")

    top_fanout = sorted(
        (
            (
                stats_by_pid[p]["max_cons_fanout"],
                stats_by_pid[p]["max_edge_fanout"],
                p,
                families_by_pid[p],
                stats_by_pid[p]["max_cons_step"],
                stats_by_pid[p]["max_cons_val"],
            )
            for p in mgr.puzzle_order
        ),
        reverse=True,
    )[:5]
    print("  Top-5 highest-fanout intermediate values:")
    for cf, ef, p, fam, step, val in top_fanout:
        print(f"    {p} ({fam:<14}) step {step:3d}: val={val} ({val.bit_length()}b), cons_fanout={cf}, edge_fanout={ef}")

    print("\n2e. Register Utilization (Live vs Defined/Occupied across 48 registers):")
    print(
        f"{'family':<15} {'pk_live':>8} {'p90_live':>8} {'pk_live=48':>13} {'pk_live>=44':>14} "
        f"{'steps_l=48':>11} {'pk_def':>8} {'pk_def=48':>13} {'steps_d=48':>11}"
    )
    print("-" * 108)
    for name, pids in groups:
        pkl = sorted(stats_by_pid[p]["peak_live"] for p in pids)
        pkd = sorted(stats_by_pid[p]["peak_defined"] for p in pids)
        n_l48 = sum(1 for x in pkl if x == 48)
        n_l44 = sum(1 for x in pkl if x >= 44)
        n_d48 = sum(1 for x in pkd if x == 48)
        tot_steps = sum(stats_by_pid[p]["len"] for p in pids)
        sl48 = sum(stats_by_pid[p]["steps_live_48"] for p in pids)
        sd48 = sum(stats_by_pid[p]["steps_def_48"] for p in pids)
        cnt = len(pids)
        print(
            f"{name:<15} {statistics.mean(pkl):>8.2f} {quantile(pkl, 0.9):>8.1f} "
            f"{f'{n_l48} ({100*n_l48/cnt:.1f}%)':>13} {f'{n_l44} ({100*n_l44/cnt:.1f}%)':>14} "
            f"{100*sl48/tot_steps:>10.2f}% {statistics.mean(pkd):>8.2f} "
            f"{f'{n_d48} ({100*n_d48/cnt:.1f}%)':>13} {100*sd48/tot_steps:>10.2f}%"
        )

    # Section 3: Annotated traces of 4 representative programs from manifest
    print("\n" + "=" * 96)
    print("3. REPRESENTATIVE 125,190 PROGRAM TRACES FROM 16-PUZZLE MANIFEST")
    print("=" * 96)
    manifest_by_fam: Dict[str, List[str]] = collections.defaultdict(list)
    for pid in MANIFEST_16:
        manifest_by_fam[families_by_pid[pid]].append(pid)

    print("16-puzzle manifest classification:")
    for fam in FAMILIES:
        ps = manifest_by_fam.get(fam, [])
        if ps:
            desc = ", ".join(f"{p}(len={stats_by_pid[p]['len']})" for p in sorted(ps, key=lambda x: stats_by_pid[x]["len"]))
            print(f"  {fam:<15}: {desc}")

    target_fams = ["independent", "shared", "mixed", "multiplicative"]
    for fam in target_fams:
        pool = manifest_by_fam.get(fam) or pids_by_fam[fam]
        pool_sorted = sorted(pool, key=lambda p: stats_by_pid[p]["len"])
        rep_pid = pool_sorted[len(pool_sorted) // 2]
        starts, targets, vlim, nreg = mgr.puzzles[rep_pid]
        prog = mgr.get_best(rep_pid)["program"]
        print()
        print_annotated_trace(
            rep_pid,
            fam,
            starts,
            targets,
            vlim,
            nreg,
            prog,
            stats_by_pid[rep_pid],
        )


if __name__ == "__main__":
    main()
