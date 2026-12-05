"""Exploratory Data Analysis & Family Profiler for Santa 2026 - The Elf Calculator."""

import collections
import csv
import json
import math
import statistics
from typing import Dict, List, Sequence, Tuple


def sieve_primes(limit: int) -> List[int]:
    is_prime = bytearray([1]) * (limit + 1)
    is_prime[0] = is_prime[1] = 0
    for p in range(2, int(limit**0.5) + 1):
        if is_prime[p]:
            is_prime[p * p : limit + 1 : p] = bytearray(len(range(p * p, limit + 1, p)))
    return [i for i in range(2, limit + 1) if is_prime[i]]


PRIMES_10K = sieve_primes(10000)


def trace_instructions(
    starts: List[int],
    targets: List[int],
    program: List[List],
    n_registers: int,
    limit_steps: int = 25,
) -> List[str]:
    regs: List[int | None] = [None] * n_registers
    for idx, v in enumerate(starts):
        regs[idx] = v
    target_set = set(targets)
    lines = []
    for step, (op, i, j, d) in enumerate(program[:limit_steps]):
        vi, vj = regs[i], regs[j]
        assert vi is not None and vj is not None
        if op == "+":
            res = vi + vj
        elif op == "-":
            res = vi - vj
        elif op == "*":
            res = vi * vj
        else:
            res = vi // vj
        regs[d] = res
        hit = " [TARGET HIT]" if res in target_set else ""
        b = bin(res)[2:]
        b_preview = b if len(b) <= 24 else f"{b[:12]}...{b[-8:]}"
        lines.append(
            f"  {step:2d}: r{d:<2d} = r{i:<2d} {op} r{j:<2d}  "
            f"({vi} {op} {vj} = {res}, bits={res.bit_length()}, bin={b_preview}){hit}"
        )
    return lines


def analyze_sample_submission(
    puzzles_csv: str = "data/puzzles.csv",
    sub_csv: str = "data/sample_submission.csv",
) -> Dict[str, Dict]:
    puzzles: Dict[str, Tuple[List[int], List[int], int, int]] = {}
    with open(puzzles_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            puzzles[row["id"]] = (
                json.loads(row["starting_values"]),
                json.loads(row["targets"]),
                int(row["value_limit"]),
                int(row["registers"]),
            )

    sub_programs: Dict[str, List[List]] = {}
    with open(sub_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sub_programs[row["id"]] = json.loads(row["program"])

    op_counts = collections.Counter()
    lengths: List[Tuple[int, str]] = []
    max_reg_written_overall = -1
    max_reg_read_overall = -1
    max_reg_per_puzzle: List[int] = []
    exact_fit_diffs: List[int] = []
    naive_formula_matches = 0
    per_puzzle_stats: Dict[str, Dict] = {}

    for pid, prog in sub_programs.items():
        starts, targets, vlim, nreg = puzzles[pid]
        plen = len(prog)
        lengths.append((plen, pid))

        p_max_reg = len(starts) - 1
        for op, i, j, d in prog:
            op_counts[op] += 1
            if i > max_reg_read_overall:
                max_reg_read_overall = i
            if j > max_reg_read_overall:
                max_reg_read_overall = j
            if d > max_reg_written_overall:
                max_reg_written_overall = d
            p_max_reg = max(p_max_reg, i, j, d)
        max_reg_per_puzzle.append(p_max_reg)

        # Binary double-and-add cost:
        # Constructing 1 from r0 / r0 (1 step), 2 = 1+1 (1 step), then per target
        # (bit_length - 1) doublings + (popcount - 1) additions (for targets > 1).
        # Wait: let's test the exact baseline formula!
        dbl_add_cost = sum(
            ((t.bit_length() - 1) + (t.bit_count() - 1)) if t > 1 else 0
            for t in targets
        )
        diff = plen - dbl_add_cost
        exact_fit_diffs.append(diff)
        if diff == 1:
            # 1 setup op: r4 = r0 / r0 (= 1), then build each target in r5 via r5+r5 and r5+r4!
            naive_formula_matches += 1

        per_puzzle_stats[pid] = {
            "len": plen,
            "n_targets": len(targets),
            "n_starts": len(starts),
            "max_reg": p_max_reg,
            "dbl_add_diff": diff,
        }

    lengths_sorted = sorted(lengths)
    len_vals = [x[0] for x in lengths_sorted]
    total_insts = sum(len_vals)
    total_ops = sum(op_counts.values())

    print("=" * 80)
    print("1. SAMPLE SUBMISSION FORENSICS (data/sample_submission.csv)")
    print("=" * 80)
    print(f"Puzzles: {len(sub_programs)} | Total instructions: {total_insts:,}")
    print(
        f"Length distribution: min={len_vals[0]}, p10={len_vals[len(len_vals)//10]}, "
        f"median={statistics.median(len_vals):.1f}, mean={statistics.mean(len_vals):.2f}, "
        f"p90={len_vals[int(len(len_vals)*0.9)]}, max={len_vals[-1]}"
    )
    print(
        f"Register usage across all 1,000 puzzles (limit=48): "
        f"max_reg_read={max_reg_read_overall}, max_reg_written={max_reg_written_overall}, "
        f"max_distinct_regs_used={max(max_reg_per_puzzle) + 1} "
        f"(median={statistics.median(max_reg_per_puzzle) + 1:.0f} regs used -> ~42 registers idle!)"
    )
    print("Operation counts:")
    for op in ("+", "-", "*", "/"):
        c = op_counts[op]
        print(f"  '{op}': {c:>9,} ({100.0 * c / total_ops:6.2f}%)")

    diff_counter = collections.Counter(exact_fit_diffs)
    print(f"Baseline algorithmic fit: len(prog) - sum((bit_length-1)+(popcount-1)): {dict(diff_counter.most_common(10))}")
    print(
        f"  -> Exact match to `1 + sum((bit_length-1)+(popcount-1))`: "
        f"{naive_formula_matches}/{len(sub_programs)} puzzles!"
    )

    print("\nTop 10 heaviest puzzles in sample_submission.csv:")
    for plen, pid in lengths_sorted[-10:][::-1]:
        starts, targets, _, _ = puzzles[pid]
        print(
            f"  {pid}: len={plen:,} | n_targets={len(targets)} | n_starts={len(starts)} | "
            f"inst/target={plen / len(targets):.2f} | max_bits={max(t.bit_length() for t in targets)}"
        )

    shortest_pid = lengths_sorted[0][1]
    longest_pid = lengths_sorted[-1][1]
    for label, pid in [
        ("scored_0001 (first)", "scored_0001"),
        (f"{shortest_pid} (shortest)", shortest_pid),
        (f"{longest_pid} (longest)", longest_pid),
    ]:
        starts, targets, _, nreg = puzzles[pid]
        prog = sub_programs[pid]
        print(f"\nTrace first 20 instructions of {label} (len={len(prog)}, starts={starts}, targets[0..2]={targets[:3]}):")
        for line in trace_instructions(starts, targets, prog, nreg, limit_steps=20):
            print(line)

    return per_puzzle_stats


def extract_features(starts: List[int], targets: List[int], value_limit: int) -> Dict[str, float]:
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

    # Pairwise GCDs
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

    # Smoothness via trial division up to 10,000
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
        # Check if remaining rem is <= threshold (since we broke early if p*p > rem, rem is prime!)
        if rem == 1:
            # Find largest prime factor? We just check rem == 1 for 10000-smooth; let's check 100 and 1000 quickly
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

        # Bit fraction stripped by primes <= 10000
        cof_b = 0 if rem == 1 else rem.bit_length()
        if rem <= 10000:
            cof_b = 0
        cofactor_bits.append(cof_b)
        tb = t.bit_length()
        smooth_bit_fracs.append((tb - cof_b) / tb if tb > 0 else 1.0)

    # Consecutive differences on sorted targets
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

    # Divisibility & near-multiple relations t_j = k * t_i +- d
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


def standardize(rows: List[Dict[str, float]], cols: List[str], stats=None):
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


def print_family_table(by_family: Dict[str, List[Dict[str, float]]], families: Sequence[str]) -> None:
    cols = [
        ("n", lambda rs: f"{len(rs):>3d}"),
        ("n_tgt", lambda rs: f"{statistics.mean(r['n_targets'] for r in rs):5.1f}"),
        ("max_b", lambda rs: f"{statistics.mean(r['max_bits'] for r in rs):5.1f}"),
        ("sprd_b", lambda rs: f"{statistics.mean(r['bit_spread'] for r in rs):6.1f}"),
        ("gcd>1%", lambda rs: f"{100*statistics.mean(r['frac_pairs_gcd_gt_1'] for r in rs):6.1f}"),
        ("gcd>100%", lambda rs: f"{100*statistics.mean(r['frac_pairs_gcd_gt_100'] for r in rs):8.1f}"),
        ("maxGcdB", lambda rs: f"{statistics.mean(r['med_max_gcd_bits'] for r in rs):7.1f}"),
        ("sm10k%", lambda rs: f"{100*statistics.mean(r['frac_10000_smooth'] for r in rs):6.1f}"),
        ("smBit%", lambda rs: f"{100*statistics.mean(r['mean_smooth_bit_frac'] for r in rs):6.1f}"),
        ("cof_b", lambda rs: f"{statistics.mean(r['med_cofactor_bits'] for r in rs):5.1f}"),
        ("diffSav", lambda rs: f"{statistics.mean(r['med_diff_savings'] for r in rs):7.1f}"),
        ("nearM%", lambda rs: f"{100*statistics.mean(r['frac_near_mult_15'] for r in rs):6.1f}"),
        ("divOth%", lambda rs: f"{100*statistics.mean(r['frac_div_by_other'] for r in rs):7.1f}"),
        ("divStr%", lambda rs: f"{100*statistics.mean(r['frac_div_by_start'] for r in rs):7.1f}"),
        ("xorSav", lambda rs: f"{statistics.mean(r['med_xor_savings'] for r in rs):6.1f}"),
    ]
    header = f"{'family':<15} " + " ".join(name for name, _ in cols)
    print(header)
    print("-" * len(header))
    for fam in families:
        rs = by_family[fam]
        row_str = f"{fam:<15} " + " ".join(
            fn(rs).rjust(len(name)) for name, fn in cols
        )
        print(row_str)


def main() -> None:
    sub_stats = analyze_sample_submission()

    # 2. Practice Puzzles
    practice_rows = []
    with open("data/practice_puzzles.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            starts = json.loads(row["starting_values"])
            targets = json.loads(row["targets"])
            vlim = int(row["value_limit"])
            feat = extract_features(starts, targets, vlim)
            feat["lower_bound"] = float(row["lower_bound"])
            feat["family"] = row["family"]
            feat["design_tier"] = row["design_tier"]
            feat["id"] = row["id"]
            practice_rows.append(feat)

    by_family: Dict[str, List[Dict[str, float]]] = collections.defaultdict(list)
    tier_by_family: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in practice_rows:
        by_family[r["family"]].append(r)
        tier_by_family[r["family"]][r["design_tier"]] += 1

    families = ["independent", "shared", "mixed", "multiplicative", "tiny"]
    print("\n" + "=" * 80)
    print("2. PRACTICE PUZZLES FAMILY PROFILING (data/practice_puzzles.csv, 200 puzzles)")
    print("=" * 80)
    print_family_table(by_family, families)

    print("\nPractice family details (tiers, lower_bound, naive baseline estimate):")
    for fam in families:
        rs = by_family[fam]
        mean_lb = statistics.mean(r["lower_bound"] for r in rs)
        mean_naive = statistics.mean(r["naive_cost"] for r in rs)
        mean_headroom = statistics.median(r["headroom"] for r in rs)
        print(
            f"  {fam:<15}: tiers={dict(tier_by_family[fam])} | "
            f"mean_lb={mean_lb:6.1f} | mean_naive={mean_naive:7.1f} | "
            f"ratio(naive/lb)={mean_naive/mean_lb:5.2f}x | med_headroom={mean_headroom:.3f}x"
        )

    # 3. Scored Puzzles Classification & Breakdown
    scored_rows = []
    scored_ids = []
    with open("data/puzzles.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            starts = json.loads(row["starting_values"])
            targets = json.loads(row["targets"])
            vlim = int(row["value_limit"])
            feat = extract_features(starts, targets, vlim)
            feat["id"] = row["id"]
            scored_rows.append(feat)
            scored_ids.append(row["id"])

    train_vecs, std_stats = standardize(practice_rows, CLASSIFIER_FEATURES)
    train_labels = [r["family"] for r in practice_rows]

    # Leave-one-out CV
    correct = 0
    conf: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for i in range(len(train_vecs)):
        pred = knn_predict_one(train_vecs[i], train_vecs, train_labels, skip_idx=i, k=5)
        true = train_labels[i]
        conf[true][pred] += 1
        if pred == true:
            correct += 1

    print("\n" + "=" * 80)
    print("3. SCORED DATASET (data/puzzles.csv, 1,000 puzzles) ESTIMATED FAMILY BREAKDOWN")
    print("=" * 80)
    print(f"5-NN Leave-One-Out CV Accuracy on practice_puzzles.csv: {correct}/{len(train_vecs)} ({100*correct/len(train_vecs):.1f}%)")
    print("LOO Confusion Matrix (rows=true, cols=predicted):")
    print(f"{'true\\pred':<15} " + " ".join(f"{f[:7]:>7}" for f in families))
    for tf in families:
        print(f"{tf:<15} " + " ".join(f"{conf[tf][pf]:>7d}" for pf in families))

    scored_vecs, _ = standardize(scored_rows, CLASSIFIER_FEATURES, stats=std_stats)
    est_by_family: Dict[str, List[Dict]] = collections.defaultdict(list)
    for r, vec in zip(scored_rows, scored_vecs):
        pred = knn_predict_one(vec, train_vecs, train_labels, k=5)
        r["pred_family"] = pred
        r["sample_len"] = sub_stats[r["id"]]["len"]
        est_by_family[pred].append(r)

    total_score = sum(sub_stats[pid]["len"] for pid in scored_ids)
    print("\nEstimated Family Share of Baseline Score (1,490,379):")
    print(
        f"{'est_family':<15} {'count':>6} {'total_inst':>12} {'share%':>8} "
        f"{'mean_len':>10} {'mean_tgts':>10} {'inst/tgt':>9}"
    )
    print("-" * 76)
    for fam in families:
        rs = est_by_family[fam]
        tot = sum(r["sample_len"] for r in rs)
        cnt = len(rs)
        mean_l = tot / cnt if cnt else 0.0
        mean_t = statistics.mean(r["n_targets"] for r in rs) if cnt else 0.0
        inst_t = tot / sum(r["n_targets"] for r in rs) if cnt else 0.0
        print(
            f"{fam:<15} {cnt:>6d} {tot:>12,} {100*tot/total_score:>7.2f}% "
            f"{mean_l:>10.1f} {mean_t:>10.1f} {inst_t:>9.2f}"
        )

    print("\nFeature comparison of estimated families on puzzles.csv:")
    print_family_table(est_by_family, families)

    print("\n" + "=" * 80)
    print("4. KEY FINDINGS & BIGGEST INSTRUCTION SAVINGS")
    print("=" * 80)
    print(
        "- Sample submission uses a pure binary double-and-add loop in just ~2 registers (r4=1, r5=accum),\n"
        "  leaving ~42 of the 48 registers completely unused (~100% of '+' and '/' ops, 0% '*' or '-').\n"
        "- Each 55-60 bit target costs ~85-90 instructions independently (~1.49M total across ~17.5k targets).\n"
        "- Base-B / Windowed-NAF / Digit-Reuse: Replacing binary double-and-add (~1.5 ops/bit) with\n"
        "  shared precomputed digits in base B in {16,32,64,256} or NAF cuts additions by ~3-5x on\n"
        "  independent & mixed targets using 10-30 idle registers.\n"
        "- Multiplicative DAGs: 'multiplicative' targets are overwhelmingly smooth or share large\n"
        "  factors; factoring and building shared prime-power/product DAGs collapses ~80-90 ops/target\n"
        "  down toward ~10-25 ops/target.\n"
        "- Shared/Difference/Linear-Combination: 'shared' & 'mixed' puzzles exhibit shared prefixes,\n"
        "  small consecutive differences, or affine/near-multiple links t_j = k*t_i +- d; reusing\n"
        "  existing targets & intermediates avoids rebuilding upper bits from scratch.\n"
        "- Tiny puzzles: Exact BFS / Meet-in-the-Middle can hit near lower_bound directly."
    )


if __name__ == "__main__":
    main()
