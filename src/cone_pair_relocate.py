"""2-target cone pair deletion and latent-ancestor / sequential co-synthesis."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.cone_relocate import (
    BackEdge,
    DeepExprNode,
    _all_dead_regs,
    _backward_edges_with_e,
    _backward_self_edges,
    _dedup_expr_nodes,
    _schedule_expr_in_dead,
    synth_target_deep,
)
from src.program_graph import apply_op
from src.verify import verify_program
from src.window_replace import replay_states


def extract_pair_cones(
    starts: Sequence[int],
    targets: Sequence[int],
    program: Sequence[Sequence],
    nreg: int,
) -> List[Tuple[int, int, List[int], int, int, int]]:
    """Extract exclusive cones for all unordered pairs of out-degree-0 unique targets.

    Returns list of (t1, t2, sorted_pair_cone, k1, k2, k_shared) sorted by
    descending (k_shared, len(pair_cone)).
    """
    reg_def: List[Optional[int]] = [None] * nreg
    reg_val: List[Optional[int]] = [None] * nreg
    for r, v in enumerate(starts):
        if r < nreg:
            reg_def[r] = -1
            reg_val[r] = v

    n_inst = len(program)
    inst_val: List[int] = [0] * n_inst
    parents: List[List[int]] = [[] for _ in range(n_inst)]
    children: List[Set[int]] = [set() for _ in range(n_inst)]

    for idx, inst in enumerate(program):
        op, a, b, d = inst
        va, vb = reg_val[a], reg_val[b]
        if va is None or vb is None:
            return []
        res = apply_op(op, va, vb)
        if res is None:
            return []
        inst_val[idx] = res
        pa, pb = reg_def[a], reg_def[b]
        if pa is not None and pa >= 0:
            parents[idx].append(pa)
            children[pa].add(idx)
        if pb is not None and pb >= 0 and pb != pa:
            parents[idx].append(pb)
            children[pb].add(idx)
        reg_def[d] = idx
        reg_val[d] = res

    start_set = set(starts)
    target_set = set(targets) - start_set
    target_producers: Dict[int, List[int]] = {}
    for idx, v in enumerate(inst_val):
        if v in target_set:
            target_producers.setdefault(v, []).append(idx)

    out0: List[Tuple[int, int]] = []
    for t_val, prod_list in target_producers.items():
        if len(prod_list) == 1 and not children[prod_list[0]]:
            out0.append((t_val, prod_list[0]))

    def _exclusive_cone(roots: Set[int], root_vals: Set[int]) -> Set[int]:
        sole_other = {
            pl[0]
            for t_other, pl in target_producers.items()
            if t_other not in root_vals and len(pl) == 1
        }
        cone = set(roots)
        changed = True
        while changed:
            changed = False
            cands = {
                p
                for u in cone
                for p in parents[u]
                if p not in cone and p not in sole_other
            }
            for p in cands:
                if children[p] <= cone:
                    cone.add(p)
                    changed = True
        return cone

    singles: Dict[int, Set[int]] = {
        tv: _exclusive_cone({root}, {tv}) for tv, root in out0
    }

    pairs: List[Tuple[int, int, List[int], int, int, int]] = []
    for i in range(len(out0)):
        t1, r1 = out0[i]
        k1 = len(singles[t1])
        for j in range(i + 1, len(out0)):
            t2, r2 = out0[j]
            k2 = len(singles[t2])
            cp = _exclusive_cone({r1, r2}, {t1, t2})
            k_sh = len(cp) - k1 - k2
            pairs.append((t1, t2, sorted(cp), k1, k2, k_sh))

    pairs.sort(key=lambda item: (-item[5], -len(item[2]), item[0], item[1]))
    return pairs


def _b1_map_for_goal(goal: int, live_vals: Sequence[int], vlim: int) -> Dict[int, BackEdge]:
    """Return z -> BackEdge for all z producing goal in 1 op via live_vals."""
    out: Dict[int, BackEdge] = {}
    for z, op, z_left, _ in _backward_self_edges(goal):
        if 1 <= z <= vlim and z != goal and z not in out:
            out[z] = (z, op, z_left, None)
    for e in live_vals:
        for z, op, z_left, e_used in _backward_edges_with_e(goal, e, vlim):
            if 1 <= z <= vlim and z != goal and z not in out:
                out[z] = (z, op, z_left, e_used)
    return out


def _cf_and_gcd_ancestors(t1: int, t2: int, live_set: Set[int], vlim: int) -> List[int]:
    """Candidate latent shared ancestors via GCD and continued-fraction convergents."""
    cands: Set[int] = set()
    g = math.gcd(t1, t2)
    if g >= 16 and g <= vlim and g not in live_set:
        cands.add(g)

    hi, lo = (t1, t2) if t1 >= t2 else (t2, t1)
    if lo >= 64:
        b_lo = lo.bit_length()
        b_hi = hi.bit_length()
        a_num, b_den = hi, lo
        p0, p1 = 0, 1
        q0, q1 = 1, 0
        while b_den:
            q_cf = a_num // b_den
            a_num, b_den = b_den, a_num % b_den
            p2 = q_cf * p1 + p0
            q2 = q_cf * q1 + q0
            p0, p1 = p1, p2
            q0, q1 = q1, q2
            if q1 > 500 or p1 > 2000:
                break
            if not (p1 == 1 and q1 == 1):
                x = (lo + q1 // 2) // q1
                if 64 <= x <= vlim and x not in live_set:
                    r1 = abs(lo - q1 * x)
                    r2 = abs(hi - p1 * x)
                    ok1 = (r1 == 0) or (r1 <= 65536) or (r1.bit_length() + 10 <= b_lo)
                    ok2 = (r2 == 0) or (r2 <= 65536) or (r2.bit_length() + 10 <= b_hi)
                    if ok1 and ok2:
                        cands.add(x)
                        if lo % q1 == 0 and (lo // q1) not in live_set:
                            cands.add(lo // q1)
                        if hi % p1 == 0 and (hi // p1) not in live_set:
                            cands.add(hi // p1)

    return sorted(cands, key=lambda x: (x.bit_length(), x))[:6]


def _merge_expr_chains(
    chain_a: Sequence[DeepExprNode],
    chain_b: Sequence[DeepExprNode],
) -> List[DeepExprNode]:
    """Concatenate chain_a and chain_b, rewiring any leaves of chain_b produced in chain_a."""
    val_to_idx: Dict[int, int] = {}
    for idx, (_op, _rl, _rr, val) in enumerate(chain_a):
        if val not in val_to_idx:
            val_to_idx[val] = idx

    off = len(chain_a)

    def remap(ref: Tuple[str, int]) -> Tuple[str, int]:
        kind, rv = ref
        if kind == "val":
            if rv in val_to_idx:
                return ("node", val_to_idx[rv])
            return ref
        return ("node", rv + off)

    merged = list(chain_a)
    for op, rl, rr, val in chain_b:
        merged.append((op, remap(rl), remap(rr), val))
    return _dedup_expr_nodes(merged)


def co_synth_pair(
    t1: int,
    t2: int,
    live_vals: Sequence[int],
    vlim: int,
    max_ops: int,
    beam_width: int = 32,
) -> Optional[List[DeepExprNode]]:
    """Co-synthesize both t1 and t2 in <= max_ops from live_vals via shared ancestor or chaining."""
    if max_ops <= 0 or t1 == t2:
        return None
    live_set = set(live_vals)
    best_nodes: Optional[List[DeepExprNode]] = None
    best_len = max_ops + 1

    # Mechanism 1a: exact 1-op shared ancestors in B1(t1) cap B1(t2).
    if best_len > 3 and max_ops >= 3:
        b1_1 = _b1_map_for_goal(t1, live_vals, vlim)
        b1_2 = _b1_map_for_goal(t2, live_vals, vlim)
        common_x = [
            x
            for x in (b1_1.keys() & b1_2.keys())
            if x not in live_set
        ]
        common_x.sort(key=lambda x: (x.bit_length(), x))
        for x in common_x[:8]:
            x_budget = min(6, min(max_ops, best_len - 1) - 2)
            if x_budget < 1:
                break
            nodes_x = synth_target_deep(x, live_vals, vlim, x_budget, beam_width=beam_width)
            if nodes_x is None:
                continue
            x_ref = ("node", len(nodes_x) - 1) if nodes_x else ("val", x)
            cand = list(nodes_x)
            for t_goal, edge in ((t1, b1_1[x]), (t2, b1_2[x])):
                _x, op_t, x_left, e_val = edge
                if e_val is None:
                    cand.append((op_t, x_ref, x_ref, t_goal))
                elif x_left:
                    cand.append((op_t, x_ref, ("val", e_val), t_goal))
                else:
                    cand.append((op_t, ("val", e_val), x_ref, t_goal))
            cand = _dedup_expr_nodes(cand)
            if len(cand) < best_len:
                best_nodes = cand
                best_len = len(cand)

    # Mechanism 1b: algebraic hidden ancestors via GCD + CF convergents.
    if best_len > 3 and max_ops >= 3:
        alg_xs = _cf_and_gcd_ancestors(t1, t2, live_set, vlim)
        for x in alg_xs:
            x_budget = min(5, min(max_ops, best_len - 1) - 2)
            if x_budget < 1:
                break
            nodes_x = synth_target_deep(x, live_vals, vlim, x_budget, beam_width=min(24, beam_width))
            if nodes_x is None:
                continue
            ext1 = sorted(live_set | {nd[3] for nd in nodes_x})
            rem_1 = min(6, min(max_ops, best_len - 1) - len(nodes_x) - 1)
            if rem_1 < 1:
                continue
            nodes_1 = synth_target_deep(t1, ext1, vlim, rem_1, beam_width=min(24, beam_width))
            if nodes_1 is None:
                continue
            c1 = _merge_expr_chains(nodes_x, nodes_1)
            rem_2 = min(6, min(max_ops, best_len - 1) - len(c1))
            if rem_2 < 1:
                continue
            ext2 = sorted(live_set | {nd[3] for nd in c1})
            nodes_2 = synth_target_deep(t2, ext2, vlim, rem_2, beam_width=min(24, beam_width))
            if nodes_2 is None:
                continue
            cand = _merge_expr_chains(c1, nodes_2)
            if len(cand) < best_len:
                best_nodes = cand
                best_len = len(cand)

    # Mechanism 2: sequential co-synthesis (t1 -> t2 and t2 -> t1).
    for ta, tb in ((t1, t2), (t2, t1)):
        budget_a = min(6, min(max_ops, best_len - 1) - 1)
        if budget_a < 1:
            continue
        nodes_a = synth_target_deep(ta, live_vals, vlim, budget_a, beam_width=beam_width)
        if nodes_a is None:
            continue
        rem_b = min(6, min(max_ops, best_len - 1) - len(nodes_a))
        if rem_b < 1:
            continue
        ext_vals = sorted(live_set | {nd[3] for nd in nodes_a})
        nodes_b = synth_target_deep(tb, ext_vals, vlim, rem_b, beam_width=beam_width)
        if nodes_b is None:
            continue
        cand = _merge_expr_chains(nodes_a, nodes_b)
        if len(cand) < best_len:
            best_nodes = cand
            best_len = len(cand)

    return best_nodes


def _select_candidate_pairs(
    pairs: Sequence[Tuple[int, int, List[int], int, int, int]],
    end_vals: Sequence[int],
    vlim: int,
) -> List[Tuple[int, int, List[int], int, int, int]]:
    """Select shared, related, and heavy candidate pairs cleanly without duplicates."""
    selected: List[Tuple[int, int, List[int], int, int, int]] = []
    seen: Set[Tuple[int, int]] = set()
    b1_cache: Dict[int, Set[int]] = {}

    def _b1_keys(tv: int) -> Set[int]:
        if tv not in b1_cache:
            b1_cache[tv] = set(_b1_map_for_goal(tv, end_vals, vlim).keys())
        return b1_cache[tv]

    # 1. All pairs with shared exclusive sub-cone (k_shared > 0).
    for item in pairs:
        t1, t2, cp, k1, k2, k_sh = item
        if k_sh > 0 and len(cp) >= 3:
            seen.add((t1, t2))
            selected.append(item)

    # 2. Correlated pairs with k_pair >= 4 (up to 40 per puzzle).
    corr_cnt = 0
    for item in pairs:
        if corr_cnt >= 40:
            break
        t1, t2, cp, k1, k2, k_sh = item
        if (t1, t2) in seen or len(cp) < 4:
            continue
        diff_b = abs(t1 - t2).bit_length()
        max_b = max(t1.bit_length(), t2.bit_length())
        related = (
            (diff_b <= max_b - 4)
            or (math.gcd(t1, t2) >= 16)
            or bool(_b1_keys(t1) & _b1_keys(t2))
        )
        if related:
            seen.add((t1, t2))
            selected.append(item)
            corr_cnt += 1

    # 3. Top remaining heaviest pairs (k_pair >= 8, up to 25 per puzzle).
    heavy_cnt = 0
    for item in sorted(pairs, key=lambda x: (-len(x[2]), x[0], x[1])):
        if heavy_cnt >= 25:
            break
        t1, t2, cp, k1, k2, k_sh = item
        if (t1, t2) in seen or len(cp) < 8:
            continue
        seen.add((t1, t2))
        selected.append(item)
        heavy_cnt += 1

    return selected


def find_best_pair_relocation(
    starts: Sequence[int],
    vlim: int,
    nreg: int,
    short_prog: Sequence[Sequence],
    t1: int,
    t2: int,
    max_ops: int,
    *,
    max_steps: int = 6,
    beam_width: int = 32,
) -> Tuple[Optional[List[List]], int]:
    """Search up to max_steps insertion points in short_prog for co-synthesizing (t1, t2)."""
    if max_ops <= 0:
        return None, -1
    n_inst = len(short_prog)
    before, _, final = replay_states(starts, short_prog, nreg)
    if len(before) != n_inst:
        return None, -1
    states = before + [final]
    dead_by_step = _all_dead_regs(short_prog, nreg)

    rich_steps = [s for s in range(n_inst) if len(dead_by_step[s]) >= 4]
    if len(rich_steps) > max_steps - 1:
        stride = len(rich_steps) / (max_steps - 1)
        sampled = sorted({rich_steps[int(i * stride)] for i in range(max_steps - 1)})
    else:
        sampled = rich_steps
    if n_inst not in sampled and len(dead_by_step[n_inst]) >= 2:
        sampled.append(n_inst)

    best_seq: Optional[List[List]] = None
    best_s = -1
    best_len = max_ops + 1

    for s in sampled:
        if best_len <= 2:
            break
        live_vals = sorted({v for v in states[s] if v is not None})
        nodes = co_synth_pair(
            t1, t2, live_vals, vlim, min(max_ops, best_len - 1), beam_width=beam_width
        )
        if nodes is None:
            continue
        seq = _schedule_expr_in_dead(nodes, states[s], dead_by_step[s])
        if seq is not None and len(seq) < best_len:
            best_seq = seq
            best_s = s
            best_len = len(seq)

    return best_seq, best_s


def optimize_puzzle_cone_pairs(
    starts: Sequence[int],
    targets: Sequence[int],
    vlim: int,
    nreg: int,
    program: Sequence[Sequence],
    *,
    max_steps: int = 6,
    beam_width: int = 32,
) -> Tuple[List[List], dict]:
    """Greedily relocate 2-target cone pairs anywhere in the program."""
    cur_prog = [list(x) for x in program]
    relocations: List[dict] = []
    pairs_checked = 0
    passes = 0

    while True:
        passes += 1
        all_pairs = extract_pair_cones(starts, targets, cur_prog, nreg)
        if not all_pairs:
            break
        _, _, final_state = replay_states(starts, cur_prog, nreg)
        end_vals = sorted({v for v in final_state if v is not None})
        candidates = _select_candidate_pairs(all_pairs, end_vals, vlim)

        improved = False
        for t1, t2, pair_cone, k1, k2, k_sh in candidates:
            k_pair = len(pair_cone)
            if k_pair < 3:
                continue
            pairs_checked += 1
            cone_set = set(pair_cone)
            short_prog = [inst for idx, inst in enumerate(cur_prog) if idx not in cone_set]
            seq, ins_s = find_best_pair_relocation(
                starts,
                vlim,
                nreg,
                short_prog,
                t1,
                t2,
                k_pair - 1,
                max_steps=max_steps,
                beam_width=beam_width,
            )
            if seq is None or len(seq) >= k_pair:
                continue
            cand = short_prog[:ins_s] + seq + short_prog[ins_s:]
            ok, _msg, length = verify_program(list(starts), list(targets), vlim, cand, nreg)
            if not ok or length >= len(cur_prog):
                continue
            saved = len(cur_prog) - length
            relocations.append(
                {
                    "t1": t1,
                    "t2": t2,
                    "k1": k1,
                    "k2": k2,
                    "k_shared": k_sh,
                    "k_pair": k_pair,
                    "new_ops": len(seq),
                    "insert_step": ins_s,
                    "saved": saved,
                }
            )
            cur_prog = cand
            improved = True
            break
        if not improved:
            break

    return cur_prog, {
        "passes": passes,
        "pairs_checked": pairs_checked,
        "relocations": relocations,
        "saved": len(program) - len(cur_prog),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse
    import json
    import resource
    from pathlib import Path

    from src.manager import SolutionManager

    parser = argparse.ArgumentParser(description="2-target cone pair relocation and co-synthesis.")
    parser.add_argument("--scope", choices=("manifest16", "all1000"), default="manifest16")
    parser.add_argument("--apply", action="store_true", help="Commit verified improvements via SolutionManager.")
    parser.add_argument("--beam-width", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--out", type=str, default="reports/cone_pair_16.json")
    args = parser.parse_args(argv)

    mgr = SolutionManager()
    if args.scope == "manifest16":
        eight = [
            "scored_0010", "scored_0408", "scored_0158", "scored_0544",
            "scored_0552", "scored_0013", "scored_0214", "scored_0632",
        ]
        rows = []
        for pid in mgr.puzzle_order:
            if pid in set(eight):
                continue
            best = mgr.get_best(pid)
            if best:
                rows.append((best["length"], pid))
        rows.sort()
        strat = [rows[int(round(i * (len(rows) - 1) / 7))][1] for i in range(8)]
        puzzle_ids = eight + strat
    else:
        puzzle_ids = list(mgr.puzzle_order)

    def cpu() -> float:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return ru.ru_utime + ru.ru_stime

    t0 = time.perf_counter()
    cpu0 = cpu()

    total_pairs = 0
    total_shared_pairs = 0
    total_shared_k = 0
    total_checked = 0
    total_saved = 0
    gains: List[dict] = []

    for pid in puzzle_ids:
        best = mgr.get_best(pid)
        if best is None:
            continue
        starts, targets, vlim, nreg = mgr.puzzles[pid]
        prog = best["program"]
        all_p = extract_pair_cones(starts, targets, prog, nreg)
        total_pairs += len(all_p)
        total_shared_pairs += sum(1 for item in all_p if item[5] > 0)
        total_shared_k += sum(item[5] for item in all_p if item[5] > 0)

        new_prog, st = optimize_puzzle_cone_pairs(
            starts,
            targets,
            vlim,
            nreg,
            prog,
            max_steps=args.max_steps,
            beam_width=args.beam_width,
        )
        total_checked += st["pairs_checked"]
        if st["saved"] > 0:
            accepted = False
            msg = "DRY_RUN"
            old_len = len(prog)
            new_len = len(new_prog)
            if args.apply:
                accepted, msg, old_l, new_l = mgr.submit_candidate(
                    pid, new_prog, source="cone_pair_relocate"
                )
                old_len = old_l if old_l is not None else old_len
                new_len = new_l
            total_saved += st["saved"]
            gains.append(
                {
                    "id": pid,
                    "old": old_len,
                    "new": new_len,
                    "saved": st["saved"],
                    "accepted": accepted,
                    "msg": msg,
                    "relocations": st["relocations"],
                }
            )
            print(f"GAIN {pid}: {old_len} -> {new_len} (-{st['saved']}, accepted={accepted})", flush=True)

    summary = {
        "scope": args.scope,
        "puzzles": len(puzzle_ids),
        "apply": bool(args.apply),
        "beam_width": args.beam_width,
        "max_steps": args.max_steps,
        "cpu_sec": cpu() - cpu0,
        "wall_sec": time.perf_counter() - t0,
        "total_out0_pairs": total_pairs,
        "shared_pairs": total_shared_pairs,
        "shared_k_sum": total_shared_k,
        "pairs_checked": total_checked,
        "puzzles_improved": len(gains),
        "verified_instructions_saved": total_saved,
        "gains": gains,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "gains"}, indent=2))


if __name__ == "__main__":
    main()
