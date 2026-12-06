import csv
import json
from typing import List, Tuple, Optional

def verify_program(
    starting_values: List[int],
    targets: List[int],
    value_limit: int,
    program: List[List],
    n_registers: int = 48,
) -> Tuple[bool, str, int]:
    """Strictly validates a Santa 2026 Elf Calculator program."""
    if not isinstance(program, list):
        return False, "Program is not a list", -1
    if len(program) > 4096:
        return False, f"Exceeds 4096 instructions ({len(program)})", -1

    regs: List[Optional[int]] = [None] * n_registers
    for idx, val in enumerate(starting_values):
        regs[idx] = val

    covered = set(starting_values) & set(targets)
    target_set = set(targets)

    for step, inst in enumerate(program):
        if not isinstance(inst, list) or len(inst) != 4:
            return False, f"Step {step}: malformed instruction {inst}", -1
        op, i, j, d = inst
        if op not in ("+", "-", "*", "/"):
            return False, f"Step {step}: invalid op {op}", -1
        if isinstance(i, bool) or isinstance(j, bool) or isinstance(d, bool):
            return False, f"Step {step}: boolean register index", -1
        if not (isinstance(i, int) and isinstance(j, int) and isinstance(d, int)):
            return False, f"Step {step}: register indices must be ints", -1
        if not (0 <= i < n_registers and 0 <= j < n_registers and 0 <= d < n_registers):
            return False, f"Step {step}: register out of range", -1
        vi, vj = regs[i], regs[j]
        if vi is None or vj is None:
            return False, f"Step {step}: undefined source register", -1

        if op == "+":
            res = vi + vj
        elif op == "-":
            if vi <= vj:
                return False, f"Step {step}: non-positive subtraction {vi} - {vj}", -1
            res = vi - vj
        elif op == "*":
            res = vi * vj
        elif op == "/":
            if vi % vj != 0:
                return False, f"Step {step}: inexact division {vi} / {vj}", -1
            res = vi // vj

        if res < 1 or res > value_limit:
            return False, f"Step {step}: value {res} out of [1, {value_limit}]", -1

        regs[d] = res
        if res in target_set:
            covered.add(res)

    if len(covered) != len(target_set):
        missing = len(target_set) - len(covered)
        return False, f"Missing {missing} target(s)", -1

    return True, "OK", len(program)


def score_submission(puzzles_csv: str, sub_csv: str) -> int:
    puzzles = {}
    expected: List[str] = []
    with open(puzzles_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            expected.append(row["id"])
            puzzles[row["id"]] = (
                json.loads(row["starting_values"]),
                json.loads(row["targets"]),
                int(row["value_limit"]),
                int(row["registers"]),
            )

    total = 0
    seen: List[str] = []
    seen_set = set()
    with open(sub_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != ["id", "program"]:
            raise ValueError(f"header must be exactly id,program in that order, got {header}")
        for row in reader:
            if len(row) != 2:
                raise ValueError(f"row must have exactly 2 columns, got {len(row)}")
            pid, prog_str = row
            if pid in seen_set:
                raise ValueError(f"duplicate id {pid}")
            if pid not in puzzles:
                raise ValueError(f"unexpected id {pid}")
            if len(prog_str.encode("utf-8")) > 131072:
                raise ValueError(f"{pid}: exceeds 128 KiB cell limit")
            prog = json.loads(prog_str)
            starts, targets, vlim, nreg = puzzles[pid]
            ok, msg, length = verify_program(starts, targets, vlim, prog, nreg)
            if not ok:
                raise ValueError(f"{pid} INVALID: {msg}")
            total += length
            seen.append(pid)
            seen_set.add(pid)

    missing = [pid for pid in expected if pid not in seen_set]
    if missing:
        raise ValueError(f"missing {len(missing)} id(s), e.g. {missing[:5]}")
    if len(seen) != len(puzzles):
        raise ValueError(f"Expected {len(puzzles)} IDs, got {len(seen)}")
    print(f"VALID SUBMISSION | Total score: {total:,} across {len(seen)} puzzles")
    return total


if __name__ == "__main__":
    score_submission("data/puzzles.csv", "data/sample_submission.csv")
