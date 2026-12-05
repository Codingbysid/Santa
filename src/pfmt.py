"""P-block text format used by Triwalk (goodpjw2008)."""

from __future__ import annotations

from typing import List, Sequence, Tuple


def write_p_block(
    puzzle_id: str,
    starts: Sequence[int],
    targets: Sequence[int],
    value_limit: int,
    n_registers: int,
    program: Sequence[Sequence],
) -> str:
    tg = sorted(set(targets))
    head = (
        ["P", puzzle_id, str(len(starts))]
        + [str(x) for x in starts]
        + [str(len(tg))]
        + [str(x) for x in tg]
        + [str(value_limit), str(n_registers), str(len(program))]
    )
    lines = [" ".join(head)]
    for op, i, j, d in program:
        lines.append(f"{op} {i} {j} {d}")
    return "\n".join(lines) + "\n"


def parse_r_blocks(stdout: str, puzzle_id: str) -> List[Tuple[str, List[List]]]:
    """Parse Triwalk stdout for R/V blocks matching puzzle_id."""
    lines = stdout.splitlines()
    out: List[Tuple[str, List[List]]] = []
    i = 0
    while i < len(lines):
        f = lines[i].split()
        if len(f) == 4 and f[0] in ("R", "V") and f[1] == puzzle_id:
            n = int(f[3])
            prog: List[List] = []
            ok = True
            for j in range(i + 1, i + 1 + n):
                if j >= len(lines):
                    ok = False
                    break
                parts = lines[j].split()
                if len(parts) != 4:
                    ok = False
                    break
                prog.append([parts[0], int(parts[1]), int(parts[2]), int(parts[3])])
            if ok and len(prog) == n:
                out.append((f[0], prog))
            i += 1 + n
            continue
        i += 1
    return out
