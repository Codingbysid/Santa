"""P-block text format used by Triwalk (goodpjw2008)."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple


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


def _parse_block_at(
    lines: List[str], i: int, puzzle_id: Optional[str]
) -> Tuple[Optional[Tuple[str, List[List]]], int]:
    """Try to parse one R/V block starting at lines[i]. Returns (block_or_None, next_i)."""
    f = lines[i].split()
    if len(f) != 4 or f[0] not in ("R", "V"):
        return None, i + 1
    if puzzle_id is not None and f[1] != puzzle_id:
        return None, i + 1
    try:
        n = int(f[3])
    except ValueError:
        return None, i + 1
    if n < 0 or n > 4096:
        return None, i + 1
    prog: List[List] = []
    for j in range(i + 1, i + 1 + n):
        if j >= len(lines):
            # Incomplete block (timeout salvage): drop this block
            return None, len(lines)
        parts = lines[j].split()
        if len(parts) != 4:
            return None, j
        try:
            prog.append([parts[0], int(parts[1]), int(parts[2]), int(parts[3])])
        except ValueError:
            return None, j
    if len(prog) != n:
        return None, i + 1
    return (f[0], prog), i + 1 + n


def parse_r_blocks(
    stdout: str,
    puzzle_id: Optional[str] = None,
    *,
    salvage_incomplete: bool = True,
) -> List[Tuple[str, List[List]]]:
    """Parse Triwalk stdout for R/V blocks.

    When salvage_incomplete is True, skips truncated trailing blocks (timeouts)
    but keeps every fully-formed earlier block.
    """
    lines = stdout.splitlines()
    out: List[Tuple[str, List[List]]] = []
    i = 0
    while i < len(lines):
        block, ni = _parse_block_at(lines, i, puzzle_id)
        if block is not None:
            out.append(block)
            i = ni
            continue
        # If header looked like R/V but body truncated, _parse_block_at advances;
        # otherwise skip the line.
        if ni == i:
            i += 1
        else:
            i = ni
            if not salvage_incomplete:
                break
    return out
