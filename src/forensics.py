"""Phase 6 generator forensics on practice_puzzles.csv."""

from __future__ import annotations

import collections
import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 23):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_rho(n: int, rng: random.Random) -> int:
    if n % 2 == 0:
        return 2
    for _ in range(8):
        c = rng.randrange(1, n - 1)
        y = rng.randrange(1, n - 1)
        m = 128
        g = r = q = 1
        x = ys = y

        def f(v: int) -> int:
            return (v * v + c) % n

        steps = 0
        while g == 1 and steps < 60:
            steps += 1
            x = y
            for _ in range(r):
                y = f(y)
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = f(y)
                    q = (q * abs(x - y)) % n
                g = math.gcd(q, n)
                k += m
            r *= 2
        if 1 < g < n:
            return g
    return n


def factorize(n: int) -> List[Tuple[int, int]]:
    rng = random.Random(n & 0xFFFFFFFF)
    res: List[List[int]] = []
    x = n
    for p in [
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97
    ]:
        if x % p == 0:
            c = 0
            while x % p == 0:
                x //= p
                c += 1
            res.append([p, c])
    stack = [x]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if is_prime(m):
            if res and res[-1][0] == m:
                res[-1][1] += 1
            else:
                res.append([m, 1])
        else:
            d = pollard_rho(m, rng)
            if d in (1, m):
                res.append([m, 1])
            else:
                stack.extend((d, m // d))
    res.sort()
    out: List[Tuple[int, int]] = []
    for p, c in res:
        if out and out[-1][0] == p:
            out[-1] = (p, out[-1][1] + c)
        else:
            out.append((p, c))
    return out


def load_practice(path: str = "data/practice_puzzles.csv") -> Dict[str, dict]:
    rows = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[row["id"]] = row
    return rows


def forensics_multiplicative(rows: Dict[str, dict]) -> None:
    print("=" * 72)
    print("MULTIPLICATIVE FORENSICS")
    print("=" * 72)
    for rid in ("practice_0001", "practice_0007", "practice_0009"):
        r = rows[rid]
        ts = sorted(set(json.loads(r["targets"])))
        starts = json.loads(r["starting_values"])
        print(f"\n{rid} starts={starts} nT={len(ts)} bits={ts[0].bit_length()}..{ts[-1].bit_length()}")
        pcount: collections.Counter = collections.Counter()
        near = 0
        for t in ts:
            best = None
            for d in range(-2, 3):
                v = t + d
                if v <= 1:
                    continue
                fs = factorize(v)
                score = (0 if d == 0 else 1, sum(c for _, c in fs), max(p.bit_length() for p, _ in fs))
                if best is None or score < best[0]:
                    best = (score, d, fs)
            assert best is not None
            d, fs = best[1], best[2]
            if d != 0:
                near += 1
            for p, _c in fs:
                pcount[p] += 1
            if t in (ts[0], ts[len(ts) // 2], ts[-1]):
                print(f"  t bits={t.bit_length()} offset={d} factors={fs}")
        primes = sorted(pcount)
        print(f"  distinct primes across targets (±2): {len(primes)}")
        print(f"  primes (<=20bit) counts: {[(p, pcount[p]) for p in primes if p.bit_length() <= 20][:40]}")
        print(f"  targets needing ±offset: {near}/{len(ts)}")
        shared = sorted(
            ((p, c) for p, c in pcount.items() if c >= 3 and p.bit_length() <= 16),
            key=lambda x: -x[1],
        )
        print(f"  primes in >=3 targets: {shared[:20]}")


def forensics_shared(rows: Dict[str, dict]) -> None:
    print("\n" + "=" * 72)
    print("SHARED FORENSICS")
    print("=" * 72)
    offsets = [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 8, 16, 32, 64, 100, 128, 256, 512, 1000]
    for rid in ("practice_0004", "practice_0006", "practice_0015"):
        r = rows[rid]
        ts = sorted(set(json.loads(r["targets"])))
        starts = json.loads(r["starting_values"])
        print(f"\n{rid} starts={starts} nT={len(ts)} bits={ts[0].bit_length()}..{ts[-1].bit_length()}")
        exact_delta = exact_mul = 0
        for i, a in enumerate(ts):
            for b in ts[i + 1 :]:
                if b - a <= 10**6:
                    exact_delta += 1
                if a > 1 and b % a == 0 and b // a <= 10**6:
                    exact_mul += 1
        print(f"  close deltas (<=1e6): {exact_delta}, exact multiples (q<=1e6): {exact_mul}")
        anchors: collections.Counter = collections.Counter()
        for i in range(len(ts)):
            for j in range(i + 1, len(ts)):
                for d1 in offsets:
                    a = ts[i] + d1
                    if a <= 1:
                        continue
                    for d2 in offsets:
                        b = ts[j] + d2
                        if b <= 1:
                            continue
                        g = math.gcd(a, b)
                        if g.bit_length() >= 16 and g < min(ts[i], ts[j]):
                            anchors[g] += 1
        top = anchors.most_common(8)
        print(f"  near-gcd anchors (>=16bit) unique={len(anchors)} top_bits={[ (g.bit_length(), c) for g, c in top ]}")
        for g, c in top[:3]:
            hits = 0
            for t in ts:
                rem = t % g
                if rem <= 1000 or g - rem <= 1000:
                    hits += 1
            print(f"    X bits={g.bit_length()} fanout_pairs={c} targets_near_multiple={hits}/{len(ts)}")


def forensics_mixed(rows: Dict[str, dict]) -> None:
    print("\n" + "=" * 72)
    print("MIXED FORENSICS")
    print("=" * 72)
    for rid in ("practice_0002", "practice_0003", "practice_0012"):
        r = rows[rid]
        ts = sorted(set(json.loads(r["targets"])))
        starts = json.loads(r["starting_values"])
        big_g = 0
        for i, t in enumerate(ts):
            for j in range(i + 1, len(ts)):
                if math.gcd(t, ts[j]) >= 256:
                    big_g += 1
        print(
            f"{rid} starts={starts} nT={len(ts)} "
            f"bits={ts[0].bit_length()}..{ts[-1].bit_length()} gcd>=256 pairs={big_g}"
        )


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    rows = load_practice(str(root / "data" / "practice_puzzles.csv"))
    forensics_multiplicative(rows)
    forensics_shared(rows)
    forensics_mixed(rows)


if __name__ == "__main__":
    main()
