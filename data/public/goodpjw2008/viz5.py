"""Hero dashboard (v5) for the 'Triwalk Live Annealing' notebook: how the public frontier converged, where annealing still
finds shorter programs, why large programs are hard (48 registers), and which search passes paid off.
Uses style / _comma and the palette from viz.py."""

SIZE_BUCKETS = [(0, 60, "<60"), (60, 100, "60–99"), (100, 150, "100–149"), (150, 200, "150–199"), (200, 10**9, "200+")]

def bucket_of(n):
    return next(lab for lo, hi, lab in SIZE_BUCKETS if lo <= n < hi)

def peak_registers(p, prog):
    """Most registers in use at any step: registers whose value is read later, plus the one being written."""
    live, after = set(), [None] * len(prog)
    for i in range(len(prog) - 1, -1, -1):
        _, a, b, d = prog[i]
        live.discard(d); live.add(a); live.add(b)
        after[i] = len(live | {d})
    return max(after, default=0)

def dashboard5(P, now, ours, stats, size_stats, daily, regcheck, lb, best_single, base_total, base_label="22 Nov"):
    """now: merged public frontier; ours: our programs; stats: [(pass kind, gain, hours, runs)];
    size_stats: {bucket: (runs, shorter)}; daily: [(date, frontier total at end of day)]; regcheck: [(pid, length, checks, failed)]."""
    style()
    fig = plt.figure(figsize=(17, 14.6))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.28, top=0.83, bottom=0.07, left=0.07, right=0.97)
    n_tot = sum(len(now[k]) for k in P)
    labs = [lab for _, _, lab in SIZE_BUCKETS]
    rate = {b: 1000 * size_stats.get(b, (0, 0))[1] / max(1, size_stats.get(b, (0, 0))[0]) for b in labs}
    mid = (size_stats.get("60–99", (0, 0))[1] + size_stats.get("100–149", (0, 0))[1]) / max(1, size_stats.get("60–99", (0, 0))[0] + size_stats.get("100–149", (0, 0))[0]) * 1000
    big = rate["200+"]
    bound = {b: [0, 0] for b in labs}
    for k in P:
        b = bucket_of(len(ours[k])); bound[b][0] += 1; bound[b][1] += peak_registers(P[k], ours[k]) >= P[k].registers

    fig.text(0.07, 0.985, "Santa 2026 · Triwalk Live Annealing", fontsize=21, fontweight="bold", va="top")
    fig.text(0.07, 0.952, "Where annealing still shortens a converged frontier, and why large programs resist it", fontsize=12.5, color=INK2, va="top")
    tiles = [(f"{lb:,}", "Kaggle LB score of this notebook", BLUE),
             (f"−{best_single[1] - lb:,}", f"vs best other public notebook ({best_single[1]:,})", INK),
             (f"{mid / max(big, 1e-9):.1f}×", f"annealing success: 60–149 vs 200+ instructions", BLUE),
             (f"{sum(v[1] for v in bound.values())}", "programs that need all 48 registers", INK)]
    for i, (bigtxt, small, col) in enumerate(tiles):
        x = 0.07 + i * 0.235
        fig.text(x, 0.918, bigtxt, fontsize=30, fontweight="bold", color=col, va="top")
        fig.text(x, 0.872, small, fontsize=10.5, color=INK2, va="top")

    # A. the public frontier per day: fast at first, converged now
    ax = fig.add_subplot(gs[0, 0])
    if daily:
        dd = [d for d, _ in daily]; tot = [t for _, t in daily]
        drops = [base_total - tot[0]] + [tot[i - 1] - tot[i] for i in range(1, len(tot))]
        x = np.arange(len(dd))
        bars = ax.bar(x, drops, color=[SEQ[3] if v > 0 else GRID for v in drops], width=0.72)
        for xi, v in zip(x, drops): ax.text(xi, v, f"{v:,}", ha="center", va="bottom", fontsize=9, color=INK2)
        ax.set_xticks(x); ax.set_xticklabels([d.strftime("%d %b") + ("\n(so far)" if i == len(dd) - 1 else "") for i, d in enumerate(dd)], fontsize=9)
        ax.set_yscale("symlog", linthresh=10); ax.set_ylim(0, max(drops + [10]) * 3)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.set_title(f"Instructions removed from the public frontier, per day (KST)")
    ax.set_ylabel("instructions (log scale)")
    ax.text(0.99, 0.97, f"{base_total:,} → {n_tot:,}", transform=ax.transAxes, ha="right", va="top", fontsize=11, fontweight="bold", color=INK)
    ax.grid(axis="x", visible=False)

    # B. annealing success by program size  +  C. register-bound share by size (same buckets, twin story)
    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(len(labs)); w = 0.38
    r1 = [rate[b] for b in labs]
    ax.bar(x - w / 2, r1, width=w, color=BLUE, label="shorter programs per 1,000 annealing runs (left)")
    for xi, b in zip(x, labs):
        ax.text(xi - w / 2, rate[b], f"{rate[b]:.0f}", ha="center", va="bottom", fontsize=9.5, color=BLUE, fontweight="bold")
        ax.text(xi - w / 2, -0.06 * max(r1 + [1]), f"{size_stats.get(b, (0, 0))[0]:,} runs", ha="center", va="top", fontsize=7.8, color=MUTED)
    ax.set_ylim(-0.12 * max(r1 + [1]), max(r1 + [1]) * 1.35)
    ax.set_ylabel("shorter programs per 1,000 runs", color=BLUE)
    ax2 = ax.twinx(); ax2.grid(False)
    r2 = [100 * bound[b][1] / max(1, bound[b][0]) for b in labs]
    ax2.bar(x + w / 2, r2, width=w, color=ORANGE, alpha=0.85, label="programs that need all 48 registers, % (right)")
    for xi, v, b in zip(x, r2, labs): ax2.text(xi + w / 2, v, f"{v:.0f}%", ha="center", va="bottom", fontsize=9.5, color=ORANGE, fontweight="bold")
    ax2.set_ylim(-12, 135); ax2.set_yticks([0, 25, 50, 75, 100]); ax2.set_ylabel("% of today's programs at 48 / 48 registers", color=ORANGE)
    ax2.spines["right"].set_visible(False); ax2.tick_params(axis="y", length=0)
    ax.set_xticks(x); ax.set_xticklabels([f"{b}\ninstructions" for b in labs], fontsize=9)
    ax.set_title("Large programs are register-bound, and annealing finds less there")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.8)
    ax.grid(axis="x", visible=False)

    # C. the periodic 48-register check during annealing on large programs
    ax = fig.add_subplot(gs[1, 0])
    if regcheck:
        rc = sorted(regcheck, key=lambda r: r[1])
        y = np.arange(len(rc))
        fail = [100 * f / max(1, c) for _, _, c, f in rc]
        ax.barh(y, [100] * len(rc), color=GRID, height=0.6)
        ax.barh(y, fail, color=RED, height=0.6)
        for yi, (pid, n, c, f), v in zip(y, rc, fail):
            ax.text(101.5, yi, f"{v:.0f}%  ({f:,} of {c:,} checks)", va="center", fontsize=9.5, color=INK2)
        ax.set_yticks(y); ax.set_yticklabels([f"{pid}\n{n} instructions" for pid, n, _, _ in rc], fontsize=9)
        ax.set_xlim(0, 150); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_title("While annealing a large program, the 48-register check keeps failing")
    ax.set_xlabel("% of periodic schedule checks that failed and sent the walk back (60 CPU-s runs, our build)")
    ax.grid(axis="y", visible=False)

    # D. instructions saved per hour, by search pass (only passes with >= 2 hours of data)
    ax = fig.add_subplot(gs[1, 1])
    st = sorted([r for r in stats if r[2] >= 2], key=lambda r: r[1] / max(r[2], 1e-9))
    y = np.arange(len(st)); vals = [g / max(h, 1e-9) for _, g, h, _ in st]
    ax.barh(y, vals, color=[BLUE if "ours" in k else AQUA if k.startswith("fresh") else "#b9cde6" for k, *_ in st], height=0.62)
    ax.set_yticks(y); ax.set_yticklabels([k.replace(" · ", ": ") for k, *_ in st], fontsize=9)
    for yi, (k, g, h, r) in zip(y, st):
        ax.text(g / max(h, 1e-9), yi, f"  {g / max(h, 1e-9):.1f}/h   (−{int(g):,} in {h:.0f} h)", va="center", fontsize=9, color=INK2)
    ax.set_xlim(0, max(vals + [1]) * 1.6)
    ax.set_title("Instructions saved per hour of search, by pass (≥ 2 h of data)")
    ax.set_xlabel("instructions saved per wall-clock hour (20 shared cores)")
    ax.legend(handles=[mpatches.Patch(color=BLUE, label="triwalk (ours)"), mpatches.Patch(color=AQUA, label="public engines on fresh programs"),
                       mpatches.Patch(color="#b9cde6", label="public engines on converged programs")], loc="lower right", fontsize=8.8)
    ax.grid(axis="y", visible=False)

    fig.text(0.07, 0.012, "Sources: our search logs (runs since 22 Nov), the public frontier as replayed by an exact referee, and today's programs in this notebook. "
             "Register use = registers whose value is read later, plus the one being written.", fontsize=8.6, color=INK2)
    return fig
