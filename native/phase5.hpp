#pragma once

// Phase 5:
// 1) native_lean_dag  — adaptive tiny/small basis Steiner sweep (kill the 39-op tax)
// 2) native_mitm      — RevHorner with reach1 remainders + reach1 multipliers

inline std::vector<std::pair<uint64_t, int>> build_lean_basis(
    Dag &dag,
    const std::vector<uint64_t> &starts,
    uint64_t vlim,
    int extra_slots
) {
    dag.n_starts = static_cast<int>(starts.size());
    dag.nodes.clear();
    for (uint64_t s : starts) dag.nodes.push_back({s, 'I', -1, -1});

    std::vector<uint64_t> want;
    want.push_back(1);
    static constexpr uint64_t tiny[] = {2, 3, 4, 5, 6, 7, 8, 9, 10};
    for (uint64_t v : tiny) {
        if (static_cast<int>(want.size()) >= extra_slots + 1) break;
        if (v <= vlim) want.push_back(v);
    }
    if (extra_slots > 9) {
        static constexpr uint64_t mid[] = {
            12, 14, 15, 16, 18, 20, 21, 24, 25, 27, 28, 30, 32, 36, 40, 42, 45, 48, 49, 50,
            54, 56, 60, 63, 64, 72, 75, 80, 81, 90, 96, 100
        };
        for (uint64_t v : mid) {
            if (static_cast<int>(want.size()) >= extra_slots + 1) break;
            if (v <= vlim) want.push_back(v);
        }
    }
    build_basis_into_dag(dag, want, vlim);

    // Grow a few cheap medium products if still under budget.
    std::unordered_set<uint64_t> have;
    std::unordered_map<uint64_t, int> val_to_id;
    std::vector<std::pair<uint64_t, int>> avail;
    for (int i = 0; i < static_cast<int>(dag.nodes.size()); ++i) {
        uint64_t v = dag.nodes[i].val;
        if (have.insert(v).second) {
            val_to_id[v] = i;
            avail.emplace_back(v, i);
        }
    }
    int target = std::max(static_cast<int>(starts.size()) + 1, extra_slots + static_cast<int>(starts.size()));
    // Cap absolute register pressure: lean means leaving headroom.
    target = std::min(target, std::min(extra_slots + static_cast<int>(starts.size()) + 2, 24));
    while (static_cast<int>(avail.size()) < target && extra_slots >= 4) {
        struct Cand {
            uint64_t val;
            char op;
            int l, r;
        };
        std::vector<Cand> cands;
        int B = static_cast<int>(avail.size());
        for (int i = 0; i < B; ++i) {
            for (int j = i; j < B; ++j) {
                uint64_t a = avail[i].first, b = avail[j].first, out = 0;
                int ia = avail[i].second, ib = avail[j].second;
                if (eval_op('*', a, b, vlim, out) && out >= 12 && out <= 400 && !have.count(out)) {
                    cands.push_back({out, '*', ia, ib});
                }
                if (eval_op('+', a, b, vlim, out) && out >= 12 && out <= 400 && !have.count(out)) {
                    cands.push_back({out, '+', ia, ib});
                }
            }
        }
        if (cands.empty()) break;
        // Prefer smaller values so SmallTable stays dense.
        std::sort(cands.begin(), cands.end(), [](const Cand &x, const Cand &y) {
            return x.val < y.val;
        });
        const auto &w = cands.front();
        int nid = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back({w.val, w.op, w.l, w.r});
        have.insert(w.val);
        val_to_id[w.val] = nid;
        avail.emplace_back(w.val, nid);
    }
    return avail;
}

inline bool solve_lean_dag(
    const std::vector<uint64_t> &starts,
    const std::vector<uint64_t> &targets,
    uint64_t vlim,
    int n_reg,
    std::vector<Inst> &out_prog,
    std::chrono::steady_clock::time_point deadline
) {
    static constexpr int KS[] = {0, 4, 8, 12, 18, 28, 39};
    std::vector<Inst> best;
    bool any = false;
    size_t init_cap = out_prog.empty() ? std::numeric_limits<size_t>::max() : out_prog.size();

    for (int K : KS) {
        auto now = std::chrono::steady_clock::now();
        if (now > deadline) break;
        // Once a lean solution is already much shorter than the input, skip heavy K.
        if (any && K >= 18 && best.size() + 40 < init_cap) break;

        Dag dag;
        std::vector<std::pair<uint64_t, int>> avail;
        if (K <= 18) {
            avail = build_lean_basis(dag, starts, vlim, K);
        } else {
            avail = build_coprime_basis(dag, starts, vlim, K, 600, 16000);
        }
        if (avail.empty()) continue;

        int beam = (K <= 8) ? 48 : 36;
        auto arbo_ms = (K <= 8) ? 70 : ((K <= 18) ? 55 : 40);
        auto lns_ms = (K <= 8) ? 45 : 30;
        auto arbo_dl = now + std::chrono::milliseconds(arbo_ms);
        auto lns_dl = arbo_dl + std::chrono::milliseconds(lns_ms);
        if (arbo_dl > deadline) arbo_dl = deadline;
        if (lns_dl > deadline) lns_dl = deadline;

        std::vector<Inst> cand;
        if (!solve_steiner_with_basis(
                std::move(dag), avail, starts, targets, vlim, n_reg, beam, cand, arbo_dl, lns_dl
            )) {
            continue;
        }
        if (!any || cand.size() < best.size()) {
            best = std::move(cand);
            any = true;
        }
    }

    if (!any) return false;
    out_prog = std::move(best);
    return verify_program_cpp(starts, targets, vlim, n_reg, out_prog);
}

// Meet-in-the-middle Horner: basis + reach1 remainders/multipliers + reach2 MitM finish.
inline bool solve_mitm_horner(
    const std::vector<uint64_t> &starts,
    const std::vector<uint64_t> &targets,
    uint64_t vlim,
    int n_reg,
    std::vector<Inst> &out_prog,
    std::chrono::steady_clock::time_point deadline
) {
    std::vector<uint64_t> sorted_t = targets;
    std::sort(sorted_t.begin(), sorted_t.end());
    sorted_t.erase(std::unique(sorted_t.begin(), sorted_t.end()), sorted_t.end());

    struct Trial {
        int size;
        uint64_t lo, hi;
        bool multitier;
    };
    static constexpr Trial trials[] = {
        {40, 800, 20000, true},
        {42, 1200, 32000, false},
        {38, 2000, 80000, false},
    };

    std::vector<Inst> best;
    bool any = false;

    for (const auto &tr : trials) {
        auto now = std::chrono::steady_clock::now();
        if (now > deadline) break;

        Dag dag;
        std::vector<std::pair<uint64_t, int>> avail;
        if (tr.multitier) {
            avail = build_multitier_basis(dag, starts, sorted_t, vlim, tr.size);
        } else {
            avail = build_coprime_basis(dag, starts, vlim, tr.size, tr.lo, tr.hi);
        }
        if (avail.size() < 8) continue;

        RevHornerIndex rh;
        rh.build(avail, vlim, /*build_small_tbl=*/false, /*build_r2=*/true);

        std::unordered_set<uint64_t> built;
        for (const auto &p : avail) built.insert(p.first);

        SynthEngine fb{rh.ri, vlim};
        bool ok = true;
        for (uint64_t t : sorted_t) {
            if (std::chrono::steady_clock::now() > deadline) {
                ok = false;
                break;
            }
            if (built.count(t)) continue;
            Expr ex;
            // allow_r2_mitm also enables reach1 rem / reach1-multiplier transitions
            if (!rh.synth(t, 120, 42, ex, /*allow_r2_mitm=*/true)) {
                if (!fb.binary_fallback(t, ex)) {
                    ok = false;
                    break;
                }
            }
            append_expr_to_dag(dag, rh.ri.avail, ex);
            built.insert(t);
        }
        if (!ok) continue;

        dag.cse_and_dce(targets);
        std::vector<Inst> cand;
        if (!dag.compile_to_program(starts, targets, vlim, n_reg, cand)) continue;
        auto lns_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(80));
        optimize_dag_lns(dag, starts, targets, vlim, n_reg, cand, lns_dl);
        if (!verify_program_cpp(starts, targets, vlim, n_reg, cand)) continue;
        if (!any || cand.size() < best.size()) {
            best = std::move(cand);
            any = true;
        }
    }

    if (!any) return false;
    out_prog = std::move(best);
    return true;
}
