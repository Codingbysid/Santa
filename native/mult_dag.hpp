#pragma once

// Exact-Division & Prime-Power Exponent-Vector DAG Solver:
// - Complete 60-bit Pollard-rho factorization + near-smooth neighbor discovery
// - BPE shared prime-power subproduct discovery + pairwise GCD Steiner pool
// - Unified SynthEngine (prime-power addition chains) + RevHornerIndex synthesis
// - Monotonic Iterative Steiner-Arborescence + LNS 3-term refinement

inline bool is_smooth_97(uint64_t n, std::vector<std::pair<uint64_t, int>> &out_fs) {
    static constexpr uint64_t ps[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97
    };
    out_fs.clear();
    uint64_t m = n;
    for (uint64_t p : ps) {
        if (m % p == 0) {
            int c = 0;
            while (m % p == 0) {
                m /= p;
                ++c;
            }
            out_fs.emplace_back(p, c);
        }
        if (m == 1) return true;
    }
    return m == 1;
}

inline bool solve_multiplicative_dag(
    const std::vector<uint64_t> &starts,
    const std::vector<uint64_t> &targets,
    uint64_t vlim,
    int n_reg,
    std::vector<Inst> &out_prog,
    std::chrono::steady_clock::time_point arbo_deadline,
    std::chrono::steady_clock::time_point lns_deadline
) {
    std::vector<uint64_t> uniq_t = targets;
    std::sort(uniq_t.begin(), uniq_t.end());
    uniq_t.erase(std::unique(uniq_t.begin(), uniq_t.end()), uniq_t.end());
    if (uniq_t.empty()) return false;

    uint64_t max_t = uniq_t.back();
    if (max_t <= 256) return false;

    // 1. Check eligibility: near-smooth targets, shared GCDs, or <= 42-bit targets
    int near_smooth_cnt = 0;
    int gcd_pairs = 0;
    struct SmoothMatch {
        uint64_t t;
        uint64_t smooth_v;
        int64_t delta;  // t = smooth_v + delta
    };
    std::vector<SmoothMatch> smooth_matches;
    std::unordered_map<uint64_t, int> prime_freq;
    std::vector<std::pair<uint64_t, int>> tmp_fs;

    for (uint64_t t : uniq_t) {
        auto fs = factorize(t);
        bool smooth = (!fs.empty() && fs.back().first <= 199);
        if (smooth) {
            ++near_smooth_cnt;
            for (auto &[p, _] : fs) {
                if (p <= 97) prime_freq[p] += 1;
            }
        } else {
            // Check small neighborhood +-96 for 97-smooth neighbor
            bool found_ns = false;
            for (int d = 1; d <= 96 && !found_ns; ++d) {
                for (int sgn : {1, -1}) {
                    if (sgn < 0 && t <= static_cast<uint64_t>(d)) continue;
                    if (sgn > 0 && t > vlim - d) continue;
                    uint64_t v = (sgn > 0) ? (t + d) : (t - d);
                    if (is_smooth_97(v, tmp_fs)) {
                        smooth_matches.push_back({t, v, sgn > 0 ? -d : d});
                        ++near_smooth_cnt;
                        for (auto &[p, _] : tmp_fs) prime_freq[p] += 1;
                        found_ns = true;
                        break;
                    }
                }
            }
        }
    }

    int nU = static_cast<int>(uniq_t.size());
    for (int i = 0; i < nU; ++i) {
        for (int j = i + 1; j < nU; ++j) {
            if (std::gcd(uniq_t[i], uniq_t[j]) >= 256) ++gcd_pairs;
        }
    }
    if (near_smooth_cnt < 4 && gcd_pairs < 4 && max_t > (1ULL << 38)) return false;

    // 2. Build compact multiplicative + coprime basis (~26-30 regs)
    Dag dag;
    dag.n_starts = static_cast<int>(starts.size());
    for (uint64_t s : starts) dag.nodes.push_back({s, 'I', -1, -1});

    std::vector<uint64_t> init_want;
    for (uint64_t v = 1; v <= 10 && v <= vlim; ++v) init_want.push_back(v);
    std::vector<std::pair<int, uint64_t>> pf_list;
    for (auto &[p, cnt] : prime_freq) {
        if (p > 10 && p <= 97 && cnt >= 2 && p <= vlim) {
            pf_list.emplace_back(cnt, p);
        }
    }
    std::sort(pf_list.rbegin(), pf_list.rend());
    for (size_t i = 0; i < pf_list.size() && i < 10; ++i) {
        init_want.push_back(pf_list[i].second);
    }
    build_basis_into_dag(dag, init_want, vlim);

    std::unordered_set<uint64_t> basis_vals;
    std::unordered_map<uint64_t, int> val_to_basis_nid;
    std::vector<std::pair<uint64_t, int>> basis_avail;
    for (int i = 0; i < static_cast<int>(dag.nodes.size()); ++i) {
        uint64_t v = dag.nodes[i].val;
        if (basis_vals.insert(v).second) {
            val_to_basis_nid[v] = i;
            basis_avail.emplace_back(v, i);
        }
    }

    // Add up to 8 coprime mid-range multipliers (150..8000) to support RevHorner offsets/cofactors
    int target_b_sz = std::min(30, std::max(18, n_reg - 16));
    while (static_cast<int>(basis_avail.size()) < target_b_sz) {
        struct CM { uint64_t val; char op; int l, r; };
        std::vector<CM> cands;
        std::unordered_set<uint64_t> seen_c;
        int B = static_cast<int>(basis_avail.size());
        for (int i = 0; i < B; ++i) {
            for (int j = i; j < B; ++j) {
                uint64_t a = basis_avail[i].first, b = basis_avail[j].first;
                int ia = basis_avail[i].second, ib = basis_avail[j].second;
                uint64_t out = 0;
                if (eval_op('*', a, b, vlim, out) && out >= 150 && out <= 8000 &&
                    !basis_vals.count(out) && seen_c.insert(out).second) {
                    cands.push_back({out, '*', ia, ib});
                }
                if (eval_op('+', a, b, vlim, out) && out >= 150 && out <= 8000 &&
                    !basis_vals.count(out) && seen_c.insert(out).second) {
                    cands.push_back({out, '+', ia, ib});
                }
            }
        }
        if (cands.empty()) break;
        size_t stride = std::max<size_t>(1, cands.size() / 200);
        int best_i = 0, best_cop = -1;
        for (size_t idx = 0; idx < cands.size(); idx += stride) {
            int cop = 0;
            for (const auto &p : basis_avail) {
                if (p.first >= 100 && std::gcd(p.first, cands[idx].val) == 1) ++cop;
            }
            if (cop > best_cop) {
                best_cop = cop;
                best_i = static_cast<int>(idx);
            }
        }
        const auto &w = cands[best_i];
        int nid = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back({w.val, w.op, w.l, w.r});
        basis_vals.insert(w.val);
        val_to_basis_nid[w.val] = nid;
        basis_avail.emplace_back(w.val, nid);
    }

    std::vector<uint64_t> uniq_starts;
    {
        std::unordered_set<uint64_t> ss;
        for (uint64_t s : starts) {
            if (ss.insert(s).second) uniq_starts.push_back(s);
        }
    }
    std::vector<uint64_t> uncov;
    {
        for (uint64_t t : uniq_t) {
            if (!basis_vals.count(t)) uncov.push_back(t);
        }
    }
    if (uncov.empty()) {
        dag.cse_and_dce(targets);
        return dag.compile_to_program(starts, targets, vlim, n_reg, out_prog);
    }

    // 3. Build unified ReachIndex + SmallTable + RevHornerIndex
    ReachIndex ri_full;
    ri_full.build(basis_avail, vlim, nullptr, /*build_small_tbl=*/true);
    RevHornerIndex rh;
    rh.build(basis_avail, vlim, /*build_small_tbl=*/true, /*build_r2=*/false);
    SynthEngine syn{ri_full, vlim};

    std::unordered_map<uint64_t, Expr> unified_cache;
    auto synth_best = [&](uint64_t val, int max_cost) -> const Expr * {
        if (max_cost <= 0 || val == 0 || val > vlim) return nullptr;
        auto it = unified_cache.find(val);
        if (it != unified_cache.end()) {
            return (it->second.cost() < max_cost) ? &it->second : nullptr;
        }
        Expr best;
        bool has = false;
        int cur_b = 42;
        if (syn.synth(val, 2, cur_b, best)) {
            has = true;
            cur_b = best.cost();
        }
        Expr rh_ex;
        if (rh.synth(val, 32, cur_b, rh_ex, /*allow_3op_term=*/false)) {
            best = std::move(rh_ex);
            has = true;
        }
        if (!has) return nullptr;
        auto [ins_it, _] = unified_cache.emplace(val, std::move(best));
        return (ins_it->second.cost() < max_cost) ? &ins_it->second : nullptr;
    };

    // 4. Mine Steiner candidates:
    // (a) Smooth neighbors S_k of targets + (b) Pairwise GCDs + (c) BPE prime-power subproducts + (d) Hidden ancestors
    std::unordered_set<uint64_t> uncov_set(uncov.begin(), uncov.end());
    std::unordered_map<uint64_t, int> cand_score;
    auto vote_cand = [&](uint64_t x, int pts) {
        if (x >= 16 && x <= vlim && !basis_vals.count(x) && !uncov_set.count(x)) {
            cand_score[x] += pts;
        }
    };

    std::vector<uint64_t> smooth_pool;
    for (const auto &sm : smooth_matches) {
        vote_cand(sm.smooth_v, 40);
        smooth_pool.push_back(sm.smooth_v);
    }
    for (uint64_t t : uncov) smooth_pool.push_back(t);

    // Pairwise GCDs of uncov & smooth neighbors
    for (size_t i = 0; i < smooth_pool.size(); ++i) {
        for (size_t j = i + 1; j < smooth_pool.size(); ++j) {
            uint64_t g = std::gcd(smooth_pool[i], smooth_pool[j]);
            if (g >= 16) vote_cand(g, 18);
        }
    }

    // BPE on prime-power multisets of smooth_pool (primes <= 97)
    {
        std::vector<std::vector<uint64_t>> bags;
        for (uint64_t v : smooth_pool) {
            auto fs = factorize(v);
            std::vector<uint64_t> bag;
            for (auto &[p, e] : fs) {
                if (p <= 400) {
                    for (int k = 0; k < e; ++k) bag.push_back(p);
                }
            }
            if (bag.size() >= 2) bags.push_back(std::move(bag));
        }
        for (int bpe_step = 0; bpe_step < 8; ++bpe_step) {
            std::unordered_map<uint64_t, int> pair_cnt;
            std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> pair_parts;
            for (const auto &bag : bags) {
                std::unordered_set<uint64_t> seen_in_bag;
                for (size_t i = 0; i < bag.size(); ++i) {
                    for (size_t j = i + 1; j < bag.size(); ++j) {
                        __uint128_t pr = static_cast<__uint128_t>(bag[i]) * bag[j];
                        if (pr > (1ULL << 30)) continue;
                        uint64_t pv = static_cast<uint64_t>(pr);
                        if (seen_in_bag.insert(pv).second) {
                            pair_cnt[pv] += 1;
                            pair_parts[pv] = {bag[i], bag[j]};
                        }
                    }
                }
            }
            uint64_t best_p = 0;
            int best_f = 2;
            for (const auto &[pv, f] : pair_cnt) {
                if (f > best_f) {
                    best_f = f;
                    best_p = pv;
                }
            }
            if (best_p == 0) break;
            vote_cand(best_p, best_f * 15);
            auto [pa, pb] = pair_parts[best_p];
            for (auto &bag : bags) {
                auto ia = std::find(bag.begin(), bag.end(), pa);
                if (ia == bag.end()) continue;
                bag.erase(ia);
                auto ib = std::find(bag.begin(), bag.end(), pb);
                if (ib == bag.end()) {
                    bag.push_back(pa);
                    continue;
                }
                bag.erase(ib);
                bag.push_back(best_p);
            }
        }
    }

    // Add CF/near-GCD hidden ancestors
    for (uint64_t hx : extract_hidden_ancestors(uncov, basis_vals, vlim)) {
        vote_cand(hx, 35);
    }

    std::vector<std::pair<int, uint64_t>> ranked_cands;
    ranked_cands.reserve(cand_score.size());
    for (const auto &[x, sc] : cand_score) ranked_cands.emplace_back(sc, x);
    std::sort(ranked_cands.rbegin(), ranked_cands.rend());
    if (ranked_cands.size() > 16) ranked_cands.resize(16);

    // 5. Monotonic Iterative Steiner-Arborescence
    int ROOT = 0;
    int nS = static_cast<int>(uniq_starts.size());
    int nT = static_cast<int>(uncov.size());

    std::vector<int> active_nodes(1 + nS + nT);
    std::iota(active_nodes.begin(), active_nodes.end(), 0);
    std::vector<uint64_t> node_val(1 + nS + nT, 0);
    for (int i = 0; i < nS; ++i) node_val[1 + i] = uniq_starts[i];
    for (int j = 0; j < nT; ++j) node_val[1 + nS + j] = uncov[j];

    std::vector<ArboRecipe> recipes;
    std::vector<ArboEdge> base_edges;
    auto add_recipe = [&](ArboRecipe &&r) -> int {
        int id = static_cast<int>(recipes.size());
        recipes.push_back(std::move(r));
        return id;
    };

    for (int i = 0; i < nS; ++i) {
        base_edges.push_back({ROOT, 1 + i, 0.0, add_recipe({0, 0, uniq_starts[i], 0, 0, {}, {}})});
    }

    std::vector<int> root_cost(1 + nS + nT, 999);
    for (int j = 0; j < nT; ++j) {
        int tid = 1 + nS + j;
        uint64_t tv = uncov[j];
        const Expr *pex = synth_best(tv, 42);
        Expr ex;
        if (pex != nullptr) ex = *pex;
        else if (!syn.binary_fallback(tv, ex)) return false;
        root_cost[tid] = ex.cost();
        base_edges.push_back({ROOT, tid, static_cast<double>(ex.cost()), add_recipe({1, 0, tv, 0, 0, ex, {}})});
    }

    for (int uid = 1; uid < 1 + nS + nT; ++uid) {
        if (std::chrono::steady_clock::now() > arbo_deadline) break;
        for (int j = 0; j < nT; ++j) {
            int tid = 1 + nS + j;
            if (uid == tid) continue;
            double w = 0.0;
            ArboRecipe rec{};
            if (eval_best_pair_edge(node_val[uid], uncov[j], root_cost[tid], vlim, synth_best, w, rec)) {
                base_edges.push_back({uid, tid, w + 1e-4, add_recipe(std::move(rec))});
            }
        }
    }

    auto best_tree = edmonds_arborescence_cpp(ROOT, active_nodes, base_edges);
    double best_W = 0.0;
    for (const auto &e : best_tree) best_W += e.w;

    std::vector<int> steiner_ids;
    for (const auto &[_, X] : ranked_cands) {
        if (std::chrono::steady_clock::now() > arbo_deadline) break;

        int xid = static_cast<int>(node_val.size());
        node_val.push_back(X);

        const Expr *px = synth_best(X, 42);
        Expr ex_x;
        if (px != nullptr) ex_x = *px;
        else if (!syn.binary_fallback(X, ex_x)) {
            node_val.pop_back();
            continue;
        }
        int x_rc = ex_x.cost();
        root_cost.push_back(x_rc);

        std::vector<ArboEdge> trial_edges = base_edges;
        trial_edges.push_back({ROOT, xid, static_cast<double>(x_rc), add_recipe({1, 0, X, 0, 0, ex_x, {}})});

        for (int uid : active_nodes) {
            if (uid == ROOT) continue;
            double w = 0.0;
            ArboRecipe rec{};
            if (eval_best_pair_edge(node_val[uid], X, x_rc, vlim, synth_best, w, rec)) {
                trial_edges.push_back({uid, xid, w + 1e-4, add_recipe(std::move(rec))});
            }
        }
        for (int vid : active_nodes) {
            if (vid == ROOT || vid <= nS) continue;
            double w = 0.0;
            ArboRecipe rec{};
            if (eval_best_pair_edge(X, node_val[vid], root_cost[vid], vlim, synth_best, w, rec)) {
                trial_edges.push_back({xid, vid, w + 1e-4, add_recipe(std::move(rec))});
            }
        }

        std::vector<int> trial_nodes = active_nodes;
        trial_nodes.push_back(xid);
        auto trial_tree = edmonds_arborescence_cpp(ROOT, trial_nodes, trial_edges);

        double w_new = 0.0;
        int out_deg = 0;
        for (const auto &e : trial_tree) {
            w_new += e.w;
            if (e.u == xid) ++out_deg;
        }

        if (out_deg >= 1 && w_new < best_W - 0.5) {
            best_W = w_new;
            best_tree = std::move(trial_tree);
            active_nodes.swap(trial_nodes);
            base_edges.swap(trial_edges);
            steiner_ids.push_back(xid);
        } else {
            node_val.pop_back();
            root_cost.pop_back();
        }
    }

    if (!steiner_ids.empty()) {
        bool any_pruned = false;
        std::vector<int> deg(node_val.size(), 0);
        for (const auto &e : best_tree) ++deg[e.u];
        std::vector<int> cleaned_nodes{ROOT};
        for (int i = 1; i < 1 + nS + nT; ++i) cleaned_nodes.push_back(i);
        for (int xid : steiner_ids) {
            if (deg[xid] > 0) cleaned_nodes.push_back(xid);
            else any_pruned = true;
        }
        if (any_pruned) {
            std::unordered_set<int> keep_set(cleaned_nodes.begin(), cleaned_nodes.end());
            std::vector<ArboEdge> cleaned_edges;
            for (const auto &e : base_edges) {
                if (keep_set.count(e.u) && keep_set.count(e.v)) cleaned_edges.push_back(e);
            }
            best_tree = edmonds_arborescence_cpp(ROOT, cleaned_nodes, cleaned_edges);
        }
    }

    std::vector<int> node_dag_id(node_val.size(), -1);
    for (int i = 0; i < nS; ++i) {
        node_dag_id[1 + i] = val_to_basis_nid[uniq_starts[i]];
    }
    emit_arbo_tree_to_dag(dag, ROOT, static_cast<int>(node_val.size()), best_tree, recipes, ri_full, node_dag_id);

    dag.cse_and_dce(targets);
    if (!dag.compile_to_program(starts, targets, vlim, n_reg, out_prog)) return false;

    auto min_lns_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    optimize_dag_lns(dag, starts, targets, vlim, n_reg, out_prog, std::max(lns_deadline, min_lns_dl));
    return verify_program_cpp(starts, targets, vlim, n_reg, out_prog);
}