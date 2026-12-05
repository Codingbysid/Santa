#pragma once

// Phase 4 Multi-Target Relation Discovery & Steiner-Arborescence Solver:
// - Generalized pairwise recipes (delta, mul, mul+add, div, gcd-rat, add+mul, div+add, add+div, mul+div)
// - Hidden-ancestor discovery via continued-fraction convergents & near-GCD
// - Monotonic iterative Steiner-node admission in Edmonds Minimum Spanning Arborescence

struct ArboRecipe {
    int kind;  // 0=start, 1=root, 2=delta, 3=mul, 4=mul+add, 5=div, 6=div+mul(gcd),
               // 7=(u+-d)*k, 8=(u/k)+-d, 9=(u+-d)/k, 10=(u*A)/B,
               // 11=(u*a ± r)/b   ex1=a, ex2=b, ex3=r; inter2=u*a; inter1=numer
    char sgn;
    uint64_t tval, inter1, inter2;
    Expr ex1, ex2, ex3;
};

template <typename SynthFn>
inline bool eval_best_pair_edge(
    uint64_t uval,
    uint64_t tval,
    int rc,
    uint64_t vlim,
    SynthFn &&synth_fn,
    double &best_w_out,
    ArboRecipe &best_rec_out
) {
    if (uval == tval || rc <= 1) return false;
    int t_bits = 64 - __builtin_clzll(tval);
    int u_bits = 64 - __builtin_clzll(uval);

    double best_w = 1e9;
    ArboRecipe best_rec{};
    bool has_rec = false;

    auto consider = [&](double w, ArboRecipe &&rec) {
        if (w < rc && w < best_w) {
            best_w = w;
            best_rec = std::move(rec);
            has_rec = true;
        }
    };

    // Kind 2: Delta (tval = uval +- d)
    uint64_t d = (tval > uval) ? (tval - uval) : (uval - tval);
    int d_bits = 64 - __builtin_clzll(d);
    if (d_bits <= t_bits - 2 || d <= 32768ULL) {
        if (const Expr *pd = synth_fn(d, rc - 1)) {
            consider(pd->cost() + 1.0, {2, (tval > uval) ? '+' : '-', tval, 0, 0, *pd, {}});
        }
    }

    if (uval < tval) {
        uint64_t q = tval / uval;
        uint64_t rem = tval % uval;
        if (rem == 0) {
            // Kind 3: Exact Mul (tval = uval * q)
            if (const Expr *pk = synth_fn(q, rc - 1)) {
                consider(pk->cost() + 1.0, {3, '*', tval, 0, 0, *pk, {}});
            }
        } else {
            // Kind 4: Mul-Then-Add (tval = q * uval + rem)
            int r_bits = 64 - __builtin_clzll(rem);
            if (q >= 2 && (r_bits <= t_bits - 2 || rem <= 32768ULL)) {
                if (const Expr *pk = synth_fn(q, rc - 2)) {
                    if (pk->cost() + 2 < rc) {
                        if (const Expr *pd = synth_fn(rem, rc - 2 - pk->cost())) {
                            consider(pk->cost() + pd->cost() + 2.0, {4, '+', tval, q * uval, 0, *pk, *pd});
                        }
                    }
                }
            }
            // Kind 4 (-): (q+1) * uval - rem2
            uint64_t kp = q + 1;
            __uint128_t prod128 = static_cast<__uint128_t>(kp) * uval;
            if (prod128 <= vlim) {
                uint64_t pv = static_cast<uint64_t>(prod128);
                uint64_t rem2 = pv - tval;
                int r2_bits = 64 - __builtin_clzll(rem2);
                if (rem2 < tval && (r2_bits <= t_bits - 2 || rem2 <= 32768ULL)) {
                    if (const Expr *pk = synth_fn(kp, rc - 2)) {
                        if (pk->cost() + 2 < rc) {
                            if (const Expr *pd = synth_fn(rem2, rc - 2 - pk->cost())) {
                                consider(pk->cost() + pd->cost() + 2.0, {4, '-', tval, pv, 0, *pk, *pd});
                            }
                        }
                    }
                }
            }
            // Kind 7: Add-Before-Multiply tval = (uval +- d) * k
            uint64_t k_approx = (tval + uval / 2) / uval;
            for (int dk = -1; dk <= 1; ++dk) {
                if (static_cast<int64_t>(k_approx) + dk < 2) continue;
                uint64_t k = k_approx + dk;
                if (k > 500000ULL || (tval % k) != 0) continue;
                uint64_t qk = tval / k;
                uint64_t dk_val = (qk > uval) ? (qk - uval) : (uval - qk);
                if (dk_val == 0) continue;
                int k_bits = 64 - __builtin_clzll(k);
                int dk_bits = 64 - __builtin_clzll(dk_val);
                if (dk_val <= 65536ULL || k_bits + dk_bits <= t_bits - 10) {
                    if (const Expr *pk = synth_fn(k, rc - 2)) {
                        if (pk->cost() + 2 < rc) {
                            if (const Expr *pd = synth_fn(dk_val, rc - 2 - pk->cost())) {
                                consider(
                                    pd->cost() + pk->cost() + 2.0,
                                    {7, (qk > uval) ? '+' : '-', tval, qk, 0, *pd, *pk}
                                );
                            }
                        }
                    }
                }
            }
        }
    } else {
        // uval > tval
        if ((uval % tval) == 0) {
            // Kind 5: Exact Div (tval = uval / k)
            uint64_t k = uval / tval;
            if (const Expr *pk = synth_fn(k, rc - 1)) {
                consider(pk->cost() + 1.0, {5, '/', tval, 0, 0, *pk, {}});
            }
        } else {
            uint64_t k_approx = (uval + tval / 2) / tval;
            for (int dk = -1; dk <= 1; ++dk) {
                if (static_cast<int64_t>(k_approx) + dk < 2) continue;
                uint64_t k = k_approx + dk;
                if (k > 500000ULL) continue;
                int k_bits = 64 - __builtin_clzll(k);
                // Kind 8: Divide-Then-Add tval = (uval / k) +- d
                if ((uval % k) == 0) {
                    uint64_t qk = uval / k;
                    uint64_t dk_val = (tval > qk) ? (tval - qk) : (qk - tval);
                    if (dk_val > 0) {
                        int dk_bits = 64 - __builtin_clzll(dk_val);
                        if (dk_val <= 65536ULL || k_bits + dk_bits <= t_bits - 10) {
                            if (const Expr *pk = synth_fn(k, rc - 2)) {
                                if (pk->cost() + 2 < rc) {
                                    if (const Expr *pd = synth_fn(dk_val, rc - 2 - pk->cost())) {
                                        consider(
                                            pk->cost() + pd->cost() + 2.0,
                                            {8, (tval > qk) ? '+' : '-', tval, qk, 0, *pk, *pd}
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                // Kind 9: Add-Then-Divide tval = (uval +- d) / k
                __uint128_t kv128 = static_cast<__uint128_t>(k) * tval;
                if (kv128 <= vlim) {
                    uint64_t kv = static_cast<uint64_t>(kv128);
                    uint64_t dk_val = (kv > uval) ? (kv - uval) : (uval - kv);
                    if (dk_val > 0) {
                        int dk_bits = 64 - __builtin_clzll(dk_val);
                        if (dk_val <= 65536ULL || k_bits + dk_bits <= u_bits - 12) {
                            if (const Expr *pk = synth_fn(k, rc - 2)) {
                                if (pk->cost() + 2 < rc) {
                                    if (const Expr *pd = synth_fn(dk_val, rc - 2 - pk->cost())) {
                                        consider(
                                            pd->cost() + pk->cost() + 2.0,
                                            {9, (kv > uval) ? '+' : '-', tval, kv, 0, *pd, *pk}
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Kind 6: Rational GCD (tval = (uval / a) * b)
    uint64_t g = std::gcd(uval, tval);
    if (g >= 16) {
        uint64_t a = uval / g;
        uint64_t b = tval / g;
        if (a > 1 && b > 1) {
            int a_bits = 64 - __builtin_clzll(a);
            int b_bits = 64 - __builtin_clzll(b);
            if (a_bits + b_bits <= t_bits - 2 || (a <= 65536ULL && b <= 65536ULL)) {
                if (const Expr *pa = synth_fn(a, rc - 2)) {
                    if (pa->cost() + 2 < rc) {
                        if (const Expr *pb = synth_fn(b, rc - 2 - pa->cost())) {
                            consider(pa->cost() + pb->cost() + 2.0, {6, 0, tval, g, 0, *pa, *pb});
                        }
                    }
                }
            }
        }
    }

    if (has_rec) {
        best_w_out = best_w;
        best_rec_out = std::move(best_rec);
        return true;
    }
    return false;
}

inline std::vector<uint64_t> extract_hidden_ancestors(
    const std::vector<uint64_t> &uncov,
    const std::unordered_set<uint64_t> &basis_vals,
    uint64_t vlim
) {
    int nT = static_cast<int>(uncov.size());
    std::unordered_set<uint64_t> raw_set;
    raw_set.reserve(512);
    std::unordered_set<uint64_t> uncov_set(uncov.begin(), uncov.end());

    auto push_cand = [&](uint64_t x) {
        if (x >= 1024 && x <= vlim && !uncov_set.count(x) && !basis_vals.count(x)) {
            raw_set.insert(x);
        }
    };

    // 1. Continued-fraction convergents of t_j / t_i
    for (int i = 0; i < nT; ++i) {
        uint64_t ti = uncov[i];
        int bi = 64 - __builtin_clzll(ti);
        for (int j = i + 1; j < nT; ++j) {
            uint64_t tj = uncov[j];
            int bj = 64 - __builtin_clzll(tj);
            auto convs = cf_convergents(tj, ti, 8192ULL, 8192ULL);
            for (const auto &c : convs) {
                if (c.p == 1 && c.q == 1) continue;
                uint64_t X = (ti + c.q / 2) / c.q;
                if (X < 1024 || X > vlim) continue;
                uint64_t r1 = (ti > c.q * X) ? (ti - c.q * X) : (c.q * X - ti);
                uint64_t r2 = (tj > c.p * X) ? (tj - c.p * X) : (c.p * X - tj);
                int b1 = (r1 == 0) ? 0 : (64 - __builtin_clzll(r1));
                int b2 = (r2 == 0) ? 0 : (64 - __builtin_clzll(r2));
                int bp = 64 - __builtin_clzll(c.p);
                int bq = 64 - __builtin_clzll(c.q);
                if (b1 + bq + 11 <= bi && b2 + bp + 11 <= bj) {
                    push_cand(X);
                    if (ti % c.q == 0) push_cand(ti / c.q);
                    if (tj % c.p == 0) push_cand(tj / c.p);
                    if (X > 1024) push_cand(X - 1);
                    if (X + 1 <= vlim) push_cand(X + 1);
                }
            }
        }
    }

    // 2. Near-GCD: gcd(t_i +- d1, t_j +- d2) for small d1, d2 in [-3..3]
    for (int i = 0; i < nT; ++i) {
        for (int j = i + 1; j < nT; ++j) {
            for (int d1 = -3; d1 <= 3; ++d1) {
                if (d1 < 0 && uncov[i] <= static_cast<uint64_t>(-d1)) continue;
                if (d1 > 0 && uncov[i] > vlim - d1) continue;
                uint64_t a = uncov[i] + d1;
                for (int d2 = -3; d2 <= 3; ++d2) {
                    if (d2 < 0 && uncov[j] <= static_cast<uint64_t>(-d2)) continue;
                    if (d2 > 0 && uncov[j] > vlim - d2) continue;
                    uint64_t b = uncov[j] + d2;
                    uint64_t g = std::gcd(a, b);
                    if (g >= 4096 && g < uncov[i]) {
                        push_cand(g);
                    }
                }
            }
        }
    }

    // 3. Exact small quotients t_i / c and difference GCDs
    for (int i = 0; i < nT; ++i) {
        for (uint64_t c = 2; c <= 256; ++c) {
            if ((uncov[i] % c) == 0) {
                uint64_t q = uncov[i] / c;
                if (q >= 1024) push_cand(q);
            }
        }
    }
    for (int i = 0; i < nT; ++i) {
        for (int j = i + 1; j < nT && j <= i + 4; ++j) {
            uint64_t d1 = uncov[j] - uncov[i];
            for (int k = j + 1; k < nT && k <= j + 4; ++k) {
                uint64_t g = std::gcd(d1, uncov[k] - uncov[i]);
                if (g >= 4096) push_cand(g);
            }
        }
    }

    // Score candidates by cluster coverage & bit savings
    struct ScoredX {
        uint64_t X;
        int score;
        int fanout;
    };
    std::vector<ScoredX> scored;
    scored.reserve(raw_set.size());
    for (uint64_t X : raw_set) {
        int bx = 64 - __builtin_clzll(X);
        int gain = 0;
        int fanout = 0;
        bool derivable = false;
        for (uint64_t tk : uncov) {
            uint64_t c = (tk + X / 2) / X;
            if (c < 1 || c > 50000ULL) continue;
            __uint128_t cx = static_cast<__uint128_t>(c) * X;
            if (cx > vlim) continue;
            uint64_t cx64 = static_cast<uint64_t>(cx);
            uint64_t r = (tk > cx64) ? (tk - cx64) : (cx64 - tk);
            int bk = 64 - __builtin_clzll(tk);
            int bc = 64 - __builtin_clzll(c);
            int br = (r == 0) ? 0 : (64 - __builtin_clzll(r));
            if (bc + br + 9 <= bk) {
                gain += bk - (bc + br + 5);
                ++fanout;
                if (r <= 4096) derivable = true;
            }
        }
        if (fanout >= 2 && gain >= 20) {
            int net = gain - (derivable ? (bx / 5) : (bx / 2));
            scored.push_back({X, net, fanout});
        }
    }

    std::sort(scored.begin(), scored.end(), [](const ScoredX &a, const ScoredX &b) {
        if (a.score != b.score) return a.score > b.score;
        return a.fanout > b.fanout;
    });

    // Deduplicate near-identical candidates within +-3
    std::vector<uint64_t> out;
    for (const auto &sx : scored) {
        bool near_dup = false;
        for (uint64_t kept : out) {
            uint64_t diff = (sx.X > kept) ? (sx.X - kept) : (kept - sx.X);
            if (diff <= 3) {
                near_dup = true;
                break;
            }
        }
        if (!near_dup) {
            out.push_back(sx.X);
            if (out.size() >= 14) break;
        }
    }
    return out;
}

inline void emit_arbo_tree_to_dag(
    Dag &dag,
    int root,
    int total_nodes,
    const std::vector<ArboEdge> &tree,
    const std::vector<ArboRecipe> &recipes,
    const ReachIndex &ri,
    std::vector<int> &node_dag_id
) {
    std::vector<std::vector<std::pair<int, int>>> children(total_nodes);
    for (const auto &e : tree) {
        children[e.u].emplace_back(e.v, e.payload);
    }

    std::vector<int> su(total_nodes, 0);
    auto comp_su = [&](auto &self, int u) -> int {
        if (children[u].empty()) {
            su[u] = 0;
            return 0;
        }
        std::vector<int> nl_vals;
        for (auto [c, _] : children[u]) {
            int sc = self(self, c);
            if (!children[c].empty()) nl_vals.push_back(sc);
        }
        if (nl_vals.empty()) {
            su[u] = 1;
            return 1;
        }
        std::sort(nl_vals.begin(), nl_vals.end());
        int m = static_cast<int>(nl_vals.size());
        int dm = 1;
        for (int idx = 0; idx < m; ++idx) dm = std::max(dm, nl_vals[idx] + (m - 1 - idx));
        su[u] = dm;
        return dm;
    };
    comp_su(comp_su, root);

    auto emit_dfs = [&](auto &self, int u) -> void {
        auto ch = children[u];
        std::sort(ch.begin(), ch.end(), [&](const auto &a, const auto &b) {
            bool la = children[a.first].empty();
            bool lb = children[b.first].empty();
            if (la != lb) return la > lb;
            return su[a.first] < su[b.first];
        });
        for (auto [v, rid] : ch) {
            const auto &rec = recipes[rid];
            if (rec.kind == 0) {
                self(self, v);
                continue;
            }
            int ru = node_dag_id[u];
            int rv = -1;
            if (rec.kind == 1) {
                rv = append_expr_to_dag(dag, ri.avail, rec.ex1);
            } else if (rec.kind == 2) {
                int rd = append_expr_to_dag(dag, ri.avail, rec.ex1);
                rv = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.tval, rec.sgn, ru, rd});
            } else if (rec.kind == 3) {
                int rk = append_expr_to_dag(dag, ri.avail, rec.ex1);
                rv = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.tval, '*', ru, rk});
            } else if (rec.kind == 4) {
                int rk = append_expr_to_dag(dag, ri.avail, rec.ex1);
                int rp = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.inter1, '*', ru, rk});
                int rd = append_expr_to_dag(dag, ri.avail, rec.ex2);
                rv = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.tval, rec.sgn, rp, rd});
            } else if (rec.kind == 5) {
                int rk = append_expr_to_dag(dag, ri.avail, rec.ex1);
                rv = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.tval, '/', ru, rk});
            } else if (rec.kind == 6) {
                int ra = append_expr_to_dag(dag, ri.avail, rec.ex1);
                int rg = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.inter1, '/', ru, ra});
                int rb = append_expr_to_dag(dag, ri.avail, rec.ex2);
                rv = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.tval, '*', rg, rb});
            } else if (rec.kind == 7) {
                int rd = append_expr_to_dag(dag, ri.avail, rec.ex1);
                int rq = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.inter1, rec.sgn, ru, rd});
                int rk = append_expr_to_dag(dag, ri.avail, rec.ex2);
                rv = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.tval, '*', rq, rk});
            } else if (rec.kind == 8) {
                int rk = append_expr_to_dag(dag, ri.avail, rec.ex1);
                int rq = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.inter1, '/', ru, rk});
                int rd = append_expr_to_dag(dag, ri.avail, rec.ex2);
                rv = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.tval, rec.sgn, rq, rd});
            } else if (rec.kind == 9) {
                int rd = append_expr_to_dag(dag, ri.avail, rec.ex1);
                int rp = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.inter1, rec.sgn, ru, rd});
                int rk = append_expr_to_dag(dag, ri.avail, rec.ex2);
                rv = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.tval, '/', rp, rk});
            } else if (rec.kind == 10) {
                int ra = append_expr_to_dag(dag, ri.avail, rec.ex1);
                int rp = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.inter1, '*', ru, ra});
                int rb = append_expr_to_dag(dag, ri.avail, rec.ex2);
                rv = static_cast<int>(dag.nodes.size());
                dag.nodes.push_back({rec.tval, '/', rp, rb});
            } else if (rec.kind == 11) {
                // t = (u * a ± r) / b. inter2 = a*u (0 if a==1). inter1 = numer.
                int numer = ru;
                if (rec.inter2 != 0) {
                    int ra = append_expr_to_dag(dag, ri.avail, rec.ex1);
                    numer = static_cast<int>(dag.nodes.size());
                    dag.nodes.push_back({rec.inter2, '*', ru, ra});
                }
                if (rec.sgn == '+' || rec.sgn == '-') {
                    int rr = append_expr_to_dag(dag, ri.avail, rec.ex3);
                    int ns = static_cast<int>(dag.nodes.size());
                    dag.nodes.push_back({rec.inter1, rec.sgn, numer, rr});
                    numer = ns;
                }
                if (rec.inter1 != rec.tval) {
                    int rb = append_expr_to_dag(dag, ri.avail, rec.ex2);
                    rv = static_cast<int>(dag.nodes.size());
                    dag.nodes.push_back({rec.tval, '/', numer, rb});
                } else {
                    rv = numer;
                }
            }
            node_dag_id[v] = rv;
            self(self, v);
        }
    };
    emit_dfs(emit_dfs, root);
}

// Helper to trim leaf basis nodes from a Dag down to <= max_nodes
inline std::vector<std::pair<uint64_t, int>> trim_basis_dag(Dag &dag, int max_nodes) {
    while (static_cast<int>(dag.nodes.size()) > max_nodes) {
        int N = static_cast<int>(dag.nodes.size());
        std::vector<int> deg(N, 0);
        for (int i = dag.n_starts; i < N; ++i) {
            ++deg[dag.nodes[i].l];
            ++deg[dag.nodes[i].r];
        }
        int victim = -1;
        for (int i = N - 1; i >= dag.n_starts; --i) {
            if (deg[i] == 0 && dag.nodes[i].val > 10) {
                victim = i;
                break;
            }
        }
        if (victim < 0) break;
        std::vector<std::pair<uint64_t, int>> dummy;
        // Rebuild without victim (append nothing by remapping nodes != victim)
        Dag nd;
        nd.n_starts = dag.n_starts;
        std::vector<int> remap(N, -1);
        for (int i = 0; i < N; ++i) {
            if (i == victim) continue;
            int nid = static_cast<int>(nd.nodes.size());
            remap[i] = nid;
            DagNode node = dag.nodes[i];
            if (i >= dag.n_starts) {
                node.l = remap[node.l];
                node.r = remap[node.r];
            }
            nd.nodes.push_back(node);
        }
        dag = std::move(nd);
    }
    std::vector<std::pair<uint64_t, int>> avail;
    std::unordered_set<uint64_t> seen;
    for (int i = 0; i < static_cast<int>(dag.nodes.size()); ++i) {
        if (seen.insert(dag.nodes[i].val).second) avail.emplace_back(dag.nodes[i].val, i);
    }
    return avail;
}

// Monotonic Iterative Steiner-Arborescence Solver using a supplied basis DAG
inline bool solve_steiner_with_basis(
    Dag dag,
    const std::vector<std::pair<uint64_t, int>> &basis_avail,
    const std::vector<uint64_t> &starts,
    const std::vector<uint64_t> &targets,
    uint64_t vlim,
    int n_reg,
    int beam_width,
    std::vector<Inst> &out_prog,
    std::chrono::steady_clock::time_point arbo_deadline,
    std::chrono::steady_clock::time_point lns_deadline
) {
    RevHornerIndex rh;
    rh.build(basis_avail, vlim, /*build_small_tbl=*/false, /*build_r2=*/false);

    std::unordered_set<uint64_t> basis_vals;
    std::unordered_map<uint64_t, int> val_to_basis_nid;
    for (const auto &p : basis_avail) {
        basis_vals.insert(p.first);
        val_to_basis_nid[p.first] = p.second;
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
        std::unordered_set<uint64_t> ts;
        for (uint64_t t : targets) {
            if (!basis_vals.count(t) && ts.insert(t).second) uncov.push_back(t);
        }
        std::sort(uncov.begin(), uncov.end());
    }

    if (uncov.empty()) {
        dag.cse_and_dce(targets);
        return dag.compile_to_program(starts, targets, vlim, n_reg, out_prog);
    }

    int ROOT = 0;
    int nS = static_cast<int>(uniq_starts.size());
    int nT = static_cast<int>(uncov.size());

    auto hidden_xs = extract_hidden_ancestors(uncov, basis_vals, vlim);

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
        int rid = add_recipe({0, 0, uniq_starts[i], 0, 0, {}, {}});
        base_edges.push_back({ROOT, 1 + i, 0.0, rid});
    }

    SynthEngine fb{rh.ri, vlim};
    std::vector<int> root_cost(1 + nS + nT, 999);
    for (int j = 0; j < nT; ++j) {
        int tid = 1 + nS + j;
        uint64_t tv = uncov[j];
        Expr ex;
        if (!rh.synth(tv, beam_width, 40, ex, /*allow_r2_mitm=*/false)) {
            if (!fb.binary_fallback(tv, ex)) return false;
        }
        rh.synth_cache[tv] = ex;
        root_cost[tid] = ex.cost();
        int rid = add_recipe({1, 0, tv, 0, 0, ex, {}});
        base_edges.push_back({ROOT, tid, static_cast<double>(ex.cost()), rid});
    }

    auto synth_fn_pair = [&](uint64_t v, int max_c) -> const Expr * {
        return rh.synth_cached(v, beam_width, max_c, /*allow_r2_mitm=*/false);
    };

    // Pairwise edges among initial nodes (starts + uncov): complete evaluation
    for (int uid = 1; uid < 1 + nS + nT; ++uid) {
        for (int j = 0; j < nT; ++j) {
            int tid = 1 + nS + j;
            if (uid == tid) continue;
            double w = 0.0;
            ArboRecipe rec{};
            if (eval_best_pair_edge(node_val[uid], uncov[j], root_cost[tid], vlim, synth_fn_pair, w, rec)) {
                int rid = add_recipe(std::move(rec));
                base_edges.push_back({uid, tid, w + 1e-4, rid});
            }
        }
    }

    // Affine edges t = (a*u ± r) / b for small a,b. Legal only when every
    // intermediate (a*u and the numerator) stays within value_limit.
    auto est_small = [](uint64_t v) -> int {
        if (v <= 1) return 0;
        int b = 64 - __builtin_clzll(v);
        if (b <= 3) return 1;
        if (b <= 8) return 2;
        if (b <= 14) return 3;
        return 4 + (b - 14) / 4;
    };
    int affine_synth_budget = 160;
    for (int uid = 1; uid < 1 + nS + nT && affine_synth_budget > 0; ++uid) {
        uint64_t u = node_val[uid];
        if (u <= 1) continue;
        for (int j = 0; j < nT; ++j) {
            int tid = 1 + nS + j;
            if (uid == tid) continue;
            uint64_t t = uncov[j];
            int rc = root_cost[tid];
            // Small targets are already cheap; scanning them explodes into
            // accidental near-misses. Keep this pass for values where Horner
            // is the expensive fallback.
            if (rc < 6 || t < (1ULL << 18)) continue;
            int max_a = 24;
            for (int a = 1; a <= max_a; ++a) {
                __uint128_t au = static_cast<__uint128_t>(a) * u;
                if (au > vlim) break;
                for (int b = 1; b <= max_a; ++b) {
                    if (a == 1 && b == 1) continue;
                    if (std::gcd(a, b) != 1) continue;
                    __uint128_t bt = static_cast<__uint128_t>(b) * t;
                    if (bt > vlim) break;
                    __int128 diff = static_cast<__int128>(au) - static_cast<__int128>(bt);
                    uint64_t r = diff < 0 ? static_cast<uint64_t>(-diff) : static_cast<uint64_t>(diff);
                    if (r > 8192ULL) continue;
                    int t_bits = 64 - __builtin_clzll(t);
                    int r_bits = (r == 0) ? 0 : (64 - __builtin_clzll(r));
                    if (r_bits + 12 > t_bits) continue;
                    int ops = (a != 1 ? 1 : 0) + (r != 0 ? 1 : 0) + (b != 1 ? 1 : 0);
                    if (ops == 0) continue;
                    int est = (a != 1 ? est_small(static_cast<uint64_t>(a)) : 0) +
                              (b != 1 ? est_small(static_cast<uint64_t>(b)) : 0) +
                              (r != 0 ? est_small(r) : 0) + ops;
                    if (est >= rc) continue;
                    const Expr *ea = nullptr;
                    const Expr *eb = nullptr;
                    const Expr *er = nullptr;
                    Expr ea_s, eb_s, er_s;
                    int c_a = 0, c_b = 0, c_r = 0;
                    if (affine_synth_budget <= 0) break;
                    if (a != 1) {
                        --affine_synth_budget;
                        ea = synth_fn_pair(static_cast<uint64_t>(a), rc - ops);
                        if (ea == nullptr) continue;
                        c_a = ea->cost();
                        ea_s = *ea;
                    }
                    int budget = rc - ops - c_a;
                    if (b != 1) {
                        if (affine_synth_budget <= 0) break;
                        --affine_synth_budget;
                        eb = synth_fn_pair(static_cast<uint64_t>(b), budget);
                        if (eb == nullptr) continue;
                        c_b = eb->cost();
                        eb_s = *eb;
                        budget -= c_b;
                    }
                    if (r != 0) {
                        if (affine_synth_budget <= 0) break;
                        --affine_synth_budget;
                        er = synth_fn_pair(r, budget);
                        if (er == nullptr) continue;
                        c_r = er->cost();
                        er_s = *er;
                    }
                    double w = static_cast<double>(c_a + c_b + c_r + ops);
                    if (w >= rc) continue;
                    ArboRecipe rec;
                    rec.kind = 11;
                    rec.sgn = (r == 0) ? '0' : (diff < 0 ? '+' : '-');
                    // diff = a*u - b*t. If diff>0, a*u = b*t + r, so numer = a*u - r.
                    // If diff<0, a*u + r = b*t, numer = a*u + r.
                    rec.tval = t;
                    rec.inter2 = (a == 1) ? 0 : static_cast<uint64_t>(au);
                    rec.inter1 = static_cast<uint64_t>(bt);
                    rec.ex1 = std::move(ea_s);
                    rec.ex2 = std::move(eb_s);
                    rec.ex3 = std::move(er_s);
                    int rid = add_recipe(std::move(rec));
                    base_edges.push_back({uid, tid, w + 1e-4, rid});
                }
            }
        }
    }

    auto best_tree = edmonds_arborescence_cpp(ROOT, active_nodes, base_edges);
    double best_W = 0.0;
    for (const auto &e : best_tree) best_W += e.w;

    // Monotonically test hidden ancestors X as candidate Steiner nodes
    auto synth_fn_steiner = [&](uint64_t v, int max_c) -> const Expr * {
        return rh.synth_cached(v, std::min(beam_width, 32), max_c, /*allow_r2_mitm=*/false);
    };
    auto steiner_dl = std::max(arbo_deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(180));
    std::vector<int> steiner_ids;
    for (uint64_t X : hidden_xs) {
        if (std::chrono::steady_clock::now() > steiner_dl) break;

        int xid = static_cast<int>(node_val.size());
        node_val.push_back(X);

        const Expr *px = rh.synth_cached(X, beam_width, 42, /*allow_r2_mitm=*/false);
        Expr ex_x;
        if (px != nullptr) ex_x = *px;
        else if (!fb.binary_fallback(X, ex_x)) {
            node_val.pop_back();
            continue;
        }
        int x_rc = ex_x.cost();
        root_cost.push_back(x_rc);

        std::vector<ArboEdge> trial_edges = base_edges;
        trial_edges.push_back({ROOT, xid, static_cast<double>(x_rc), add_recipe({1, 0, X, 0, 0, ex_x, {}})});

        // Incoming edges active_nodes -> X
        for (int uid : active_nodes) {
            if (uid == ROOT) continue;
            double w = 0.0;
            ArboRecipe rec{};
            if (eval_best_pair_edge(node_val[uid], X, x_rc, vlim, synth_fn_steiner, w, rec)) {
                trial_edges.push_back({uid, xid, w + 1e-4, add_recipe(std::move(rec))});
            }
        }

        // Outgoing edges X -> active_targets & active_steiners
        for (int vid : active_nodes) {
            if (vid == ROOT || vid <= nS) continue;
            double w = 0.0;
            ArboRecipe rec{};
            if (eval_best_pair_edge(X, node_val[vid], root_cost[vid], vlim, synth_fn_steiner, w, rec)) {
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

    // Prune any Steiner node whose final out-degree is 0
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
    emit_arbo_tree_to_dag(dag, ROOT, static_cast<int>(node_val.size()), best_tree, recipes, rh.ri, node_dag_id);

    dag.cse_and_dce(targets);
    if (!dag.compile_to_program(starts, targets, vlim, n_reg, out_prog)) return false;

    auto min_lns_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(60);
    optimize_dag_lns(dag, starts, targets, vlim, n_reg, out_prog, std::max(lns_deadline, min_lns_dl));
    return verify_program_cpp(starts, targets, vlim, n_reg, out_prog);
}

inline bool solve_steiner_relations(
    const std::vector<uint64_t> &starts,
    const std::vector<uint64_t> &targets,
    uint64_t vlim,
    int n_reg,
    int basis_size,
    bool use_multitier,
    uint64_t lo_mult,
    uint64_t hi_mult,
    int beam_width,
    std::vector<Inst> &out_prog,
    std::chrono::steady_clock::time_point arbo_deadline,
    std::chrono::steady_clock::time_point lns_deadline
) {
    Dag dag;
    std::vector<std::pair<uint64_t, int>> basis_avail;
    if (use_multitier) {
        basis_avail = build_multitier_basis(dag, starts, targets, vlim, basis_size);
    } else {
        basis_avail = build_coprime_basis(dag, starts, vlim, basis_size, lo_mult, hi_mult);
    }
    return solve_steiner_with_basis(
        std::move(dag), basis_avail, starts, targets, vlim, n_reg, beam_width, out_prog, arbo_deadline, lns_deadline
    );
}