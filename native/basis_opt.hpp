#pragma once

// Upgraded RevHornerIndex (FlatMap + find_3op + reach1-offset large steps + exact-div seeding),
// Multi-Tier Large-Multiplier Basis Builder, and Per-Puzzle Greedy Basis Swap Optimizer.
// Included inside optimizer.cpp anonymous namespace after ReachIndex, SynthEngine,
// build_basis_into_dag, build_coprime_basis, append_expr_to_dag, optimize_dag_lns.

struct RevHornerIndex {
    ReachIndex ri;
    uint64_t vlim = 0;

    // Sorted (rem, d_idx) pairs per multiplier idx for d in basis
    std::vector<std::vector<std::pair<uint64_t, uint16_t>>> rev_pos;
    std::vector<std::vector<std::pair<uint64_t, uint16_t>>> rev_neg;

    struct R2Entry {
        char op2;
        uint8_t b_idx;
        uint8_t order;  // 0: r1 op2 b, 1: b op2 r1, 2: r1 op2 r1
        uint32_t r1_idx;
    };
    static constexpr uint64_t R2_CAP = (1ULL << 28);
    FlatMap<R2Entry> reach2;
    bool has_reach2 = false;

    std::unordered_map<uint64_t, Expr> synth_cache;

    void build(
        const std::vector<std::pair<uint64_t, int>> &in_avail,
        uint64_t value_limit,
        bool build_small_tbl = true,
        bool build_r2 = false,
        const std::unordered_set<uint64_t> *priority_vals = nullptr
    ) {
        vlim = value_limit;
        ri.build(in_avail, vlim, nullptr, build_small_tbl, priority_vals);
        synth_cache.clear();
        has_reach2 = false;

        int A = static_cast<int>(ri.avail.size());
        rev_pos.assign(A, {});
        rev_neg.assign(A, {});

        for (int idx = 0; idx < A; ++idx) {
            uint64_t m = ri.avail[idx].first;
            if (m < 2) continue;
            rev_pos[idx].reserve(A);
            rev_neg[idx].reserve(A);
            for (int d_idx = 0; d_idx < A; ++d_idx) {
                uint64_t d = ri.avail[d_idx].first;
                uint64_t rp = d % m;
                uint64_t rn = (rp == 0) ? 0 : (m - rp);
                rev_pos[idx].emplace_back(rp, static_cast<uint16_t>(d_idx));
                rev_neg[idx].emplace_back(rn, static_cast<uint16_t>(d_idx));
            }
            std::sort(rev_pos[idx].begin(), rev_pos[idx].end());
            std::sort(rev_neg[idx].begin(), rev_neg[idx].end());
        }

        if (build_r2 && !ri.reach1_vals.empty()) {
            uint64_t r2_lim = std::min(vlim, R2_CAP);
            size_t R1 = ri.reach1_vals.size();
            reach2.init(R1 * static_cast<size_t>(A) * 2 + 1024);
            auto try_r2 = [&](uint64_t res, char op, uint8_t b_idx, uint8_t order, uint32_t r1_idx) {
                if (res >= 1 && res <= r2_lim && !ri.val_to_avail_idx.count(res) && !ri.reach1.count(res)) {
                    reach2.emplace(res, R2Entry{op, b_idx, order, r1_idx});
                }
            };
            for (size_t ri_i = 0; ri_i < R1; ++ri_i) {
                uint64_t m = ri.reach1_vals[ri_i];
                if (m > r2_lim) break;
                uint64_t out = 0;
                if (eval_op('+', m, m, r2_lim, out)) try_r2(out, '+', 0, 2, static_cast<uint32_t>(ri_i));
                if (eval_op('*', m, m, r2_lim, out)) try_r2(out, '*', 0, 2, static_cast<uint32_t>(ri_i));
                for (int ib = 0; ib < A; ++ib) {
                    uint64_t c = ri.avail[ib].first;
                    if (eval_op('+', m, c, r2_lim, out)) try_r2(out, '+', static_cast<uint8_t>(ib), 0, static_cast<uint32_t>(ri_i));
                    if (eval_op('*', m, c, r2_lim, out)) try_r2(out, '*', static_cast<uint8_t>(ib), 0, static_cast<uint32_t>(ri_i));
                    if (m > c) try_r2(m - c, '-', static_cast<uint8_t>(ib), 0, static_cast<uint32_t>(ri_i));
                    else if (c > m) try_r2(c - m, '-', static_cast<uint8_t>(ib), 1, static_cast<uint32_t>(ri_i));
                    if (c > 1 && m % c == 0) try_r2(m / c, '/', static_cast<uint8_t>(ib), 0, static_cast<uint32_t>(ri_i));
                    else if (m > 1 && c % m == 0) try_r2(c / m, '/', static_cast<uint8_t>(ib), 1, static_cast<uint32_t>(ri_i));
                }
            }
            has_reach2 = true;
        }
    }

    bool emit_r2_val(uint64_t val, const R2Entry &e2, Expr &out) const {
        uint64_t r1_v = ri.reach1_vals[e2.r1_idx];
        Expr er1;
        if (!ri.find_1op(r1_v, er1)) return false;
        if (e2.order == 2) {
            out = combine_exprs_op(er1, er1, e2.op2, val, ri);
            return true;
        }
        Expr eb;
        eb.root = ri.avail_ref(e2.b_idx);
        if (e2.order == 0) out = combine_exprs_op(er1, eb, e2.op2, val, ri);
        else out = combine_exprs_op(eb, er1, e2.op2, val, ri);
        return true;
    }

    bool find_3op_r2(uint64_t x, Expr &out) const {
        if (!has_reach2) return false;
        uint64_t lim = std::min(vlim, R2_CAP * 2);
        if (x > lim) return false;
        uint64_t r2_lim = std::min(vlim, R2_CAP);
        int A = static_cast<int>(ri.avail.size());
        for (int ic = 0; ic < A; ++ic) {
            uint64_t c = ri.avail[ic].first;
            Expr ec;
            ec.root = ri.avail_ref(ic);
            if (x > c) {
                if (const R2Entry *e2 = reach2.find_ptr(x - c)) {
                    Expr em;
                    if (emit_r2_val(x - c, *e2, em)) {
                        out = combine_exprs_op(em, ec, '+', x, ri);
                        if (out.cost() <= 3) return true;
                    }
                }
            }
            if (x <= vlim - c) {
                if (const R2Entry *e2 = reach2.find_ptr(x + c)) {
                    Expr em;
                    if (emit_r2_val(x + c, *e2, em)) {
                        out = combine_exprs_op(em, ec, '-', x, ri);
                        if (out.cost() <= 3) return true;
                    }
                }
            }
            if (c > x) {
                if (const R2Entry *e2 = reach2.find_ptr(c - x)) {
                    Expr em;
                    if (emit_r2_val(c - x, *e2, em)) {
                        out = combine_exprs_op(ec, em, '-', x, ri);
                        if (out.cost() <= 3) return true;
                    }
                }
            }
            if (c > 1 && (x % c) == 0) {
                if (const R2Entry *e2 = reach2.find_ptr(x / c)) {
                    Expr em;
                    if (emit_r2_val(x / c, *e2, em)) {
                        out = combine_exprs_op(em, ec, '*', x, ri);
                        if (out.cost() <= 3) return true;
                    }
                }
            }
            __uint128_t prod = static_cast<__uint128_t>(x) * c;
            if (c > 1 && prod <= r2_lim) {
                uint64_t m = static_cast<uint64_t>(prod);
                if (const R2Entry *e2 = reach2.find_ptr(m)) {
                    Expr em;
                    if (emit_r2_val(m, *e2, em)) {
                        out = combine_exprs_op(em, ec, '/', x, ri);
                        if (out.cost() <= 3) return true;
                    }
                }
            }
            if (c > x && (c % x) == 0) {
                uint64_t m = c / x;
                if (const R2Entry *e2 = reach2.find_ptr(m)) {
                    Expr em;
                    if (emit_r2_val(m, *e2, em)) {
                        out = combine_exprs_op(ec, em, '/', x, ri);
                        if (out.cost() <= 3) return true;
                    }
                }
            }
        }
        return false;
    }

    bool find_4op_r2r1(uint64_t x, Expr &out) const {
        if (!has_reach2 || x > (1ULL << 33) || ri.reach1_vals.empty()) return false;
        for (uint64_t w : ri.reach1_vals) {
            if (w > (1ULL << 33)) break;
            if (x > w) {
                if (const R2Entry *e2 = reach2.find_ptr(x - w)) {
                    Expr em, ew;
                    if (emit_r2_val(x - w, *e2, em) && ri.find_1op(w, ew)) {
                        out = combine_exprs_op(em, ew, '+', x, ri);
                        if (out.cost() <= 4) return true;
                    }
                }
            }
            if (x <= vlim - w) {
                if (const R2Entry *e2 = reach2.find_ptr(x + w)) {
                    Expr em, ew;
                    if (emit_r2_val(x + w, *e2, em) && ri.find_1op(w, ew)) {
                        out = combine_exprs_op(em, ew, '-', x, ri);
                        if (out.cost() <= 4) return true;
                    }
                }
            }
            if (w > x) {
                if (const R2Entry *e2 = reach2.find_ptr(w - x)) {
                    Expr em, ew;
                    if (emit_r2_val(w - x, *e2, em) && ri.find_1op(w, ew)) {
                        out = combine_exprs_op(ew, em, '-', x, ri);
                        if (out.cost() <= 4) return true;
                    }
                }
            }
        }
        return false;
    }

    bool synth(uint64_t target, int beam_width, int max_cost, Expr &out, bool allow_r2_mitm = false) const {
        if (max_cost <= 0) return false;
        if (ri.find_0op(target, out)) return true;
        if (max_cost <= 1) return false;
        if (ri.find_1op(target, out)) return true;
        if (max_cost <= 2) return false;
        if (ri.find_2op(target, out)) return true;

        int best_cost = max_cost;
        Expr best_q_expr;
        uint8_t best_len = 0;
        struct RevStep {
            char op;  // '*', '+', '-', 'Q', '/'
            int32_t m_idx;
            int32_t d_idx;
            uint8_t flags;  // bit0: m from reach1, bit1: d from reach1
        };
        std::array<RevStep, 14> best_steps{};
        bool found_sol = false;

        if (target <= ri.small_tbl.cap && ri.small_tbl.cost[target] < best_cost) {
            Expr st_ex;
            if (ri.emit_small_tbl(target, st_ex) && st_ex.cost() < best_cost) {
                if (st_ex.cost() <= 3) {
                    out = std::move(st_ex);
                    return true;
                }
                best_cost = st_ex.cost();
                best_q_expr = std::move(st_ex);
                best_len = 0;
                found_sol = true;
            }
        }
        if (max_cost <= 3) return false;
        if (allow_r2_mitm && has_reach2 && target <= (1ULL << 26) && find_3op_r2(target, out)) return true;

        struct BeamState {
            uint64_t x;
            uint8_t cost;
            uint8_t len;
            std::array<RevStep, 14> steps;
        };

        std::vector<BeamState> beam;
        BeamState init{};
        init.x = target;
        init.cost = 0;
        init.len = 0;
        beam.push_back(init);

        int A = static_cast<int>(ri.avail.size());

        // Pre-index the largest reach1 values as candidate Horner multipliers.
        std::vector<uint32_t> r1_mult_idx;
        if (allow_r2_mitm && !ri.reach1_vals.empty()) {
            size_t R1 = ri.reach1_vals.size();
            r1_mult_idx.reserve(std::min<size_t>(R1, 240));
            for (size_t i = R1; i-- > 0;) {
                uint64_t m = ri.reach1_vals[i];
                int mb = 64 - __builtin_clzll(m);
                if (m >= 256 && mb >= 9 && mb <= 22) {
                    r1_mult_idx.push_back(static_cast<uint32_t>(i));
                    if (r1_mult_idx.size() >= 220) break;
                }
            }
        }

        auto r1_index_of = [&](uint64_t val) -> int {
            auto it = std::lower_bound(ri.reach1_vals.begin(), ri.reach1_vals.end(), val);
            if (it == ri.reach1_vals.end() || *it != val) return -1;
            return static_cast<int>(it - ri.reach1_vals.begin());
        };

        for (int step_round = 0; step_round < 14; ++step_round) {
            std::vector<BeamState> next_beam;
            next_beam.reserve(beam.size() * 32);

            int r3_checks = 0;
            for (const auto &st : beam) {
                if (static_cast<int>(st.cost) >= best_cost) continue;

                Expr eq;
                if (ri.find_0op(st.x, eq)) {
                    if (static_cast<int>(st.cost) < best_cost) {
                        best_cost = st.cost;
                        best_q_expr = std::move(eq);
                        best_len = st.len;
                        best_steps = st.steps;
                        found_sol = true;
                    }
                    continue;
                }
                if (static_cast<int>(st.cost) + 1 < best_cost && ri.find_1op(st.x, eq)) {
                    best_cost = st.cost + 1;
                    best_q_expr = std::move(eq);
                    best_len = st.len;
                    best_steps = st.steps;
                    found_sol = true;
                }
                if (static_cast<int>(st.cost) + 2 < best_cost && ri.find_2op(st.x, eq)) {
                    best_cost = st.cost + 2;
                    best_q_expr = std::move(eq);
                    best_len = st.len;
                    best_steps = st.steps;
                    found_sol = true;
                }
                if (st.x <= ri.small_tbl.cap &&
                    static_cast<int>(st.cost) + static_cast<int>(ri.small_tbl.cost[st.x]) < best_cost) {
                    if (ri.emit_small_tbl(st.x, eq) && static_cast<int>(st.cost) + eq.cost() < best_cost) {
                        best_cost = static_cast<int>(st.cost) + eq.cost();
                        best_q_expr = std::move(eq);
                        best_len = st.len;
                        best_steps = st.steps;
                        found_sol = true;
                    }
                }
                if (allow_r2_mitm && has_reach2 && r3_checks < 20 && static_cast<int>(st.cost) + 3 < best_cost &&
                    st.x <= (1ULL << 26)) {
                    ++r3_checks;
                    if (find_3op_r2(st.x, eq)) {
                        int ctot = static_cast<int>(st.cost) + eq.cost();
                        if (ctot < best_cost) {
                            best_cost = ctot;
                            best_q_expr = std::move(eq);
                            best_len = st.len;
                            best_steps = st.steps;
                            found_sol = true;
                        }
                    }
                }

                if (static_cast<int>(st.cost) + 2 >= best_cost || st.len >= 14) continue;

                // Square root transition
                if (st.x > 1) {
                    uint64_t sq = isqrt_u64(st.x);
                    if (sq > 1 && static_cast<__uint128_t>(sq) * sq == st.x) {
                        BeamState ns = st;
                        ns.x = sq;
                        ns.cost = st.cost + 1;
                        ns.steps[ns.len++] = {'Q', -1, -1, 0};
                        next_beam.push_back(ns);
                    }
                }

                auto push_basis_mul = [&](int idx, uint64_t m) {
                    uint64_t rem = st.x % m;
                    if (rem == 0) {
                        BeamState ns = st;
                        ns.x = st.x / m;
                        ns.cost = st.cost + 1;
                        ns.steps[ns.len++] = {'*', idx, -1, 0};
                        next_beam.push_back(ns);
                    }
                    if (static_cast<int>(st.cost) + 2 >= best_cost) return;

                    const auto &rp = rev_pos[idx];
                    auto it_p = std::lower_bound(rp.begin(), rp.end(), std::make_pair(rem, uint16_t(0)));
                    for (; it_p != rp.end() && it_p->first == rem; ++it_p) {
                        uint16_t d_idx = it_p->second;
                        uint64_t d = ri.avail[d_idx].first;
                        if (st.x > d) {
                            uint64_t q = (st.x - d) / m;
                            if (q >= 1) {
                                BeamState ns = st;
                                ns.x = q;
                                ns.cost = st.cost + 2;
                                ns.steps[ns.len++] = {'+', idx, static_cast<int32_t>(d_idx), 0};
                                next_beam.push_back(ns);
                            }
                        }
                    }

                    const auto &rn = rev_neg[idx];
                    auto it_n = std::lower_bound(rn.begin(), rn.end(), std::make_pair(rem, uint16_t(0)));
                    for (; it_n != rn.end() && it_n->first == rem; ++it_n) {
                        uint16_t d_idx = it_n->second;
                        uint64_t d = ri.avail[d_idx].first;
                        if (st.x <= vlim - d) {
                            uint64_t q = (st.x + d) / m;
                            if (q >= 1) {
                                BeamState ns = st;
                                ns.x = q;
                                ns.cost = st.cost + 2;
                                ns.steps[ns.len++] = {'-', idx, static_cast<int32_t>(d_idx), 0};
                                next_beam.push_back(ns);
                            }
                        }
                    }

                    // Phase 5: remainder in reach1 (1 extra op) — ~11.5 bits of rem entropy.
                    if (allow_r2_mitm && rem != 0 && static_cast<int>(st.cost) + 3 < best_cost) {
                        int d_r1 = r1_index_of(rem);
                        if (d_r1 >= 0 && st.x > rem) {
                            uint64_t q = (st.x - rem) / m;
                            if (q >= 1) {
                                BeamState ns = st;
                                ns.x = q;
                                ns.cost = st.cost + 3;
                                ns.steps[ns.len++] = {'+', idx, d_r1, 0x2};
                                next_beam.push_back(ns);
                            }
                        }
                        uint64_t inv = m - rem;
                        d_r1 = r1_index_of(inv);
                        if (d_r1 >= 0 && st.x <= vlim - inv) {
                            uint64_t q = (st.x + inv) / m;
                            if (q >= 1) {
                                BeamState ns = st;
                                ns.x = q;
                                ns.cost = st.cost + 3;
                                ns.steps[ns.len++] = {'-', idx, d_r1, 0x2};
                                next_beam.push_back(ns);
                            }
                        }
                    }
                };

                for (int idx = 0; idx < A; ++idx) {
                    uint64_t m = ri.avail[idx].first;
                    if (m < 2 || m > st.x) continue;
                    push_basis_mul(idx, m);
                }

                // Phase 5: reach1 values as multipliers (strip ~10–20 bits / 2–3 ops).
                if (allow_r2_mitm && !r1_mult_idx.empty() && static_cast<int>(st.cost) + 2 < best_cost) {
                    int tried = 0;
                    for (uint32_t ri_i : r1_mult_idx) {
                        if (++tried > 80) break;
                        uint64_t m = ri.reach1_vals[ri_i];
                        if (m < 2 || m > st.x) continue;
                        uint64_t rem = st.x % m;
                        if (rem == 0) {
                            BeamState ns = st;
                            ns.x = st.x / m;
                            ns.cost = st.cost + 2;  // build m (1) + multiply (1)
                            ns.steps[ns.len++] = {'*', static_cast<int32_t>(ri_i), -1, 0x1};
                            next_beam.push_back(ns);
                            continue;
                        }
                        // rem must be a basis digit for this higher-cost path
                        if (static_cast<int>(st.cost) + 3 >= best_cost) continue;
                        if (const int *pd = ri.val_to_avail_idx.find_ptr(rem)) {
                            if (st.x > rem) {
                                uint64_t q = (st.x - rem) / m;
                                if (q >= 1) {
                                    BeamState ns = st;
                                    ns.x = q;
                                    ns.cost = st.cost + 3;
                                    ns.steps[ns.len++] = {
                                        '+', static_cast<int32_t>(ri_i), static_cast<int32_t>(*pd), 0x1
                                    };
                                    next_beam.push_back(ns);
                                }
                            }
                        }
                        uint64_t inv = m - rem;
                        if (const int *pd = ri.val_to_avail_idx.find_ptr(inv)) {
                            if (st.x <= vlim - inv) {
                                uint64_t q = (st.x + inv) / m;
                                if (q >= 1) {
                                    BeamState ns = st;
                                    ns.x = q;
                                    ns.cost = st.cost + 3;
                                    ns.steps[ns.len++] = {
                                        '-', static_cast<int32_t>(ri_i), static_cast<int32_t>(*pd), 0x1
                                    };
                                    next_beam.push_back(ns);
                                }
                            }
                        }
                    }
                }
            }

            if (next_beam.empty()) break;

            // Deduplicate by x keeping minimum cost
            std::sort(next_beam.begin(), next_beam.end(), [](const BeamState &a, const BeamState &b) {
                if (a.x != b.x) return a.x < b.x;
                return a.cost < b.cost;
            });
            size_t write_idx = 0;
            for (size_t i = 0; i < next_beam.size(); ++i) {
                if (i == 0 || next_beam[i].x != next_beam[write_idx - 1].x) {
                    next_beam[write_idx++] = next_beam[i];
                }
            }
            next_beam.resize(write_idx);

            auto rank_key = [](const BeamState &s) {
                int bits = 64 - __builtin_clzll(s.x);
                return static_cast<double>(bits) + 6.0 * static_cast<double>(s.cost);
            };
            auto rank_cmp = [&](const BeamState &a, const BeamState &b) {
                double ra = rank_key(a), rb = rank_key(b);
                if (ra != rb) return ra < rb;
                return a.x < b.x;
            };
            if (static_cast<int>(next_beam.size()) > beam_width) {
                std::nth_element(
                    next_beam.begin(),
                    next_beam.begin() + beam_width,
                    next_beam.end(),
                    rank_cmp
                );
                next_beam.resize(beam_width);
            }
            std::sort(next_beam.begin(), next_beam.end(), rank_cmp);
            beam.swap(next_beam);
        }

        if (!found_sol) return false;

        Expr cur = std::move(best_q_expr);
        uint64_t cur_val = (cur.root < 0) ? ri.avail[-(cur.root + 1)].first : cur.ops[cur.root].val;

        auto emit_m = [&](const RevStep &st, Expr &em, uint64_t &m) -> bool {
            if (st.flags & 0x1) {
                if (st.m_idx < 0 || static_cast<size_t>(st.m_idx) >= ri.reach1_vals.size()) return false;
                m = ri.reach1_vals[st.m_idx];
                return ri.find_1op(m, em);
            }
            if (st.m_idx < 0 || st.m_idx >= static_cast<int>(ri.avail.size())) return false;
            m = ri.avail[st.m_idx].first;
            em.root = ri.avail_ref(st.m_idx);
            return true;
        };
        auto emit_d = [&](const RevStep &st, Expr &ed, uint64_t &d) -> bool {
            if (st.flags & 0x2) {
                if (st.d_idx < 0 || static_cast<size_t>(st.d_idx) >= ri.reach1_vals.size()) return false;
                d = ri.reach1_vals[st.d_idx];
                return ri.find_1op(d, ed);
            }
            if (st.d_idx < 0 || st.d_idx >= static_cast<int>(ri.avail.size())) return false;
            d = ri.avail[st.d_idx].first;
            ed.root = ri.avail_ref(st.d_idx);
            return true;
        };

        for (int k = static_cast<int>(best_len) - 1; k >= 0; --k) {
            const auto &st = best_steps[k];
            if (st.op == 'Q') {
                __uint128_t sq = static_cast<__uint128_t>(cur_val) * cur_val;
                if (sq > vlim) return false;
                cur_val = static_cast<uint64_t>(sq);
                cur = combine_exprs_op(cur, cur, '*', cur_val, ri);
            } else if (st.op == '*') {
                Expr em;
                uint64_t m = 0;
                if (!emit_m(st, em, m)) return false;
                __uint128_t pr = static_cast<__uint128_t>(cur_val) * m;
                if (pr > vlim) return false;
                cur_val = static_cast<uint64_t>(pr);
                cur = combine_exprs_op(cur, em, '*', cur_val, ri);
            } else if (st.op == '/') {
                uint64_t c = ri.avail[st.m_idx].first;
                if (c == 0 || (cur_val % c) != 0) return false;
                Expr ec;
                ec.root = ri.avail_ref(st.m_idx);
                cur_val /= c;
                cur = combine_exprs_op(cur, ec, '/', cur_val, ri);
            } else if (st.op == '+') {
                Expr em, ed;
                uint64_t m = 0, d = 0;
                if (!emit_m(st, em, m) || !emit_d(st, ed, d)) return false;
                __uint128_t pr = static_cast<__uint128_t>(cur_val) * m;
                if (pr > vlim || pr + d > vlim) return false;
                cur_val = static_cast<uint64_t>(pr);
                cur = combine_exprs_op(cur, em, '*', cur_val, ri);
                cur_val += d;
                cur = combine_exprs_op(cur, ed, '+', cur_val, ri);
            } else if (st.op == '-') {
                Expr em, ed;
                uint64_t m = 0, d = 0;
                if (!emit_m(st, em, m) || !emit_d(st, ed, d)) return false;
                __uint128_t pr = static_cast<__uint128_t>(cur_val) * m;
                if (pr > vlim || pr <= d) return false;
                cur_val = static_cast<uint64_t>(pr);
                cur = combine_exprs_op(cur, em, '*', cur_val, ri);
                cur_val -= d;
                cur = combine_exprs_op(cur, ed, '-', cur_val, ri);
            }
        }
        if (cur_val != target || cur.cost() >= max_cost) return false;
        out = std::move(cur);
        return true;
    }

    const Expr *synth_cached(uint64_t target, int beam_width, int max_cost, bool allow_r2_mitm = false) {
        auto it = synth_cache.find(target);
        if (it != synth_cache.end()) {
            if (it->second.cost() < max_cost) return &it->second;
            return nullptr;
        }
        Expr ex;
        if (!synth(target, beam_width, max_cost, ex, allow_r2_mitm)) return nullptr;
        auto [ins_it, _] = synth_cache.emplace(target, std::move(ex));
        return &ins_it->second;
    }
};

// Multi-tier coprime basis builder (1..10, medium 54..350, mid-large 1200..45k, large 60k..4M)
inline std::vector<std::pair<uint64_t, int>> build_multitier_basis(
    Dag &dag,
    const std::vector<uint64_t> &starts,
    const std::vector<uint64_t> &targets,
    uint64_t vlim,
    int target_size
) {
    dag.n_starts = static_cast<int>(starts.size());
    dag.nodes.clear();
    for (uint64_t s : starts) dag.nodes.push_back({s, 'I', -1, -1});

    std::vector<uint64_t> small_init;
    for (uint64_t v = 1; v <= 10; ++v) {
        if (v <= vlim) small_init.push_back(v);
    }
    build_basis_into_dag(dag, small_init, vlim);

    std::unordered_set<uint64_t> have;
    std::vector<std::pair<uint64_t, int>> basis_avail;
    for (int i = 0; i < static_cast<int>(dag.nodes.size()); ++i) {
        uint64_t v = dag.nodes[i].val;
        if (have.insert(v).second) basis_avail.emplace_back(v, i);
    }

    auto add_node = [&](uint64_t val, char op, int l, int r) -> bool {
        if (static_cast<int>(basis_avail.size()) >= target_size) return false;
        if (val < 1 || val > vlim || have.count(val)) return false;
        int nid = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back({val, op, l, r});
        have.insert(val);
        basis_avail.emplace_back(val, nid);
        return true;
    };

    auto find_nid = [&](uint64_t v) -> int {
        for (const auto &p : basis_avail) {
            if (p.first == v) return p.second;
        }
        return -1;
    };

    // Tier 1: Medium building blocks (6-9 bits, 1 op each from 1..10)
    static constexpr std::pair<uint64_t, uint64_t> med_pairs[] = {
        {6, 9}, {7, 8}, {7, 9}, {8, 8}, {7, 10}, {8, 9}, {9, 10}, {10, 10}, {8, 10}
    };
    for (auto [a, b] : med_pairs) {
        int ia = find_nid(a), ib = find_nid(b);
        if (ia >= 0 && ib >= 0) add_node(a * b, '*', ia, ib);
    }

    // Helper: pick greedy coprime candidate from 1-op expansions in [lo, hi]
    // with bonus for matching target quotients (t +- d) % x == 0
    std::vector<uint64_t> small_offs{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    auto add_tier = [&](uint64_t lo, uint64_t hi, int goal_sz, bool score_target_hits) {
        uint64_t eff_hi = std::min(hi, vlim);
        while (static_cast<int>(basis_avail.size()) < std::min(target_size, goal_sz)) {
            struct CandM {
                uint64_t val;
                char op;
                int l, r;
            };
            std::vector<CandM> cands;
            std::unordered_set<uint64_t> seen_cand;
            int B = static_cast<int>(basis_avail.size());
            for (int i = 0; i < B; ++i) {
                uint64_t a = basis_avail[i].first;
                int ia = basis_avail[i].second;
                for (int j = i; j < B; ++j) {
                    uint64_t b = basis_avail[j].first;
                    int ib = basis_avail[j].second;
                    uint64_t out = 0;
                    auto try_c = [&](char op, int l, int r, uint64_t la, uint64_t lb) {
                        if (eval_op(op, la, lb, vlim, out) && out >= lo && out <= eff_hi &&
                            !have.count(out) && seen_cand.insert(out).second) {
                            cands.push_back({out, op, l, r});
                        }
                    };
                    try_c('*', ia, ib, a, b);
                    try_c('+', ia, ib, a, b);
                    if (a > b) try_c('-', ia, ib, a, b);
                    else if (b > a) try_c('-', ib, ia, b, a);
                }
            }
            if (cands.empty()) break;

            std::vector<uint64_t> peer_R;
            for (const auto &p : basis_avail) {
                if (p.first >= 400) peer_R.push_back(p.first);
            }

            size_t stride = std::max<size_t>(1, cands.size() / 420);
            int best_idx = 0;
            std::tuple<int, int, uint64_t, uint64_t> best_sc{-1, -1, 0, 0};
            for (size_t idx = 0; idx < cands.size(); idx += stride) {
                uint64_t x = cands[idx].val;
                int t_hits = 0;
                if (score_target_hits && x >= 1000 && targets.size() <= 40) {
                    for (uint64_t tv : targets) {
                        uint64_t rem = tv % x;
                        if (rem <= 10 || x - rem <= 10) {
                            ++t_hits;
                        }
                    }
                }
                int cop = 0;
                uint64_t min_d = std::numeric_limits<uint64_t>::max();
                for (uint64_t u : peer_R) {
                    if (std::gcd(u, x) == 1) ++cop;
                    uint64_t d = (x > u) ? (x - u) : (u - x);
                    if (d < min_d) min_d = d;
                }
                std::tuple<int, int, uint64_t, uint64_t> sc{t_hits, cop, min_d, x};
                if (sc > best_sc) {
                    best_sc = sc;
                    best_idx = static_cast<int>(idx);
                }
            }
            const auto &win = cands[best_idx];
            add_node(win.val, win.op, win.l, win.r);
        }
    };

    // Tier 2: ~14 mid-large coprime multipliers [1400..42000]
    int t2_goal = std::min(target_size, static_cast<int>(basis_avail.size()) + 14);
    add_tier(1400ULL, 42000ULL, t2_goal, true);

    // Tier 3: remaining slots with large 15.5..19 bit coprime multipliers [45000..450000]
    add_tier(45000ULL, 450000ULL, target_size, true);

    // Fill any leftover slots if Tier 3 ran dry
    if (static_cast<int>(basis_avail.size()) < target_size) {
        add_tier(400ULL, 1000000ULL, target_size, false);
    }

    // Keep 20–28 bit products only when they are exact Horner multipliers
    // for at least one puzzle target (remainder is an existing digit).
    {
        std::vector<uint64_t> digits;
        digits.reserve(basis_avail.size());
        for (const auto &p : basis_avail) {
            if (p.first <= 4096) digits.push_back(p.first);
        }
        struct HitP {
            uint64_t val;
            int l, r, hits, bits;
        };
        std::vector<HitP> hits;
        int B = static_cast<int>(basis_avail.size());
        for (int i = 0; i < B; ++i) {
            uint64_t a = basis_avail[i].first;
            if (a < 16) continue;
            for (int j = i; j < B; ++j) {
                uint64_t b = basis_avail[j].first;
                if (b < 16) continue;
                __uint128_t prod = static_cast<__uint128_t>(a) * b;
                if (prod < (1ULL << 18) || prod > (1ULL << 28) || prod > vlim) continue;
                uint64_t m = static_cast<uint64_t>(prod);
                if (have.count(m)) continue;
                int h = 0;
                for (uint64_t tv : targets) {
                    if (tv <= m) continue;
                    uint64_t rem = tv % m;
                    for (uint64_t d : digits) {
                        if (rem == d || (rem != 0 && rem + d == m)) {
                            ++h;
                            break;
                        }
                    }
                }
                if (h > 0) {
                    hits.push_back({m, basis_avail[i].second, basis_avail[j].second, h,
                                    64 - __builtin_clzll(m)});
                }
            }
        }
        std::sort(hits.begin(), hits.end(), [](const HitP &a, const HitP &b) {
            if (a.hits != b.hits) return a.hits > b.hits;
            return a.bits > b.bits;
        });
        int added = 0;
        int cap = std::min(target_size + 6, 46);
        for (const auto &h : hits) {
            if (added >= 8 || static_cast<int>(basis_avail.size()) >= cap) break;
            if (h.val < 1 || h.val > vlim || have.count(h.val)) continue;
            int nid = static_cast<int>(dag.nodes.size());
            dag.nodes.push_back({h.val, '*', h.l, h.r});
            have.insert(h.val);
            basis_avail.emplace_back(h.val, nid);
            ++added;
        }
    }
    return basis_avail;
}

inline Dag rebuild_dag_replacing_leaf(
    const Dag &dag,
    int victim_nid,
    uint64_t new_val,
    char op,
    int l_nid,
    int r_nid,
    std::vector<std::pair<uint64_t, int>> &out_avail
) {
    Dag nd;
    nd.n_starts = dag.n_starts;
    int N = static_cast<int>(dag.nodes.size());
    std::vector<int> remap(N, -1);
    nd.nodes.reserve(N);

    for (int i = 0; i < N; ++i) {
        if (i == victim_nid) continue;
        int nid = static_cast<int>(nd.nodes.size());
        remap[i] = nid;
        DagNode node = dag.nodes[i];
        if (i >= dag.n_starts) {
            node.l = remap[node.l];
            node.r = remap[node.r];
        }
        nd.nodes.push_back(node);
    }
    nd.nodes.push_back({new_val, op, remap[l_nid], remap[r_nid]});

    out_avail.clear();
    std::unordered_set<uint64_t> seen;
    for (int i = 0; i < static_cast<int>(nd.nodes.size()); ++i) {
        if (seen.insert(nd.nodes[i].val).second) {
            out_avail.emplace_back(nd.nodes[i].val, i);
        }
    }
    return nd;
}

inline bool solve_rev_horner(
    const std::vector<uint64_t> &starts,
    const std::vector<uint64_t> &targets,
    uint64_t vlim,
    int n_reg,
    int target_size,
    uint64_t lo_mult,
    uint64_t hi_mult,
    int beam_width,
    std::vector<Inst> &out_prog
) {
    Dag dag;
    auto basis_avail = build_coprime_basis(dag, starts, vlim, target_size, lo_mult, hi_mult);
    RevHornerIndex rh;
    rh.build(basis_avail, vlim, /*build_small_tbl=*/false, /*build_r2=*/true);

    std::unordered_set<uint64_t> built;
    for (const auto &p : basis_avail) built.insert(p.first);

    std::vector<uint64_t> sorted_t = targets;
    std::sort(sorted_t.begin(), sorted_t.end());
    sorted_t.erase(std::unique(sorted_t.begin(), sorted_t.end()), sorted_t.end());

    SynthEngine fb{rh.ri, vlim};
    for (uint64_t t : sorted_t) {
        if (built.count(t)) continue;
        Expr ex;
        if (!rh.synth(t, beam_width, 40, ex, /*allow_r2_mitm=*/true)) {
            if (!fb.binary_fallback(t, ex)) return false;
        }
        append_expr_to_dag(dag, rh.ri.avail, ex);
        built.insert(t);
    }

    dag.cse_and_dce(targets);
    return dag.compile_to_program(starts, targets, vlim, n_reg, out_prog);
}

// Per-puzzle Greedy Basis Swap / SA Optimizer around Multi-Tier + Coprime Bases
inline bool solve_basis_sa(
    const std::vector<uint64_t> &starts,
    const std::vector<uint64_t> &targets,
    uint64_t vlim,
    int n_reg,
    std::vector<Inst> &out_prog,
    std::chrono::steady_clock::time_point sa_deadline,
    std::chrono::steady_clock::time_point lns_deadline,
    Dag *out_best_basis_dag = nullptr
) {
    std::vector<uint64_t> sorted_t = targets;
    std::sort(sorted_t.begin(), sorted_t.end());
    sorted_t.erase(std::unique(sorted_t.begin(), sorted_t.end()), sorted_t.end());

    auto eval_basis = [&](const Dag &bdag, const std::vector<std::pair<uint64_t, int>> &b_avail,
                          int bw, int cutoff,
                          std::vector<int> &out_usage, std::vector<std::pair<uint64_t, int>> &out_hot_r1) -> int {
        RevHornerIndex rh;
        rh.build(b_avail, vlim, /*build_small_tbl=*/false, /*build_r2=*/false);
        out_usage.assign(bdag.nodes.size(), 0);
        std::unordered_map<uint64_t, int> hot_r1;

        int total = static_cast<int>(bdag.nodes.size()) - bdag.n_starts;
        std::unordered_set<uint64_t> bset;
        bset.reserve(b_avail.size() * 2 + 8);
        for (const auto &p : b_avail) bset.insert(p.first);

        SynthEngine fb{rh.ri, vlim};
        for (size_t idx = 0; idx < sorted_t.size(); ++idx) {
            uint64_t t = sorted_t[idx];
            if (bset.count(t)) continue;
            Expr ex;
            if (!rh.synth(t, bw, 38, ex, /*allow_3op_term=*/false)) {
                if (!fb.binary_fallback(t, ex)) return 1'000'000;
            }
            total += ex.cost();
            int rem_t = static_cast<int>(sorted_t.size() - 1 - idx);
            if (total + rem_t >= cutoff) return total + rem_t;

            for (const auto &nd : ex.ops) {
                if (nd.l < 0) {
                    int nid = rh.ri.avail[-(nd.l + 1)].second;
                    if (nid < static_cast<int>(out_usage.size())) ++out_usage[nid];
                }
                if (nd.r < 0) {
                    int nid = rh.ri.avail[-(nd.r + 1)].second;
                    if (nid < static_cast<int>(out_usage.size())) ++out_usage[nid];
                }
                if (nd.val > 100 && !bset.count(nd.val) && rh.ri.reach1.count(nd.val)) {
                    hot_r1[nd.val] += 1;
                }
            }
            if (ex.root < 0) {
                int nid = rh.ri.avail[-(ex.root + 1)].second;
                if (nid < static_cast<int>(out_usage.size())) ++out_usage[nid];
            }
        }
        out_hot_r1.assign(hot_r1.begin(), hot_r1.end());
        std::sort(out_hot_r1.begin(), out_hot_r1.end(), [](const auto &a, const auto &b) {
            return a.second > b.second;
        });
        return total;
    };

    Dag best_dag;
    std::vector<std::pair<uint64_t, int>> best_avail;
    int best_score = 1'000'000;
    std::vector<int> best_usage;
    std::vector<std::pair<uint64_t, int>> best_hot_r1;

    int cap_reg = std::min(45, std::max(16, n_reg - 3));
    {
        Dag d1;
        auto a1 = build_multitier_basis(d1, starts, sorted_t, vlim, std::min(44, cap_reg));
        std::vector<int> u1;
        std::vector<std::pair<uint64_t, int>> h1;
        int sc1 = eval_basis(d1, a1, 24, best_score, u1, h1);
        if (sc1 < best_score) {
            best_score = sc1;
            best_dag = std::move(d1);
            best_avail = std::move(a1);
            best_usage = std::move(u1);
            best_hot_r1 = std::move(h1);
        }
    }
    {
        Dag d2;
        auto a2 = build_coprime_basis(d2, starts, vlim, cap_reg, 1500, 38000);
        std::vector<int> u2;
        std::vector<std::pair<uint64_t, int>> h2;
        int sc2 = eval_basis(d2, a2, 24, best_score, u2, h2);
        if (sc2 < best_score) {
            best_score = sc2;
            best_dag = std::move(d2);
            best_avail = std::move(a2);
            best_usage = std::move(u2);
            best_hot_r1 = std::move(h2);
        }
    }
    {
        Dag d3;
        auto a3 = build_coprime_basis(d3, starts, vlim, std::min(44, cap_reg), 2500, 95000);
        std::vector<int> u3;
        std::vector<std::pair<uint64_t, int>> h3;
        int sc3 = eval_basis(d3, a3, 24, best_score, u3, h3);
        if (sc3 < best_score) {
            best_score = sc3;
            best_dag = std::move(d3);
            best_avail = std::move(a3);
            best_usage = std::move(u3);
            best_hot_r1 = std::move(h3);
        }
    }

    if (best_dag.nodes.empty()) return false;

    // Greedy 1-register leaf swap rounds
    uint64_t rng = 0x517cc1b727220a95ULL ^ vlim;
    auto next_rng = [&]() -> uint64_t {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };

    std::unordered_set<uint64_t> tried_victims;
    for (int round = 0; round < 32; ++round) {
        if (std::chrono::steady_clock::now() > sa_deadline) break;

        int N = static_cast<int>(best_dag.nodes.size());
        std::vector<int> basis_out_deg(N, 0);
        for (int i = best_dag.n_starts; i < N; ++i) {
            ++basis_out_deg[best_dag.nodes[i].l];
            ++basis_out_deg[best_dag.nodes[i].r];
        }

        // Collect removable leaf basis nodes (val > 10, no basis consumers)
        std::vector<std::pair<int, int>> leaves;  // (usage, nid)
        for (int i = best_dag.n_starts; i < N; ++i) {
            if (basis_out_deg[i] == 0 && best_dag.nodes[i].val > 10) {
                leaves.emplace_back(best_usage[i], i);
            }
        }
        if (leaves.empty()) break;
        std::sort(leaves.begin(), leaves.end());

        int victim = -1;
        for (const auto &[_, nid] : leaves) {
            if (!tried_victims.count(best_dag.nodes[nid].val)) {
                victim = nid;
                break;
            }
        }
        if (victim < 0) {
            tried_victims.clear();
            victim = leaves[next_rng() % std::min<size_t>(leaves.size(), 4)].second;
        }
        tried_victims.insert(best_dag.nodes[victim].val);

        // Build candidate 1-op replacements from best_dag \ {victim}
        std::unordered_set<uint64_t> cur_have;
        std::vector<int> active_nids;
        for (int i = 0; i < N; ++i) {
            if (i == victim) continue;
            cur_have.insert(best_dag.nodes[i].val);
            active_nids.push_back(i);
        }

        struct CandRep {
            uint64_t val;
            char op;
            int l, r;
            int priority;
        };
        std::vector<CandRep> all_1op;
        std::unordered_set<uint64_t> seen_1op;
        std::unordered_map<uint64_t, int> hot_map;
        for (size_t hi = 0; hi < best_hot_r1.size() && hi < 12; ++hi) {
            hot_map[best_hot_r1[hi].first] = best_hot_r1[hi].second;
        }

        int A = static_cast<int>(active_nids.size());
        for (int ii = 0; ii < A; ++ii) {
            int ia = active_nids[ii];
            uint64_t a = best_dag.nodes[ia].val;
            for (int jj = ii; jj < A; ++jj) {
                int ib = active_nids[jj];
                uint64_t b = best_dag.nodes[ib].val;
                auto add_cand = [&](uint64_t val, char op, int l, int r) {
                    if (val < 500 || val > std::min<uint64_t>(vlim, 1ULL << 28) || cur_have.count(val)) return;
                    if (!seen_1op.insert(val).second) return;
                    int pr = 0;
                    auto it_h = hot_map.find(val);
                    if (it_h != hot_map.end()) pr += 500 + it_h->second * 50;
                    all_1op.push_back({val, op, l, r, pr});
                };
                uint64_t out = 0;
                if (eval_op('*', a, b, vlim, out)) add_cand(out, '*', ia, ib);
                if (eval_op('+', a, b, vlim, out)) add_cand(out, '+', ia, ib);
                if (a > b && eval_op('-', a, b, vlim, out)) add_cand(out, '-', ia, ib);
                else if (b > a && eval_op('-', b, a, vlim, out)) add_cand(out, '-', ib, ia);
            }
        }
        if (all_1op.empty()) continue;

        std::sort(all_1op.begin(), all_1op.end(), [](const CandRep &x, const CandRep &y) {
            return x.priority > y.priority;
        });

        std::vector<CandRep> test_list;
        // Take top 2 hot_r1 candidates
        for (size_t i = 0; i < all_1op.size() && test_list.size() < 2; ++i) {
            if (all_1op[i].priority > 0) test_list.push_back(all_1op[i]);
        }
        // Sample up to 320 candidates to find top quasi-divisors & coprime values in both tiers
        size_t stride = std::max<size_t>(1, all_1op.size() / 320);
        int best_qd_idx = -1, best_qd_sc = 0;
        int best_cop_mid_idx = -1, best_cop_hi_idx = -1;
        std::pair<int, uint64_t> best_cop_mid_sc{-1, 0}, best_cop_hi_sc{-1, 0};

        for (size_t idx = 0; idx < all_1op.size(); idx += stride) {
            uint64_t x = all_1op[idx].val;
            if (x == best_dag.nodes[victim].val) continue;
            int hits = 0;
            for (uint64_t tv : sorted_t) {
                uint64_t rem = tv % x;
                if (rem <= 10 || x - rem <= 10) ++hits;
            }
            if (hits > best_qd_sc) {
                best_qd_sc = hits;
                best_qd_idx = static_cast<int>(idx);
            }
            int cop = 0;
            for (int ia : active_nids) {
                uint64_t u = best_dag.nodes[ia].val;
                if (u >= 400 && std::gcd(u, x) == 1) ++cop;
            }
            std::pair<int, uint64_t> sc{cop, x};
            if (x >= 1500 && x <= 45000ULL && sc > best_cop_mid_sc) {
                best_cop_mid_sc = sc;
                best_cop_mid_idx = static_cast<int>(idx);
            }
            if (x > 45000ULL && x <= 450000ULL && sc > best_cop_hi_sc) {
                best_cop_hi_sc = sc;
                best_cop_hi_idx = static_cast<int>(idx);
            }
        }
        if (best_qd_idx >= 0) test_list.push_back(all_1op[best_qd_idx]);
        if (best_cop_mid_idx >= 0) test_list.push_back(all_1op[best_cop_mid_idx]);
        if (best_cop_hi_idx >= 0) test_list.push_back(all_1op[best_cop_hi_idx]);
        if (!all_1op.empty() && test_list.size() < 5) {
            test_list.push_back(all_1op[next_rng() % all_1op.size()]);
        }
        if (test_list.size() > 5) test_list.resize(5);

        std::unordered_set<uint64_t> tested_vals;
        for (const auto &cand : test_list) {
            if (std::chrono::steady_clock::now() > sa_deadline) break;
            if (!tested_vals.insert(cand.val).second) continue;

            std::vector<std::pair<uint64_t, int>> new_avail;
            Dag nd = rebuild_dag_replacing_leaf(
                best_dag, victim, cand.val, cand.op, cand.l, cand.r, new_avail
            );
            std::vector<int> nu;
            std::vector<std::pair<uint64_t, int>> nh;
            // Allow neutral moves and mild worsening of the heuristic eval so the
            // search can escape local minima; final acceptance is still whole-program
            // compile length below (verify_program_cpp).
            int sc = eval_basis(nd, new_avail, 22, best_score + 32, nu, nh);
            int delta = sc - best_score;
            bool accept = sc < best_score;
            if (!accept && delta == 0 && (next_rng() & 1ULL)) accept = true;
            if (!accept && delta > 0 && delta <= 12 && (next_rng() % 5ULL) == 0) accept = true;
            if (accept) {
                best_score = sc;
                best_dag = std::move(nd);
                best_avail = std::move(new_avail);
                best_usage = std::move(nu);
                best_hot_r1 = std::move(nh);
                // Continue trying further swaps in later rounds (do not freeze after one win).
                break;
            }
        }
    }

    if (out_best_basis_dag != nullptr) {
        *out_best_basis_dag = best_dag;
    }

    // Final high-width compilation with LNS
    auto compile_with_dag = [&](Dag dag, const std::vector<std::pair<uint64_t, int>> &avail) -> bool {
        RevHornerIndex rh;
        rh.build(avail, vlim, /*build_small_tbl=*/false, /*build_r2=*/true);

        std::unordered_set<uint64_t> built;
        for (const auto &p : avail) built.insert(p.first);
        SynthEngine fb{rh.ri, vlim};
        for (uint64_t t : sorted_t) {
            if (built.count(t)) continue;
            Expr ex;
            if (!rh.synth(t, 140, 42, ex, /*allow_r2_mitm=*/true)) {
                if (!fb.binary_fallback(t, ex)) return false;
            }
            append_expr_to_dag(dag, rh.ri.avail, ex);
            built.insert(t);
        }
        dag.cse_and_dce(targets);
        if (!dag.compile_to_program(starts, targets, vlim, n_reg, out_prog)) return false;
        auto min_lns_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
        optimize_dag_lns(dag, starts, targets, vlim, n_reg, out_prog, std::max(lns_deadline, min_lns_dl));
        return verify_program_cpp(starts, targets, vlim, n_reg, out_prog);
    };

    if (compile_with_dag(best_dag, best_avail)) return true;

    // Fallback with slightly smaller basis if register pressure hit limit
    Dag small_d;
    auto small_a = build_coprime_basis(small_d, starts, vlim, std::min(40, n_reg - 8), 1200, 32000);
    return compile_with_dag(std::move(small_d), small_a);
}