#include "arith.hpp"

#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace santa;

namespace {

// ---------------------------------------------------------------------------
// SSA Value DAG & Register Allocator
// ---------------------------------------------------------------------------

struct DagNode {
    uint64_t val;
    char op;  // 'I' for starting_values, or '+', '-', '*', '/'
    int l;
    int r;
};

struct Dag {
    int n_starts = 0;
    std::vector<DagNode> nodes;

    static Dag from_program(
        const std::vector<uint64_t> &starts,
        const std::vector<uint64_t> &targets,
        uint64_t vlim,
        int n_reg,
        const std::vector<Inst> &prog
    ) {
        Dag d;
        d.n_starts = static_cast<int>(starts.size());
        std::vector<int> reg_node(n_reg, -1);
        std::unordered_map<uint64_t, int> val_to_node;
        val_to_node.reserve(prog.size() + starts.size() + 16);

        for (int i = 0; i < d.n_starts; ++i) {
            int nid = static_cast<int>(d.nodes.size());
            d.nodes.push_back({starts[i], 'I', -1, -1});
            auto [it, inserted] = val_to_node.emplace(starts[i], nid);
            reg_node[i] = it->second;
        }

        for (const auto &inst : prog) {
            int nl = reg_node[inst.i];
            int nr = reg_node[inst.j];
            if (nl < 0 || nr < 0) continue;
            uint64_t res = 0;
            if (!eval_op(inst.op, d.nodes[nl].val, d.nodes[nr].val, vlim, res)) continue;

            auto it = val_to_node.find(res);
            if (it != val_to_node.end()) {
                reg_node[inst.d] = it->second;
            } else {
                int nid = static_cast<int>(d.nodes.size());
                d.nodes.push_back({res, inst.op, nl, nr});
                val_to_node.emplace(res, nid);
                reg_node[inst.d] = nid;
            }
        }

        d.cse_and_dce(targets);
        return d;
    }

    void cse_and_dce(const std::vector<uint64_t> &targets) {
        int N = static_cast<int>(nodes.size());
        std::unordered_map<uint64_t, int> first_val;
        first_val.reserve(N * 2 + 16);
        std::vector<int> canonical(N, -1);

        for (int i = 0; i < N; ++i) {
            if (i < n_starts) {
                canonical[i] = i;
                first_val.emplace(nodes[i].val, i);
            } else {
                int cl = canonical[nodes[i].l];
                int cr = canonical[nodes[i].r];
                nodes[i].l = cl;
                nodes[i].r = cr;
                auto [it, ins] = first_val.emplace(nodes[i].val, i);
                canonical[i] = it->second;
            }
        }
        for (int i = n_starts; i < N; ++i) {
            nodes[i].l = canonical[nodes[i].l];
            nodes[i].r = canonical[nodes[i].r];
        }

        std::unordered_set<uint64_t> tset(targets.begin(), targets.end());
        std::unordered_set<uint64_t> seen_targets;
        std::vector<uint8_t> keep(N, 0);
        for (int i = 0; i < n_starts; ++i) {
            keep[i] = 1;
            if (tset.count(nodes[i].val)) seen_targets.insert(nodes[i].val);
        }

        std::vector<int> stk;
        for (int i = n_starts; i < N; ++i) {
            if (canonical[i] == i && tset.count(nodes[i].val) && !seen_targets.count(nodes[i].val)) {
                seen_targets.insert(nodes[i].val);
                stk.push_back(i);
            }
        }
        while (!stk.empty()) {
            int u = stk.back();
            stk.pop_back();
            if (keep[u]) continue;
            keep[u] = 1;
            if (u >= n_starts) {
                if (!keep[nodes[u].l]) stk.push_back(nodes[u].l);
                if (!keep[nodes[u].r]) stk.push_back(nodes[u].r);
            }
        }

        std::vector<int> remap(N, -1);
        std::vector<DagNode> next_nodes;
        next_nodes.reserve(N);
        for (int i = 0; i < N; ++i) {
            if (!keep[i]) continue;
            int nid = static_cast<int>(next_nodes.size());
            remap[i] = nid;
            DagNode nd = nodes[i];
            if (i >= n_starts) {
                nd.l = remap[nd.l];
                nd.r = remap[nd.r];
            }
            next_nodes.push_back(nd);
        }
        nodes.swap(next_nodes);
    }

    int computed_count() const {
        return static_cast<int>(nodes.size()) - n_starts;
    }

    bool allocate_regs(
        const std::vector<int> &order,
        const std::vector<uint64_t> &starts,
        const std::vector<uint64_t> &targets,
        uint64_t vlim,
        int n_reg,
        std::vector<Inst> &out_prog
    ) const {
        int N = static_cast<int>(nodes.size());
        int M = static_cast<int>(order.size());
        std::vector<int> last_use(N, -1);
        for (int pos = 0; pos < M; ++pos) {
            int u = order[pos];
            last_use[nodes[u].l] = std::max(last_use[nodes[u].l], pos);
            last_use[nodes[u].r] = std::max(last_use[nodes[u].r], pos);
        }

        std::vector<int> reg_of(N, -1);
        std::vector<int> reg_owner(n_reg, -1);
        for (int i = 0; i < n_starts; ++i) {
            if (last_use[i] >= 0) {
                reg_of[i] = i;
                reg_owner[i] = i;
            }
        }

        out_prog.clear();
        out_prog.reserve(M);

        for (int pos = 0; pos < M; ++pos) {
            int u = order[pos];
            int l = nodes[u].l;
            int r = nodes[u].r;
            int ra = reg_of[l];
            int rb = reg_of[r];
            if (ra < 0 || rb < 0) return false;

            int r_dest = -1;
            if (last_use[l] == pos) {
                r_dest = ra;
            } else if (last_use[r] == pos) {
                r_dest = rb;
            } else {
                for (int rg = 0; rg < n_reg; ++rg) {
                    if (reg_owner[rg] == -1) {
                        r_dest = rg;
                        break;
                    }
                }
                if (r_dest < 0) return false;
            }

            if (last_use[l] == pos) reg_owner[ra] = -1;
            if (last_use[r] == pos) reg_owner[rb] = -1;
            if (last_use[u] > pos) {
                reg_owner[r_dest] = u;
                reg_of[u] = r_dest;
            }
            out_prog.push_back({nodes[u].op, ra, rb, r_dest});
        }

        return verify_program_cpp(starts, targets, vlim, n_reg, out_prog);
    }

    bool compile_to_program(
        const std::vector<uint64_t> &starts,
        const std::vector<uint64_t> &targets,
        uint64_t vlim,
        int n_reg,
        std::vector<Inst> &out_prog
    ) const {
        int N = static_cast<int>(nodes.size());
        if (N == n_starts) {
            out_prog.clear();
            return verify_program_cpp(starts, targets, vlim, n_reg, out_prog);
        }

        // Schedule 1: Natural order
        std::vector<int> ord1;
        ord1.reserve(N - n_starts);
        for (int i = n_starts; i < N; ++i) ord1.push_back(i);
        if (allocate_regs(ord1, starts, targets, vlim, n_reg, out_prog)) return true;

        // Precompute consumer counts (distinct instruction uses)
        std::vector<int> rem_uses(N, 0);
        std::unordered_set<uint64_t> tset(targets.begin(), targets.end());
        for (int i = n_starts; i < N; ++i) {
            rem_uses[nodes[i].l] += 1;
            if (nodes[i].r != nodes[i].l) rem_uses[nodes[i].r] += 1;
        }

        // Schedule 2: Greedy min-register-pressure topological order
        {
            std::vector<int> uses = rem_uses;
            std::vector<uint8_t> done(N, 0);
            for (int i = 0; i < n_starts; ++i) done[i] = 1;
            std::vector<int> ready;
            for (int i = n_starts; i < N; ++i) {
                if (done[nodes[i].l] && done[nodes[i].r]) ready.push_back(i);
            }
            std::vector<std::vector<int>> adj(N);
            for (int i = n_starts; i < N; ++i) {
                adj[nodes[i].l].push_back(i);
                if (nodes[i].r != nodes[i].l) adj[nodes[i].r].push_back(i);
            }

            std::vector<int> ord2;
            ord2.reserve(N - n_starts);
            while (!ready.empty()) {
                int best_idx = 0;
                int best_score = std::numeric_limits<int>::min();
                for (int idx = 0; idx < static_cast<int>(ready.size()); ++idx) {
                    int u = ready[idx];
                    int freed = 0;
                    if (uses[nodes[u].l] == 1) ++freed;
                    if (nodes[u].r != nodes[u].l && uses[nodes[u].r] == 1) ++freed;
                    int kept = (rem_uses[u] > 0) ? 1 : 0;
                    int sc = (freed - kept) * 100 - rem_uses[u];
                    if (sc > best_score) {
                        best_score = sc;
                        best_idx = idx;
                    }
                }
                int u = ready[best_idx];
                ready[best_idx] = ready.back();
                ready.pop_back();
                ord2.push_back(u);
                done[u] = 1;

                auto dec_use = [&](int p) {
                    if (p >= 0) --uses[p];
                };
                dec_use(nodes[u].l);
                if (nodes[u].r != nodes[u].l) dec_use(nodes[u].r);

                for (int ch : adj[u]) {
                    if (!done[ch] && done[nodes[ch].l] && done[nodes[ch].r]) {
                        ready.push_back(ch);
                    }
                }
            }
            if (static_cast<int>(ord2.size()) == N - n_starts) {
                if (allocate_regs(ord2, starts, targets, vlim, n_reg, out_prog)) return true;
            }
        }

        // Schedule 3: Sethi-Ullman DFS per node (leaves/smallest targets first)
        {
            std::vector<int> su(N, 0);
            for (int i = n_starts; i < N; ++i) {
                int sl = su[nodes[i].l];
                int sr = su[nodes[i].r];
                if (sl == sr) su[i] = sl + 1;
                else su[i] = std::max(sl, sr);
            }
            std::vector<uint8_t> emitted(N, 0);
            for (int i = 0; i < n_starts; ++i) emitted[i] = 1;
            std::vector<int> ord3;
            ord3.reserve(N - n_starts);

            auto dfs = [&](auto &self, int u) -> void {
                if (emitted[u]) return;
                int l = nodes[u].l;
                int r = nodes[u].r;
                if (su[l] >= su[r]) {
                    self(self, l);
                    self(self, r);
                } else {
                    self(self, r);
                    self(self, l);
                }
                emitted[u] = 1;
                ord3.push_back(u);
            };
            for (int i = n_starts; i < N; ++i) {
                if (rem_uses[i] == 0) dfs(dfs, i);
            }
            for (int i = n_starts; i < N; ++i) dfs(dfs, i);
            if (allocate_regs(ord3, starts, targets, vlim, n_reg, out_prog)) return true;
        }

        return false;
    }
};

// ---------------------------------------------------------------------------
// Local Expression Tree & Fast 1-op / 2-op Reachability Index
// ---------------------------------------------------------------------------

struct ExprNode {
    char op;
    int l;  // < 0 -> avail index -(l+1); >= 0 -> local expr node index
    int r;
    uint64_t val;
};

struct Expr {
    std::vector<ExprNode> ops;
    int root = -1;  // < 0 -> avail index -(root+1); >= 0 -> ops index

    int cost() const { return static_cast<int>(ops.size()); }
};

struct ReachIndex {
    uint64_t vlim = 0;
    uint64_t max_reach2_bound = 0;
    uint64_t max_reach3_bound = 0;
    std::vector<std::pair<uint64_t, int>> avail;  // (val, dag_node_id)
    FlatMap<int> val_to_avail_idx;

    struct R1Entry {
        char op;
        int idx_a;
        int idx_b;
    };
    FlatMap<R1Entry> reach1;
    std::vector<uint64_t> reach1_vals;
    std::vector<uint64_t> small_avail_vals;
    std::vector<uint64_t> all_avail_vals;
    SmallTable small_tbl;

    void build(
        const std::vector<std::pair<uint64_t, int>> &in_avail,
        uint64_t value_limit,
        const SmallTable *cached_tbl = nullptr,
        bool build_small_tbl = true,
        const std::unordered_set<uint64_t> *priority_vals = nullptr
    ) {
        vlim = value_limit;
        avail = in_avail;
        std::sort(avail.begin(), avail.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
        });
        if (!avail.empty()) {
            __uint128_t mr = avail.back().first;
            __uint128_t mr2 = mr * mr;
            __uint128_t mr3 = (mr2 > vlim) ? vlim : (mr2 * mr);
            max_reach2_bound = (mr3 > vlim) ? vlim : static_cast<uint64_t>(mr3);
            __uint128_t mr4 = (max_reach2_bound >= vlim) ? vlim : (static_cast<__uint128_t>(max_reach2_bound) * mr);
            max_reach3_bound = (mr4 > vlim) ? vlim : static_cast<uint64_t>(mr4);
        } else {
            max_reach2_bound = 0;
            max_reach3_bound = 0;
        }

        val_to_avail_idx.init(avail.size());
        small_avail_vals.clear();
        all_avail_vals.clear();
        all_avail_vals.reserve(avail.size());

        std::vector<uint64_t> basis_for_tbl;
        basis_for_tbl.reserve(avail.size());
        for (int i = 0; i < static_cast<int>(avail.size()); ++i) {
            uint64_t v = avail[i].first;
            val_to_avail_idx.emplace(v, i);
            all_avail_vals.push_back(v);
            if (v <= 32768) basis_for_tbl.push_back(v);
            if (v <= 1024) small_avail_vals.push_back(v);
        }
        if (!build_small_tbl) {
            small_tbl.cap = 0;
        } else if (cached_tbl != nullptr) {
            small_tbl = *cached_tbl;
        } else {
            small_tbl.build(basis_for_tbl, vlim);
        }

        // Build 1-op reachability map (prioritize target/high-fanout + small + largest if avail > 110)
        std::vector<int> pair_indices;
        int A = static_cast<int>(avail.size());
        if (A <= 115) {
            pair_indices.resize(A);
            std::iota(pair_indices.begin(), pair_indices.end(), 0);
        } else {
            std::vector<uint8_t> used(A, 0);
            auto add_idx = [&](int idx) {
                if (!used[idx]) {
                    used[idx] = 1;
                    pair_indices.push_back(idx);
                }
            };
            if (priority_vals != nullptr) {
                int p_cnt = 0;
                for (int i = A - 1; i >= 0 && p_cnt < 45; --i) {
                    if (priority_vals->count(avail[i].first)) {
                        add_idx(i);
                        ++p_cnt;
                    }
                }
            }
            for (int i = 0; i < std::min(45, A); ++i) add_idx(i);
            for (int i = std::max(0, A - 25); i < A; ++i) add_idx(i);
            for (int i = 0; i < A && static_cast<int>(pair_indices.size()) < 115; ++i) add_idx(i);
        }

        size_t p_sz = pair_indices.size();
        reach1.init(p_sz * p_sz);
        reach1_vals.clear();
        reach1_vals.reserve(p_sz * p_sz);
        auto add_r1 = [&](uint64_t val, char op, int ia, int ib) {
            if (!val_to_avail_idx.count(val) && reach1.emplace(val, R1Entry{op, ia, ib})) {
                reach1_vals.push_back(val);
            }
        };
        for (size_t ii = 0; ii < p_sz; ++ii) {
            int ia = pair_indices[ii];
            uint64_t a = avail[ia].first;
            for (size_t jj = ii; jj < p_sz; ++jj) {
                int ib = pair_indices[jj];
                uint64_t b = avail[ib].first;
                uint64_t out = 0;
                if (eval_op('+', a, b, vlim, out)) add_r1(out, '+', ia, ib);
                if (eval_op('*', a, b, vlim, out)) add_r1(out, '*', ia, ib);
                if (b > a && eval_op('-', b, a, vlim, out)) add_r1(out, '-', ib, ia);
                else if (a > b && eval_op('-', a, b, vlim, out)) add_r1(out, '-', ia, ib);
                if (b % a == 0 && eval_op('/', b, a, vlim, out)) add_r1(out, '/', ib, ia);
                else if (a % b == 0 && eval_op('/', a, b, vlim, out)) add_r1(out, '/', ia, ib);
            }
        }
        std::sort(reach1_vals.begin(), reach1_vals.end());
    }

    int avail_ref(int idx) const { return -(idx + 1); }

    bool find_0op(uint64_t x, Expr &out) const {
        const int *p = val_to_avail_idx.find_ptr(x);
        if (p == nullptr) return false;
        out.ops.clear();
        out.root = avail_ref(*p);
        return true;
    }

    bool find_1op(uint64_t x, Expr &out) const {
        const R1Entry *e = reach1.find_ptr(x);
        if (e == nullptr) return false;
        out.ops = {{e->op, avail_ref(e->idx_a), avail_ref(e->idx_b), x}};
        out.root = 0;
        return true;
    }

    bool find_2op(uint64_t x, Expr &out) const {
        if (x > max_reach2_bound) return false;
        auto emit2 = [&](const R1Entry &e1, uint64_t m, char op2, int ref_l, int ref_r) {
            out.ops.clear();
            out.ops.push_back({e1.op, avail_ref(e1.idx_a), avail_ref(e1.idx_b), m});
            out.ops.push_back({op2, ref_l, ref_r, x});
            out.root = 1;
        };

        // Case A: m + m = x (if x even), m * m = x (if square)
        if ((x & 1ULL) == 0) {
            if (const R1Entry *e = reach1.find_ptr(x >> 1)) {
                emit2(*e, x >> 1, '+', 0, 0);
                return true;
            }
        }
        uint64_t sq = isqrt_u64(x);
        if (sq > 1 && static_cast<__uint128_t>(sq) * sq == x) {
            if (const R1Entry *e = reach1.find_ptr(sq)) {
                emit2(*e, sq, '*', 0, 0);
                return true;
            }
        }

        // Case B: x = m op2 avail[ic] (or avail[ic] op2 m)
        for (int ic = 0; ic < static_cast<int>(avail.size()); ++ic) {
            uint64_t c = avail[ic].first;
            int rc = avail_ref(ic);
            if (x > c) {
                if (const R1Entry *e = reach1.find_ptr(x - c)) {
                    emit2(*e, x - c, '+', 0, rc);
                    return true;
                }
            }
            if (x <= vlim - c) {
                if (const R1Entry *e = reach1.find_ptr(x + c)) {
                    emit2(*e, x + c, '-', 0, rc);
                    return true;
                }
            }
            if (c > x) {
                if (const R1Entry *e = reach1.find_ptr(c - x)) {
                    emit2(*e, c - x, '-', rc, 0);
                    return true;
                }
            }
            if (c > 1 && x % c == 0) {
                if (const R1Entry *e = reach1.find_ptr(x / c)) {
                    emit2(*e, x / c, '*', 0, rc);
                    return true;
                }
            }
            __uint128_t prod = static_cast<__uint128_t>(x) * c;
            if (c > 1 && prod <= vlim) {
                uint64_t m = static_cast<uint64_t>(prod);
                if (const R1Entry *e = reach1.find_ptr(m)) {
                    emit2(*e, m, '/', 0, rc);
                    return true;
                }
            }
            if (c > x && c % x == 0) {
                uint64_t m = c / x;
                if (const R1Entry *e = reach1.find_ptr(m)) {
                    emit2(*e, m, '/', rc, 0);
                    return true;
                }
            }
        }
        return false;
    }

    bool find_3op(uint64_t x, Expr &out, bool allow_additive = true) const {
        if (x > max_reach3_bound || reach1_vals.empty()) return false;

        auto emit_r1_pair = [&](uint64_t a, const R1Entry &ea, uint64_t b, const R1Entry &eb, char op) -> bool {
            out.ops.clear();
            if (a == b) {
                out.ops.push_back({ea.op, avail_ref(ea.idx_a), avail_ref(ea.idx_b), a});
                out.ops.push_back({op, 0, 0, x});
                out.root = 1;
                return true;
            }
            out.ops.push_back({ea.op, avail_ref(ea.idx_a), avail_ref(ea.idx_b), a});
            out.ops.push_back({eb.op, avail_ref(eb.idx_a), avail_ref(eb.idx_b), b});
            out.ops.push_back({op, 0, 1, x});
            out.root = 2;
            return true;
        };

        // 1. Multiplicative MitM: r1_a * r1_b = x
        for (uint64_t v : reach1_vals) {
            if (static_cast<__uint128_t>(v) * v > x) break;
            if (v > 1 && x % v == 0) {
                uint64_t w = x / v;
                if (const R1Entry *ew = reach1.find_ptr(w)) {
                    const R1Entry *ev = reach1.find_ptr(v);
                    if (ev != nullptr) return emit_r1_pair(v, *ev, w, *ew, '*');
                }
            }
        }

        // 2. Additive/Subtractive MitM: r1_a +- r1_b = x (bounded to x <= 2^30)
        if (allow_additive && x <= (1ULL << 30) && !reach1_vals.empty() &&
            static_cast<__uint128_t>(x) <= static_cast<__uint128_t>(reach1_vals.back()) * 2) {
            size_t lim = std::min<size_t>(reach1_vals.size(), 3000);
            for (size_t i = 0; i < lim; ++i) {
                uint64_t v = reach1_vals[i];
                if (v < x && v <= x - v) {
                    uint64_t w = x - v;
                    if (const R1Entry *ew = reach1.find_ptr(w)) {
                        const R1Entry *ev = reach1.find_ptr(v);
                        if (ev != nullptr) return emit_r1_pair(v, *ev, w, *ew, '+');
                    }
                }
                if (x <= vlim - v) {
                    uint64_t w = x + v;
                    if (const R1Entry *ew = reach1.find_ptr(w)) {
                        const R1Entry *ev = reach1.find_ptr(v);
                        if (ev != nullptr) return emit_r1_pair(w, *ew, v, *ev, '-');
                    }
                }
                if (v > x) {
                    uint64_t w = v - x;
                    if (const R1Entry *ew = reach1.find_ptr(w)) {
                        const R1Entry *ev = reach1.find_ptr(v);
                        if (ev != nullptr) return emit_r1_pair(v, *ev, w, *ew, '-');
                    }
                }
            }
        }

        // 3. Exact division by avail or reach1: (r1_a * r1_b) or r1_a / r1_b?
        // Also check x = (avail * reach1) +- avail is covered in 3-term or small steps;
        // check r1_a / r1_b = x when r1_b is small (<= 512)
        for (uint64_t b : reach1_vals) {
            if (b > 512) break;
            __uint128_t p = static_cast<__uint128_t>(x) * b;
            if (p <= vlim) {
                if (const R1Entry *ea = reach1.find_ptr(static_cast<uint64_t>(p))) {
                    const R1Entry *eb = reach1.find_ptr(b);
                    if (eb != nullptr) return emit_r1_pair(static_cast<uint64_t>(p), *ea, b, *eb, '/');
                }
            }
        }
        return false;
    }

    bool emit_small_tbl(uint64_t x, Expr &out) const {
        if (x < 1 || x > small_tbl.cap || small_tbl.cost[x] >= 250) return false;
        out.ops.clear();
        std::unordered_map<uint16_t, int> built;
        auto build_rec = [&](auto &self, uint16_t v) -> int {
            if (const int *p = val_to_avail_idx.find_ptr(v)) return avail_ref(*p);
            auto it_b = built.find(v);
            if (it_b != built.end()) return it_b->second;
            int rl = self(self, small_tbl.left[v]);
            int rr = self(self, small_tbl.right[v]);
            int nid = static_cast<int>(out.ops.size());
            out.ops.push_back({small_tbl.op[v], rl, rr, v});
            built.emplace(v, nid);
            return nid;
        };
        out.root = build_rec(build_rec, static_cast<uint16_t>(x));
        return true;
    }
};

// Merge helper: deduplicate identical computed values inside an Expr
Expr combine_exprs_op(const Expr &ea, const Expr &eb, char op, uint64_t res, const ReachIndex &ri) {
    Expr out;
    std::unordered_map<uint64_t, int> local_val;
    local_val.reserve(ea.ops.size() + eb.ops.size() + 4);

    auto import_expr = [&](const Expr &e) -> int {
        std::vector<int> map_idx(e.ops.size(), -1);
        auto get_ref = [&](int ref) -> int {
            if (ref < 0) return ref;
            return map_idx[ref];
        };
        for (size_t i = 0; i < e.ops.size(); ++i) {
            const auto &nd = e.ops[i];
            if (const int *p = ri.val_to_avail_idx.find_ptr(nd.val)) {
                map_idx[i] = ri.avail_ref(*p);
                continue;
            }
            auto it_loc = local_val.find(nd.val);
            if (it_loc != local_val.end()) {
                map_idx[i] = it_loc->second;
                continue;
            }
            int nid = static_cast<int>(out.ops.size());
            out.ops.push_back({nd.op, get_ref(nd.l), get_ref(nd.r), nd.val});
            local_val.emplace(nd.val, nid);
            map_idx[i] = nid;
        }
        return get_ref(e.root);
    };

    int ra = import_expr(ea);
    int rb = import_expr(eb);
    if (const int *p = ri.val_to_avail_idx.find_ptr(res)) {
        out.root = ri.avail_ref(*p);
        return out;
    }
    auto it_loc = local_val.find(res);
    if (it_loc != local_val.end()) {
        out.root = it_loc->second;
        return out;
    }
    out.root = static_cast<int>(out.ops.size());
    out.ops.push_back({op, ra, rb, res});
    return out;
}

Expr append_op_to_expr(const Expr &ea, char op, uint64_t b_val, bool b_on_right, uint64_t res, const ReachIndex &ri) {
    Expr eb;
    if (const int *p = ri.val_to_avail_idx.find_ptr(b_val)) {
        eb.root = ri.avail_ref(*p);
    } else if (!ri.emit_small_tbl(b_val, eb)) {
        return ea;
    }
    if (b_on_right) return combine_exprs_op(ea, eb, op, res, ri);
    return combine_exprs_op(eb, ea, op, res, ri);
}

// ---------------------------------------------------------------------------
// Recursive Factor-Split Engine
// ---------------------------------------------------------------------------

struct SynthEngine {
    const ReachIndex &ri;
    uint64_t vlim;
    std::unordered_map<uint64_t, Expr> memo[4]{};
    std::unordered_map<uint64_t, int> failed_budget[4]{};

    // Binary fallback guaranteed to succeed within vlim if '1' is in avail or small_tbl
    bool binary_fallback(uint64_t x, Expr &out) const {
        if (ri.find_0op(x, out)) return true;
        if (ri.find_1op(x, out)) return true;
        if (ri.emit_small_tbl(x, out)) return true;
        if (ri.find_2op(x, out)) return true;

        // Need 1 in avail or small_tbl
        Expr e1;
        if (!ri.find_0op(1, e1) && !ri.emit_small_tbl(1, e1)) return false;

        int bits = 64 - __builtin_clzll(x);
        // Find highest bit-prefix already in avail or small_tbl
        int start_b = bits - 1;
        Expr cur;
        for (int b = bits - 1; b >= 0; --b) {
            uint64_t pref = x >> b;
            if (ri.find_0op(pref, cur) || ri.emit_small_tbl(pref, cur)) {
                start_b = b;
                break;
            }
        }
        for (int b = start_b - 1; b >= 0; --b) {
            uint64_t cur_val = x >> (b + 1);
            cur = combine_exprs_op(cur, cur, '+', cur_val * 2, ri);
            if ((x >> b) & 1ULL) {
                cur = combine_exprs_op(cur, e1, '+', (cur_val * 2) + 1, ri);
            }
        }
        out = std::move(cur);
        return true;
    }

    // Build prime power p^e efficiently
    bool synth_prime_power(uint64_t p, int e, int depth, int budget, Expr &out) {
        if (budget <= 0) return false;
        uint64_t pe = 1;
        for (int i = 0; i < e; ++i) pe *= p;

        if (ri.find_0op(pe, out)) return true;
        if (budget > 1 && ri.find_1op(pe, out)) return true;
        if (pe <= ri.small_tbl.cap && ri.small_tbl.cost[pe] < budget) {
            return ri.emit_small_tbl(pe, out);
        }
        if (e == 1) return synth(p, depth, budget, out);

        // Addition chain / binary exponentiation for p^e
        Expr base_e;
        if (!synth(p, depth, budget - 1, base_e)) return false;

        // Try splitting e = a + b or doubling
        std::vector<std::pair<int, Expr>> chain;
        chain.push_back({1, base_e});
        // Binary addition chain for e
        int bits = 32 - __builtin_clz(static_cast<unsigned>(e));
        Expr acc = base_e;
        uint64_t acc_v = p;
        for (int b = bits - 2; b >= 0; --b) {
            acc_v *= acc_v;
            acc = combine_exprs_op(acc, acc, '*', acc_v, ri);
            if (acc.cost() >= budget) return false;
            if ((e >> b) & 1) {
                acc_v *= p;
                acc = combine_exprs_op(acc, base_e, '*', acc_v, ri);
                if (acc.cost() >= budget) return false;
            }
        }
        out = std::move(acc);
        return out.cost() < budget;
    }

    bool solve_composite(uint64_t y, int depth, int budget, Expr &out) {
        if (budget <= 0) return false;
        if (ri.find_0op(y, out)) return true;
        if (budget > 1 && ri.find_1op(y, out)) return true;
        if (y <= ri.small_tbl.cap && ri.small_tbl.cost[y] < budget) {
            return ri.emit_small_tbl(y, out);
        }
        if (budget > 2 && ri.find_2op(y, out)) return true;

        auto fs = factorize(y);
        if (fs.size() == 1 && fs[0].second == 1) {
            // Prime!
            return false;
        }

        // First try fast 3-op check: product of two reach1 items or avail * reach1
        if (budget > 3 && fs.size() + 1 <= 6) {
            // Enumerate divisors up to sqrt(y) (only if divisor count is modest)
            uint64_t ndiv = 1;
            for (auto &[p, e] : fs) ndiv *= (e + 1);
            if (ndiv <= 128) {
                std::vector<uint64_t> divs{1};
                for (auto &[p, e] : fs) {
                    size_t cur_sz = divs.size();
                    uint64_t pw = 1;
                    for (int k = 1; k <= e; ++k) {
                        pw *= p;
                        for (size_t idx = 0; idx < cur_sz; ++idx) {
                            divs.push_back(divs[idx] * pw);
                        }
                    }
                }
                for (uint64_t d : divs) {
                    if (d <= 1 || d * d > y) continue;
                    uint64_t q = y / d;
                    Expr ea, eb;
                    bool oka = ri.find_0op(d, ea) || ri.find_1op(d, ea) || ri.emit_small_tbl(d, ea);
                    bool okb = ri.find_0op(q, eb) || ri.find_1op(q, eb) || ri.emit_small_tbl(q, eb);
                    if (oka && okb) {
                        Expr cand = combine_exprs_op(ea, eb, '*', y, ri);
                        if (cand.cost() < budget) {
                            out = std::move(cand);
                            budget = out.cost();
                        }
                    }
                }
                if (budget <= 3) return true;
            }
        }

        // General factor-packing:
        // 1) Greedily pull out largest avail values dividing y (0 cost each)
        std::vector<Expr> parts;
        uint64_t rem = y;
        for (int idx = static_cast<int>(ri.all_avail_vals.size()) - 1; idx >= 0; --idx) {
            uint64_t v = ri.all_avail_vals[idx];
            if (v <= 1 || v > rem) continue;
            while (rem % v == 0) {
                Expr ev;
                ri.find_0op(v, ev);
                parts.push_back(std::move(ev));
                rem /= v;
            }
            if (rem == 1) break;
        }

        if (rem > 1) {
            auto rfs = factorize(rem);
            // Separate small primes (packable into <= small_tbl.cap) and large primes
            std::vector<uint64_t> small_list;
            std::vector<std::pair<uint64_t, int>> large_pows;

            for (auto &[p, e] : rfs) {
                if (p <= ri.small_tbl.cap) {
                    for (int k = 0; k < e; ++k) small_list.push_back(p);
                } else {
                    large_pows.emplace_back(p, e);
                }
            }

            // Pack small primes greedily into chunks <= small_tbl.cap (largest first)
            std::sort(small_list.rbegin(), small_list.rend());
            std::vector<uint64_t> small_chunks;
            for (uint64_t p : small_list) {
                bool placed = false;
                // Prefer merging into chunk if resulting chunk has <= cost(a)+cost(b)+1
                for (uint64_t &ch : small_chunks) {
                    if (static_cast<__uint128_t>(ch) * p <= ri.small_tbl.cap) {
                        uint64_t merged = ch * p;
                        if (ri.small_tbl.cost[merged] <= ri.small_tbl.cost[ch] + ri.small_tbl.cost[p] + 1) {
                            ch = merged;
                            placed = true;
                            break;
                        }
                    }
                }
                if (!placed) small_chunks.push_back(p);
            }

            for (uint64_t ch : small_chunks) {
                Expr ech;
                if (!ri.emit_small_tbl(ch, ech)) {
                    if (!synth(ch, std::max(0, depth - 1), budget, ech)) return false;
                }
                parts.push_back(std::move(ech));
            }

            // Also check if >= 2 large primes can be solved individually <= depth-1
            if (large_pows.size() >= 2 && depth >= 2) {
                bool ind_ok = true;
                std::vector<Expr> lp_parts;
                int sub_budget = budget - static_cast<int>(parts.size()) - static_cast<int>(large_pows.size());
                for (auto &[p, e] : large_pows) {
                    Expr elp;
                    if (!synth_prime_power(p, e, depth - 1, std::max(1, sub_budget), elp)) {
                        ind_ok = false;
                        break;
                    }
                    lp_parts.push_back(std::move(elp));
                }
                if (ind_ok) {
                    for (auto &lp : lp_parts) parts.push_back(std::move(lp));
                } else {
                    return false;
                }
            } else {
                for (auto &[p, e] : large_pows) {
                    if (depth <= 0) return false;
                    Expr elp;
                    if (!synth_prime_power(p, e, depth - 1, budget - static_cast<int>(parts.size()), elp)) {
                        return false;
                    }
                    parts.push_back(std::move(elp));
                }
            }
        }

        if (parts.empty()) return false;
        // Multiply parts sorted by cost ascending (smallest first)
        std::sort(parts.begin(), parts.end(), [](const Expr &a, const Expr &b) {
            return a.cost() < b.cost();
        });
        Expr acc = std::move(parts[0]);
        uint64_t acc_val = (acc.root < 0) ? ri.avail[-(acc.root + 1)].first : acc.ops[acc.root].val;
        for (size_t i = 1; i < parts.size(); ++i) {
            uint64_t pv = (parts[i].root < 0) ? ri.avail[-(parts[i].root + 1)].first : parts[i].ops[parts[i].root].val;
            acc_val *= pv;
            acc = combine_exprs_op(acc, parts[i], '*', acc_val, ri);
            if (acc.cost() >= budget) return false;
        }
        if (acc.cost() < budget) {
            out = std::move(acc);
            return true;
        }
        return false;
    }

    bool synth(uint64_t x, int depth, int budget, Expr &out) {
        if (budget <= 0) return false;
        if (ri.find_0op(x, out)) return true;
        if (budget == 1) return false;
        if (ri.find_1op(x, out)) return true;
        if (budget == 2) return false;
        if (x <= ri.small_tbl.cap && ri.small_tbl.cost[x] < budget) {
            return ri.emit_small_tbl(x, out);
        }
        if (ri.find_2op(x, out)) return true;
        if (budget == 3) return false;

        auto it_m = memo[depth].find(x);
        if (it_m != memo[depth].end()) {
            if (it_m->second.cost() < budget) {
                out = it_m->second;
                return true;
            }
            return false;
        }
        auto it_f = failed_budget[depth].find(x);
        if (it_f != failed_budget[depth].end() && it_f->second >= budget) {
            return false;
        }

        Expr best;
        bool has_best = false;
        int cur_budget = budget;

        auto consider = [&](Expr &&cand) {
            if (cand.cost() < cur_budget) {
                cur_budget = cand.cost();
                best = std::move(cand);
                has_best = true;
            }
        };

        // 0. If composite, try direct factor decomposition (c = 0)
        if (!is_prime(x)) {
            Expr comp;
            if (solve_composite(x, depth, cur_budget, comp)) {
                consider(std::move(comp));
            }
        }

        if (depth == 0) {
            if (has_best) {
                memo[depth][x] = best;
                out = std::move(best);
                return true;
            }
            failed_budget[depth][x] = std::max(failed_budget[depth][x], budget);
            return false;
        }

        // 1. Offset candidates: x +- c -> y = a * b
        struct OffCand {
            uint64_t y;
            uint64_t c;
            char rec_op;  // '+' means x = y + c (y = x - c); '-' means x = y - c (y = x + c)
            int c_cost;
            int est_cost;
            uint64_t max_p;
        };
        std::vector<OffCand> cands;

        auto score_y = [&](uint64_t y, int c_cost, int &est_out, uint64_t &max_p_out) -> bool {
            if (is_prime(y)) return false;
            auto fs = factorize(y);
            int est = c_cost + 1;
            int n_terms = 0;
            uint64_t mp = 1;
            for (const auto &[p, e] : fs) {
                if (p > mp && !ri.val_to_avail_idx.count(p)) mp = p;
                if (ri.val_to_avail_idx.count(p)) {
                    n_terms += e;
                } else if (p <= ri.small_tbl.cap) {
                    uint8_t sc = ri.small_tbl.cost[p];
                    int pc = (sc < 250) ? static_cast<int>(sc) : 5;
                    est += std::min(pc, 2) * e;
                    n_terms += e;
                } else {
                    if (depth == 1) return false;
                    int pb = 64 - __builtin_clzll(p);
                    int pc = (pb <= 30) ? 5 : ((pb <= 38) ? 8 : 11 + (pb - 38) / 2);
                    est += pc + (e > 1 ? e : 0);
                    n_terms += 1;
                }
            }
            est += std::max(0, n_terms - 1) / 2;
            if (est >= cur_budget + 3) return false;
            est_out = est;
            max_p_out = mp;
            return true;
        };

        auto add_offset = [&](uint64_t c, int c_cost) {
            if (c == 0 || c_cost + 2 >= cur_budget) return;
            int est = 0;
            uint64_t mp = 1;
            if (x > c) {
                uint64_t y = x - c;
                if (score_y(y, c_cost, est, mp)) {
                    cands.push_back({y, c, '+', c_cost, est, mp});
                }
            }
            if (x <= vlim - c) {
                uint64_t y = x + c;
                if (score_y(y, c_cost, est, mp)) {
                    cands.push_back({y, c, '-', c_cost, est, mp});
                }
            }
        };

        int max_small_off = (depth >= 3) ? 32 : ((depth == 2) ? 24 : 20);
        int off_cnt = 0;
        for (uint64_t v : ri.small_avail_vals) {
            add_offset(v, 0);
            if (++off_cnt >= max_small_off) break;
        }
        if (depth >= 3) {
            // Also include any large avail values (like prior targets) as 0-op offsets
            for (uint64_t v : ri.all_avail_vals) {
                if (v > 1024) add_offset(v, 0);
            }
            if (cur_budget >= 6) {
                int added = 0;
                for (uint16_t v : ri.small_tbl.layers[1]) {
                    if (v > 256) continue;
                    add_offset(v, 1);
                    if (++added >= 32) break;
                }
            }
        }

        std::sort(cands.begin(), cands.end(), [](const OffCand &a, const OffCand &b) {
            if (a.est_cost != b.est_cost) return a.est_cost < b.est_cost;
            if (a.max_p != b.max_p) return a.max_p < b.max_p;
            return a.c_cost < b.c_cost;
        });

        int max_eval = (depth >= 3) ? 8 : ((depth == 2) ? 4 : 3);
        int evaled = 0;
        for (const auto &oc : cands) {
            if (evaled >= max_eval) break;
            if (oc.c_cost + 2 >= cur_budget) continue;
            ++evaled;
            Expr ey;
            if (solve_composite(oc.y, depth, cur_budget - oc.c_cost - 1, ey)) {
                Expr ex = append_op_to_expr(ey, oc.rec_op, oc.c, true, x, ri);
                consider(std::move(ex));
            }
        }

        // 2. Depth >= 2: Affine / Quotient-Remainder / Div / GCD / Pairwise Product from avail
        if (depth >= 2) {
            int sub_d = std::min(depth - 1, 1);
            int x_bits = 64 - __builtin_clzll(x);
            for (uint64_t u : ri.all_avail_vals) {
                if (u == x) continue;
                uint64_t d = (x > u) ? (x - u) : (u - x);
                if (d < x && d <= ri.small_tbl.cap && ri.small_tbl.cost[d] + 1 < cur_budget) {
                    Expr eu;
                    ri.find_0op(u, eu);
                    Expr ex = append_op_to_expr(eu, (x > u) ? '+' : '-', d, true, x, ri);
                    consider(std::move(ex));
                }
                if (u > 32 && u < x) {
                    uint64_t q = x / u;
                    uint64_t rem = x % u;
                    if (rem == 0) {
                        Expr eq;
                        if (synth(q, sub_d, cur_budget - 1, eq)) {
                            Expr eu;
                            ri.find_0op(u, eu);
                            consider(combine_exprs_op(eu, eq, '*', x, ri));
                        }
                    } else {
                        int q_bits = 64 - __builtin_clzll(q);
                        int r_bits = 64 - __builtin_clzll(rem);
                        if (q >= 2 && rem <= ri.small_tbl.cap && q_bits + r_bits + 4 <= x_bits &&
                            ri.small_tbl.cost[rem] + 2 < cur_budget) {
                            Expr eq;
                            if (synth(q, sub_d, cur_budget - ri.small_tbl.cost[rem] - 2, eq)) {
                                Expr eu;
                                ri.find_0op(u, eu);
                                Expr ep = combine_exprs_op(eu, eq, '*', q * u, ri);
                                Expr ex = append_op_to_expr(ep, '+', rem, true, x, ri);
                                consider(std::move(ex));
                            }
                        }
                        uint64_t kp = q + 1;
                        __uint128_t prod = static_cast<__uint128_t>(kp) * u;
                        if (prod <= vlim) {
                            uint64_t pv = static_cast<uint64_t>(prod);
                            uint64_t rem2 = pv - x;
                            int kp_bits = 64 - __builtin_clzll(kp);
                            int r2_bits = (rem2 == 0) ? 0 : (64 - __builtin_clzll(rem2));
                            if (rem2 <= ri.small_tbl.cap && kp_bits + r2_bits + 4 <= x_bits &&
                                ri.small_tbl.cost[rem2] + 2 < cur_budget) {
                                Expr ekp;
                                if (synth(kp, sub_d, cur_budget - ri.small_tbl.cost[rem2] - 2, ekp)) {
                                    Expr eu;
                                    ri.find_0op(u, eu);
                                    Expr ep = combine_exprs_op(eu, ekp, '*', pv, ri);
                                    Expr ex = append_op_to_expr(ep, '-', rem2, true, x, ri);
                                    consider(std::move(ex));
                                }
                            }
                        }
                    }
                } else if (u > x && (u % x) == 0) {
                    uint64_t k = u / x;
                    Expr ek;
                    if (synth(k, sub_d, cur_budget - 1, ek)) {
                        Expr eu;
                        ri.find_0op(u, eu);
                        consider(combine_exprs_op(eu, ek, '/', x, ri));
                    }
                }
                if (u > 32) {
                    uint64_t g = std::gcd(u, x);
                    if (g >= 64 || (g >= 16 && x <= 4096)) {
                        uint64_t a = u / g;
                        uint64_t b = x / g;
                        if (a > 1 && b > 1) {
                            Expr ea, eb;
                            if (synth(a, sub_d, cur_budget - 2, ea)) {
                                int rem_b = cur_budget - 2 - ea.cost();
                                if (rem_b > 0 && synth(b, sub_d, rem_b, eb)) {
                                    Expr eu;
                                    ri.find_0op(u, eu);
                                    Expr eg = combine_exprs_op(eu, ea, '/', g, ri);
                                    Expr ex = combine_exprs_op(eg, eb, '*', x, ri);
                                    consider(std::move(ex));
                                }
                            }
                        }
                    }
                }
            }

            // Pairwise product +- small delta from large avail values
            int n_av = static_cast<int>(ri.all_avail_vals.size());
            for (int ia = 0; ia < n_av; ++ia) {
                uint64_t ua = ri.all_avail_vals[ia];
                if (ua <= 32 || ua > x) continue;
                if (static_cast<__uint128_t>(ua) * ua > vlim) break;
                for (int ib = ia; ib < n_av; ++ib) {
                    uint64_t ub = ri.all_avail_vals[ib];
                    if (ub <= 32) continue;
                    __uint128_t p128 = static_cast<__uint128_t>(ua) * ub;
                    if (p128 > vlim) break;
                    uint64_t p = static_cast<uint64_t>(p128);
                    if (p == x) {
                        Expr ea, eb;
                        ri.find_0op(ua, ea);
                        ri.find_0op(ub, eb);
                        consider(combine_exprs_op(ea, eb, '*', x, ri));
                    } else {
                        uint64_t diff = (x > p) ? (x - p) : (p - x);
                        if (diff <= ri.small_tbl.cap && ri.small_tbl.cost[diff] + 2 < cur_budget) {
                            Expr ea, eb;
                            ri.find_0op(ua, ea);
                            ri.find_0op(ub, eb);
                            Expr ep = combine_exprs_op(ea, eb, '*', p, ri);
                            consider(append_op_to_expr(ep, (x > p) ? '+' : '-', diff, true, x, ri));
                        }
                    }
                }
            }
        }

        // 3. Exact-division lift (depth >= 3): x = (y +- c) / m, pre-ranked top 3 only
        if (depth >= 3 && cur_budget >= 6 && x <= vlim / 2) {
            struct LiftCand {
                uint64_t y, m, c, mx;
                char op_rec;
                int est;
            };
            std::vector<LiftCand> lifts;
            for (uint64_t m : {2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 8ULL}) {
                if (!ri.val_to_avail_idx.count(m)) continue;
                __uint128_t mx128 = static_cast<__uint128_t>(m) * x;
                if (mx128 > vlim) break;
                uint64_t mx = static_cast<uint64_t>(mx128);
                for (uint64_t c : ri.small_avail_vals) {
                    if (c == 0 || c > 20) continue;
                    int est = 0;
                    uint64_t mp = 1;
                    if (mx > c && score_y(mx - c, 2, est, mp)) {
                        lifts.push_back({mx - c, m, c, mx, '+', est});
                    }
                    if (mx <= vlim - c && score_y(mx + c, 2, est, mp)) {
                        lifts.push_back({mx + c, m, c, mx, '-', est});
                    }
                }
            }
            std::sort(lifts.begin(), lifts.end(), [](const LiftCand &a, const LiftCand &b) {
                return a.est < b.est;
            });
            int lmax = std::min<int>(3, static_cast<int>(lifts.size()));
            for (int li = 0; li < lmax; ++li) {
                const auto &lc = lifts[li];
                if (lc.est >= cur_budget) break;
                Expr ey;
                if (solve_composite(lc.y, 2, cur_budget - 2, ey)) {
                    Expr emx = append_op_to_expr(ey, lc.op_rec, lc.c, true, lc.mx, ri);
                    Expr em;
                    ri.find_0op(lc.m, em);
                    consider(combine_exprs_op(emx, em, '/', x, ri));
                }
            }
        }

        if (has_best) {
            memo[depth][x] = best;
            out = std::move(best);
            return true;
        }
        failed_budget[depth][x] = std::max(failed_budget[depth][x], budget);
        return false;
    }
};

// ---------------------------------------------------------------------------
// Bounded Beam Search for Sub-DAG Replacement
// ---------------------------------------------------------------------------

bool beam_search_target(
    uint64_t target,
    const ReachIndex &ri,
    int max_steps,
    Expr &out
) {
    if (max_steps <= 2) return false;
    if (max_steps > 5) max_steps = 5;

    // Seed beam with top <= 20 most relevant avail values (small + closest ratios/diffs)
    std::vector<std::pair<double, int>> scored;
    scored.reserve(ri.avail.size());
    for (int i = 0; i < static_cast<int>(ri.avail.size()); ++i) {
        uint64_t v = ri.avail[i].first;
        double sc = 100.0;
        if (v <= 32) sc = 0.0 + static_cast<double>(v);
        else {
            uint64_t d = (target > v) ? (target - v) : (v - target);
            sc = 10.0 + std::log2(static_cast<double>(d + 1));
            if (target > v && (target % v) == 0) sc -= 8.0;
        }
        scored.emplace_back(sc, i);
    }
    std::sort(scored.begin(), scored.end());
    if (scored.size() > 18) scored.resize(18);

    struct State {
        std::vector<uint64_t> vals;
        std::vector<int> refs;  // initial avail refs (<0) or op idx (>=0)
        std::vector<ExprNode> ops;
        double score;
    };

    auto eval_dist = [&](uint64_t v) -> double {
        if (v == target) return -1e9;
        uint64_t d = (target > v) ? (target - v) : (v - target);
        double s = std::log2(static_cast<double>(d + 1));
        if (target > v && v > 1) {
            uint64_t r = target % v;
            uint64_t r2 = v - r;
            s = std::min(s, std::log2(static_cast<double>(std::min(r, r2) + 1)) + 1.5);
        }
        return s;
    };

    State init;
    for (auto &[_, idx] : scored) {
        init.vals.push_back(ri.avail[idx].first);
        init.refs.push_back(ri.avail_ref(idx));
    }
    init.score = 1e6;

    std::vector<State> beam{std::move(init)};
    constexpr int WIDTH = 40;

    for (int step = 1; step <= max_steps; ++step) {
        std::vector<State> next_beam;
        std::unordered_set<uint64_t> seen_last;

        for (const auto &st : beam) {
            int n = static_cast<int>(st.vals.size());
            // Check 1-op hit to target first
            for (int i = 0; i < n; ++i) {
                uint64_t a = st.vals[i];
                for (int j = i; j < n; ++j) {
                    uint64_t b = st.vals[j];
                    auto check = [&](char op, int l_idx, int r_idx, uint64_t val) -> bool {
                        if (val != target) return false;
                        out.ops = st.ops;
                        out.root = static_cast<int>(out.ops.size());
                        out.ops.push_back({op, st.refs[l_idx], st.refs[r_idx], val});
                        return true;
                    };
                    uint64_t out_v = 0;
                    if (eval_op('+', a, b, ri.vlim, out_v) && check('+', i, j, out_v)) return true;
                    if (eval_op('*', a, b, ri.vlim, out_v) && check('*', i, j, out_v)) return true;
                    if (a > b && eval_op('-', a, b, ri.vlim, out_v) && check('-', i, j, out_v)) return true;
                    if (b > a && eval_op('-', b, a, ri.vlim, out_v) && check('-', j, i, out_v)) return true;
                    if (a % b == 0 && eval_op('/', a, b, ri.vlim, out_v) && check('/', i, j, out_v)) return true;
                    if (b % a == 0 && eval_op('/', b, a, ri.vlim, out_v) && check('/', j, i, out_v)) return true;
                }
            }
            if (step == max_steps) continue;

            // Collect promising expansions
            struct Move {
                double sc;
                char op;
                int li, ri_idx;
                uint64_t val;
            };
            std::vector<Move> moves;
            std::unordered_set<uint64_t> cur_set(st.vals.begin(), st.vals.end());
            for (int i = 0; i < n; ++i) {
                uint64_t a = st.vals[i];
                for (int j = i; j < n; ++j) {
                    uint64_t b = st.vals[j];
                    auto push_m = [&](char op, int li, int rj, uint64_t val) {
                        if (cur_set.count(val)) return;
                        moves.push_back({eval_dist(val), op, li, rj, val});
                    };
                    uint64_t out_v = 0;
                    if (eval_op('+', a, b, ri.vlim, out_v)) push_m('+', i, j, out_v);
                    if (eval_op('*', a, b, ri.vlim, out_v)) push_m('*', i, j, out_v);
                    if (a > b && eval_op('-', a, b, ri.vlim, out_v)) push_m('-', i, j, out_v);
                    else if (b > a && eval_op('-', b, a, ri.vlim, out_v)) push_m('-', j, i, out_v);
                    if (a % b == 0 && eval_op('/', a, b, ri.vlim, out_v)) push_m('/', i, j, out_v);
                    else if (b % a == 0 && eval_op('/', b, a, ri.vlim, out_v)) push_m('/', j, i, out_v);
                }
            }
            std::sort(moves.begin(), moves.end(), [](const Move &x, const Move &y) {
                return x.sc < y.sc;
            });
            int keep_m = std::min<int>(8, static_cast<int>(moves.size()));
            for (int k = 0; k < keep_m; ++k) {
                const auto &mv = moves[k];
                if (!seen_last.insert(mv.val).second) continue;
                State ns = st;
                int nid = static_cast<int>(ns.ops.size());
                ns.ops.push_back({mv.op, ns.refs[mv.li], ns.refs[mv.ri_idx], mv.val});
                ns.vals.push_back(mv.val);
                ns.refs.push_back(nid);
                ns.score = mv.sc;
                next_beam.push_back(std::move(ns));
            }
        }

        if (next_beam.empty()) break;
        std::sort(next_beam.begin(), next_beam.end(), [](const State &a, const State &b) {
            return a.score < b.score;
        });
        if (next_beam.size() > WIDTH) next_beam.resize(WIDTH);
        beam.swap(next_beam);
    }
    return false;
}

// ---------------------------------------------------------------------------
// LNS Sub-DAG Rip-and-Replace Optimizer
// ---------------------------------------------------------------------------

void splice_expr_into_dag(
    Dag &dag,
    int target_node_id,
    const std::vector<std::pair<uint64_t, int>> &avail,
    const Expr &expr,
    const std::vector<uint64_t> &targets
) {
    int N = static_cast<int>(dag.nodes.size());
    int S = dag.n_starts;
    std::vector<uint8_t> desc(N, 0);
    desc[target_node_id] = 1;
    for (int i = target_node_id + 1; i < N; ++i) {
        if (desc[dag.nodes[i].l] || desc[dag.nodes[i].r]) desc[i] = 1;
    }

    std::vector<DagNode> next_nodes;
    next_nodes.reserve(N + expr.ops.size());
    std::vector<int> remap(N, -1);

    // 1. Inputs & non-descendants in original topological order
    for (int i = 0; i < N; ++i) {
        if (desc[i]) continue;
        int nid = static_cast<int>(next_nodes.size());
        remap[i] = nid;
        DagNode nd = dag.nodes[i];
        if (i >= S) {
            nd.l = remap[nd.l];
            nd.r = remap[nd.r];
        }
        next_nodes.push_back(nd);
    }

    // 2. Inserted expression nodes (depend only on avail in group 1 and earlier expr nodes)
    std::vector<int> map_expr(expr.ops.size(), -1);
    for (size_t i = 0; i < expr.ops.size(); ++i) {
        const auto &nd = expr.ops[i];
        int nl = (nd.l < 0) ? remap[avail[-(nd.l + 1)].second] : map_expr[nd.l];
        int nr = (nd.r < 0) ? remap[avail[-(nd.r + 1)].second] : map_expr[nd.r];
        int nid = static_cast<int>(next_nodes.size());
        next_nodes.push_back({nd.val, nd.op, nl, nr});
        map_expr[i] = nid;
    }
    int new_root = (expr.root < 0) ? remap[avail[-(expr.root + 1)].second] : map_expr[expr.root];
    remap[target_node_id] = new_root;

    // 3. Descendants of target_node_id (excluding target_node_id itself)
    for (int i = target_node_id + 1; i < N; ++i) {
        if (!desc[i]) continue;
        int nid = static_cast<int>(next_nodes.size());
        remap[i] = nid;
        DagNode nd = dag.nodes[i];
        nd.l = remap[nd.l];
        nd.r = remap[nd.r];
        next_nodes.push_back(nd);
    }

    dag.nodes.swap(next_nodes);
    dag.cse_and_dce(targets);
}

void compute_excl_and_avail(
    const Dag &dag,
    int u,
    const std::vector<uint64_t> &targets,
    int &excl_count,
    std::vector<std::pair<uint64_t, int>> &avail
) {
    int N = static_cast<int>(dag.nodes.size());
    int S = dag.n_starts;
    std::vector<uint8_t> desc(N, 0);
    desc[u] = 1;
    for (int i = u + 1; i < N; ++i) {
        if (desc[dag.nodes[i].l] || desc[dag.nodes[i].r]) desc[i] = 1;
    }

    std::unordered_set<uint64_t> tset(targets.begin(), targets.end());
    std::vector<uint8_t> outside_needed(N, 0);
    for (int i = 0; i < S; ++i) outside_needed[i] = 1;

    // Nodes that are targets (other than u's subtree) or feed nodes in desc\{u}
    for (int i = S; i < N; ++i) {
        if (!desc[i] && tset.count(dag.nodes[i].val)) {
            outside_needed[i] = 1;
        }
        if (desc[i] && i != u) {
            if (!desc[dag.nodes[i].l]) outside_needed[dag.nodes[i].l] = 1;
            if (!desc[dag.nodes[i].r]) outside_needed[dag.nodes[i].r] = 1;
        }
    }
    for (int i = N - 1; i >= S; --i) {
        if (!desc[i] && outside_needed[i]) {
            outside_needed[dag.nodes[i].l] = 1;
            outside_needed[dag.nodes[i].r] = 1;
        }
    }

    excl_count = 1;  // u itself
    avail.clear();
    std::unordered_set<uint64_t> seen_av;
    for (int i = 0; i < N; ++i) {
        if (i >= S && !desc[i] && !outside_needed[i]) {
            ++excl_count;
        } else if (!desc[i] && (i < S || outside_needed[i])) {
            if (seen_av.insert(dag.nodes[i].val).second) {
                avail.emplace_back(dag.nodes[i].val, i);
            }
        }
    }
}

bool can_resolve_01(uint64_t k, const ReachIndex &ri, int max_cost) {
    if (k == 0 || max_cost <= 0) return false;
    if (ri.val_to_avail_idx.count(k)) return true;
    if (max_cost >= 2 && ri.reach1.count(k)) return true;
    if (k <= ri.small_tbl.cap && ri.small_tbl.cost[k] < max_cost) return true;
    return false;
}

bool resolve_01_expr(uint64_t k, const ReachIndex &ri, int max_cost, Expr &out) {
    if (k == 0 || max_cost <= 0) return false;
    if (ri.find_0op(k, out)) return true;
    if (max_cost <= 1) return false;
    if (ri.find_1op(k, out)) return true;
    if (k <= ri.small_tbl.cap && ri.small_tbl.cost[k] < max_cost) {
        return ri.emit_small_tbl(k, out);
    }
    return false;
}

// 3-Term linear & affine relations: (ua +- ub) +- d, (ua +- ub) * k, (ua +- ub) / k,
// (ua * ub) +- d, (ua * ub) / w, (ua * a) +- ub +- d.
// O(1) hash checks on misses; zero Expr allocations until a verified improvement exists.
bool try_3term_relation(
    uint64_t target_val,
    const ReachIndex &ri,
    const std::unordered_set<uint64_t> &tset,
    int budget,
    Expr &out
) {
    if (budget <= 1) return false;
    int cur_b = budget;
    Expr best;
    bool has_best = false;
    auto consider = [&](Expr &&cand) {
        if (cand.cost() < cur_b) {
            cur_b = cand.cost();
            best = std::move(cand);
            has_best = true;
        }
    };

    // Cap large_idx to 32 (up to 20 target vals > 16, plus large non-target vals > 64)
    std::vector<int> large_idx;
    int A = static_cast<int>(ri.avail.size());
    std::vector<uint8_t> picked(A, 0);
    for (int i = A - 1; i >= 0 && static_cast<int>(large_idx.size()) < 20; --i) {
        if (ri.avail[i].first > 16 && tset.count(ri.avail[i].first)) {
            picked[i] = 1;
            large_idx.push_back(i);
        }
    }
    for (int i = A - 1; i >= 0 && static_cast<int>(large_idx.size()) < 32; --i) {
        if (!picked[i] && ri.avail[i].first > 64) {
            picked[i] = 1;
            large_idx.push_back(i);
        }
    }

    auto check_base_val = [&](uint64_t base_v, int base_cost, auto &&build_base_expr) {
        if (base_cost >= cur_b) return;
        if (base_v == target_val) {
            consider(build_base_expr());
            return;
        }
        int rem_b = cur_b - base_cost - 1;
        if (rem_b <= 0) return;

        uint64_t diff = (target_val > base_v) ? (target_val - base_v) : (base_v - target_val);
        if (can_resolve_01(diff, ri, rem_b)) {
            Expr ed;
            if (resolve_01_expr(diff, ri, rem_b, ed)) {
                consider(combine_exprs_op(build_base_expr(), ed, (target_val > base_v) ? '+' : '-', target_val, ri));
            }
        }

        rem_b = cur_b - base_cost - 1;
        if (rem_b <= 0) return;
        if (base_v > 1 && target_val % base_v == 0) {
            uint64_t k = target_val / base_v;
            if (can_resolve_01(k, ri, rem_b)) {
                Expr ek;
                if (resolve_01_expr(k, ri, rem_b, ek)) {
                    consider(combine_exprs_op(build_base_expr(), ek, '*', target_val, ri));
                }
            }
        } else if (base_v > target_val && base_v % target_val == 0) {
            uint64_t w = base_v / target_val;
            if (can_resolve_01(w, ri, rem_b)) {
                Expr ew;
                if (resolve_01_expr(w, ri, rem_b, ew)) {
                    consider(combine_exprs_op(build_base_expr(), ew, '/', target_val, ri));
                }
            }
        }
    };

    for (size_t ii = 0; ii < large_idx.size(); ++ii) {
        int ia = large_idx[ii];
        uint64_t ua = ri.avail[ia].first;
        for (size_t jj = ii; jj < large_idx.size(); ++jj) {
            int ib = large_idx[jj];
            uint64_t ub = ri.avail[ib].first;

            uint64_t res = 0;
            if (eval_op('+', ua, ub, ri.vlim, res)) {
                check_base_val(res, 1, [&]() {
                    Expr ea, eb;
                    ea.root = ri.avail_ref(ia);
                    eb.root = ri.avail_ref(ib);
                    return combine_exprs_op(ea, eb, '+', res, ri);
                });
            }
            if (ua > ub && eval_op('-', ua, ub, ri.vlim, res)) {
                check_base_val(res, 1, [&]() {
                    Expr ea, eb;
                    ea.root = ri.avail_ref(ia);
                    eb.root = ri.avail_ref(ib);
                    return combine_exprs_op(ea, eb, '-', res, ri);
                });
            } else if (ub > ua && eval_op('-', ub, ua, ri.vlim, res)) {
                check_base_val(res, 1, [&]() {
                    Expr ea, eb;
                    ea.root = ri.avail_ref(ia);
                    eb.root = ri.avail_ref(ib);
                    return combine_exprs_op(eb, ea, '-', res, ri);
                });
            }
            if (cur_b >= 3 && eval_op('*', ua, ub, ri.vlim, res)) {
                check_base_val(res, 1, [&]() {
                    Expr ea, eb;
                    ea.root = ri.avail_ref(ia);
                    eb.root = ri.avail_ref(ib);
                    return combine_exprs_op(ea, eb, '*', res, ri);
                });
            }
        }

        // Check (ua * a) +- ub (+- d) for small a in small_avail_vals (2 <= a <= 16)
        for (uint64_t a : ri.small_avail_vals) {
            if (a < 2 || a > 16) continue;
            uint64_t au = 0;
            if (!eval_op('*', ua, a, ri.vlim, au)) continue;

            auto make_e_au = [&]() {
                Expr ea, e_a;
                ea.root = ri.avail_ref(ia);
                ri.find_0op(a, e_a);
                return combine_exprs_op(ea, e_a, '*', au, ri);
            };

            if (target_val > au) {
                uint64_t rem = target_val - au;
                if (ri.val_to_avail_idx.count(rem)) {
                    Expr er;
                    ri.find_0op(rem, er);
                    consider(combine_exprs_op(make_e_au(), er, '+', target_val, ri));
                } else if (cur_b > 3 && ri.reach1.count(rem)) {
                    Expr er;
                    if (ri.find_1op(rem, er)) {
                        consider(combine_exprs_op(make_e_au(), er, '+', target_val, ri));
                    }
                }
            } else if (au > target_val) {
                uint64_t rem = au - target_val;
                if (ri.val_to_avail_idx.count(rem)) {
                    Expr er;
                    ri.find_0op(rem, er);
                    consider(combine_exprs_op(make_e_au(), er, '-', target_val, ri));
                } else if (cur_b > 3 && ri.reach1.count(rem)) {
                    Expr er;
                    if (ri.find_1op(rem, er)) {
                        consider(combine_exprs_op(make_e_au(), er, '-', target_val, ri));
                    }
                }
            }
            if (cur_b >= 4) {
                for (int ib : large_idx) {
                    uint64_t ub = ri.avail[ib].first;
                    uint64_t s = 0;
                    if (eval_op('+', au, ub, ri.vlim, s)) {
                        check_base_val(s, 2, [&]() {
                            Expr eb;
                            eb.root = ri.avail_ref(ib);
                            return combine_exprs_op(make_e_au(), eb, '+', s, ri);
                        });
                    }
                    if (au > ub && eval_op('-', au, ub, ri.vlim, s)) {
                        check_base_val(s, 2, [&]() {
                            Expr eb;
                            eb.root = ri.avail_ref(ib);
                            return combine_exprs_op(make_e_au(), eb, '-', s, ri);
                        });
                    } else if (ub > au && eval_op('-', ub, au, ri.vlim, s)) {
                        check_base_val(s, 2, [&]() {
                            Expr eb;
                            eb.root = ri.avail_ref(ib);
                            return combine_exprs_op(eb, make_e_au(), '-', s, ri);
                        });
                    }
                }
            }
        }
    }

    if (has_best) {
        out = std::move(best);
        return true;
    }
    return false;
}

void optimize_dag_lns(
    Dag &dag,
    const std::vector<uint64_t> &starts,
    const std::vector<uint64_t> &targets,
    uint64_t vlim,
    int n_reg,
    std::vector<Inst> &best_prog,
    std::chrono::steady_clock::time_point deadline
) {
    std::unordered_set<uint64_t> tset(targets.begin(), targets.end());

    // Deadline-driven LNS: keep best validated incumbent separate from the working DAG.
    // No fixed 4-improvement ceiling; stop on deadline / stagnation / work budget.
    Dag work = dag;
    std::vector<Inst> incumbent = best_prog;
    int stagnant_passes = 0;
    int improvements = 0;
    int max_improvements = 64;
    int max_passes = 48;
    int work_splices = 0;
    const int max_splices = 400;

    for (int pass = 0; pass < max_passes; ++pass) {
        if (std::chrono::steady_clock::now() > deadline) break;
        if (improvements >= max_improvements) break;
        if (stagnant_passes >= 3) break;

        bool improved_pass = false;

        int N = static_cast<int>(work.nodes.size());
        struct CandNode {
            int nid;
            int excl;
            bool is_target;
        };
        std::vector<CandNode> cands;
        for (int i = work.n_starts; i < N; ++i) {
            bool is_t = tset.count(work.nodes[i].val) > 0;
            int ex = 0;
            std::vector<std::pair<uint64_t, int>> av;
            compute_excl_and_avail(work, i, targets, ex, av);
            if (ex >= 2) cands.push_back({i, ex, is_t});
        }
        std::sort(cands.begin(), cands.end(), [](const CandNode &a, const CandNode &b) {
            if (a.is_target != b.is_target) return a.is_target > b.is_target;
            return a.excl > b.excl;
        });

        int internal_tried = 0;
        std::vector<uint64_t> last_tbl_basis;
        SmallTable cached_tbl;
        bool has_cached_tbl = false;

        for (const auto &cn : cands) {
            if (std::chrono::steady_clock::now() > deadline) break;
            if (work_splices >= max_splices) break;
            if (!cn.is_target) {
                if (cn.excl < 3 || internal_tried >= 16) continue;
                ++internal_tried;
            }
            if (cn.nid >= static_cast<int>(work.nodes.size())) continue;
            uint64_t target_val = work.nodes[cn.nid].val;

            int excl_k = 0;
            std::vector<std::pair<uint64_t, int>> avail;
            compute_excl_and_avail(work, cn.nid, targets, excl_k, avail);
            if (excl_k < 2) continue;

            std::vector<uint64_t> cur_tbl_basis;
            for (const auto &p : avail) {
                if (p.first <= 32768) cur_tbl_basis.push_back(p.first);
            }
            std::sort(cur_tbl_basis.begin(), cur_tbl_basis.end());
            ReachIndex ri;
            if (has_cached_tbl && cur_tbl_basis == last_tbl_basis) {
                ri.build(avail, vlim, &cached_tbl, true, &tset);
            } else {
                ri.build(avail, vlim, nullptr, true, &tset);
                last_tbl_basis = std::move(cur_tbl_basis);
                cached_tbl = ri.small_tbl;
                has_cached_tbl = true;
            }
            SynthEngine eng{ri, vlim};

            Expr rep;
            int depth = cn.is_target ? 3 : 2;
            bool found = eng.synth(target_val, depth, excl_k, rep);

            int cap_now = found ? rep.cost() : excl_k;
            if (cap_now > 3) {
                Expr r3;
                if (ri.find_3op(target_val, r3, true) && r3.cost() < cap_now) {
                    rep = std::move(r3);
                    found = true;
                    cap_now = rep.cost();
                }
            }
            if (cn.is_target && cap_now >= 2) {
                Expr t3;
                if (try_3term_relation(target_val, ri, tset, cap_now, t3) && t3.cost() < cap_now) {
                    rep = std::move(t3);
                    found = true;
                    cap_now = rep.cost();
                }
            }

            if (cn.is_target && excl_k >= 3 && excl_k <= 6 && (!found || rep.cost() >= excl_k - 1)) {
                int bcap = found ? (rep.cost() - 1) : (excl_k - 1);
                Expr brep;
                if (beam_search_target(target_val, ri, bcap, brep)) {
                    if (!found || brep.cost() < rep.cost()) {
                        rep = std::move(brep);
                        found = true;
                    }
                }
            }

            // Accept strictly cheaper exclusive recipes; commit only if full program improves.
            if (found && rep.cost() < excl_k) {
                ++work_splices;
                Dag cand_dag = work;
                splice_expr_into_dag(cand_dag, cn.nid, avail, rep, targets);
                std::vector<Inst> cand_prog;
                if (cand_dag.compile_to_program(starts, targets, vlim, n_reg, cand_prog)) {
                    if (cand_prog.size() < incumbent.size()) {
                        work = std::move(cand_dag);
                        incumbent = std::move(cand_prog);
                        improved_pass = true;
                        ++improvements;
                        // Continue scanning remaining candidates in this pass (no early break).
                        // Refresh indices after mutation: restart candidate loop next pass.
                        break;
                    }
                }
            }
        }
        if (improved_pass) {
            stagnant_passes = 0;
        } else {
            ++stagnant_passes;
        }
    }

    dag = std::move(work);
    best_prog = std::move(incumbent);
}

// ---------------------------------------------------------------------------
// Standalone From-Scratch Factor-Split Multi-Target Solver
// ---------------------------------------------------------------------------

void build_basis_into_dag(
    Dag &dag,
    const std::vector<uint64_t> &basis_targets,
    uint64_t vlim
) {
    std::unordered_set<uint64_t> have;
    std::unordered_map<uint64_t, int> val_to_id;
    for (int i = 0; i < static_cast<int>(dag.nodes.size()); ++i) {
        have.insert(dag.nodes[i].val);
        val_to_id.emplace(dag.nodes[i].val, i);
    }

    auto ensure_one = [&]() {
        if (have.count(1)) return;
        int N = static_cast<int>(dag.nodes.size());
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                if (dag.nodes[i].val == dag.nodes[j].val + 1) {
                    int id = static_cast<int>(dag.nodes.size());
                    dag.nodes.push_back({1, '-', i, j});
                    have.insert(1);
                    val_to_id[1] = id;
                    return;
                }
            }
        }
        int id = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back({1, '/', 0, 0});
        have.insert(1);
        val_to_id[1] = id;
    };

    // First check 1-op pairs of starts producing any desired basis target
    std::vector<uint64_t> want = basis_targets;
    std::sort(want.begin(), want.end());
    want.erase(std::unique(want.begin(), want.end()), want.end());
    std::unordered_set<uint64_t> want_set(want.begin(), want.end());

    int S = dag.n_starts;
    for (int i = 0; i < S; ++i) {
        for (int j = i; j < S; ++j) {
            uint64_t a = dag.nodes[i].val, b = dag.nodes[j].val, out = 0;
            auto try_s = [&](char op, int l, int r) {
                if (eval_op(op, dag.nodes[l].val, dag.nodes[r].val, vlim, out) &&
                    want_set.count(out) && !have.count(out)) {
                    int id = static_cast<int>(dag.nodes.size());
                    dag.nodes.push_back({out, op, l, r});
                    have.insert(out);
                    val_to_id[out] = id;
                }
            };
            try_s('+', i, j);
            try_s('*', i, j);
            if (a > b) try_s('-', i, j);
            else if (b > a) try_s('-', j, i);
            if (a % b == 0) try_s('/', i, j);
            else if (b % a == 0) try_s('/', j, i);
        }
    }

    ensure_one();

    // Greedily add wanted values reachable in 1 op, else step toward smallest missing
    for (;;) {
        bool progress = false;
        for (uint64_t w : want) {
            if (have.count(w) || w > vlim) continue;
            // Check 1-op from current nodes
            int N = static_cast<int>(dag.nodes.size());
            bool built = false;
            for (int i = 0; i < N && !built; ++i) {
                uint64_t a = dag.nodes[i].val;
                if (w > a && val_to_id.count(w - a)) {
                    int id = static_cast<int>(dag.nodes.size());
                    dag.nodes.push_back({w, '+', i, val_to_id[w - a]});
                    have.insert(w);
                    val_to_id[w] = id;
                    built = true;
                } else if (w % a == 0 && val_to_id.count(w / a)) {
                    int id = static_cast<int>(dag.nodes.size());
                    dag.nodes.push_back({w, '*', i, val_to_id[w / a]});
                    have.insert(w);
                    val_to_id[w] = id;
                    built = true;
                } else if (a > w && val_to_id.count(a - w)) {
                    int id = static_cast<int>(dag.nodes.size());
                    dag.nodes.push_back({w, '-', i, val_to_id[a - w]});
                    have.insert(w);
                    val_to_id[w] = id;
                    built = true;
                }
            }
            if (built) progress = true;
        }
        if (progress) continue;

        uint64_t missing = 0;
        for (uint64_t w : want) {
            if (!have.count(w) && w <= vlim) {
                missing = w;
                break;
            }
        }
        if (missing == 0) break;

        // Build smallest missing via binary/greedy addition from largest existing < missing
        uint64_t best_a = 1;
        for (uint64_t v : have) {
            if (v < missing && v > best_a) best_a = v;
        }
        // Step closer to missing: either best_a * 2 (if <= missing) or best_a + largest <= missing-best_a
        if (best_a * 2 <= missing) {
            uint64_t nv = best_a * 2;
            int id = static_cast<int>(dag.nodes.size());
            int ra = val_to_id[best_a];
            dag.nodes.push_back({nv, '+', ra, ra});
            have.insert(nv);
            val_to_id[nv] = id;
        } else {
            uint64_t rem = missing - best_a;
            uint64_t best_b = 1;
            for (uint64_t v : have) {
                if (v <= rem && v > best_b) best_b = v;
            }
            uint64_t nv = best_a + best_b;
            int id = static_cast<int>(dag.nodes.size());
            dag.nodes.push_back({nv, '+', val_to_id[best_a], val_to_id[best_b]});
            have.insert(nv);
            val_to_id[nv] = id;
        }
    }
}

std::vector<std::pair<uint64_t, int>> build_coprime_basis(
    Dag &dag,
    const std::vector<uint64_t> &starts,
    uint64_t vlim,
    int target_size,
    uint64_t lo_mult,
    uint64_t hi_mult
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
    std::unordered_map<uint64_t, int> val_to_id;
    std::vector<std::pair<uint64_t, int>> basis_avail;
    for (int i = 0; i < static_cast<int>(dag.nodes.size()); ++i) {
        uint64_t v = dag.nodes[i].val;
        if (have.insert(v).second) {
            val_to_id[v] = i;
            basis_avail.emplace_back(v, i);
        }
    }

    static constexpr std::pair<uint64_t, uint64_t> med_pairs[] = {
        {6, 9}, {7, 8}, {7, 9}, {8, 8}, {7, 10}, {8, 9}, {9, 10}, {10, 10}
    };
    for (auto [a, b] : med_pairs) {
        if (static_cast<int>(basis_avail.size()) >= target_size) break;
        uint64_t prod = a * b;
        if (prod <= vlim && !have.count(prod) && val_to_id.count(a) && val_to_id.count(b)) {
            int nid = static_cast<int>(dag.nodes.size());
            dag.nodes.push_back({prod, '*', val_to_id[a], val_to_id[b]});
            have.insert(prod);
            val_to_id[prod] = nid;
            basis_avail.emplace_back(prod, nid);
        }
    }

    uint64_t eff_hi = std::min(hi_mult, vlim);
    while (static_cast<int>(basis_avail.size()) < target_size) {
        struct CandM { uint64_t val; char op; int l, r; };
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
                    if (eval_op(op, la, lb, vlim, out) && out >= lo_mult && out <= eff_hi &&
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
        if (cands.empty()) {
            for (int i = 0; i < B; ++i) {
                uint64_t a = basis_avail[i].first;
                int ia = basis_avail[i].second;
                for (int j = i; j < B; ++j) {
                    uint64_t b = basis_avail[j].first;
                    int ib = basis_avail[j].second;
                    uint64_t out = 0;
                    if (eval_op('*', a, b, vlim, out) && out >= 150 && out <= vlim &&
                        !have.count(out) && seen_cand.insert(out).second) {
                        cands.push_back({out, '*', ia, ib});
                    }
                    if (eval_op('+', a, b, vlim, out) && out >= 150 && out <= vlim &&
                        !have.count(out) && seen_cand.insert(out).second) {
                        cands.push_back({out, '+', ia, ib});
                    }
                }
            }
            if (cands.empty()) break;
        }

        std::vector<uint64_t> large_R;
        for (const auto &p : basis_avail) {
            if (p.first >= 400) large_R.push_back(p.first);
        }

        size_t stride = std::max<size_t>(1, cands.size() / 450);
        int best_idx = 0;
        std::tuple<int, uint64_t, uint64_t> best_sc{-1, 0, 0};
        for (size_t idx = 0; idx < cands.size(); idx += stride) {
            uint64_t x = cands[idx].val;
            int cop = 0;
            uint64_t min_d = std::numeric_limits<uint64_t>::max();
            for (uint64_t u : large_R) {
                if (std::gcd(u, x) == 1) ++cop;
                uint64_t d = (x > u) ? (x - u) : (u - x);
                if (d < min_d) min_d = d;
            }
            std::tuple<int, uint64_t, uint64_t> sc{cop, min_d, x};
            if (sc > best_sc) {
                best_sc = sc;
                best_idx = static_cast<int>(idx);
            }
        }

        const auto &win = cands[best_idx];
        int nid = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back({win.val, win.op, win.l, win.r});
        have.insert(win.val);
        val_to_id[win.val] = nid;
        basis_avail.emplace_back(win.val, nid);
    }

    return basis_avail;
}

// Append Expr into Dag using avail mapping; returns root Dag node ID
int append_expr_to_dag(
    Dag &dag,
    const std::vector<std::pair<uint64_t, int>> &avail,
    const Expr &ex
) {
    if (ex.root < 0) return avail[-(ex.root + 1)].second;
    std::vector<int> map_e(ex.ops.size(), -1);
    for (size_t i = 0; i < ex.ops.size(); ++i) {
        const auto &nd = ex.ops[i];
        int nl = (nd.l < 0) ? avail[-(nd.l + 1)].second : map_e[nd.l];
        int nr = (nd.r < 0) ? avail[-(nd.r + 1)].second : map_e[nd.r];
        int nid = static_cast<int>(dag.nodes.size());
        dag.nodes.push_back({nd.val, nd.op, nl, nr});
        map_e[i] = nid;
    }
    return map_e[ex.root];
}

// Chu-Liu / Edmonds Minimum Spanning Arborescence
struct ArboEdge {
    int u, v;
    double w;
    int payload;
};

std::vector<ArboEdge> edmonds_arborescence_cpp(
    int root,
    const std::vector<int> &nodes,
    const std::vector<ArboEdge> &edges
) {
    std::unordered_map<uint64_t, ArboEdge> best_pair;
    best_pair.reserve(edges.size() * 2 + 16);
    for (const auto &e : edges) {
        if (e.v == root || e.u == e.v) continue;
        uint64_t key = (static_cast<uint64_t>(e.u) << 32) | static_cast<uint32_t>(e.v);
        auto it = best_pair.find(key);
        if (it == best_pair.end() || e.w < it->second.w) {
            best_pair[key] = e;
        }
    }

    std::vector<ArboEdge> orig;
    orig.reserve(best_pair.size());
    struct IdxEdge { int u, v; double w; int eid; };
    std::vector<IdxEdge> init_edges;
    init_edges.reserve(best_pair.size());
    for (const auto &[_, e] : best_pair) {
        int eid = static_cast<int>(orig.size());
        orig.push_back(e);
        init_edges.push_back({e.u, e.v, e.w, eid});
    }

    int next_super = 0;
    for (int x : nodes) next_super = std::max(next_super, x + 1);

    auto solve = [&](auto &self, const std::vector<int> &cur_nodes, const std::vector<IdxEdge> &cur_edges)
        -> std::unordered_map<int, int> {
        std::unordered_map<uint64_t, IdxEdge> best_uv;
        best_uv.reserve(cur_edges.size() * 2 + 16);
        for (const auto &e : cur_edges) {
            if (e.v == root || e.u == e.v) continue;
            uint64_t key = (static_cast<uint64_t>(e.u) << 32) | static_cast<uint32_t>(e.v);
            auto it = best_uv.find(key);
            if (it == best_uv.end() || e.w < it->second.w) {
                best_uv[key] = e;
            }
        }
        std::vector<IdxEdge> dedup;
        dedup.reserve(best_uv.size());
        std::unordered_map<int, IdxEdge> in_best;
        for (const auto &[_, e] : best_uv) {
            dedup.push_back(e);
            auto it = in_best.find(e.v);
            if (it == in_best.end() || e.w < it->second.w) {
                in_best[e.v] = e;
            }
        }

        std::unordered_map<int, int> state;
        std::vector<int> cycle_nodes;
        for (int st : cur_nodes) {
            if (st == root || state.count(st)) continue;
            std::vector<int> path;
            std::unordered_map<int, int> pos;
            int cur = st;
            while (cur != root && state[cur] != 1) {
                auto it_p = pos.find(cur);
                if (it_p != pos.end()) {
                    cycle_nodes.assign(path.begin() + it_p->second, path.end());
                    break;
                }
                pos[cur] = static_cast<int>(path.size());
                path.push_back(cur);
                cur = in_best[cur].u;
            }
            for (int x : path) state[x] = 1;
            if (!cycle_nodes.empty()) break;
        }

        if (cycle_nodes.empty()) {
            std::unordered_map<int, int> res;
            for (int v : cur_nodes) {
                if (v != root) res[v] = in_best[v].eid;
            }
            return res;
        }

        std::unordered_set<int> cset(cycle_nodes.begin(), cycle_nodes.end());
        int s_node = next_super++;
        std::vector<int> new_nodes;
        for (int v : cur_nodes) {
            if (!cset.count(v)) new_nodes.push_back(v);
        }
        new_nodes.push_back(s_node);

        std::vector<IdxEdge> new_edges;
        std::unordered_map<int, int> edge_to_v;
        for (const auto &e : dedup) {
            bool u_in = cset.count(e.u) > 0;
            bool v_in = cset.count(e.v) > 0;
            if (u_in && v_in) continue;
            if (!u_in && v_in) {
                edge_to_v[e.eid] = e.v;
                new_edges.push_back({e.u, s_node, e.w - in_best[e.v].w, e.eid});
            } else if (u_in && !v_in) {
                new_edges.push_back({s_node, e.v, e.w, e.eid});
            } else {
                new_edges.push_back(e);
            }
        }

        auto sub = self(self, new_nodes, new_edges);
        int enter_eid = sub[s_node];
        int enter_v = edge_to_v[enter_eid];

        std::unordered_map<int, int> res;
        for (int v : cur_nodes) {
            if (v == root || cset.count(v)) continue;
            res[v] = sub[v];
        }
        for (int v : cycle_nodes) {
            res[v] = (v == enter_v) ? enter_eid : in_best[v].eid;
        }
        return res;
    };

    auto chosen = solve(solve, nodes, init_edges);
    std::vector<ArboEdge> out;
    out.reserve(chosen.size());
    for (const auto &[_, eid] : chosen) out.push_back(orig[eid]);
    return out;
}

#include "basis_opt.hpp"
#include "relations.hpp"
#include "mult_dag.hpp"
#include "phase5.hpp"
#include "phase6.hpp"

// ---------------------------------------------------------------------------
// Per-Puzzle Driver
// ---------------------------------------------------------------------------

struct PuzzleInput {
    std::string id;
    uint64_t vlim;
    int n_reg;
    std::vector<uint64_t> starts;
    std::vector<uint64_t> targets;
    std::vector<Inst> init_prog;
};

struct PuzzleResult {
    std::string id;
    std::string strategy;
    std::vector<Inst> prog;
};

PuzzleResult optimize_puzzle(const PuzzleInput &in) {
    auto start_tp = std::chrono::steady_clock::now();
    auto lns_dl = start_tp + std::chrono::milliseconds(120);

    std::vector<Inst> best_prog = in.init_prog;
    std::string best_strat = "unchanged";

    // 1. Upgraded LNS (3-term relations + find_3op) + CSE/DCE on existing solution
    Dag dag = Dag::from_program(in.starts, in.targets, in.vlim, in.n_reg, in.init_prog);
    std::vector<Inst> dag_prog;
    if (dag.compile_to_program(in.starts, in.targets, in.vlim, in.n_reg, dag_prog)) {
        if (dag_prog.size() < best_prog.size()) {
            best_prog = std::move(dag_prog);
            best_strat = "native_lns";
        }
        size_t before_lns = best_prog.size();
        optimize_dag_lns(dag, in.starts, in.targets, in.vlim, in.n_reg, best_prog, lns_dl);
        if (best_prog.size() < before_lns) {
            best_strat = "native_lns";
        }
    }

    uint64_t max_t = *std::max_element(in.targets.begin(), in.targets.end());
    if (max_t > 256) {
        // 2. Phase 5 lean DAG: adaptive tiny/small basis Steiner sweep
        {
            std::vector<Inst> cand = best_prog;
            auto lean_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(420);
            if (solve_lean_dag(in.starts, in.targets, in.vlim, in.n_reg, cand, lean_dl)) {
                if (cand.size() < best_prog.size()) {
                    best_prog = std::move(cand);
                    best_strat = "native_lean_dag";
                }
            }
        }

        // 3. Classic Steiner (fixed mid basis) as a fallback competitor
        {
            std::vector<Inst> cand;
            auto now = std::chrono::steady_clock::now();
            auto arbo_dl = now + std::chrono::milliseconds(160);
            auto st_lns_dl = now + std::chrono::milliseconds(200);
            if (solve_steiner_relations(
                    in.starts, in.targets, in.vlim, in.n_reg, 28, false, 600, 14000, 48, cand, arbo_dl, st_lns_dl
                )) {
                if (cand.size() < best_prog.size()) {
                    best_prog = std::move(cand);
                    best_strat = "native_steiner";
                }
            }
        }

        // 4. Exact-Division & Prime-Power Exponent-Vector + BPE DAG
        {
            std::vector<Inst> cand;
            auto now = std::chrono::steady_clock::now();
            auto arbo_dl = now + std::chrono::milliseconds(180);
            auto md_lns_dl = now + std::chrono::milliseconds(220);
            if (solve_multiplicative_dag(in.starts, in.targets, in.vlim, in.n_reg, cand, arbo_dl, md_lns_dl)) {
                if (cand.size() < best_prog.size()) {
                    best_prog = std::move(cand);
                    best_strat = "native_mult_dag";
                }
            }
        }

        // 5. Phase 6 bilinear — only when still far above Horner pace
        if (best_prog.size() > in.targets.size() * 8 + 40) {
            std::vector<Inst> cand;
            auto bil_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
            if (solve_bilinear(in.starts, in.targets, in.vlim, in.n_reg, cand, bil_dl)) {
                if (cand.size() < best_prog.size()) {
                    best_prog = std::move(cand);
                    best_strat = "native_bilinear";
                }
            }
        }

        // 6. Phase 6 latent prime DAG — multiplicative/shared leftovers
        if (best_prog.size() > in.targets.size() * 5 + 20) {
            std::vector<Inst> cand;
            auto lat_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
            if (solve_latent_dag(in.starts, in.targets, in.vlim, in.n_reg, cand, lat_dl)) {
                if (cand.size() < best_prog.size()) {
                    best_prog = std::move(cand);
                    best_strat = "native_latent_dag";
                }
            }
        }

        // 7. Phase 5 MitM Horner (reach1 rem/mult + reach2 finish)
        if (best_prog.size() > in.targets.size() * 5 + 8) {
            std::vector<Inst> cand;
            auto mitm_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(280);
            if (solve_mitm_horner(in.starts, in.targets, in.vlim, in.n_reg, cand, mitm_dl)) {
                if (cand.size() < best_prog.size()) {
                    best_prog = std::move(cand);
                    best_strat = "native_mitm";
                }
            }
        }

        // 8. Legacy RevHorner profiles (gated)
        if (best_prog.size() > in.targets.size() * 6 + 30) {
            {
                std::vector<Inst> cand;
                if (solve_rev_horner(in.starts, in.targets, in.vlim, in.n_reg, 46, 800, 16000, 160, cand)) {
                    if (cand.size() < best_prog.size()) {
                        best_prog = std::move(cand);
                        best_strat = "native_rhorner";
                    }
                }
            }
            {
                std::vector<Inst> cand;
                if (solve_rev_horner(in.starts, in.targets, in.vlim, in.n_reg, 46, 1500, 32000, 160, cand)) {
                    if (cand.size() < best_prog.size()) {
                        best_prog = std::move(cand);
                        best_strat = "native_rhorner";
                    }
                }
            }
        }

        // 9. Multi-Tier Basis + Greedy Swap / SA (gated)
        if (best_prog.size() > in.targets.size() * 6 + 20) {
            std::vector<Inst> cand;
            auto sa_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
            auto b_lns_dl = sa_dl + std::chrono::milliseconds(140);
            if (solve_basis_sa(in.starts, in.targets, in.vlim, in.n_reg, cand, sa_dl, b_lns_dl, nullptr)) {
                if (cand.size() < best_prog.size()) {
                    best_prog = std::move(cand);
                    best_strat = "native_basis_sa";
                }
            }
        }
    }

    // Final safety guarantee
    if (!verify_program_cpp(in.starts, in.targets, in.vlim, in.n_reg, best_prog)) {
        best_prog = in.init_prog;
        best_strat = "unchanged";
    }
    return {in.id, best_strat, std::move(best_prog)};
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <in_file> <out_file> [--threads N]\n";
        return 1;
    }
    std::string in_path = argv[1];
    std::string out_path = argv[2];
    unsigned int n_threads = std::thread::hardware_concurrency();
    if (n_threads == 0) n_threads = 4;
    for (int i = 3; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--threads") {
            n_threads = static_cast<unsigned int>(std::max(1, std::stoi(argv[i + 1])));
        }
    }

    std::ifstream fin(in_path);
    if (!fin) {
        std::cerr << "Failed to open input file: " << in_path << "\n";
        return 1;
    }

    size_t n_puzzles = 0;
    fin >> n_puzzles;
    std::vector<PuzzleInput> inputs(n_puzzles);
    for (size_t idx = 0; idx < n_puzzles; ++idx) {
        auto &pz = inputs[idx];
        size_t ns = 0, nt = 0, np = 0;
        fin >> pz.id >> pz.vlim >> pz.n_reg >> ns;
        pz.starts.resize(ns);
        for (size_t k = 0; k < ns; ++k) fin >> pz.starts[k];
        fin >> nt;
        pz.targets.resize(nt);
        for (size_t k = 0; k < nt; ++k) fin >> pz.targets[k];
        fin >> np;
        pz.init_prog.resize(np);
        for (size_t k = 0; k < np; ++k) {
            std::string op_s;
            fin >> op_s >> pz.init_prog[k].i >> pz.init_prog[k].j >> pz.init_prog[k].d;
            pz.init_prog[k].op = op_s[0];
        }
    }
    fin.close();

    std::vector<PuzzleResult> results(n_puzzles);
    std::atomic<size_t> next_idx{0};
    unsigned int workers = std::min<unsigned int>(n_threads, static_cast<unsigned int>(std::max<size_t>(1, n_puzzles)));

    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (unsigned int t = 0; t < workers; ++t) {
        threads.emplace_back([&]() {
            for (;;) {
                size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= n_puzzles) break;
                results[i] = optimize_puzzle(inputs[i]);
            }
        });
    }
    for (auto &th : threads) th.join();

    std::ofstream fout(out_path);
    if (!fout) {
        std::cerr << "Failed to open output file: " << out_path << "\n";
        return 1;
    }
    fout << n_puzzles << "\n";
    for (const auto &res : results) {
        fout << res.id << " " << res.strategy << " " << res.prog.size() << "\n";
        for (const auto &inst : res.prog) {
            fout << inst.op << " " << inst.i << " " << inst.j << " " << inst.d << "\n";
        }
    }
    fout.close();
    return 0;
}
