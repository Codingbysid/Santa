#pragma once

// Phase 6:
// 1) native_bilinear   — T ± r = A·B recursive balanced factor-split (independent / mixed)
// 2) native_latent_dag — prime-power DAG + hidden-anchor extraction (multiplicative / shared)

inline void enum_divisors_capped(
    const std::vector<std::pair<uint64_t, int>> &fs,
    uint64_t lim,
    std::vector<uint64_t> &out
) {
    out.clear();
    out.push_back(1);
    for (const auto &[p, e] : fs) {
        std::vector<uint64_t> nd;
        nd.reserve(out.size() * static_cast<size_t>(e + 1));
        __uint128_t mul = 1;
        for (int k = 0; k <= e; ++k) {
            for (uint64_t d : out) {
                __uint128_t v = static_cast<__uint128_t>(d) * mul;
                if (v <= lim) nd.push_back(static_cast<uint64_t>(v));
            }
            mul *= p;
            if (mul > lim) break;
        }
        std::sort(nd.begin(), nd.end());
        nd.erase(std::unique(nd.begin(), nd.end()), nd.end());
        out.swap(nd);
        if (out.size() > 4096) {
            // keep denser low half + spread high half
            std::vector<uint64_t> keep;
            keep.reserve(2048);
            size_t step = std::max<size_t>(1, out.size() / 2048);
            for (size_t i = 0; i < out.size(); i += step) keep.push_back(out[i]);
            out.swap(keep);
        }
    }
}

struct BilinSplit {
    uint64_t A = 0, B = 0, r = 0;
    char sgn = '+';  // T = A*B sgn r   with sgn in {+, -} ; r==0 => exact
    int score = 1'000'000;
};

inline bool find_balanced_split(
    uint64_t n,
    int bits_cap,
    const std::unordered_set<uint64_t> &have,
    BilinSplit &out
) {
    if (n < 4) return false;
    auto fs = factorize(n);
    if (fs.empty()) return false;
    // Reject near-prime: only one large prime factor and tiny rest
    if (fs.size() == 1 && fs[0].second == 1) return false;

    uint64_t lim = (bits_cap >= 63) ? ~0ULL : (1ULL << bits_cap);
    std::vector<uint64_t> divs;
    enum_divisors_capped(fs, lim, divs);

    BilinSplit best;
    bool ok = false;
    for (uint64_t a : divs) {
        if (a < 2) continue;
        if (n % a != 0) continue;
        uint64_t b = n / a;
        if (b < a) continue;  // order A <= B
        int ba = 64 - __builtin_clzll(a);
        int bb = 64 - __builtin_clzll(b);
        int mb = std::max(ba, bb);
        if (mb > bits_cap) continue;
        int sc = mb * 20 + std::abs(ba - bb);
        if (have.count(a)) sc -= 40;
        if (have.count(b)) sc -= 40;
        if (a <= 1024) sc -= 5;
        if (b <= 1024) sc -= 5;
        if (!ok || sc < best.score) {
            best.A = a;
            best.B = b;
            best.score = sc;
            ok = true;
        }
    }
    if (!ok) return false;
    out = best;
    return true;
}

inline bool search_offset_split(
    uint64_t t,
    uint64_t vlim,
    int bits_cap,
    int rmax,
    const std::unordered_set<uint64_t> &have,
    BilinSplit &out
) {
    BilinSplit best;
    bool ok = false;
    for (int r = 0; r <= rmax; ++r) {
        for (int s = 0; s < (r == 0 ? 1 : 2); ++s) {
            // s=0: T - r = A*B  => T = A*B + r
            // s=1: T + r = A*B  => T = A*B - r  (need T+r <= vlim)
            uint64_t v = 0;
            char sgn = '+';
            if (s == 0) {
                if (t <= static_cast<uint64_t>(r)) continue;
                v = t - static_cast<uint64_t>(r);
                sgn = '+';
            } else {
                if (t > vlim - static_cast<uint64_t>(r)) continue;
                v = t + static_cast<uint64_t>(r);
                sgn = '-';
            }
            BilinSplit sp;
            if (!find_balanced_split(v, bits_cap, have, sp)) continue;
            sp.r = static_cast<uint64_t>(r);
            sp.sgn = sgn;
            sp.score += r;  // prefer smaller offsets
            if (!ok || sp.score < best.score) {
                best = sp;
                ok = true;
            }
            // Early exit: first decent split is enough (Pollard is the cost)
            if (ok && (r == 0 || sp.score <= bits_cap * 14)) return (out = best, true);
        }
        if (ok && r >= 4) break;
    }
    if (!ok) return false;
    out = best;
    return true;
}

// Prefer T±r that are highly smooth, then multiply small primes from a pinned pool.
// Independent targets rarely share mid-size factors, so classical balanced A·B without
// a smooth bias collapses to Horner-cost and blows the 4096-op cap.
inline const std::vector<uint32_t> &primes_65k() {
    static const std::vector<uint32_t> ps = []() {
        std::vector<uint32_t> out;
        std::vector<bool> isp(65536, true);
        isp[0] = isp[1] = false;
        for (int i = 2; i < 65536; ++i) {
            if (!isp[i]) continue;
            out.push_back(static_cast<uint32_t>(i));
            if (static_cast<int64_t>(i) * i >= 65536) continue;
            for (int j = i * i; j < 65536; j += i) isp[j] = false;
        }
        return out;
    }();
    return ps;
}

struct SmoothHit {
    uint64_t r = 0;
    char sgn = '+';  // T = smooth sgn r
    uint64_t smooth = 0;
    std::vector<std::pair<uint64_t, int>> fs;
    int max_pbits = 99;
};

// Fast smooth test: strip primes <= 1000, then allow at most one cofactor prime <= pbound.
// Avoids O(rmax · π(65536)) trial division which is too slow for 60-bit targets.
inline bool trial_factor_upto(
    uint64_t n,
    uint64_t pbound,
    std::vector<std::pair<uint64_t, int>> &fs,
    uint64_t &cof
) {
    fs.clear();
    if (n < 2) {
        cof = n;
        return false;
    }
    uint64_t x = strip_small_primes(n, fs);
    cof = x;
    if (x == 1) return true;
    if (x <= pbound && is_prime(x)) {
        fs.emplace_back(x, 1);
        cof = 1;
        return true;
    }
    // Optional light peel: primes 1009..min(pbound, 4096) only when cofactor isn't huge
    if (x < (1ULL << 40)) {
        for (uint32_t p : primes_65k()) {
            if (p <= 997) continue;
            if (static_cast<uint64_t>(p) > pbound || static_cast<uint64_t>(p) > 4096) break;
            if (static_cast<uint64_t>(p) * p > x) break;
            if (x % p == 0) {
                int c = 0;
                while (x % p == 0) {
                    x /= p;
                    ++c;
                }
                fs.emplace_back(p, c);
                if (x == 1) {
                    cof = 1;
                    return true;
                }
                if (x <= pbound && is_prime(x)) {
                    fs.emplace_back(x, 1);
                    cof = 1;
                    return true;
                }
            }
        }
        cof = x;
    }
    return false;
}

inline bool find_smooth_offset(
    uint64_t t,
    uint64_t vlim,
    int rmax,
    uint64_t pbound,
    SmoothHit &out,
    std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max()
) {
    SmoothHit best;
    bool ok = false;
    // Prefer multiples of small primes: scan r but bail early on good hits.
    for (int r = 0; r <= rmax; ++r) {
        if ((r & 31) == 0 && std::chrono::steady_clock::now() > deadline) break;
        for (int s = 0; s < (r == 0 ? 1 : 2); ++s) {
            uint64_t v = 0;
            char sgn = '+';
            if (s == 0) {
                if (t <= static_cast<uint64_t>(r)) continue;
                v = t - static_cast<uint64_t>(r);
                sgn = '+';
            } else {
                if (t > vlim - static_cast<uint64_t>(r)) continue;
                v = t + static_cast<uint64_t>(r);
                sgn = '-';
            }
            std::vector<std::pair<uint64_t, int>> fs;
            uint64_t cof = 0;
            if (!trial_factor_upto(v, pbound, fs, cof)) continue;
            int mb = 0;
            for (auto &[p, e] : fs) mb = std::max(mb, 64 - __builtin_clzll(p));
            SmoothHit hit;
            hit.r = static_cast<uint64_t>(r);
            hit.sgn = sgn;
            hit.smooth = v;
            hit.fs = std::move(fs);
            hit.max_pbits = mb;
            if (!ok || hit.max_pbits < best.max_pbits ||
                (hit.max_pbits == best.max_pbits && hit.r < best.r)) {
                best = std::move(hit);
                ok = true;
            }
            if (ok && best.max_pbits <= 14) {
                out = std::move(best);
                return true;
            }
        }
        if (ok && best.max_pbits <= 16 && r >= 64) break;
        if (ok && best.max_pbits <= 20 && r >= 256) break;
    }
    if (!ok) return false;
    out = std::move(best);
    return true;
}

inline bool solve_bilinear(
    const std::vector<uint64_t> &starts,
    const std::vector<uint64_t> &targets,
    uint64_t vlim,
    int n_reg,
    std::vector<Inst> &out_prog,
    std::chrono::steady_clock::time_point deadline
) {
    std::vector<uint64_t> uniq = targets;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    if (uniq.empty() || n_reg < 8) return false;

    std::vector<uint64_t> regs(n_reg, 0);
    std::vector<uint8_t> valid(n_reg, 0);
    std::unordered_map<uint64_t, int> at;
    std::unordered_set<uint64_t> pinned;
    std::vector<Inst> prog;
    prog.reserve(uniq.size() * 6);

    auto rebind = [&](int r, uint64_t v) {
        if (valid[r]) {
            auto it = at.find(regs[r]);
            if (it != at.end() && it->second == r) at.erase(it);
        }
        regs[r] = v;
        valid[r] = 1;
        at[v] = r;
    };

    for (int i = 0; i < static_cast<int>(starts.size()) && i < n_reg; ++i) {
        regs[i] = starts[i];
        valid[i] = 1;
        at[starts[i]] = i;
        pinned.insert(starts[i]);
    }

    auto alloc_dest = [&](int keep_a, int keep_b) -> int {
        for (int r = 0; r < n_reg; ++r)
            if (!valid[r]) return r;
        // Prefer unpinned non-operands. Never clobber the canonical register of a
        // pinned value; stale duplicate copies are fair game.
        for (int r = 0; r < n_reg; ++r) {
            if (r == keep_a || r == keep_b) continue;
            auto it = at.find(regs[r]);
            const bool canonical = it != at.end() && it->second == r;
            if (!canonical) return r;
            if (!pinned.count(regs[r])) return r;
        }
        return -1;
    };

    auto emit_op = [&](char op, int i, int j) -> int {
        if (i < 0 || j < 0 || !valid[i] || !valid[j]) return -1;
        uint64_t res = 0;
        if (!eval_op(op, regs[i], regs[j], vlim, res)) return -1;
        int d = alloc_dest(i, j);
        if (d < 0) return -1;
        prog.push_back({op, i, j, d});
        rebind(d, res);
        return d;
    };

    auto live = [&](uint64_t v) -> int {
        auto it = at.find(v);
        if (it != at.end() && valid[it->second] && regs[it->second] == v) return it->second;
        return -1;
    };

    auto ensure_one = [&]() -> int {
        int r = live(1);
        if (r >= 0) return r;
        for (int i = 0; i < n_reg; ++i) {
            if (!valid[i] || regs[i] < 1) continue;
            int d = emit_op('/', i, i);
            if (d >= 0) {
                pinned.insert(1);
                return d;
            }
        }
        return -1;
    };

    std::unordered_set<uint64_t> ensuring;
    std::unordered_map<uint64_t, SmoothHit> plan_by_t;
    std::function<int(uint64_t, int)> ensure;

    // Build small x <= 256 from pinned digits without recursion blow-ups.
    auto ensure_small = [&](uint64_t x) -> int {
        int r = live(x);
        if (r >= 0) return r;
        if (x == 1) return ensure_one();
        // try 1-op from live
        for (int i = 0; i < n_reg; ++i) {
            if (!valid[i]) continue;
            uint64_t a = regs[i], out = 0;
            if (eval_op('+', a, a, vlim, out) && out == x) {
                int d = emit_op('+', i, i);
                if (d >= 0) return d;
            }
            if (eval_op('*', a, a, vlim, out) && out == x) {
                int d = emit_op('*', i, i);
                if (d >= 0) return d;
            }
        }
        for (int i = 0; i < n_reg; ++i) {
            if (!valid[i]) continue;
            for (int j = i; j < n_reg; ++j) {
                if (!valid[j]) continue;
                uint64_t a = regs[i], b = regs[j], out = 0;
                for (char op : {'+', '*', '-', '/'}) {
                    if (eval_op(op, a, b, vlim, out) && out == x) {
                        int d = emit_op(op, i, j);
                        if (d >= 0) return d;
                    }
                    if (i != j && eval_op(op, b, a, vlim, out) && out == x) {
                        int d = emit_op(op, j, i);
                        if (d >= 0) return d;
                    }
                }
            }
        }
        // increment from nearest smaller live value
        int one = ensure_one();
        if (one < 0) return -1;
        uint64_t cur = 1;
        int cr = one;
        pinned.insert(1);
        while (cur < x) {
            if (cur <= x / 2) {
                int d = emit_op('+', cr, cr);
                if (d < 0) return -1;
                cr = d;
                cur = regs[cr];
            } else {
                one = ensure_one();
                int d = emit_op('+', cr, one);
                if (d < 0) return -1;
                cr = d;
                cur = regs[cr];
            }
            if (cur == x) {
                if (x <= 16) pinned.insert(x);
                return cr;
            }
            if (cur > x) return -1;
        }
        return live(x);
    };

    // Horner base-10 for unsplittable medium primes (rare path).
    auto ensure_horner = [&](uint64_t x) -> int {
        int r0 = live(x);
        if (r0 >= 0) return r0;
        constexpr uint64_t BASE = 10;
        int br = ensure_small(BASE);
        if (br < 0) return -1;
        pinned.insert(BASE);
        std::vector<uint64_t> digits;
        for (uint64_t tmp = x; tmp; tmp /= BASE) digits.push_back(tmp % BASE);
        std::reverse(digits.begin(), digits.end());
        if (digits.empty() || digits[0] == 0) return -1;
        int acc = ensure_small(digits[0]);
        if (acc < 0) return -1;
        uint64_t acc_v = digits[0];
        auto pin_tmp = [&](uint64_t v) {
            if (v > 16) pinned.insert(v);
        };
        auto unpin_tmp = [&](uint64_t v) {
            if (v > 16) pinned.erase(v);
        };
        pin_tmp(acc_v);
        for (size_t i = 1; i < digits.size(); ++i) {
            acc = live(acc_v);
            br = live(BASE);
            if (acc < 0 || br < 0) {
                unpin_tmp(acc_v);
                return -1;
            }
            int np = emit_op('*', acc, br);
            if (np < 0) {
                unpin_tmp(acc_v);
                return -1;
            }
            unpin_tmp(acc_v);
            acc = np;
            acc_v = regs[acc];
            pin_tmp(acc_v);
            if (digits[i] > 0) {
                int dr = ensure_small(digits[i]);
                acc = live(acc_v);
                if (dr < 0 || acc < 0) {
                    unpin_tmp(acc_v);
                    return -1;
                }
                int ns = emit_op('+', acc, dr);
                if (ns < 0) {
                    unpin_tmp(acc_v);
                    return -1;
                }
                unpin_tmp(acc_v);
                acc = ns;
                acc_v = regs[acc];
                pin_tmp(acc_v);
            }
        }
        if (acc >= 0 && regs[acc] == x) {
            unpin_tmp(x);  // caller may re-pin if needed
            return acc;
        }
        unpin_tmp(acc_v);
        return -1;
    };

    ensure = [&](uint64_t x, int depth) -> int {
        if (x < 1 || x > vlim) return -1;
        int r = live(x);
        if (r >= 0) return r;
        if (std::chrono::steady_clock::now() > deadline) return -1;
        if (prog.size() > 3800) return -1;
        if (ensuring.count(x)) return -1;
        ensuring.insert(x);
        auto done = [&](int v) {
            ensuring.erase(x);
            return v;
        };

        if (x <= 256) return done(ensure_small(x));

        // Live 1-op/2-op
        for (int i = 0; i < n_reg; ++i) {
            if (!valid[i]) continue;
            uint64_t a = regs[i], out = 0;
            if (eval_op('+', a, a, vlim, out) && out == x) {
                int d = emit_op('+', i, i);
                if (d >= 0) return done(d);
            }
            if (eval_op('*', a, a, vlim, out) && out == x) {
                int d = emit_op('*', i, i);
                if (d >= 0) return done(d);
            }
        }

        // Medium primes: Horner directly (avoid re-running smooth search)
        if (x > 256 && x <= 65535 && is_prime(x)) {
            return done(ensure_horner(x));
        }

        // Smooth-offset synthesis (primary) — prefer cached puzzle plans
        if (depth > 0) {
            SmoothHit hit;
            bool have_hit = false;
            auto pit = plan_by_t.find(x);
            if (pit != plan_by_t.end() && !pit->second.fs.empty()) {
                hit = pit->second;
                have_hit = true;
            } else {
                int rmax = (x >= (1ULL << 50)) ? 128 : 64;
                have_hit = find_smooth_offset(x, vlim, rmax, 4096ULL, hit, deadline) &&
                           hit.max_pbits <= 16;
            }
            if (have_hit) {
                // Materialize primes then multiply
                int acc = -1;
                uint64_t acc_v = 1;
                bool ok = true;
                for (auto &[p, e] : hit.fs) {
                    int pr = ensure(p, 1);
                    if (pr < 0) {
                        ok = false;
                        break;
                    }
                    pinned.insert(p);
                    uint64_t pe = 1;
                    int pe_r = -1;
                    for (int k = 0; k < e; ++k) {
                        if (pe == 1) {
                            pe = p;
                            pe_r = live(p);
                            if (pe_r < 0) {
                                ok = false;
                                break;
                            }
                            pinned.insert(pe);
                        } else {
                            pe_r = live(pe);
                            pr = live(p);
                            if (pe_r < 0 || pr < 0) {
                                ok = false;
                                break;
                            }
                            int d = emit_op('*', pe_r, pr);
                            if (d < 0) {
                                ok = false;
                                break;
                            }
                            pinned.erase(pe);
                            pe = regs[d];
                            pe_r = d;
                            pinned.insert(pe);
                        }
                    }
                    if (p > 16) pinned.erase(p);
                    if (!ok) break;
                    if (acc_v == 1) {
                        acc = pe_r;
                        acc_v = pe;
                        pinned.insert(acc_v);
                    } else {
                        acc = live(acc_v);
                        pe_r = live(pe);
                        if (acc < 0 || pe_r < 0) {
                            ok = false;
                            break;
                        }
                        int d = emit_op('*', acc, pe_r);
                        if (d < 0) {
                            ok = false;
                            break;
                        }
                        pinned.erase(acc_v);
                        if (pe != acc_v) pinned.erase(pe);
                        acc = d;
                        acc_v = regs[d];
                        pinned.insert(acc_v);
                    }
                }
                if (ok && acc >= 0 && acc_v == hit.smooth) {
                    if (hit.r == 0) {
                        if (hit.smooth > 16) pinned.erase(hit.smooth);
                        return done(acc);
                    }
                    pinned.insert(hit.smooth);
                    int nr = ensure(hit.r, 1);
                    acc = live(hit.smooth);
                    nr = (nr >= 0) ? live(hit.r) : -1;
                    if (nr >= 0 && acc >= 0) {
                        int nt = emit_op(hit.sgn, acc, nr);
                        if (hit.smooth > 16) pinned.erase(hit.smooth);
                        if (nt >= 0 && regs[nt] == x) return done(nt);
                    } else {
                        if (hit.smooth > 16) pinned.erase(hit.smooth);
                    }
                } else if (have_hit) {
                    // drop any leftover temp pins from a partial product
                    if (acc_v > 16) pinned.erase(acc_v);
                }
            }

            // Balanced A·B split as secondary
            int bits = 64 - __builtin_clzll(x);
            int cap = (bits + 1) / 2 + 3;
            BilinSplit sp;
            std::unordered_set<uint64_t> have_live;
            for (auto &kv : at)
                if (valid[kv.second] && regs[kv.second] == kv.first) have_live.insert(kv.first);
            if (false && prog.size() < 2000 && search_offset_split(x, vlim, cap, 32, have_live, sp)) {
                pinned.insert(sp.A);
                int na = ensure(sp.A, depth - 1);
                int nb = ensure(sp.B, depth - 1);
                na = (na >= 0) ? live(sp.A) : -1;
                nb = (nb >= 0) ? live(sp.B) : -1;
                if (na < 0 && sp.A > 0) na = ensure(sp.A, depth - 1);
                if (nb < 0 && sp.B > 0) nb = ensure(sp.B, depth - 1);
                if (na >= 0 && nb >= 0) {
                    int np = emit_op('*', na, nb);
                    if (np >= 0) {
                        if (sp.r == 0 && regs[np] == x) {
                            if (sp.A > 256) pinned.erase(sp.A);
                            return done(np);
                        }
                        if (sp.r > 0) {
                            uint64_t pv = 0;
                            if (eval_op('*', sp.A, sp.B, vlim, pv)) {
                                int nr = ensure(sp.r, 1);
                                np = live(pv);
                                nr = (nr >= 0) ? live(sp.r) : -1;
                                if (np >= 0 && nr >= 0) {
                                    int nt = emit_op(sp.sgn, np, nr);
                                    if (nt >= 0 && regs[nt] == x) {
                                        if (sp.A > 256) pinned.erase(sp.A);
                                        return done(nt);
                                    }
                                }
                            }
                        }
                    }
                }
                if (sp.A > 256) pinned.erase(sp.A);
            }
        }

        return done(ensure_horner(x));
    };

    // Seed digits + small primes used by smooth hits
    if (ensure_one() < 0) return false;
    for (uint64_t s : {2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 7ULL, 8ULL, 9ULL, 10ULL, 11ULL, 12ULL, 13ULL, 14ULL, 15ULL, 16ULL}) {
        if (s > vlim) continue;
        int r = ensure_small(s);
        if (r >= 0) pinned.insert(s);
    }

    // Mine smooth plans + pin frequent primes
    std::unordered_map<uint64_t, int> prime_freq;
    std::vector<SmoothHit> plans(uniq.size());
    for (size_t i = 0; i < uniq.size(); ++i) {
        if (std::chrono::steady_clock::now() > deadline) break;
        SmoothHit hit;
        int bits = 64 - __builtin_clzll(uniq[i]);
        int rmax = bits >= 50 ? 256 : 128;
        if (find_smooth_offset(uniq[i], vlim, rmax, 4096ULL, hit, deadline)) {
            plans[i] = hit;
            plan_by_t[uniq[i]] = hit;
            for (auto &[p, e] : hit.fs) prime_freq[p] += e;
        }
    }
    std::vector<std::pair<int, uint64_t>> prank;
    for (auto &[p, c] : prime_freq)
        if (p > 64 && p <= 4096) prank.emplace_back(c, p);
    std::sort(prank.rbegin(), prank.rend());
    for (size_t i = 0; i < prank.size() && i < 8; ++i) {
        ensure(prank[i].second, 1);  // warm pool, do not pin
    }

    std::vector<uint64_t> order = uniq;
    std::sort(order.rbegin(), order.rend());
    for (uint64_t t : order) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        if (live(t) >= 0) continue;
        if (ensure(t, 3) < 0) return false;
    }

    if (!verify_program_cpp(starts, targets, vlim, n_reg, prog)) return false;
    out_prog = std::move(prog);
    return true;
}


// Streaming prime-product / smooth-offset latent solver for multiplicative & shared.
inline bool solve_latent_dag(
    const std::vector<uint64_t> &starts,
    const std::vector<uint64_t> &targets,
    uint64_t vlim,
    int n_reg,
    std::vector<Inst> &out_prog,
    std::chrono::steady_clock::time_point deadline
) {
    // Reuse bilinear streaming engine: exact factors are a special case of smooth
    // hits with r=0. First try exact factorization plans, then fall back to bilinear.
    std::vector<uint64_t> uniq = targets;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    if (uniq.empty() || n_reg < 8) return false;

    // Pre-build exact factor plans into a temporary map by injecting into bilinear
    // via a dedicated pass: synthesize each target from factorize(t) with the same
    // register machine as bilinear by calling solve_bilinear first (smooth-biased),
    // then try a tighter exact-factor streaming build.

    std::vector<uint64_t> regs(n_reg, 0);
    std::vector<uint8_t> valid(n_reg, 0);
    std::unordered_map<uint64_t, int> at;
    std::unordered_set<uint64_t> pinned;
    std::vector<Inst> prog;
    prog.reserve(uniq.size() * 5);

    auto rebind = [&](int r, uint64_t v) {
        if (valid[r]) {
            auto it = at.find(regs[r]);
            if (it != at.end() && it->second == r) at.erase(it);
        }
        regs[r] = v;
        valid[r] = 1;
        at[v] = r;
    };
    for (int i = 0; i < static_cast<int>(starts.size()) && i < n_reg; ++i) {
        regs[i] = starts[i];
        valid[i] = 1;
        at[starts[i]] = i;
        pinned.insert(starts[i]);
    }
    auto live = [&](uint64_t v) -> int {
        auto it = at.find(v);
        if (it != at.end() && valid[it->second] && regs[it->second] == v) return it->second;
        return -1;
    };
    auto alloc_dest = [&](int keep_a, int keep_b) -> int {
        for (int r = 0; r < n_reg; ++r)
            if (!valid[r]) return r;
        for (int r = 0; r < n_reg; ++r) {
            if (r == keep_a || r == keep_b) continue;
            auto it = at.find(regs[r]);
            const bool canonical = it != at.end() && it->second == r;
            if (!canonical || !pinned.count(regs[r])) return r;
        }
        return -1;
    };
    auto emit_op = [&](char op, int i, int j) -> int {
        if (i < 0 || j < 0 || !valid[i] || !valid[j]) return -1;
        uint64_t res = 0;
        if (!eval_op(op, regs[i], regs[j], vlim, res)) return -1;
        int d = alloc_dest(i, j);
        if (d < 0) return -1;
        prog.push_back({op, i, j, d});
        rebind(d, res);
        return d;
    };
    auto ensure_one = [&]() -> int {
        int r = live(1);
        if (r >= 0) return r;
        for (int i = 0; i < n_reg; ++i) {
            if (valid[i] && regs[i] >= 1) {
                int d = emit_op('/', i, i);
                if (d >= 0) {
                    pinned.insert(1);
                    return d;
                }
            }
        }
        return -1;
    };
    std::function<int(uint64_t)> ensure_horner;
    std::function<int(uint64_t)> ensure_val;

    auto ensure_small = [&](uint64_t x) -> int {
        int r = live(x);
        if (r >= 0) return r;
        if (x == 1) return ensure_one();
        for (int i = 0; i < n_reg; ++i) {
            if (!valid[i]) continue;
            uint64_t a = regs[i], out = 0;
            if (eval_op('+', a, a, vlim, out) && out == x) {
                int d = emit_op('+', i, i);
                if (d >= 0) return d;
            }
            if (eval_op('*', a, a, vlim, out) && out == x) {
                int d = emit_op('*', i, i);
                if (d >= 0) return d;
            }
        }
        for (int i = 0; i < n_reg; ++i) {
            if (!valid[i]) continue;
            for (int j = i; j < n_reg; ++j) {
                if (!valid[j]) continue;
                uint64_t a = regs[i], b = regs[j], out = 0;
                for (char op : {'+', '*', '-', '/'}) {
                    if (eval_op(op, a, b, vlim, out) && out == x) {
                        int d = emit_op(op, i, j);
                        if (d >= 0) return d;
                    }
                    if (i != j && eval_op(op, b, a, vlim, out) && out == x) {
                        int d = emit_op(op, j, i);
                        if (d >= 0) return d;
                    }
                }
            }
        }
        int one = ensure_one();
        if (one < 0) return -1;
        uint64_t cur = 1;
        int cr = one;
        while (cur < x) {
            if (cur <= x / 2) {
                int d = emit_op('+', cr, cr);
                if (d < 0) return -1;
                cr = d;
                cur = regs[cr];
            } else {
                one = ensure_one();
                int d = emit_op('+', cr, one);
                if (d < 0) return -1;
                cr = d;
                cur = regs[cr];
            }
            if (cur == x) {
                if (x <= 16) pinned.insert(x);
                return cr;
            }
            if (cur > x) return -1;
        }
        return live(x);
    };

    ensure_horner = [&](uint64_t x) -> int {
        int r0 = live(x);
        if (r0 >= 0) return r0;
        constexpr uint64_t BASE = 10;
        if (ensure_small(BASE) < 0) return -1;
        pinned.insert(BASE);
        std::vector<uint64_t> digits;
        for (uint64_t tmp = x; tmp; tmp /= BASE) digits.push_back(tmp % BASE);
        std::reverse(digits.begin(), digits.end());
        if (digits.empty() || digits[0] == 0) return -1;
        int acc = ensure_small(digits[0]);
        if (acc < 0) return -1;
        uint64_t acc_v = digits[0];
        auto pin_tmp = [&](uint64_t v) { if (v > 16) pinned.insert(v); };
        auto unpin_tmp = [&](uint64_t v) { if (v > 16) pinned.erase(v); };
        pin_tmp(acc_v);
        for (size_t i = 1; i < digits.size(); ++i) {
            acc = live(acc_v);
            int br = live(BASE);
            if (acc < 0 || br < 0) { unpin_tmp(acc_v); return -1; }
            int np = emit_op('*', acc, br);
            if (np < 0) { unpin_tmp(acc_v); return -1; }
            unpin_tmp(acc_v);
            acc = np; acc_v = regs[acc]; pin_tmp(acc_v);
            if (digits[i] > 0) {
                int dr = ensure_small(digits[i]);
                acc = live(acc_v);
                if (dr < 0 || acc < 0) { unpin_tmp(acc_v); return -1; }
                int ns = emit_op('+', acc, dr);
                if (ns < 0) { unpin_tmp(acc_v); return -1; }
                unpin_tmp(acc_v);
                acc = ns; acc_v = regs[acc]; pin_tmp(acc_v);
            }
        }
        if (acc >= 0 && regs[acc] == x) { unpin_tmp(x); return acc; }
        unpin_tmp(acc_v);
        return -1;
    };

    std::unordered_set<uint64_t> ensuring;
    ensure_val = [&](uint64_t x) -> int {
        if (x < 1 || x > vlim) return -1;
        int r = live(x);
        if (r >= 0) return r;
        if (std::chrono::steady_clock::now() > deadline) return -1;
        if (prog.size() > 3800) return -1;
        if (ensuring.count(x)) return -1;
        ensuring.insert(x);
        auto done = [&](int v) { ensuring.erase(x); return v; };
        if (x <= 256) return done(ensure_small(x));
        if (x <= 65535 && is_prime(x)) return done(ensure_horner(x));

        // Exact factorization product
        auto fs = factorize(x);
        if (!fs.empty() && !(fs.size() == 1 && fs[0].second == 1 && fs[0].first == x && x > 65535)) {
            // Build from prime powers
            bool ok = true;
            int acc = -1;
            uint64_t acc_v = 1;
            for (auto &[p, e] : fs) {
                int pr = (p <= 256) ? ensure_small(p) : ensure_val(p);
                if (pr < 0) { ok = false; break; }
                pinned.insert(p);
                uint64_t pe = 1;
                int pe_r = -1;
                for (int k = 0; k < e; ++k) {
                    if (pe == 1) {
                        pe = p; pe_r = live(p);
                        if (pe_r < 0) { ok = false; break; }
                        pinned.insert(pe);
                    } else {
                        pe_r = live(pe); pr = live(p);
                        if (pe_r < 0 || pr < 0) { ok = false; break; }
                        int d = emit_op('*', pe_r, pr);
                        if (d < 0) { ok = false; break; }
                        pinned.erase(pe);
                        pe = regs[d]; pe_r = d; pinned.insert(pe);
                    }
                }
                if (p > 16) pinned.erase(p);
                if (!ok) break;
                if (acc_v == 1) {
                    acc = pe_r; acc_v = pe; pinned.insert(acc_v);
                } else {
                    acc = live(acc_v); pe_r = live(pe);
                    if (acc < 0 || pe_r < 0) { ok = false; break; }
                    int d = emit_op('*', acc, pe_r);
                    if (d < 0) { ok = false; break; }
                    pinned.erase(acc_v);
                    if (pe != acc_v) pinned.erase(pe);
                    acc = d; acc_v = regs[d]; pinned.insert(acc_v);
                }
            }
            if (ok && acc >= 0 && acc_v == x) {
                if (x > 16) pinned.erase(x);
                return done(acc);
            }
            if (acc_v > 16) pinned.erase(acc_v);
        }

        // Large prime or hard: Horner
        return done(ensure_horner(x));
    };

    if (ensure_one() < 0) return false;
    for (uint64_t s : {2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 7ULL, 8ULL, 9ULL, 10ULL, 11ULL, 12ULL, 13ULL, 14ULL, 15ULL, 16ULL}) {
        if (ensure_small(s) >= 0) pinned.insert(s);
    }

    // Warm frequent small primes across targets
    std::unordered_map<uint64_t, int> pf;
    std::vector<std::vector<std::pair<uint64_t, int>>> tfs(uniq.size());
    for (size_t i = 0; i < uniq.size(); ++i) {
        if (std::chrono::steady_clock::now() > deadline) break;
        tfs[i] = factorize(uniq[i]);
        for (auto &[p, e] : tfs[i]) pf[p] += e;
    }
    std::vector<std::pair<int, uint64_t>> prank;
    for (auto &[p, c] : pf)
        if (p > 16 && p <= 4096) prank.emplace_back(c, p);
    std::sort(prank.rbegin(), prank.rend());
    for (size_t i = 0; i < prank.size() && i < 12; ++i) ensure_val(prank[i].second);

    std::vector<uint64_t> order = uniq;
    std::sort(order.rbegin(), order.rend());
    for (uint64_t t : order) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        if (live(t) >= 0) continue;
        if (ensure_val(t) < 0) return false;
    }
    if (!verify_program_cpp(starts, targets, vlim, n_reg, prog)) return false;
    out_prog = std::move(prog);
    return true;
}
