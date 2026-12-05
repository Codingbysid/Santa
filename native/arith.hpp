#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace santa {

struct Inst {
    char op;
    int i;
    int j;
    int d;
};

inline bool eval_op(char op, uint64_t a, uint64_t b, uint64_t vlim, uint64_t &out) {
    switch (op) {
        case '+': {
            __uint128_t s = static_cast<__uint128_t>(a) + b;
            if (s < 1 || s > vlim) return false;
            out = static_cast<uint64_t>(s);
            return true;
        }
        case '-': {
            if (a <= b) return false;
            uint64_t d = a - b;
            if (d < 1 || d > vlim) return false;
            out = d;
            return true;
        }
        case '*': {
            __uint128_t p = static_cast<__uint128_t>(a) * b;
            if (p < 1 || p > vlim) return false;
            out = static_cast<uint64_t>(p);
            return true;
        }
        case '/': {
            if (b == 0 || (a % b) != 0) return false;
            uint64_t q = a / b;
            if (q < 1 || q > vlim) return false;
            out = q;
            return true;
        }
        default:
            return false;
    }
}

inline bool verify_program_cpp(
    const std::vector<uint64_t> &starts,
    const std::vector<uint64_t> &targets,
    uint64_t vlim,
    int n_reg,
    const std::vector<Inst> &prog
) {
    if (prog.size() > 4096) return false;
    std::vector<uint64_t> regs(n_reg, 0);
    std::vector<uint8_t> valid(n_reg, 0);
    for (size_t i = 0; i < starts.size(); ++i) {
        if (i >= static_cast<size_t>(n_reg)) return false;
        regs[i] = starts[i];
        valid[i] = 1;
    }

    std::vector<uint64_t> uniq_targets = targets;
    std::sort(uniq_targets.begin(), uniq_targets.end());
    uniq_targets.erase(std::unique(uniq_targets.begin(), uniq_targets.end()), uniq_targets.end());

    std::vector<uint8_t> cov(uniq_targets.size(), 0);
    size_t cov_count = 0;
    auto mark_val = [&](uint64_t v) {
        auto it = std::lower_bound(uniq_targets.begin(), uniq_targets.end(), v);
        if (it != uniq_targets.end() && *it == v) {
            size_t idx = static_cast<size_t>(it - uniq_targets.begin());
            if (!cov[idx]) {
                cov[idx] = 1;
                ++cov_count;
            }
        }
    };

    for (uint64_t sv : starts) mark_val(sv);

    for (const auto &inst : prog) {
        if (inst.i < 0 || inst.i >= n_reg || inst.j < 0 || inst.j >= n_reg || inst.d < 0 || inst.d >= n_reg)
            return false;
        if (!valid[inst.i] || !valid[inst.j]) return false;
        uint64_t res = 0;
        if (!eval_op(inst.op, regs[inst.i], regs[inst.j], vlim, res)) return false;
        regs[inst.d] = res;
        valid[inst.d] = 1;
        mark_val(res);
    }

    return cov_count == uniq_targets.size();
}

// ---------------------------------------------------------------------------
// 64-bit Deterministic Miller-Rabin & Pollard-Brent Rho
// ---------------------------------------------------------------------------

inline uint64_t mulmod(uint64_t a, uint64_t b, uint64_t m) {
    return static_cast<uint64_t>((static_cast<__uint128_t>(a) * b) % m);
}

inline uint64_t powmod(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t res = 1;
    a %= m;
    while (e > 0) {
        if (e & 1) res = mulmod(res, a, m);
        a = mulmod(a, a, m);
        e >>= 1;
    }
    return res;
}

inline bool is_prime(uint64_t n) {
    if (n < 2) return false;
    static constexpr uint64_t small_p[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : small_p) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    if (n < 41 * 41) return true;

    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1) == 0) {
        d >>= 1;
        ++s;
    }

    static constexpr uint64_t bases[] = {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};
    for (uint64_t a : bases) {
        if (a % n == 0) continue;
        uint64_t x = powmod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mulmod(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

inline const std::vector<uint32_t> &primes_1000() {
    static const std::vector<uint32_t> primes = []() {
        std::vector<uint32_t> ps;
        std::array<bool, 1001> isp{};
        isp.fill(true);
        isp[0] = isp[1] = false;
        for (int p = 2; p <= 1000; ++p) {
            if (isp[p]) {
                ps.push_back(static_cast<uint32_t>(p));
                for (int q = p * p; q <= 1000; q += p) isp[q] = false;
            }
        }
        return ps;
    }();
    return primes;
}

inline uint64_t pollard_rho(uint64_t n) {
    if ((n & 1ULL) == 0) return 2;
    uint64_t seed = 0x9e3779b97f4a7c15ULL ^ n;
    auto next_rng = [&]() -> uint64_t {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return seed;
    };

    while (true) {
        uint64_t c = (next_rng() % (n - 1)) + 1;
        uint64_t y = (next_rng() % (n - 1)) + 1;
        uint64_t m = 128;
        uint64_t g = 1, r = 1, q = 1;
        uint64_t ys = y, x = y;
        auto f = [&](uint64_t v) -> uint64_t {
            uint64_t sq = mulmod(v, v, n) + c;
            return sq >= n ? sq - n : sq;
        };

        while (g == 1) {
            x = y;
            for (uint64_t i = 0; i < r; ++i) y = f(y);
            uint64_t k = 0;
            while (k < r && g == 1) {
                ys = y;
                uint64_t lim = std::min(m, r - k);
                for (uint64_t i = 0; i < lim; ++i) {
                    y = f(y);
                    uint64_t diff = x > y ? x - y : y - x;
                    q = mulmod(q, diff, n);
                }
                g = std::gcd(q, n);
                k += m;
            }
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = f(ys);
                uint64_t diff = x > ys ? x - ys : ys - x;
                g = std::gcd(diff, n);
            } while (g == 1);
        }
        if (g != n) return g;
    }
}

inline std::vector<std::pair<uint64_t, int>> factorize(uint64_t n) {
    if (n <= 1) return {};
    thread_local std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, int>>> cache;
    auto it = cache.find(n);
    if (it != cache.end()) return it->second;

    uint64_t orig = n;
    std::vector<std::pair<uint64_t, int>> res;

    for (uint32_t p : primes_1000()) {
        if (static_cast<uint64_t>(p) * p > n) break;
        if (n % p == 0) {
            int cnt = 0;
            while (n % p == 0) {
                n /= p;
                ++cnt;
            }
            res.emplace_back(p, cnt);
        }
    }

    if (n > 1) {
        std::vector<uint64_t> stk{n};
        std::vector<uint64_t> big;
        while (!stk.empty()) {
            uint64_t m = stk.back();
            stk.pop_back();
            if (m <= 1) continue;
            if (is_prime(m)) {
                big.push_back(m);
            } else {
                uint64_t d = pollard_rho(m);
                stk.push_back(d);
                stk.push_back(m / d);
            }
        }
        std::sort(big.begin(), big.end());
        for (uint64_t p : big) {
            if (!res.empty() && res.back().first == p) {
                res.back().second += 1;
            } else {
                res.emplace_back(p, 1);
            }
        }
    }
    if (cache.size() > 32768) cache.clear();
    cache.emplace(orig, res);
    return res;
}

// Fast smoothness / cofactor pre-filter: returns cofactor after stripping primes <= 1000
inline uint64_t strip_small_primes(uint64_t n, std::vector<std::pair<uint64_t, int>> &out) {
    out.clear();
    for (uint32_t p : primes_1000()) {
        if (static_cast<uint64_t>(p) * p > n) break;
        if (n % p == 0) {
            int cnt = 0;
            while (n % p == 0) {
                n /= p;
                ++cnt;
            }
            out.emplace_back(p, cnt);
        }
    }
    return n;
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Fast power-of-2 open-addressing hash map for non-zero uint64_t keys (0 = empty sentinel).
template <typename V>
struct FlatMap {
    std::vector<uint64_t> keys;
    std::vector<V> vals;
    size_t mask = 0;
    size_t sz = 0;

    void init(size_t expected) {
        size_t cap = 16;
        size_t need = expected * 2 + 16;
        while (cap < need) cap <<= 1;
        keys.assign(cap, 0ULL);
        vals.assign(cap, V{});
        mask = cap - 1;
        sz = 0;
    }

    void clear() {
        if (keys.empty()) {
            init(16);
        } else {
            std::fill(keys.begin(), keys.end(), 0ULL);
            sz = 0;
        }
    }

    void reserve(size_t expected) {
        if (keys.empty()) {
            init(expected);
            return;
        }
        if (expected * 2 + 16 > keys.size()) {
            rehash_to(expected * 2 + 16);
        }
    }

    size_t size() const { return sz; }

    void rehash_to(size_t min_cap) {
        size_t new_cap = 16;
        while (new_cap < min_cap) new_cap <<= 1;
        std::vector<uint64_t> old_k = std::move(keys);
        std::vector<V> old_v = std::move(vals);
        keys.assign(new_cap, 0ULL);
        vals.assign(new_cap, V{});
        mask = new_cap - 1;
        sz = 0;
        for (size_t i = 0; i < old_k.size(); ++i) {
            if (old_k[i] != 0ULL) {
                size_t idx = static_cast<size_t>(splitmix64(old_k[i])) & mask;
                while (keys[idx] != 0ULL) idx = (idx + 1) & mask;
                keys[idx] = old_k[i];
                vals[idx] = std::move(old_v[i]);
                ++sz;
            }
        }
    }

    bool emplace(uint64_t k, const V &v) {
        if (k == 0ULL) return false;
        if (keys.empty()) init(16);
        if ((sz + 1) * 2 > keys.size()) rehash_to(keys.size() * 2);
        size_t idx = static_cast<size_t>(splitmix64(k)) & mask;
        while (keys[idx] != 0ULL) {
            if (keys[idx] == k) return false;
            idx = (idx + 1) & mask;
        }
        keys[idx] = k;
        vals[idx] = v;
        ++sz;
        return true;
    }

    const V *find_ptr(uint64_t k) const {
        if (k == 0ULL || keys.empty()) return nullptr;
        size_t idx = static_cast<size_t>(splitmix64(k)) & mask;
        while (keys[idx] != 0ULL) {
            if (keys[idx] == k) return &vals[idx];
            idx = (idx + 1) & mask;
        }
        return nullptr;
    }

    bool count(uint64_t k) const { return find_ptr(k) != nullptr; }
};

struct CFConv {
    uint64_t p;
    uint64_t q;
};

// Continued-fraction convergents (p, q) of a / b (with a >= b > 0) up to max_q, max_p.
inline std::vector<CFConv> cf_convergents(uint64_t a, uint64_t b, uint64_t max_q, uint64_t max_p) {
    std::vector<CFConv> out;
    if (b == 0 || a < b) return out;
    __uint128_t p0 = 0, p1 = 1;
    __uint128_t q0 = 1, q1 = 0;
    uint64_t x = a, y = b;
    while (y > 0) {
        uint64_t q = x / y;
        __uint128_t p2 = static_cast<__uint128_t>(q) * p1 + p0;
        __uint128_t q2 = static_cast<__uint128_t>(q) * q1 + q0;
        if (q2 > max_q || p2 > max_p) break;
        out.push_back({static_cast<uint64_t>(p2), static_cast<uint64_t>(q2)});
        p0 = p1;
        p1 = p2;
        q0 = q1;
        q1 = q2;
        uint64_t rem = x % y;
        x = y;
        y = rem;
    }
    return out;
}

inline uint64_t isqrt_u64(uint64_t n) {
    if (n < 2) return n;
    uint64_t x = static_cast<uint64_t>(std::sqrt(static_cast<double>(n)));
    while ((static_cast<__uint128_t>(x) + 1) * (x + 1) <= n) ++x;
    while (static_cast<__uint128_t>(x) * x > n) --x;
    return x;
}

// ---------------------------------------------------------------------------
// Per-Basis Shortest-Chain Lookup Table for 1..cap (cap <= 32768)
// ---------------------------------------------------------------------------

struct SmallTable {
    uint64_t cap = 0;
    std::vector<uint8_t> cost;
    std::vector<char> op;
    std::vector<uint16_t> left;
    std::vector<uint16_t> right;
    std::vector<std::vector<uint16_t>> layers;

    void build(const std::vector<uint64_t> &basis_vals, uint64_t vlim) {
        cap = std::min<uint64_t>(32768ULL, vlim);
        cost.assign(cap + 1, 255);
        op.assign(cap + 1, 0);
        left.assign(cap + 1, 0);
        right.assign(cap + 1, 0);
        layers.assign(6, {});

        for (uint64_t v : basis_vals) {
            if (v >= 1 && v <= cap && cost[v] == 255) {
                cost[v] = 0;
                op[v] = 'I';
                layers[0].push_back(static_cast<uint16_t>(v));
            }
        }

        auto try_add = [&](uint32_t res, uint8_t c, char o, uint16_t a, uint16_t b) {
            if (res >= 1 && res <= cap && cost[res] > c) {
                cost[res] = c;
                op[res] = o;
                left[res] = a;
                right[res] = b;
                layers[c].push_back(static_cast<uint16_t>(res));
            }
        };

        auto expand_pair = [&](uint16_t a, uint16_t b, uint8_t c) {
            uint32_t sum = static_cast<uint32_t>(a) + b;
            if (sum <= cap) try_add(sum, c, '+', a, b);
            uint32_t prod = static_cast<uint32_t>(a) * b;
            if (prod <= cap) try_add(prod, c, '*', a, b);
            if (a > b) {
                try_add(a - b, c, '-', a, b);
            } else if (b > a) {
                try_add(b - a, c, '-', b, a);
            }
            if (a % b == 0) {
                try_add(a / b, c, '/', a, b);
            } else if (b % a == 0) {
                try_add(b / a, c, '/', b, a);
            }
        };

        // Level 1: (0, 0)
        for (size_t i = 0; i < layers[0].size(); ++i) {
            for (size_t j = i; j < layers[0].size(); ++j) {
                expand_pair(layers[0][i], layers[0][j], 1);
            }
        }
        // Level 2: (1, 0)
        for (uint16_t m : layers[1]) {
            for (uint16_t b : layers[0]) expand_pair(m, b, 2);
            if (static_cast<uint32_t>(m) + m <= cap) try_add(m + m, 2, '+', m, m);
            if (static_cast<uint32_t>(m) * m <= cap) try_add(static_cast<uint32_t>(m) * m, 2, '*', m, m);
        }
        // Level 3: (2, 0) and (1, 1)
        for (uint16_t m : layers[2]) {
            for (uint16_t b : layers[0]) expand_pair(m, b, 3);
        }
        size_t l1_cap = std::min<size_t>(layers[1].size(), 400);
        for (size_t i = 0; i < l1_cap; ++i) {
            for (size_t j = i; j < l1_cap; ++j) {
                expand_pair(layers[1][i], layers[1][j], 3);
            }
        }
        // Level 4: (3, 0) and bounded (2, 1)
        for (uint16_t m : layers[3]) {
            for (uint16_t b : layers[0]) expand_pair(m, b, 4);
        }
        size_t filled = layers[0].size() + layers[1].size() + layers[2].size() + layers[3].size() + layers[4].size();
        if (filled < cap) {
            size_t l1_sub = std::min<size_t>(layers[1].size(), 120);
            size_t l2_sub = std::min<size_t>(layers[2].size(), 1800);
            for (size_t i = 0; i < l2_sub; ++i) {
                uint16_t m2 = layers[2][i];
                for (size_t j = 0; j < l1_sub; ++j) {
                    expand_pair(m2, layers[1][j], 4);
                }
            }
        }
        // Level 5: (4, 0) for any sparse leftovers
        for (uint16_t m : layers[4]) {
            for (uint16_t b : layers[0]) expand_pair(m, b, 5);
        }
    }
};

}  // namespace santa
