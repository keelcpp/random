#include "keel/array.h"
#include "keel/complex.h"
#include "keel/format.h"
#include "keel/fs.h"
#include "keel/math.h"
#include "keel/random.h"
#include "keel/string.h"

using namespace keel::random;

namespace {

keel::i32 g_failures = 0;

void check(bool cond, const char* expr, keel::i32 line) {
    if (!cond) {
        keel::eprintln("FAIL [line {}]: {}", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct SampleStats {
    keel::f64 mean = 0.0;
    keel::f64 variance = 0.0;
    keel::f64 min_val = 0.0;
    keel::f64 max_val = 0.0;
};

template <typename Fn>
SampleStats collect_stats(keel::usize n, Fn&& fn) {
    keel::f64 mean = 0.0;
    keel::f64 m2 = 0.0;
    keel::f64 lo = 1e300;
    keel::f64 hi = -1e300;
    for (keel::usize i = 1; i <= n; ++i) {
        const keel::f64 x = keel::as<keel::f64>(fn());
        if (x < lo) lo = x;
        if (x > hi) hi = x;
        const keel::f64 delta = x - mean;
        mean += delta / keel::as<keel::f64>(i);
        m2 += delta * (x - mean);
    }
    return SampleStats{mean, m2 / keel::as<keel::f64>(n - 1), lo, hi};
}

void test_os_random() {
    keel::u8 empty[1] = {0xAA};
    CHECK(keel::random::os_random_bytes(keel::MutArrayRef<keel::u8>(empty, 0)).is_ok());
    CHECK(empty[0] == 0xAA);

    keel::u8 buf1[32] = {};
    keel::u8 buf2[32] = {};
    CHECK(keel::random::os_random_bytes(keel::MutArrayRef<keel::u8>(buf1, 32)).is_ok());
    CHECK(keel::random::os_random_bytes(keel::MutArrayRef<keel::u8>(buf2, 32)).is_ok());

    bool differs = false;
    bool any_nonzero = false;
    for (keel::usize i = 0; i < 32; ++i) {
        if (buf1[i] != buf2[i]) differs = true;
        if (buf1[i] != 0) any_nonzero = true;
    }
    CHECK(differs);
    CHECK(any_nonzero);

    auto r64_a = keel::random::os_random_u64();
    auto r64_b = keel::random::os_random_u64();
    CHECK(r64_a.is_ok() && r64_b.is_ok());
    CHECK(r64_a.value() != r64_b.value());

    auto r32 = keel::random::os_random_u32();
    CHECK(r32.is_ok());

    auto rng_res = keel::random::Xoshiro256PlusPlus::from_os();
    CHECK(rng_res.is_ok());
}

void test_prng_determinism() {
    // Constexpr check on SplitMix64 & Xoshiro256PlusPlus & Pcg32.
    constexpr keel::u64 c_sm = []() {
        keel::random::SplitMix64 sm(42ULL);
        return sm.next_u64();
    }();
    CHECK(c_sm != 0ULL);

    constexpr keel::u64 c_xo = []() {
        keel::random::Xoshiro256PlusPlus xo(12345ULL);
        return xo.next_u64();
    }();
    keel::random::Xoshiro256PlusPlus xo1(12345ULL);
    keel::random::Xoshiro256PlusPlus xo2(12345ULL);
    CHECK(xo1.next_u64() == c_xo);
    CHECK(xo2.next_u64() == c_xo);

    // Zero-state guard.
    keel::random::Xoshiro256PlusPlus xo_zero(0, 0, 0, 0);
    CHECK(xo_zero.next_u64() != 0ULL);

    // Jump produces distinct streams.
    keel::random::Xoshiro256PlusPlus j1(777ULL);
    keel::random::Xoshiro256PlusPlus j2 = j1;
    j2.jump();
    keel::random::Xoshiro256PlusPlus j3 = j1;
    j3.long_jump();
    const keel::u64 v1 = j1.next_u64();
    const keel::u64 v2 = j2.next_u64();
    const keel::u64 v3 = j3.next_u64();
    CHECK(v1 != v2 && v2 != v3 && v1 != v3);

    // PCG32 distinct streams.
    keel::random::Pcg32 p1(42ULL, 1ULL);
    keel::random::Pcg32 p2(42ULL, 1ULL);
    keel::random::Pcg32 p3(42ULL, 2ULL);
    CHECK(p1.next_u32() == p2.next_u32());
    CHECK(p1.next_u32() != p3.next_u32());
}

void test_mt19937_vectors() {
    // Canonical C++11 [rand.predef] requirement: 10000th draw of mt19937(5489) == 4123659995.
    keel::random::Mt19937 mt(5489u);
    keel::u32 first = mt.next_u32();
    CHECK(first == 3499211612u);
    keel::u32 ten_thousandth = first;
    for (keel::usize i = 1; i < 10000; ++i) {
        ten_thousandth = mt.next_u32();
    }
    CHECK(ten_thousandth == 4123659995u);

    // Canonical seed(5489): first 53-bit uniform == 0.8147236863931789.
    mt.seed(5489u);
    const keel::f64 u0 = mt.next_f64_open();
    CHECK(keel::abs(u0 - 0.8147236863931789) < 1e-15);

    // Reference mt19937ar.c init_by_array({0x123, 0x234, 0x345, 0x456}) vector.
    const keel::u32 init_keys[4] = {0x123u, 0x234u, 0x345u, 0x456u};
    mt.seed_array(keel::ArrayRef<keel::u32>(init_keys, 4));
    CHECK(mt.next_u32() == 1067595299u);
    CHECK(mt.next_u32() == 955945823u);
    CHECK(mt.next_u32() == 477289528u);

    // State save & restore round-trip.
    keel::u32 state[keel::random::Mt19937::kStateSize] = {};
    CHECK(!mt.get_state(keel::MutArrayRef<keel::u32>(state, 10)).is_ok());
    const auto idx_res = mt.get_state(keel::MutArrayRef<keel::u32>(state, keel::random::Mt19937::kStateSize));
    CHECK(idx_res.is_ok());
    const keel::usize idx = *idx_res;
    const keel::u32 next_a = mt.next_u32();
    const keel::f64 next_f = mt.next_f64_open();

    keel::random::Mt19937 mt_restored;
    CHECK(!mt_restored.set_state(keel::ArrayRef<keel::u32>(state, 10), idx).is_ok());
    CHECK(!mt_restored.set_state(keel::ArrayRef<keel::u32>(state, keel::random::Mt19937::kStateSize), 999).is_ok());
    CHECK(mt_restored.set_state(keel::ArrayRef<keel::u32>(state, keel::random::Mt19937::kStateSize), idx).is_ok());
    CHECK(mt_restored.next_u32() == next_a);
    CHECK(mt_restored.next_f64_open() == next_f);

    // All-zero state guard: never stays stuck at 0.
    keel::u32 zeros[keel::random::Mt19937::kStateSize] = {};
    CHECK(mt_restored.set_state(keel::ArrayRef<keel::u32>(zeros, keel::random::Mt19937::kStateSize), 0).is_ok());
    bool nonzero = false;
    for (keel::usize i = 0; i < 16; ++i) {
        if (mt_restored.next_u32() != 0u) nonzero = true;
    }
    CHECK(nonzero);
}

struct MinimalUrbg32 {
    keel::u32 s = 0x12345678u;
    keel::u32 operator()() noexcept {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
};

void test_minimal_urbg_interop() {
    MinimalUrbg32 g;
    const keel::f64 u = keel::random::uniform_f64(g);
    CHECK(u >= 0.0 && u < 1.0);
    const keel::f64 z = keel::random::normal_f64(g);
    CHECK(keel::is_finite(z));
    const keel::u64 b = keel::random::uniform_u64_bound(g, 100);
    CHECK(b < 100);
}

void test_batch_fill_generators() {
    const keel::usize edge_sizes[] = {0, 1, 2, 7, 15, 16, 64, 512, 4096};
    for (keel::usize sz : edge_sizes) {
        keel::Array<keel::f32> u32_a(sz);
        keel::Array<keel::f32> u32_b(sz);
        keel::Array<keel::f64> u64_a(sz);
        keel::Array<keel::f64> u64_b(sz);
        keel::Array<keel::f32> n32_a(sz);
        keel::Array<keel::f32> n32_b(sz);
        keel::Array<keel::f64> n64_a(sz);
        keel::Array<keel::f64> n64_b(sz);

        keel::random::Xoshiro256PlusPlus r1(424242ULL);
        keel::random::Xoshiro256PlusPlus r2(424242ULL);
        const auto init_state = r1.s;

        keel::random::fill_uniform(r1, u32_a.as_mut_ref(), -2.0f, 5.0f);
        keel::random::fill_uniform(r2, u32_b.as_mut_ref(), -2.0f, 5.0f);
        CHECK(r1.s == r2.s);
        if (sz == 0) {
            CHECK(r1.s == init_state);
        } else {
            CHECK(r1.s != init_state);
        }
        for (keel::usize i = 0; i < sz; ++i) {
            CHECK(u32_a[i] == u32_b[i]);
            CHECK(u32_a[i] >= -2.0f && u32_a[i] < 5.0f);
        }

        keel::random::fill_uniform(r1, u64_a.as_mut_ref(), -10.0, 20.0);
        keel::random::fill_uniform(r2, u64_b.as_mut_ref(), -10.0, 20.0);
        CHECK(r1.s == r2.s);
        for (keel::usize i = 0; i < sz; ++i) {
            CHECK(u64_a[i] == u64_b[i]);
            CHECK(u64_a[i] >= -10.0 && u64_a[i] < 20.0);
        }

        keel::random::fill_normal(r1, n32_a.as_mut_ref(), 1.5f, 2.5f);
        keel::random::fill_normal(r2, n32_b.as_mut_ref(), 1.5f, 2.5f);
        CHECK(r1.s == r2.s);
        for (keel::usize i = 0; i < sz; ++i) {
            CHECK(n32_a[i] == n32_b[i]);
            CHECK(keel::is_finite(n32_a[i]));
        }

        keel::random::fill_normal(r1, n64_a.as_mut_ref(), -3.0, 0.75);
        keel::random::fill_normal(r2, n64_b.as_mut_ref(), -3.0, 0.75);
        CHECK(r1.s == r2.s);
        for (keel::usize i = 0; i < sz; ++i) {
            CHECK(n64_a[i] == n64_b[i]);
            CHECK(keel::is_finite(n64_a[i]));
        }
    }

    // Consecutive batch calls must produce distinct streams (caller RNG advanced deterministically)
    {
        keel::random::Xoshiro256PlusPlus xo(9999ULL);
        keel::Array<keel::f64> b1(64);
        keel::Array<keel::f64> b2(64);
        keel::random::fill_uniform(xo, b1.as_mut_ref());
        keel::random::fill_uniform(xo, b2.as_mut_ref());
        bool any_diff = false;
        for (keel::usize i = 0; i < 64; ++i) {
            CHECK(b1[i] >= 0.0 && b1[i] < 1.0);
            CHECK(b2[i] >= 0.0 && b2[i] < 1.0);
            if (b1[i] != b2[i]) any_diff = true;
        }
        CHECK(any_diff);
    }

    // Statistical moments on large batches for Xoshiro256PlusPlus, Pcg32, Mt19937, MinimalUrbg32
    constexpr keel::usize kLarge = 100003;
    {
        keel::random::Xoshiro256PlusPlus xo(20261204ULL);
        keel::Array<keel::f32> uf32(kLarge);
        keel::Array<keel::f64> uf64(kLarge);
        keel::Array<keel::f32> nf32(kLarge);
        keel::Array<keel::f64> nf64(kLarge);

        keel::random::fill_uniform(xo, uf32.as_mut_ref(), 2.0f, 8.0f);
        keel::usize idx = 0;
        auto st_uf32 = collect_stats(kLarge, [&]() { return uf32[idx++]; });
        CHECK(st_uf32.min_val >= 2.0 && st_uf32.max_val < 8.0);
        CHECK(keel::abs(st_uf32.mean - 5.0) < 0.04);
        CHECK(keel::abs(st_uf32.variance - 3.0) < 0.06);

        keel::random::fill_uniform(xo, uf64.as_mut_ref(), -4.0, 2.0);
        idx = 0;
        auto st_uf64 = collect_stats(kLarge, [&]() { return uf64[idx++]; });
        CHECK(st_uf64.min_val >= -4.0 && st_uf64.max_val < 2.0);
        CHECK(keel::abs(st_uf64.mean - (-1.0)) < 0.04);
        CHECK(keel::abs(st_uf64.variance - 3.0) < 0.06);

        keel::random::fill_normal(xo, nf32.as_mut_ref(), 4.0f, 1.5f);
        idx = 0;
        auto st_nf32 = collect_stats(kLarge, [&]() { return nf32[idx++]; });
        CHECK(keel::abs(st_nf32.mean - 4.0) < 0.03);
        CHECK(keel::abs(st_nf32.variance - 2.25) < 0.06);

        keel::random::fill_normal(xo, nf64.as_mut_ref(), -2.5, 3.0);
        idx = 0;
        auto st_nf64 = collect_stats(kLarge, [&]() { return nf64[idx++]; });
        CHECK(keel::abs(st_nf64.mean - (-2.5)) < 0.05);
        CHECK(keel::abs(st_nf64.variance - 9.0) < 0.20);

        // Default [0, 1) and N(0, 1) overloads
        keel::random::fill_uniform(xo, uf32.as_mut_ref());
        idx = 0;
        auto st_def_u32 = collect_stats(kLarge, [&]() { return uf32[idx++]; });
        CHECK(st_def_u32.min_val >= 0.0 && st_def_u32.max_val < 1.0);
        CHECK(keel::abs(st_def_u32.mean - 0.5) < 0.01);

        keel::random::fill_normal(xo, nf64.as_mut_ref());
        idx = 0;
        auto st_def_n64 = collect_stats(kLarge, [&]() { return nf64[idx++]; });
        CHECK(keel::abs(st_def_n64.mean) < 0.02);
        CHECK(keel::abs(st_def_n64.variance - 1.0) < 0.03);
    }

    // Generic fallback engines (Pcg32, Mt19937, MinimalUrbg32) + degenerate bounds
    {
        keel::random::Pcg32 pcg(777ULL, 99ULL);
        keel::random::Mt19937 mt(12345u);
        MinimalUrbg32 min_g{};

        keel::Array<keel::f32> b32(4096);
        keel::Array<keel::f64> b64(4096);

        keel::random::fill_uniform(pcg, b32.as_mut_ref(), -1.0f, 1.0f);
        keel::usize idx = 0;
        auto st_pcg_u = collect_stats(4096, [&]() { return b32[idx++]; });
        CHECK(st_pcg_u.min_val >= -1.0 && st_pcg_u.max_val < 1.0);
        CHECK(keel::abs(st_pcg_u.mean) < 0.06);

        keel::random::fill_normal(mt, b64.as_mut_ref(), 2.0, 0.5);
        idx = 0;
        auto st_mt_n = collect_stats(4096, [&]() { return b64[idx++]; });
        CHECK(keel::abs(st_mt_n.mean - 2.0) < 0.05);
        CHECK(keel::abs(st_mt_n.variance - 0.25) < 0.04);

        keel::random::fill_uniform(min_g, b64.as_mut_ref());
        keel::random::fill_normal(min_g, b32.as_mut_ref());
        CHECK(b64[0] >= 0.0 && b64[0] < 1.0);
        CHECK(keel::is_finite(b32[0]));

        // Degenerate low >= high writes `low`
        keel::random::Xoshiro256PlusPlus xo_deg(1ULL);
        keel::random::fill_uniform(xo_deg, b32.as_mut_ref(), 5.0f, 3.0f);
        CHECK(b32[0] == 5.0f && b32[4095] == 5.0f);
        keel::random::fill_uniform(pcg, b64.as_mut_ref(), 7.0, 7.0);
        CHECK(b64[0] == 7.0 && b64[4095] == 7.0);
    }
}

void test_uniform_distributions() {
    keel::random::DefaultRng rng(20261120ULL);
    constexpr keel::usize kN = 100000;

    auto s_f64 = collect_stats(kN, [&]() { return keel::random::uniform_f64(rng, -2.0, 6.0); });
    CHECK(s_f64.min_val >= -2.0 && s_f64.max_val < 6.0);
    CHECK(keel::abs(s_f64.mean - 2.0) < 0.03);
    CHECK(keel::abs(s_f64.variance - (64.0 / 12.0)) < 0.08);

    for (keel::usize i = 0; i < 10000; ++i) {
        const keel::f64 uo = keel::random::uniform_f64_open(rng);
        CHECK(uo > 0.0 && uo < 1.0);
    }

    auto s_f32 = collect_stats(kN, [&]() { return keel::random::uniform_f32(rng, 1.0f, 3.0f); });
    CHECK(s_f32.min_val >= 1.0 && s_f32.max_val < 3.0);
    CHECK(keel::abs(s_f32.mean - 2.0) < 0.02);

    // Lemire unbiased integer bounds & inclusive ranges.
    keel::u64 counts[7] = {};
    for (keel::usize i = 0; i < 70000; ++i) {
        const keel::u64 v = keel::random::uniform_u64_bound(rng, 7);
        CHECK(v < 7);
        ++counts[v];
    }
    for (keel::usize b = 0; b < 7; ++b) {
        CHECK(counts[b] > 9400 && counts[b] < 10600);
    }

    auto s_i64 = collect_stats(kN, [&]() { return keel::random::uniform_i64(rng, -5, 5); });
    CHECK(s_i64.min_val == -5.0 && s_i64.max_val == 5.0);
    CHECK(keel::abs(s_i64.mean - 0.0) < 0.04);
    CHECK(keel::abs(s_i64.variance - 10.0) < 0.15);

    CHECK(keel::random::uniform_u64_bound(rng, 0) == 0);
    CHECK(keel::random::uniform_u64_bound(rng, 1) == 0);
    CHECK(keel::random::uniform_i64(rng, 9, 4) == 9);
    CHECK(keel::random::uniform_usize(rng, 3, 3) == 3);

    auto s_bern = collect_stats(kN, [&]() { return keel::random::bernoulli(rng, 0.3) ? 1.0 : 0.0; });
    CHECK(keel::abs(s_bern.mean - 0.3) < 0.01);
    CHECK(!keel::random::bernoulli(rng, 0.0));
    CHECK(keel::random::bernoulli(rng, 1.0));
}

void test_continuous_distributions() {
    keel::random::DefaultRng rng(987654321ULL);
    constexpr keel::usize kN = 100000;

    // Normal N(3, 2^2).
    auto s_norm = collect_stats(kN, [&]() { return keel::random::normal_f64(rng, 3.0, 2.0); });
    CHECK(keel::abs(s_norm.mean - 3.0) < 0.03);
    CHECK(keel::abs(s_norm.variance - 4.0) < 0.08);

    // Normal f32.
    auto s_norm32 = collect_stats(20000, [&]() { return keel::random::normal_f32(rng, -1.0f, 0.5f); });
    CHECK(keel::abs(s_norm32.mean + 1.0) < 0.03);
    CHECK(keel::abs(s_norm32.variance - 0.25) < 0.02);

    // Lognormal(0.5, 0.4): mean = exp(0.5 + 0.08) = exp(0.58).
    auto s_ln = collect_stats(kN, [&]() { return keel::random::lognormal_f64(rng, 0.5, 0.4); });
    const keel::f64 ln_mean = keel::exp(0.5 + 0.5 * 0.16);
    CHECK(s_ln.min_val > 0.0);
    CHECK(keel::abs(s_ln.mean - ln_mean) < 0.02);

    // Exponential(rate = 2.5): mean = 0.4, var = 0.16.
    auto s_exp = collect_stats(kN, [&]() { return keel::random::exponential_f64(rng, 2.5); });
    CHECK(s_exp.min_val > 0.0);
    CHECK(keel::abs(s_exp.mean - 0.4) < 0.01);
    CHECK(keel::abs(s_exp.variance - 0.16) < 0.01);

    // Gamma(shape = 4.5, scale = 2.0): mean = 9.0, var = 18.0.
    auto s_gam1 = collect_stats(kN, [&]() { return keel::random::gamma_f64(rng, 4.5, 2.0); });
    CHECK(s_gam1.min_val > 0.0);
    CHECK(keel::abs(s_gam1.mean - 9.0) < 0.08);
    CHECK(keel::abs(s_gam1.variance - 18.0) < 0.4);

    // Gamma(shape = 0.35, scale = 3.0) (Ahrens-Dieter boost): mean = 1.05, var = 3.15.
    auto s_gam2 = collect_stats(kN, [&]() { return keel::random::gamma_f64(rng, 0.35, 3.0); });
    CHECK(s_gam2.min_val > 0.0);
    CHECK(keel::abs(s_gam2.mean - 1.05) < 0.04);
    CHECK(keel::abs(s_gam2.variance - 3.15) < 0.2);

    // Beta(2.5, 5.0): mean = 1/3, var = (2.5*5.0) / (7.5^2 * 8.5) = 0.02614379...
    auto s_beta = collect_stats(kN, [&]() { return keel::random::beta_f64(rng, 2.5, 5.0); });
    CHECK(s_beta.min_val >= 0.0 && s_beta.max_val <= 1.0);
    CHECK(keel::abs(s_beta.mean - (2.5 / 7.5)) < 0.005);
    CHECK(keel::abs(s_beta.variance - 0.02614379) < 0.0015);

    // Tiny Beta(0.01, 0.01) underflow guard.
    for (keel::usize i = 0; i < 1000; ++i) {
        const keel::f64 b = keel::random::beta_f64(rng, 0.01, 0.01);
        CHECK(keel::is_finite(b) && b >= 0.0 && b <= 1.0);
    }

    // Chi-squared(df = 7): mean = 7, var = 14.
    auto s_chi2 = collect_stats(kN, [&]() { return keel::random::chi_squared_f64(rng, 7.0); });
    CHECK(keel::abs(s_chi2.mean - 7.0) < 0.06);
    CHECK(keel::abs(s_chi2.variance - 14.0) < 0.35);

    // Student-t(df = 10): mean = 0, var = 10 / 8 = 1.25.
    auto s_t = collect_stats(kN, [&]() { return keel::random::student_t_f64(rng, 10.0); });
    CHECK(keel::abs(s_t.mean) < 0.02);
    CHECK(keel::abs(s_t.variance - 1.25) < 0.05);

    // Weibull(shape = 2.0, scale = 3.0) (Rayleigh): mean = 3*sqrt(pi)/2 = 2.65868, var = 9*(1 - pi/4) = 1.93142.
    auto s_wbl = collect_stats(kN, [&]() { return keel::random::weibull_f64(rng, 2.0, 3.0); });
    CHECK(s_wbl.min_val > 0.0);
    CHECK(keel::abs(s_wbl.mean - 2.658680776) < 0.025);
    CHECK(keel::abs(s_wbl.variance - 1.931416597) < 0.05);

    // f32 counterparts smoke & moment checks.
    for (keel::usize i = 0; i < 1000; ++i) {
        const keel::f32 uo32 = keel::random::uniform_f32_open(rng);
        CHECK(uo32 > 0.0f && uo32 < 1.0f);
    }
    auto s_exp32 = collect_stats(20000, [&]() { return keel::random::exponential_f32(rng, 2.0f); });
    CHECK(keel::abs(s_exp32.mean - 0.5) < 0.02);
    auto s_gam32 = collect_stats(20000, [&]() { return keel::random::gamma_f32(rng, 3.0f, 2.0f); });
    CHECK(keel::abs(s_gam32.mean - 6.0) < 0.1);
    auto s_beta32 = collect_stats(20000, [&]() { return keel::random::beta_f32(rng, 2.0f, 2.0f); });
    CHECK(keel::abs(s_beta32.mean - 0.5) < 0.02);
    auto s_ln32 = collect_stats(20000, [&]() { return keel::random::lognormal_f32(rng, 0.0f, 0.5f); });
    CHECK(s_ln32.min_val > 0.0);
    auto s_chi32 = collect_stats(20000, [&]() { return keel::random::chi_squared_f32(rng, 4.0f); });
    CHECK(keel::abs(s_chi32.mean - 4.0) < 0.1);
    auto s_t32 = collect_stats(20000, [&]() { return keel::random::student_t_f32(rng, 8.0f); });
    CHECK(keel::abs(s_t32.mean) < 0.05);
    auto s_wbl32 = collect_stats(20000, [&]() { return keel::random::weibull_f32(rng, 2.0f, 1.0f); });
    CHECK(s_wbl32.min_val > 0.0);

    const keel::f32 wf32[3] = {1.0f, 3.0f, 6.0f};
    const auto didx32 = keel::random::discrete_index(rng, keel::ArrayRef<keel::f32>(wf32, 3));
    CHECK(didx32.is_ok() && *didx32 < 3);
}

void test_discrete_and_combinatorial() {
    keel::random::DefaultRng rng(135792468ULL);
    constexpr keel::usize kN = 100000;

    // Poisson edge cases + Knuth + PTRS.
    CHECK(keel::random::poisson_u64(rng, 0.0) == 0ULL);
    CHECK(keel::random::poisson_u64(rng, -5.0) == 0ULL);

    auto s_p1 = collect_stats(kN, [&]() { return keel::random::poisson_u64(rng, 4.5); });
    CHECK(keel::abs(s_p1.mean - 4.5) < 0.04);
    CHECK(keel::abs(s_p1.variance - 4.5) < 0.1);

    auto s_p2 = collect_stats(kN, [&]() { return keel::random::poisson_u64(rng, 50.0); });
    CHECK(keel::abs(s_p2.mean - 50.0) < 0.15);
    CHECK(keel::abs(s_p2.variance - 50.0) < 1.0);

    auto s_p3 = collect_stats(50000, [&]() { return keel::random::poisson_u64(rng, 500.0); });
    CHECK(keel::abs(s_p3.mean - 500.0) < 0.5);
    CHECK(keel::abs(s_p3.variance - 500.0) < 15.0);

    // Binomial edges + BINV + BTPE + flipped BTPE.
    CHECK(keel::random::binomial_u64(rng, 0, 0.5) == 0ULL);
    CHECK(keel::random::binomial_u64(rng, 50, 0.0) == 0ULL);
    CHECK(keel::random::binomial_u64(rng, 50, 1.0) == 50ULL);

    auto s_b1 = collect_stats(kN, [&]() { return keel::random::binomial_u64(rng, 20, 0.25); }); // BINV: mean=5, var=3.75
    CHECK(s_b1.max_val <= 20.0);
    CHECK(keel::abs(s_b1.mean - 5.0) < 0.04);
    CHECK(keel::abs(s_b1.variance - 3.75) < 0.09);

    auto s_b2 = collect_stats(kN, [&]() { return keel::random::binomial_u64(rng, 100, 0.3); }); // BTPE: mean=30, var=21
    CHECK(s_b2.max_val <= 100.0);
    CHECK(keel::abs(s_b2.mean - 30.0) < 0.08);
    CHECK(keel::abs(s_b2.variance - 21.0) < 0.5);

    auto s_b3 = collect_stats(kN, [&]() { return keel::random::binomial_u64(rng, 1000, 0.73); }); // Flipped BTPE: mean=730, var=197.1
    CHECK(s_b3.max_val <= 1000.0);
    CHECK(keel::abs(s_b3.mean - 730.0) < 0.25);
    CHECK(keel::abs(s_b3.variance - 197.1) < 5.0);

    // Geometric(p = 0.25): 0-based failures, mean = (1-p)/p = 3.0, var = (1-p)/p^2 = 12.0.
    CHECK(keel::random::geometric_u64(rng, 1.0) == 0ULL);
    auto s_geo = collect_stats(kN, [&]() { return keel::random::geometric_u64(rng, 0.25); });
    CHECK(keel::abs(s_geo.mean - 3.0) < 0.06);
    CHECK(keel::abs(s_geo.variance - 12.0) < 0.4);

    // Discrete index.
    const keel::f64 weights[4] = {1.0, 2.0, 3.0, 4.0};
    keel::u64 hist[4] = {};
    for (keel::usize i = 0; i < 100000; ++i) {
        const auto idx = keel::random::discrete_index(rng, keel::ArrayRef<keel::f64>(weights, 4));
        CHECK(idx.is_ok() && *idx < 4);
        ++hist[*idx];
    }
    CHECK(keel::abs(keel::as<keel::f64>(hist[0]) / 100000.0 - 0.1) < 0.005);
    CHECK(keel::abs(keel::as<keel::f64>(hist[1]) / 100000.0 - 0.2) < 0.005);
    CHECK(keel::abs(keel::as<keel::f64>(hist[2]) / 100000.0 - 0.3) < 0.005);
    CHECK(keel::abs(keel::as<keel::f64>(hist[3]) / 100000.0 - 0.4) < 0.005);

    // Shuffle preserves all elements and distributes uniformly.
    keel::u64 pos0[5] = {};
    for (keel::usize trial = 0; trial < 50000; ++trial) {
        keel::u32 arr[5] = {0, 1, 2, 3, 4};
        keel::random::shuffle(rng, keel::MutArrayRef<keel::u32>(arr, 5));
        keel::u32 mask = 0;
        for (keel::usize i = 0; i < 5; ++i) mask |= (1u << arr[i]);
        CHECK(mask == 31u);
        ++pos0[arr[0]];
    }
    for (keel::usize v = 0; v < 5; ++v) {
        CHECK(pos0[v] > 9400 && pos0[v] < 10600);
    }

    // sample_indices: k=4 from n=10, distinct & uniform.
    keel::u64 freq[10] = {};
    for (keel::usize trial = 0; trial < 50000; ++trial) {
        keel::usize out[4] = {};
        const keel::usize got = keel::random::sample_indices(rng, 10, keel::MutArrayRef<keel::usize>(out, 4));
        CHECK(got == 4);
        keel::u32 seen = 0;
        for (keel::usize i = 0; i < 4; ++i) {
            CHECK(out[i] < 10);
            CHECK((seen & (1u << out[i])) == 0u);
            seen |= (1u << out[i]);
            ++freq[out[i]];
        }
    }
    for (keel::usize i = 0; i < 10; ++i) {
        CHECK(freq[i] > 19000 && freq[i] < 21000);
    }

    // discrete_sample_n (O(N + K log N) batch CDF) & discrete_sample_without_replacement (wswor).
    const keel::f64 w_batch[5] = {0.0, 1.0, 2.0, 7.0, 0.0};
    keel::Array<keel::usize> batch_out(40000);
    CHECK(keel::random::discrete_sample_n(rng, keel::ArrayRef<keel::f64>(w_batch, 5), batch_out.as_mut_ref()).is_ok());
    keel::u64 bhist[5] = {};
    for (keel::usize i = 0; i < batch_out.size(); ++i) {
        CHECK(batch_out[i] >= 1 && batch_out[i] <= 3);
        ++bhist[batch_out[i]];
    }
    CHECK(bhist[0] == 0 && bhist[4] == 0);
    CHECK(keel::abs(keel::as<keel::f64>(bhist[1]) / 40000.0 - 0.1) < 0.008);
    CHECK(keel::abs(keel::as<keel::f64>(bhist[2]) / 40000.0 - 0.2) < 0.008);
    CHECK(keel::abs(keel::as<keel::f64>(bhist[3]) / 40000.0 - 0.7) < 0.008);

    keel::u64 first_pick[4] = {};
    for (keel::usize trial = 0; trial < 20000; ++trial) {
        keel::usize wout[2] = {};
        const auto res = keel::random::discrete_sample_without_replacement(
            rng, keel::ArrayRef<keel::f64>(weights, 4), keel::MutArrayRef<keel::usize>(wout, 2));
        CHECK(res.is_ok() && *res == 2);
        CHECK(wout[0] < 4 && wout[1] < 4 && wout[0] != wout[1]);
        ++first_pick[wout[0]];
    }
    CHECK(keel::abs(keel::as<keel::f64>(first_pick[3]) / 20000.0 - 0.4) < 0.012);
}

void test_nan_inf_and_extreme_bounds() {
    keel::random::DefaultRng rng(0xCAFEBABEULL);
    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();
    const keel::f64 inf = keel::Limits<keel::f64>::infinity();

    // NaN & Inf must NEVER hang or produce UB in any distribution!
    CHECK(keel::is_nan(keel::random::exponential_f64(rng, nan)));
    CHECK(keel::is_nan(keel::random::exponential_f64(rng, inf)));
    CHECK(keel::is_nan(keel::random::exponential_f64(rng, -1.0)));
    CHECK(keel::is_nan(keel::random::gamma_f64(rng, nan, 1.0)));
    CHECK(keel::is_nan(keel::random::gamma_f64(rng, inf, 1.0)));
    CHECK(keel::is_nan(keel::random::gamma_f64(rng, 2.0, nan)));
    CHECK(keel::is_nan(keel::random::gamma_f64(rng, 2.0, inf)));
    CHECK(keel::is_nan(keel::random::beta_f64(rng, nan, 1.0)));
    CHECK(keel::is_nan(keel::random::beta_f64(rng, 1.0, nan)));
    CHECK(keel::is_nan(keel::random::beta_f64(rng, inf, 1.0)));
    CHECK(keel::is_nan(keel::random::chi_squared_f64(rng, nan)));
    CHECK(keel::is_nan(keel::random::chi_squared_f64(rng, inf)));
    CHECK(keel::is_nan(keel::random::student_t_f64(rng, nan)));
    CHECK(keel::is_nan(keel::random::student_t_f64(rng, inf)));
    CHECK(keel::is_nan(keel::random::weibull_f64(rng, nan, 1.0)));
    CHECK(keel::is_nan(keel::random::weibull_f64(rng, 1.0, nan)));
    CHECK(keel::random::poisson_u64(rng, nan) == 0ULL);
    CHECK(keel::random::poisson_u64(rng, inf) == 0ULL);
    CHECK(keel::random::binomial_u64(rng, 100ULL, nan) == 0ULL);
    CHECK(keel::random::binomial_u64(rng, 100ULL, -inf) == 0ULL);
    CHECK(keel::random::binomial_u64(rng, 100ULL, inf) == 100ULL);
    CHECK(!keel::random::bernoulli(rng, nan));
    CHECK(keel::random::geometric_u64(rng, nan) == keel::Limits<keel::u64>::kMax);
    CHECK(keel::random::geometric_u64(rng, 0.0) == keel::Limits<keel::u64>::kMax);

    // Astronomical n in binomial_u64 (formerly wrapped n+1ULL and hung in BTPE).
    const keel::u64 b_huge = keel::random::binomial_u64(rng, keel::Limits<keel::u64>::kMax, 0.5);
    CHECK(b_huge > (keel::u64{1} << 62) && b_huge < (keel::u64{3} << 62));

    // Tiny p in geometric_u64 (uses log1p(-p), exact for p = 1e-12).
    const keel::u64 g_tiny = keel::random::geometric_u64(rng, 1e-12);
    CHECK(g_tiny > 1000000ULL && g_tiny < 1000000000000000ULL);

    // Huge weights near DBL_MAX in discrete_index (overflow-safe scaling) + invalid weight guards.
    const keel::f64 huge_w[3] = {1e307, 2e307, 3e307};
    keel::u64 hcnt[3] = {};
    for (keel::usize i = 0; i < 6000; ++i) {
        const auto idx = keel::random::discrete_index(rng, keel::ArrayRef<keel::f64>(huge_w, 3));
        CHECK(idx.is_ok() && *idx < 3);
        ++hcnt[*idx];
    }
    CHECK(hcnt[0] > 700 && hcnt[2] > 2600);
    const keel::f64 bad_w1[2] = {1.0, -0.5};
    const keel::f64 bad_w2[2] = {0.0, 0.0};
    const keel::f64 bad_w3[2] = {1.0, nan};
    CHECK(keel::random::discrete_index(rng, keel::ArrayRef<keel::f64>()).is_err());
    CHECK(keel::random::discrete_index(rng, keel::ArrayRef<keel::f64>(bad_w1, 2)).is_err());
    CHECK(keel::random::discrete_index(rng, keel::ArrayRef<keel::f64>(bad_w2, 2)).is_err());
    CHECK(keel::random::discrete_index(rng, keel::ArrayRef<keel::f64>(bad_w3, 2)).is_err());
}

void test_mt19937_extensions() {
    // seed_zero_default maps 0 -> 5489 and keeps nonzero seeds unchanged.
    keel::random::Mt19937 mt_zero;
    mt_zero.seed_zero_default(0u);
    keel::random::Mt19937 mt_5489(5489u);
    CHECK(mt_zero.next_u32() == mt_5489.next_u32());
    CHECK(mt_zero.next_f64_open() == mt_5489.next_f64_open());

    keel::random::Mt19937 mt_42a;
    keel::random::Mt19937 mt_42b(42u);
    mt_42a.seed_zero_default(42u);
    CHECK(mt_42a.next_u32() == mt_42b.next_u32());

    // next_normal_f64 determinism, statistical moments, and tail coverage (|z| > 3.654).
    keel::random::Mt19937 mt_na(5489u);
    keel::random::Mt19937 mt_nb(5489u);
    for (keel::usize i = 0; i < 64; ++i) {
        CHECK(mt_na.next_normal_f64() == mt_nb.next_normal_f64());
    }
    bool saw_tail = false;
    auto st_norm = collect_stats(50000, [&]() {
        const keel::f64 z = mt_na.next_normal_f64();
        if (keel::abs(z) > 3.6541528853610088) saw_tail = true;
        return z;
    });
    CHECK(saw_tail);
    CHECK(keel::abs(st_norm.mean) < 0.03);
    CHECK(keel::abs(st_norm.variance - 1.0) < 0.04);

    // serialize_state / deserialize_state round-trip (both freshly seeded and mid-buffer).
    keel::random::Mt19937 mt_src(12345u);
    for (keel::usize i = 0; i < 17; ++i) {
        (void)mt_src.next_u32();
    }
    const keel::String blob = mt_src.serialize_state();
    CHECK(blob.as_ref().starts_with("mt19937 "));
    keel::random::Mt19937 mt_dst(999u);
    CHECK(mt_dst.deserialize_state(blob.as_ref()).is_ok());
    for (keel::usize i = 0; i < 128; ++i) {
        CHECK(mt_src.next_u32() == mt_dst.next_u32());
    }
    for (keel::usize i = 0; i < 16; ++i) {
        CHECK(mt_src.next_normal_f64() == mt_dst.next_normal_f64());
    }

    // Malformed state blobs must fail with InvalidArgument.
    keel::random::Mt19937 mt_err;
    CHECK(mt_err.deserialize_state("").code == keel::ErrorCode::InvalidArgument);
    CHECK(mt_err.deserialize_state("mt19938 1 2 3").code == keel::ErrorCode::InvalidArgument);
    CHECK(mt_err.deserialize_state("mt19937 1 2 3").code == keel::ErrorCode::InvalidArgument);

    keel::String bad_idx("mt19937");
    for (keel::usize i = 0; i < keel::random::Mt19937::kStateSize; ++i) {
        bad_idx.append(" 1");
    }
    keel::String neg_idx(bad_idx.as_ref());
    neg_idx.append(" -1");
    CHECK(mt_err.deserialize_state(neg_idx.as_ref()).code == keel::ErrorCode::InvalidArgument);

    keel::String big_idx(bad_idx.as_ref());
    big_idx.append(" 625");
    CHECK(mt_err.deserialize_state(big_idx.as_ref()).code == keel::ErrorCode::InvalidArgument);

    keel::String extra_tok(bad_idx.as_ref());
    extra_tok.append(" 0 extra");
    CHECK(mt_err.deserialize_state(extra_tok.as_ref()).code == keel::ErrorCode::InvalidArgument);

    // All-zero state (high bit of word 0 clear, all remaining words 0) must fail.
    keel::String zero_blob("mt19937 2147483647"); // 0x7FFFFFFF -> MSB is 0
    for (keel::usize i = 1; i < keel::random::Mt19937::kStateSize; ++i) {
        zero_blob.append(" 0");
    }
    zero_blob.append(" 0");
    CHECK(mt_err.deserialize_state(zero_blob.as_ref()).is_err());
}

void test_session_rng() {
    // Default constructor matches seed(0ULL) -> MT19937(5489).
    SessionRng s0;
    SessionRng s1;
    s1.seed(0ULL);
    CHECK(s0.min() == 0u && s0.max() == 0xFFFFFFFFu);
    const keel::f64 u0 = s0.next_uniform();
    CHECK(keel::abs(u0 - 0.8147236863931789) < 1e-15);
    CHECK(u0 == s1.next_res53());
    CHECK(s0.next_f64() == s1.next_uniform());
    CHECK(s0.next_normal() == s1.next_normal());
    CHECK(s0() == s1());

    // Generic keel::random::uniform_f64(SessionRng&) forwards through next_f64().
    SessionRng s_gen;
    s_gen.seed(77ULL);
    SessionRng s_ref;
    s_ref.seed(77ULL);
    CHECK(keel::random::uniform_f64(s_gen) == s_ref.next_uniform());

    // shuffle() exits legacy mode and produces valid uniforms.
    s_gen.set_legacy_v4(42ULL);
    CHECK(s_gen.legacy_v4());
    s_gen.shuffle();
    CHECK(!s_gen.legacy_v4());
    const keel::f64 ush = s_gen.next_uniform();
    CHECK(ush > 0.0 && ush < 1.0);

    // serialize_state / deserialize_state exits legacy mode on Ok.
    s_ref.seed(31415ULL);
    (void)s_ref.next_uniform();
    const keel::String snap = s_ref.serialize_state();
    s_gen.set_legacy_v4(99ULL);
    CHECK(s_gen.legacy_v4());
    CHECK(s_gen.deserialize_state(snap.as_ref()).is_ok());
    CHECK(!s_gen.legacy_v4());
    CHECK(s_gen.next_uniform() == s_ref.next_uniform());
    CHECK(s_gen.next_normal() == s_ref.next_normal());

    // Legacy v4 rand & randn.
    SessionRng v4;
    v4.set_legacy_v4_rand(0ULL);
    CHECK(v4.legacy_rand_seed() == 0ULL);
    CHECK(v4.legacy_v4());
    const keel::u64 expected_v4_state1 = 16807ULL * 1144108930ULL % 2147483647ULL;
    CHECK(v4.next_uniform() == keel::as<keel::f64>(expected_v4_state1) / 2147483647.0);

    v4.set_legacy_v4(5ULL);
    CHECK(v4.legacy_rand_seed() == 5ULL);
    CHECK(v4.legacy_randn_seed() == 5ULL);
    const keel::f64 v4n = v4.next_normal();
    CHECK(keel::is_finite(v4n));
    CHECK(keel::random::uniform_f64(v4) > 0.0);

    // Legacy twister rand state clamping on idx < 0.
    keel::u32 raw_mt[Mt19937::kStateSize] = {};
    CHECK(s_ref.mt().get_state(keel::MutArrayRef<keel::u32>(raw_mt, Mt19937::kStateSize)).is_ok());
    SessionRng tw;
    tw.set_legacy_twister_rand(42ULL);
    tw.set_legacy_twister_rand_state(keel::ArrayRef<keel::u32>(raw_mt, Mt19937::kStateSize), -1);
    keel::u32 check_mt[Mt19937::kStateSize] = {};
    const auto idx_res = tw.mt().get_state(keel::MutArrayRef<keel::u32>(check_mt, Mt19937::kStateSize));
    CHECK(idx_res.is_ok() && *idx_res == Mt19937::kStateSize);

    // Legacy v5 rand (SWB + XORshift) & state save/restore.
    SessionRng v5;
    v5.set_legacy_v5_rand(123ULL);
    CHECK(!v5.legacy_v4());
    CHECK(v5.v5_swb_z().size() == 32);
    CHECK(v5.v5_swb_j() == 123u);
    for (keel::usize i = 0; i < 100; ++i) {
        const keel::f64 u = v5.next_uniform();
        CHECK(u >= 0.0 && u < 1.0);
    }
    SessionRng v5_copy;
    v5_copy.set_legacy_v5_rand_state(v5.v5_swb_z(), v5.v5_swb_idx(), v5.v5_swb_borrow(), v5.v5_swb_j());
    for (keel::usize i = 0; i < 32; ++i) {
        CHECK(v5.next_uniform() == v5_copy.next_uniform());
    }

    // Legacy v5 randn (Shr3Cong 64-layer Ziggurat) & state save/restore.
    v5.set_legacy_v5_randn(0ULL);
    CHECK(v5.v5_randn_icng() == 362436069u);
    CHECK(v5.v5_randn_jsr() == 521288629u);
    auto st_v5n = collect_stats(20000, [&]() { return v5.next_normal(); });
    CHECK(keel::abs(st_v5n.mean) < 0.04);
    CHECK(keel::abs(st_v5n.variance - 1.0) < 0.06);

    SessionRng v5n_a;
    SessionRng v5n_b;
    v5n_a.set_legacy_v5_randn_state(v5.v5_randn_icng(), v5.v5_randn_jsr());
    v5n_b.set_legacy_v5_randn_state(v5.v5_randn_icng(), v5.v5_randn_jsr());
    for (keel::usize i = 0; i < 32; ++i) {
        CHECK(v5n_a.next_normal() == v5n_b.next_normal());
    }
}

void test_session_batch_and_permutations() {
    // fill_session_uniform & fill_session_normal.
    SessionRng a;
    SessionRng b;
    a.seed(2026ULL);
    b.seed(2026ULL);
    keel::Array<keel::f64> bu(16);
    keel::Array<keel::f64> bn(16);
    fill_session_uniform(a, bu.as_mut_ref());
    for (keel::usize i = 0; i < 16; ++i) {
        CHECK(bu[i] == b.next_uniform());
    }
    fill_session_normal(a, bn.as_mut_ref(), 2.5);
    for (keel::usize i = 0; i < 16; ++i) {
        CHECK(bn[i] == 2.5 * b.next_normal());
    }

    // fill_complex_normal.
    a.seed(777ULL);
    b.seed(777ULL);
    keel::Array<keel::c64> bc(8);
    fill_complex_normal(a, bc.as_mut_ref(), 0.5);
    for (keel::usize i = 0; i < 8; ++i) {
        const keel::f64 re = 0.5 * b.next_normal();
        const keel::f64 im = 0.5 * b.next_normal();
        CHECK(bc[i].re == re && bc[i].im == im);
    }

    // fill_rayleigh_cn01: all real parts drawn first, then all imaginary parts, scaled by sqrt(0.5).
    a.seed(888ULL);
    b.seed(888ULL);
    keel::Array<keel::c64> br(8);
    fill_rayleigh_cn01(a, br.as_mut_ref());
    const keel::f64 scale = keel::sqrt(0.5);
    for (keel::usize i = 0; i < 8; ++i) {
        CHECK(br[i].re == scale * b.next_normal());
    }
    for (keel::usize i = 0; i < 8; ++i) {
        CHECK(br[i].im == scale * b.next_normal());
    }
    keel::Array<keel::c64> br_empty;
    fill_rayleigh_cn01(a, br_empty.as_mut_ref());

    // fill_res53 & fill_res53_seeded.
    keel::Array<keel::f64> r0(12);
    keel::Array<keel::f64> r1(12);
    keel::Array<keel::f64> r2(12);
    SessionRng sr;
    fill_res53(sr, r0.as_mut_ref());
    fill_res53_seeded(0u, r1.as_mut_ref());
    fill_res53_seeded(5489u, r2.as_mut_ref());
    for (keel::usize i = 0; i < 12; ++i) {
        CHECK(r0[i] == r1[i] && r1[i] == r2[i]);
    }

    // fill_uniform_int_f64.
    keel::Array<keel::f64> ri(32);
    CHECK(fill_uniform_int_f64(a, 10, 5, ri.as_mut_ref()).code == keel::ErrorCode::InvalidArgument);
    CHECK(fill_uniform_int_f64(a, 7, 7, ri.as_mut_ref()).is_ok());
    for (keel::usize i = 0; i < 32; ++i) {
        CHECK(ri[i] == 7.0);
    }
    CHECK(fill_uniform_int_f64(a, -3, 4, ri.as_mut_ref()).is_ok());
    for (keel::usize i = 0; i < 32; ++i) {
        CHECK(ri[i] >= -3.0 && ri[i] <= 4.0 && keel::floor(ri[i]) == ri[i]);
    }
    CHECK(fill_uniform_int_f64(a, keel::Limits<keel::i64>::kMin, keel::Limits<keel::i64>::kMax, ri.as_mut_ref()).is_ok());
    for (keel::usize i = 0; i < 32; ++i) {
        CHECK(keel::is_finite(ri[i]));
    }

    // randperm_sort_1based.
    a.seed(4242ULL);
    b.seed(4242ULL);
    keel::Array<keel::f64> perm1(15);
    randperm_sort_1based(a, perm1.as_mut_ref());
    keel::u32 seen_mask = 0u;
    for (keel::usize i = 0; i < 15; ++i) {
        const keel::usize val = keel::as<keel::usize>(perm1[i]);
        CHECK(val >= 1 && val <= 15);
        seen_mask |= (1u << (val - 1));
    }
    CHECK(seen_mask == ((1u << 15) - 1u));
    keel::Array<keel::f64> perm1_empty;
    randperm_sort_1based(a, perm1_empty.as_mut_ref());

    // randperm_k_1based: errors + all 3 branches.
    keel::Array<keel::f64> pk(12);
    CHECK(randperm_k_1based(a, 5, 6, pk.as_mut_ref()).code == keel::ErrorCode::InvalidArgument);
    keel::Array<keel::f64> pk_small(3);
    CHECK(randperm_k_1based(a, 10, 4, pk_small.as_mut_ref()).code == keel::ErrorCode::InvalidArgument);
    CHECK(randperm_k_1based(a, 10, 0, pk_small.as_mut_ref()).is_ok());

    auto check_distinct_range = [](const keel::Array<keel::f64>& arr, keel::usize k, keel::usize n) {
        for (keel::usize i = 0; i < k; ++i) {
            CHECK(arr[i] >= 1.0 && arr[i] <= keel::as<keel::f64>(n));
            CHECK(keel::floor(arr[i]) == arr[i]);
            for (keel::usize j = i + 1; j < k; ++j) {
                CHECK(arr[i] != arr[j]);
            }
        }
    };

    // Branch 1: k == n
    a.seed(111ULL);
    b.seed(111ULL);
    keel::Array<keel::f64> pk_eq_a(10);
    keel::Array<keel::f64> pk_eq_b(10);
    CHECK(randperm_k_1based(a, 10, 10, pk_eq_a.as_mut_ref()).is_ok());
    CHECK(randperm_k_1based(b, 10, 10, pk_eq_b.as_mut_ref()).is_ok());
    check_distinct_range(pk_eq_a, 10, 10);
    for (keel::usize i = 0; i < 10; ++i) CHECK(pk_eq_a[i] == pk_eq_b[i]);

    // Branch 2: 4 * k < n (HashMap sparse)
    a.seed(222ULL);
    b.seed(222ULL);
    keel::Array<keel::f64> pk_sparse_a(8);
    keel::Array<keel::f64> pk_sparse_b(8);
    CHECK(randperm_k_1based(a, 1000, 8, pk_sparse_a.as_mut_ref()).is_ok());
    CHECK(randperm_k_1based(b, 1000, 8, pk_sparse_b.as_mut_ref()).is_ok());
    check_distinct_range(pk_sparse_a, 8, 1000);
    for (keel::usize i = 0; i < 8; ++i) CHECK(pk_sparse_a[i] == pk_sparse_b[i]);

    // Branch 3: 4 * k >= n && k < n (Knuth S)
    a.seed(333ULL);
    b.seed(333ULL);
    keel::Array<keel::f64> pk_dense_a(6);
    keel::Array<keel::f64> pk_dense_b(6);
    CHECK(randperm_k_1based(a, 10, 6, pk_dense_a.as_mut_ref()).is_ok());
    CHECK(randperm_k_1based(b, 10, 6, pk_dense_b.as_mut_ref()).is_ok());
    check_distinct_range(pk_dense_a, 6, 10);
    for (keel::usize i = 0; i < 6; ++i) CHECK(pk_dense_a[i] == pk_dense_b[i]);
}

void test_wave5_distributions() {
    const keel::f64 nan = keel::Limits<keel::f64>::quiet_nan();

    // Domain validation checks (NaN on invalid params, 0.0 on rayleigh_f64(b == 0.0)).
    {
        keel::random::DefaultRng rng(101ULL);
        CHECK(keel::is_nan(extreme_value_f64(rng, 0.0, 0.0)));
        CHECK(keel::is_nan(extreme_value_f64(rng, 0.0, -1.0)));
        CHECK(keel::is_nan(extreme_value_f64(rng, 0.0, nan)));

        CHECK(keel::is_nan(generalized_pareto_f64(rng, 0.5, 0.0, 0.0)));
        CHECK(keel::is_nan(generalized_pareto_f64(rng, 0.5, -2.0, 0.0)));
        CHECK(keel::is_nan(generalized_pareto_f64(rng, 0.5, nan, 0.0)));

        CHECK(keel::is_nan(nakagami_f64(rng, 0.0, 1.0)));
        CHECK(keel::is_nan(nakagami_f64(rng, -1.0, 1.0)));
        CHECK(keel::is_nan(nakagami_f64(rng, 1.0, 0.0)));
        CHECK(keel::is_nan(nakagami_f64(rng, 1.0, -1.0)));
        CHECK(keel::is_nan(nakagami_f64(rng, nan, 1.0)));
        CHECK(keel::is_nan(nakagami_f64(rng, 1.0, nan)));

        CHECK(rayleigh_f64(rng, 0.0) == 0.0);
        CHECK(keel::is_nan(rayleigh_f64(rng, -0.5)));
        CHECK(keel::is_nan(rayleigh_f64(rng, nan)));

        CHECK(keel::is_nan(rician_f64(rng, -0.1, 1.0)));
        CHECK(keel::is_nan(rician_f64(rng, 1.0, 0.0)));
        CHECK(keel::is_nan(rician_f64(rng, 1.0, -1.0)));
        CHECK(keel::is_nan(rician_f64(rng, nan, 1.0)));
        CHECK(keel::is_nan(rician_f64(rng, 1.0, nan)));
    }

    // SessionRng draw parity: extreme_value & generalized_pareto draw next_res53();
    // rayleigh draws next_normal(); nakagami & rician draw gamma_f64 / normal_f64.
    {
        SessionRng sa;
        SessionRng sb;
        sa.seed(0ULL);
        sb.seed(0ULL);
        const keel::f64 ev = extreme_value_f64(sa, 1.5, 2.0);
        const keel::f64 u_ev = sb.next_res53();
        CHECK(keel::abs(ev - (1.5 + 2.0 * keel::log(-keel::log(u_ev)))) < 1e-15);

        sa.seed(42ULL);
        sb.seed(42ULL);
        const keel::f64 gp0 = generalized_pareto_f64(sa, 0.0, 1.5, 2.0);
        const keel::f64 u_gp0 = sb.next_res53();
        CHECK(keel::abs(gp0 - (2.0 - 1.5 * keel::log(u_gp0))) < 1e-15);

        const keel::f64 gp1 = generalized_pareto_f64(sa, 0.25, 1.5, 2.0);
        const keel::f64 u_gp1 = sb.next_res53();
        CHECK(keel::abs(gp1 - (2.0 + 1.5 * (keel::pow(u_gp1, -0.25) - 1.0) / 0.25)) < 1e-15);

        sa.seed(77ULL);
        sb.seed(77ULL);
        const keel::f64 ry = rayleigh_f64(sa, 3.0);
        const keel::f64 z1 = sb.next_normal();
        const keel::f64 z2 = sb.next_normal();
        CHECK(keel::abs(ry - keel::sqrt(z1 * z1 + z2 * z2) * 3.0) < 1e-15);

        sa.seed(99ULL);
        sb.seed(99ULL);
        const keel::f64 nk = nakagami_f64(sa, 2.0, 8.0);
        CHECK(keel::abs(nk - keel::sqrt(gamma_f64(sb, 2.0, 4.0))) < 1e-15);

        sa.seed(123ULL);
        sb.seed(123ULL);
        const keel::f64 rc = rician_f64(sa, 0.0, 2.5);
        const keel::f64 rca = normal_f64(sb, 0.0, 2.5);
        const keel::f64 rcb = normal_f64(sb, 0.0, 2.5);
        CHECK(keel::abs(rc - keel::sqrt(rca * rca + rcb * rcb)) < 1e-15);
    }

    // Moment checks with DefaultRng (Xoshiro256PlusPlus).
    {
        keel::random::DefaultRng rng(20261210ULL);
        constexpr keel::usize kN = 20000;
        // EV(mu=1.0, sigma=2.0): mean = mu - gamma*sigma ~ 1.0 - 0.57721566*2 ~ -0.1544313
        auto st_ev = collect_stats(kN, [&]() { return extreme_value_f64(rng, 1.0, 2.0); });
        CHECK(keel::abs(st_ev.mean - (1.0 - 2.0 * 0.5772156649015329)) < 0.08);

        // GP(k=0.0, sigma=2.0, theta=1.0) == theta + Exp(rate=1/sigma): mean = 3.0
        auto st_gp = collect_stats(kN, [&]() { return generalized_pareto_f64(rng, 0.0, 2.0, 1.0); });
        CHECK(keel::abs(st_gp.mean - 3.0) < 0.08);

        // Rayleigh(b=2.0): mean = b * sqrt(pi / 2) ~ 2.506628
        auto st_ry = collect_stats(kN, [&]() { return rayleigh_f64(rng, 2.0); });
        CHECK(keel::abs(st_ry.mean - 2.0 * keel::sqrt(keel::kPi * 0.5)) < 0.06);

        // Nakagami(mu=2.0, omega=4.0): E[X^2] = omega = 4.0
        auto st_nk2 = collect_stats(kN, [&]() {
            const keel::f64 x = nakagami_f64(rng, 2.0, 4.0);
            return x * x;
        });
        CHECK(keel::abs(st_nk2.mean - 4.0) < 0.12);

        // Rician(s=3.0, sigma=1.0): E[X^2] = s^2 + 2*sigma^2 = 11.0
        auto st_rc2 = collect_stats(kN, [&]() {
            const keel::f64 x = rician_f64(rng, 3.0, 1.0);
            return x * x;
        });
        CHECK(keel::abs(st_rc2.mean - 11.0) < 0.20);
    }
}

keel::i32 cli_dump_reference(keel::StringRef out_dir) {
    // 1. PRNG reference streams (binary u64/u32)
    {
        keel::random::Mt19937 mt(5489u);
        keel::Array<keel::u32> out_mt(1000);
        for (keel::usize i = 0; i < 1000; ++i) out_mt[i] = mt.next_u32();
        (void)keel::fs_write_file(
            keel::format("{}/mt19937_5489.u32", out_dir),
            keel::ArrayRef<keel::u8>(reinterpret_cast<const keel::u8*>(out_mt.data()), out_mt.size() * 4));

        const keel::u32 keys[4] = {0x123u, 0x234u, 0x345u, 0x456u};
        mt.seed_array(keel::ArrayRef<keel::u32>(keys, 4));
        for (keel::usize i = 0; i < 1000; ++i) out_mt[i] = mt.next_u32();
        (void)keel::fs_write_file(
            keel::format("{}/mt19937_array.u32", out_dir),
            keel::ArrayRef<keel::u8>(reinterpret_cast<const keel::u8*>(out_mt.data()), out_mt.size() * 4));

        keel::random::SplitMix64 sm(123456789ULL);
        keel::Array<keel::u64> out_sm(128);
        for (keel::usize i = 0; i < 128; ++i) out_sm[i] = sm.next_u64();
        (void)keel::fs_write_file(
            keel::format("{}/splitmix64.u64", out_dir),
            keel::ArrayRef<keel::u8>(reinterpret_cast<const keel::u8*>(out_sm.data()), out_sm.size() * 8));

        keel::random::Xoshiro256PlusPlus xo(987654321ULL);
        keel::Array<keel::u64> out_xo(128);
        for (keel::usize i = 0; i < 64; ++i) out_xo[i] = xo.next_u64();
        xo.jump();
        for (keel::usize i = 64; i < 96; ++i) out_xo[i] = xo.next_u64();
        xo.long_jump();
        for (keel::usize i = 96; i < 128; ++i) out_xo[i] = xo.next_u64();
        (void)keel::fs_write_file(
            keel::format("{}/xoshiro256pp.u64", out_dir),
            keel::ArrayRef<keel::u8>(reinterpret_cast<const keel::u8*>(out_xo.data()), out_xo.size() * 8));

        keel::random::Pcg32 pcg(42ULL, 54ULL);
        keel::Array<keel::u32> out_pcg(128);
        for (keel::usize i = 0; i < 128; ++i) out_pcg[i] = pcg.next_u32();
        (void)keel::fs_write_file(
            keel::format("{}/pcg32.u32", out_dir),
            keel::ArrayRef<keel::u8>(reinterpret_cast<const keel::u8*>(out_pcg.data()), out_pcg.size() * 4));
    }

    // 2. Distribution sample batches (100,000 samples each) for SciPy KS / chi-square verification
    keel::random::DefaultRng rng(20261126ULL);
    constexpr keel::usize kN = 100000;
    auto dump_f64 = [&](const char* name, auto&& fn) {
        keel::Array<keel::f64> buf(kN);
        for (keel::usize i = 0; i < kN; ++i) buf[i] = fn();
        (void)keel::fs_write_file(
            keel::format("{}/{}.f64", out_dir, name),
            keel::ArrayRef<keel::u8>(reinterpret_cast<const keel::u8*>(buf.data()), buf.size() * 8));
    };
    auto dump_u64 = [&](const char* name, auto&& fn) {
        keel::Array<keel::u64> buf(kN);
        for (keel::usize i = 0; i < kN; ++i) buf[i] = fn();
        (void)keel::fs_write_file(
            keel::format("{}/{}.u64", out_dir, name),
            keel::ArrayRef<keel::u8>(reinterpret_cast<const keel::u8*>(buf.data()), buf.size() * 8));
    };

    dump_f64("uniform", [&]() { return uniform_f64(rng, -3.5, 4.5); });
    dump_f64("normal", [&]() { return normal_f64(rng, 2.5, 1.75); });
    dump_f64("lognormal", [&]() { return lognormal_f64(rng, 0.3, 0.6); });
    dump_f64("exponential", [&]() { return exponential_f64(rng, 1.8); });
    dump_f64("gamma_gt1", [&]() { return gamma_f64(rng, 3.7, 2.2); });
    dump_f64("gamma_lt1", [&]() { return gamma_f64(rng, 0.4, 1.5); });
    dump_f64("beta", [&]() { return beta_f64(rng, 2.2, 4.8); });
    dump_f64("beta_tiny", [&]() { return beta_f64(rng, 0.25, 0.35); });
    dump_f64("chi2", [&]() { return chi_squared_f64(rng, 5.5); });
    dump_f64("student_t", [&]() { return student_t_f64(rng, 6.0); });
    dump_f64("weibull", [&]() { return weibull_f64(rng, 1.7, 2.5); });
    dump_u64("poisson_knuth", [&]() { return poisson_u64(rng, 7.5); });
    dump_u64("poisson_ptrs", [&]() { return poisson_u64(rng, 45.0); });
    dump_u64("binomial_binv", [&]() { return binomial_u64(rng, 25ULL, 0.2); });
    dump_u64("binomial_btpe", [&]() { return binomial_u64(rng, 120ULL, 0.35); });
    dump_u64("binomial_flip", [&]() { return binomial_u64(rng, 200ULL, 0.8); });
    dump_u64("geometric", [&]() { return geometric_u64(rng, 0.3); });
    dump_u64("geometric_tiny", [&]() { return geometric_u64(rng, 1e-4); });
    const keel::f64 w[5] = {0.1, 0.25, 0.05, 0.4, 0.2};
    dump_u64("discrete", [&]() { return keel::as<keel::u64>(*discrete_index(rng, keel::ArrayRef<keel::f64>(w, 5))); });
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && keel::StringRef(argv[1]) == "--dump-ref") {
        return cli_dump_reference(keel::StringRef(argv[2]));
    }

    test_os_random();
    test_prng_determinism();
    test_mt19937_vectors();
    test_minimal_urbg_interop();
    test_batch_fill_generators();
    test_uniform_distributions();
    test_continuous_distributions();
    test_discrete_and_combinatorial();
    test_nan_inf_and_extreme_bounds();
    test_mt19937_extensions();
    test_session_rng();
    test_session_batch_and_permutations();
    test_wave5_distributions();

    if (g_failures == 0) {
        keel::println("All keel::random tests passed.");
        return 0;
    }
    keel::eprintln("{} test failure(s).", g_failures);
    return 1;
}
