#pragma once

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/bits.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/math.h"
#include "keel/os_random.h"
#include "keel/ref.h"
#include "keel/result.h"
#include "keel/static_array.h"
#include "keel/string.h"

namespace keel::random {

// ============================================================================
// 1. OS Cryptographic Entropy (re-exported from keel core)
// ============================================================================

using keel::os_random_bytes;
using keel::os_random_u32;
using keel::os_random_u64;

// ============================================================================
// 2. Deterministic Pseudo-Random Number Generators
// ============================================================================

/// SplitMix64: fast 64-bit state mixer and PRNG seeder.
struct SplitMix64 {
    u64 state = 0x9e3779b97f4a7c15ULL;

    constexpr SplitMix64() noexcept = default;
    constexpr explicit SplitMix64(u64 s) noexcept : state(s) {}

    constexpr void seed(u64 s) noexcept { state = s; }

    [[nodiscard]] constexpr u64 next_u64() noexcept {
        u64 z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    [[nodiscard]] constexpr u32 next_u32() noexcept { return as<u32>(next_u64() >> 32); }

    [[nodiscard]] constexpr f64 next_f64() noexcept {
        return as<f64>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    [[nodiscard]] constexpr f32 next_f32() noexcept {
        return as<f32>(next_u32() >> 8) * (1.0f / 16777216.0f);
    }

    [[nodiscard]] constexpr u64 operator()() noexcept { return next_u64(); }
};

/// xoshiro256++: fast, high-quality 64-bit general-purpose PRNG with 256-bit
/// state and exact jump functions for independent parallel streams.
struct Xoshiro256PlusPlus {
    StaticArray<u64, 4> s{};

    constexpr Xoshiro256PlusPlus() noexcept { seed(0x9e3779b97f4a7c15ULL); }
    constexpr explicit Xoshiro256PlusPlus(u64 init_seed) noexcept { seed(init_seed); }

    constexpr Xoshiro256PlusPlus(u64 s0, u64 s1, u64 s2, u64 s3) noexcept {
        if ((s0 | s1 | s2 | s3) == 0ULL) {
            seed(0ULL);
        } else {
            s[0] = s0;
            s[1] = s1;
            s[2] = s2;
            s[3] = s3;
        }
    }

    constexpr void seed(u64 init_seed) noexcept {
        SplitMix64 sm(init_seed);
        s[0] = sm.next_u64();
        s[1] = sm.next_u64();
        s[2] = sm.next_u64();
        s[3] = sm.next_u64();
        if ((s[0] | s[1] | s[2] | s[3]) == 0ULL) {
            s[0] = 0x9e3779b97f4a7c15ULL;
        }
    }

    [[nodiscard]] static Result<Xoshiro256PlusPlus> from_os() noexcept {
        StaticArray<u8, 32> buf{};
        const Error err = os_random_bytes(buf.as_mut_ref());
        if (err.is_err()) {
            return err;
        }
        const ByteRef view = buf.as_ref();
        auto load_u64 = [&view](usize off) noexcept -> u64 {
            return as<u64>(view[off + 0]) | (as<u64>(view[off + 1]) << 8) |
                   (as<u64>(view[off + 2]) << 16) | (as<u64>(view[off + 3]) << 24) |
                   (as<u64>(view[off + 4]) << 32) | (as<u64>(view[off + 5]) << 40) |
                   (as<u64>(view[off + 6]) << 48) | (as<u64>(view[off + 7]) << 56);
        };
        return Xoshiro256PlusPlus(load_u64(0), load_u64(8), load_u64(16), load_u64(24));
    }

    [[nodiscard]] constexpr u64 next_u64() noexcept {
        const u64 result = rotl(s[0] + s[3], 23) + s[0];
        const u64 t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    [[nodiscard]] constexpr u32 next_u32() noexcept { return as<u32>(next_u64() >> 32); }

    [[nodiscard]] constexpr f64 next_f64() noexcept {
        return as<f64>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    [[nodiscard]] constexpr f32 next_f32() noexcept {
        return as<f32>(next_u32() >> 8) * (1.0f / 16777216.0f);
    }

    [[nodiscard]] constexpr u64 operator()() noexcept { return next_u64(); }

    /// Advance the generator state by 2^128 calls to next_u64().
    constexpr void jump() noexcept {
        constexpr StaticArray<u64, 4> kJump{{
            0x180ec6d33cfd0abaULL, 0xd5a61266f0c9392cULL, 0xa9582618e03fc9aaULL, 0x39abdc4529b1661cULL}};
        apply_jump(kJump);
    }

    /// Advance the generator state by 2^192 calls to next_u64().
    constexpr void long_jump() noexcept {
        constexpr StaticArray<u64, 4> kLongJump{{
            0x76e15d3efefdcbbfULL, 0xc5004e441c522fb3ULL, 0x77710069854ee241ULL, 0x39109bb02acbe635ULL}};
        apply_jump(kLongJump);
    }

private:
    constexpr void apply_jump(const StaticArray<u64, 4>& poly) noexcept {
        u64 s0 = 0;
        u64 s1 = 0;
        u64 s2 = 0;
        u64 s3 = 0;
        for (usize i = 0; i < 4; ++i) {
            for (u32 b = 0; b < 64; ++b) {
                if ((poly[i] & (u64{1} << b)) != 0ULL) {
                    s0 ^= s[0];
                    s1 ^= s[1];
                    s2 ^= s[2];
                    s3 ^= s[3];
                }
                (void)next_u64();
            }
        }
        s[0] = s0;
        s[1] = s1;
        s[2] = s2;
        s[3] = s3;
    }
};

/// PCG32 (PCG-XSH-RR): compact 16-byte 32-bit generator with selectable streams.
struct Pcg32 {
    u64 state = 0;
    u64 inc = 0;

    constexpr explicit Pcg32(u64 init_state = 0x853c49e6748fea9bULL, u64 stream = 0xda3e39cb94b95bdbULL) noexcept {
        seed(init_state, stream);
    }

    constexpr void seed(u64 init_state, u64 stream = 0xda3e39cb94b95bdbULL) noexcept {
        state = 0ULL;
        inc = (stream << 1) | 1ULL;
        (void)next_u32();
        state += init_state;
        (void)next_u32();
    }

    [[nodiscard]] constexpr u32 next_u32() noexcept {
        const u64 oldstate = state;
        state = oldstate * 6364136223846793005ULL + inc;
        const u32 xorshifted = as<u32>(((oldstate >> 18) ^ oldstate) >> 27);
        const u32 rot = as<u32>(oldstate >> 59);
        return (xorshifted >> rot) | (xorshifted << ((0u - rot) & 31u));
    }

    [[nodiscard]] constexpr u64 next_u64() noexcept {
        const u64 hi = as<u64>(next_u32());
        const u64 lo = as<u64>(next_u32());
        return (hi << 32) | lo;
    }

    [[nodiscard]] constexpr f64 next_f64() noexcept {
        return as<f64>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    [[nodiscard]] constexpr f32 next_f32() noexcept {
        return as<f32>(next_u32() >> 8) * (1.0f / 16777216.0f);
    }

    [[nodiscard]] constexpr u32 operator()() noexcept { return next_u32(); }
};

/// Canonical Matsumoto-Nishimura 1998 32-bit Mersenne Twister (MT19937).
/// Bit-identical to reference mt19937ar.c across all platforms and compilers.
struct Mt19937 {
    static constexpr usize kStateSize = 624;

    explicit Mt19937(u32 s = 5489u) noexcept;

    /// Seed with a single 32-bit integer (canonical init_genrand).
    void seed(u32 s) noexcept;

    /// Seed with a single 32-bit integer, mapping 0 to the default seed 5489.
    void seed_zero_default(u32 s) noexcept { seed(s == 0u ? 5489u : s); }

    /// Seed with an array of 32-bit keys (canonical init_by_array).
    void seed_array(ArrayRef<u32> key) noexcept;

    /// Draw next 32-bit unsigned word.
    [[nodiscard]] u32 next_u32() noexcept;

    /// Draw 64 bits from two consecutive 32-bit draws (high word first).
    [[nodiscard]] u64 next_u64() noexcept;

    /// 53-bit uniform double in [0, 1) (canonical genrand_res53).
    [[nodiscard]] f64 next_f64() noexcept;

    /// 53-bit uniform double in (0, 1) (strictly positive, skips 0.0).
    [[nodiscard]] f64 next_f64_open() noexcept;

    /// Standard normal N(0, 1) via 256-layer Marsaglia-Tsang Ziggurat (reference-engine draw layout).
    [[nodiscard]] f64 next_normal_f64() noexcept;

    /// 24-bit uniform float in [0, 1).
    [[nodiscard]] f32 next_f32() noexcept;

    [[nodiscard]] u32 operator()() noexcept { return next_u32(); }

    /// Copy the internal 624-word state into `out_state` (size >= kStateSize) and return cursor index [0..624].
    [[nodiscard]] Result<usize> get_state(MutArrayRef<u32> out_state) const noexcept;

    /// Restore state from `in_state` (size >= kStateSize); guards against the absorbing all-zero state.
    [[nodiscard]] Error set_state(ArrayRef<u32> in_state, usize in_index) noexcept;

    /// Format internal state as `"mt19937 <624 u32 words> <m_mti>"`.
    [[nodiscard]] String serialize_state(Allocator* alloc = nullptr) const;

    /// Parse and restore internal state from `"mt19937 <624 u32 words> <idx>"`.
    [[nodiscard]] Error deserialize_state(StringRef blob) noexcept;

private:
    void twist() noexcept;

    StaticArray<u32, kStateSize> m_mt{};
    usize m_mti = kStateSize;
};

using DefaultRng = Xoshiro256PlusPlus;

// ============================================================================
// 3. Internal Generator Adapters & Shared Tables
// ============================================================================

namespace random_detail {

// 256-layer Marsaglia-Tsang Ziggurat tables for N(0, 1) (r = 3.6541528853610088).
// kZigguratX[0] = 0.0; kZigguratX[k+1] is the right endpoint of strip k (0..254),
// and kZigguratX[256] = v / f(r) is the virtual width of the base/tail strip.
extern const StaticArray<f64, 257> kZigguratX;
extern const StaticArray<f64, 257> kZigguratF;

void fill_uniform_xoshiro_f32(Xoshiro256PlusPlus& rng, MutArrayRef<f32> out, f32 low, f32 high) noexcept;
void fill_uniform_xoshiro_f64(Xoshiro256PlusPlus& rng, MutArrayRef<f64> out, f64 low, f64 high) noexcept;
void fill_normal_xoshiro_f32(Xoshiro256PlusPlus& rng, MutArrayRef<f32> out, f32 mean, f32 stddev) noexcept;
void fill_normal_xoshiro_f64(Xoshiro256PlusPlus& rng, MutArrayRef<f64> out, f64 mean, f64 stddev) noexcept;

// Portable 64x64 -> 128-bit unsigned multiplication (zero compiler extensions).
constexpr void mul_u64_hi_lo(u64 a, u64 b, u64& hi, u64& lo) noexcept {
    const u64 a_lo = a & 0xFFFFFFFFULL;
    const u64 a_hi = a >> 32;
    const u64 b_lo = b & 0xFFFFFFFFULL;
    const u64 b_hi = b >> 32;

    const u64 p0 = a_lo * b_lo;
    const u64 p1 = a_lo * b_hi;
    const u64 p2 = a_hi * b_lo;
    const u64 p3 = a_hi * b_hi;

    const u64 mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
    hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
    lo = (mid << 32) | (p0 & 0xFFFFFFFFULL);
}

template <typename G>
[[nodiscard]] inline u64 draw_u64(G& rng) noexcept {
    if constexpr (requires { rng.next_u64(); }) {
        return as<u64>(rng.next_u64());
    } else if constexpr (requires { rng.next_u32(); }) {
        const u64 hi = as<u64>(rng.next_u32());
        const u64 lo = as<u64>(rng.next_u32());
        return (hi << 32) | lo;
    } else {
        using R = decltype(rng());
        if constexpr (sizeof(R) >= 8) {
            return as<u64>(rng());
        } else {
            const u64 hi = as<u64>(as<u32>(rng()));
            const u64 lo = as<u64>(as<u32>(rng()));
            return (hi << 32) | lo;
        }
    }
}

template <typename G>
[[nodiscard]] inline u32 draw_u32(G& rng) noexcept {
    if constexpr (requires { rng.next_u32(); }) {
        return as<u32>(rng.next_u32());
    } else if constexpr (requires { rng.next_u64(); }) {
        return as<u32>(rng.next_u64() >> 32);
    } else {
        using R = decltype(rng());
        if constexpr (sizeof(R) >= 8) {
            return as<u32>(as<u64>(rng()) >> 32);
        } else {
            return as<u32>(rng());
        }
    }
}

// Accurate ln(k!) for all k >= 0 (< 1 ULP).
[[nodiscard]] inline f64 log_factorial(u64 k) noexcept {
    static constexpr StaticArray<f64, 33> kSmallLogFact{{
        0.00000000000000000000e+00, // 0!
        0.00000000000000000000e+00, // 1!
        6.93147180559945309417e-01, // 2!
        1.79175946922805500081e+00, // 3!
        3.17805383034794561965e+00, // 4!
        4.78749174278204599425e+00, // 5!
        6.57925121201010099506e+00, // 6!
        8.52516136106541430017e+00, // 7!
        1.06046029027452502284e+01, // 8!
        1.28018274800814696112e+01, // 9!
        1.51044125730755152952e+01, // 10!
        1.75023078458738858393e+01, // 11!
        1.99872144956618861495e+01, // 12!
        2.25521638531234228856e+01, // 13!
        2.51912211827386815000e+01, // 14!
        2.78992713838408915661e+01, // 15!
        3.06718601060806728038e+01, // 16!
        3.35050734501368888840e+01, // 17!
        3.63954452080330535762e+01, // 18!
        3.93398841871994940362e+01, // 19!
        4.23356164607534850297e+01, // 20!
        4.53801388984769080262e+01, // 21!
        4.84711813518352238796e+01, // 22!
        5.16066755677643735704e+01, // 23!
        5.47847293981123191901e+01, // 24!
        5.80036052229805199393e+01, // 25!
        6.12617017610020019848e+01, // 26!
        6.45575386270063310590e+01, // 27!
        6.78897431371815349829e+01, // 28!
        7.12570389671680090101e+01, // 29!
        7.46582363488301643855e+01, // 30!
        7.80922235533153106335e+01, // 31!
        8.15579594561150371785e+01, // 32!
    }};
    if (k <= 32ULL) {
        return kSmallLogFact[as<usize>(k)];
    }
    const f64 x = as<f64>(k);
    const f64 inv = 1.0 / x;
    const f64 inv2 = inv * inv;
    constexpr f64 kHalfLogTau = 0.91893853320467274178032973640562; // 0.5 * ln(2*pi)
    const f64 corr = inv * ((1.0 / 12.0) - inv2 * ((1.0 / 360.0) - inv2 * ((1.0 / 1260.0) - inv2 * (1.0 / 1680.0))));
    return (x + 0.5) * keel::log(x) - x + kHalfLogTau + corr;
}

} // namespace random_detail

// ============================================================================
// 4. Uniform Distributions
// ============================================================================

/// Uniform double in [0, 1) with 53-bit precision.
template <typename G>
[[nodiscard]] inline f64 uniform_f64(G& rng) noexcept {
    if constexpr (requires { rng.next_f64(); }) {
        return rng.next_f64();
    } else {
        return as<f64>(random_detail::draw_u64(rng) >> 11) * (1.0 / 9007199254740992.0);
    }
}

/// Strictly positive uniform double in (0, 1) with 53-bit precision.
template <typename G>
[[nodiscard]] inline f64 uniform_f64_open(G& rng) noexcept {
    if constexpr (requires { rng.next_f64_open(); }) {
        return rng.next_f64_open();
    } else {
        for (;;) {
            const u64 bits = random_detail::draw_u64(rng) >> 11;
            if (bits != 0ULL) {
                return as<f64>(bits) * (1.0 / 9007199254740992.0);
            }
        }
    }
}

/// Uniform double in [a, b). Returns `a` if `!(a < b)`.
template <typename G>
[[nodiscard]] inline f64 uniform_f64(G& rng, f64 a, f64 b) noexcept {
    if (!(a < b)) return a;
    return a + (b - a) * uniform_f64(rng);
}

/// Uniform float in [0, 1) with 24-bit precision.
template <typename G>
[[nodiscard]] inline f32 uniform_f32(G& rng) noexcept {
    if constexpr (requires { rng.next_f32(); }) {
        return rng.next_f32();
    } else {
        return as<f32>(random_detail::draw_u32(rng) >> 8) * (1.0f / 16777216.0f);
    }
}

/// Strictly positive uniform float in (0, 1) with 24-bit precision.
template <typename G>
[[nodiscard]] inline f32 uniform_f32_open(G& rng) noexcept {
    for (;;) {
        const u32 bits = random_detail::draw_u32(rng) >> 8;
        if (bits != 0u) {
            return as<f32>(bits) * (1.0f / 16777216.0f);
        }
    }
}

/// Uniform float in [a, b). Returns `a` if `!(a < b)`.
template <typename G>
[[nodiscard]] inline f32 uniform_f32(G& rng, f32 a, f32 b) noexcept {
    if (!(a < b)) return a;
    return a + (b - a) * uniform_f32(rng);
}

/// Unbiased uniform integer in [0, bound) via Lemire's nearly divisionless method.
/// Returns 0 if `bound <= 1`.
template <typename G>
[[nodiscard]] inline u64 uniform_u64_bound(G& rng, u64 bound) noexcept {
    if (bound <= 1ULL) return 0ULL;
    u64 hi = 0;
    u64 lo = 0;
    random_detail::mul_u64_hi_lo(random_detail::draw_u64(rng), bound, hi, lo);
    if (lo < bound) {
        const u64 threshold = (0ULL - bound) % bound;
        while (lo < threshold) {
            random_detail::mul_u64_hi_lo(random_detail::draw_u64(rng), bound, hi, lo);
        }
    }
    return hi;
}

/// Unbiased uniform u64 in inclusive range [lo, hi]. Returns `lo` if `lo >= hi`.
template <typename G>
[[nodiscard]] inline u64 uniform_u64(G& rng, u64 lo, u64 hi) noexcept {
    if (lo >= hi) return lo;
    const u64 span = hi - lo;
    if (span == Limits<u64>::kMax) {
        return random_detail::draw_u64(rng);
    }
    return lo + uniform_u64_bound(rng, span + 1ULL);
}

/// Unbiased uniform i64 in inclusive range [lo, hi]. Returns `lo` if `lo >= hi`.
template <typename G>
[[nodiscard]] inline i64 uniform_i64(G& rng, i64 lo, i64 hi) noexcept {
    if (lo >= hi) return lo;
    const u64 span = as<u64>(hi) - as<u64>(lo);
    if (span == Limits<u64>::kMax) {
        return as<i64>(random_detail::draw_u64(rng));
    }
    return as<i64>(as<u64>(lo) + uniform_u64_bound(rng, span + 1ULL));
}

/// Unbiased uniform usize in inclusive range [lo, hi]. Returns `lo` if `lo >= hi`.
template <typename G>
[[nodiscard]] inline usize uniform_usize(G& rng, usize lo, usize hi) noexcept {
    if (lo >= hi) return lo;
    return as<usize>(uniform_u64(rng, as<u64>(lo), as<u64>(hi)));
}

/// Bernoulli trial with success probability `p` in [0, 1].
template <typename G>
[[nodiscard]] inline bool bernoulli(G& rng, f64 p = 0.5) noexcept {
    if (!(p > 0.0)) return false;
    if (p >= 1.0) return true;
    return uniform_f64(rng) < p;
}

// ============================================================================
// 5. Continuous Distributions
// ============================================================================

/// Standard normal N(0, 1) via 256-layer Marsaglia-Tsang Ziggurat.
template <typename G>
[[nodiscard]] inline f64 normal_f64(G& rng) noexcept {
    for (;;) {
        const u64 bits = random_detail::draw_u64(rng);
        const usize k = as<usize>(bits >> 56);
        const i64 u53 = as<i64>(bits & 0x001FFFFFFFFFFFFFULL) - (i64{1} << 52);
        const f64 u = as<f64>(u53) * (1.0 / 4503599627370496.0);
        const f64 z = u * random_detail::kZigguratX[k + 1];
        if (keel::abs(z) < random_detail::kZigguratX[k]) {
            return z;
        }
        if (k == 255u) {
            constexpr f64 kR = 0x1.d3bb48209ad36p+1; // kZigguratX[255]
            constexpr f64 kInvR = 1.0 / kR;
            for (;;) {
                const f64 tx = -keel::log(uniform_f64_open(rng)) * kInvR;
                const f64 ty = -keel::log(uniform_f64_open(rng));
                if (ty + ty >= tx * tx) {
                    return (u53 >= 0) ? (kR + tx) : -(kR + tx);
                }
            }
        } else {
            const f64 y = (random_detail::kZigguratF[k] - random_detail::kZigguratF[k + 1]) * uniform_f64(rng);
            if (y < keel::exp(-0.5 * z * z) - random_detail::kZigguratF[k + 1]) {
                return z;
            }
        }
    }
}

/// Normal N(mean, stddev^2).
template <typename G>
[[nodiscard]] inline f64 normal_f64(G& rng, f64 mean, f64 stddev) noexcept {
    return mean + stddev * normal_f64(rng);
}

/// Standard normal float N(0, 1).
template <typename G>
[[nodiscard]] inline f32 normal_f32(G& rng) noexcept {
    return as<f32>(normal_f64(rng));
}

/// Normal float N(mean, stddev^2).
template <typename G>
[[nodiscard]] inline f32 normal_f32(G& rng, f32 mean, f32 stddev) noexcept {
    return mean + stddev * as<f32>(normal_f64(rng));
}

/// Log-normal distribution: exp(mu + sigma * N(0, 1)).
template <typename G>
[[nodiscard]] inline f64 lognormal_f64(G& rng, f64 mu = 0.0, f64 sigma = 1.0) noexcept {
    return keel::exp(mu + sigma * normal_f64(rng));
}

/// Exponential distribution with rate parameter `rate > 0` (mean = 1 / rate).
/// Returns IEEE NaN for non-positive or non-finite `rate`.
template <typename G>
[[nodiscard]] inline f64 exponential_f64(G& rng, f64 rate = 1.0) noexcept {
    if (!(rate > 0.0) || !keel::is_finite(rate)) return Limits<f64>::quiet_nan();
    return -keel::log(uniform_f64_open(rng)) / rate;
}

/// Gamma(shape, scale) via Marsaglia-Tsang (shape >= 1) and Ahrens-Dieter boost
/// (0 < shape < 1). Mean = shape * scale. Returns IEEE NaN for invalid parameters.
template <typename G>
[[nodiscard]] inline f64 gamma_f64(G& rng, f64 shape, f64 scale = 1.0) noexcept {
    if (!(shape > 0.0) || !keel::is_finite(shape) || !(scale > 0.0) || !keel::is_finite(scale)) {
        return Limits<f64>::quiet_nan();
    }
    if (shape < 1.0) {
        const f64 g = gamma_f64(rng, shape + 1.0, scale);
        const f64 u = uniform_f64_open(rng);
        return g * keel::pow(u, 1.0 / shape);
    }
    const f64 d = shape - (1.0 / 3.0);
    const f64 c = 1.0 / keel::sqrt(9.0 * d);
    for (;;) {
        const f64 x = normal_f64(rng);
        f64 v = 1.0 + c * x;
        if (v <= 0.0) continue;
        v = v * v * v;
        const f64 u = uniform_f64_open(rng);
        const f64 x2 = x * x;
        if (u < 1.0 - 0.0331 * x2 * x2) {
            return d * v * scale;
        }
        if (keel::log(u) < 0.5 * x2 + d * (1.0 - v + keel::log(v))) {
            return d * v * scale;
        }
    }
}

/// Beta(a, b) on [0, 1] for a > 0, b > 0. Returns IEEE NaN for invalid parameters.
template <typename G>
[[nodiscard]] inline f64 beta_f64(G& rng, f64 a, f64 b) noexcept {
    if (!(a > 0.0) || !keel::is_finite(a) || !(b > 0.0) || !keel::is_finite(b)) {
        return Limits<f64>::quiet_nan();
    }
    const f64 x = gamma_f64(rng, a, 1.0);
    const f64 y = gamma_f64(rng, b, 1.0);
    const f64 sum = x + y;
    if (sum > 0.0) {
        return x / sum;
    }
    // Underflow fallback for extremely small a, b via log-space Johnk method.
    for (;;) {
        const f64 log_u = keel::log(uniform_f64_open(rng)) / a;
        const f64 log_v = keel::log(uniform_f64_open(rng)) / b;
        const f64 mx = (log_u > log_v) ? log_u : log_v;
        const f64 log_sum = mx + keel::log(keel::exp(log_u - mx) + keel::exp(log_v - mx));
        if (log_sum <= 0.0) {
            return keel::exp(log_u - log_sum);
        }
    }
}

/// Chi-squared distribution with `df > 0` degrees of freedom. Returns IEEE NaN for invalid `df`.
template <typename G>
[[nodiscard]] inline f64 chi_squared_f64(G& rng, f64 df) noexcept {
    if (!(df > 0.0) || !keel::is_finite(df)) return Limits<f64>::quiet_nan();
    return gamma_f64(rng, 0.5 * df, 2.0);
}

/// Student's t distribution with `df > 0` degrees of freedom. Returns IEEE NaN for invalid `df`.
template <typename G>
[[nodiscard]] inline f64 student_t_f64(G& rng, f64 df) noexcept {
    if (!(df > 0.0) || !keel::is_finite(df)) return Limits<f64>::quiet_nan();
    const f64 z = normal_f64(rng);
    f64 v = chi_squared_f64(rng, df);
    if (v <= 0.0) {
        v = Limits<f64>::kMinPositive;
    }
    return z / keel::sqrt(v / df);
}

/// Weibull distribution with `shape > 0` (k) and `scale > 0` (lambda).
/// CDF: F(x) = 1 - exp(-(x / scale)^shape). Returns IEEE NaN for invalid parameters.
template <typename G>
[[nodiscard]] inline f64 weibull_f64(G& rng, f64 shape, f64 scale = 1.0) noexcept {
    if (!(shape > 0.0) || !keel::is_finite(shape) || !(scale > 0.0) || !keel::is_finite(scale)) {
        return Limits<f64>::quiet_nan();
    }
    return scale * keel::pow(-keel::log(uniform_f64_open(rng)), 1.0 / shape);
}

namespace random_detail {

template <typename G>
[[nodiscard]] inline f64 draw_res53_open(G& rng) noexcept {
    if constexpr (requires { rng.next_res53(); }) {
        return rng.next_res53();
    } else if constexpr (requires { rng.genRes53(); }) {
        return rng.genRes53();
    } else {
        return uniform_f64_open(rng);
    }
}

template <typename G>
[[nodiscard]] inline f64 draw_session_normal(G& rng) noexcept {
    if constexpr (requires { rng.next_normal(); }) {
        return rng.next_normal();
    } else if constexpr (requires { rng.nextNormal(); }) {
        return rng.nextNormal();
    } else {
        return normal_f64(rng);
    }
}

} // namespace random_detail

/// Extreme value (type-I minimum Gumbel) distribution with location `mu` and scale `sigma > 0`.
/// Returns IEEE NaN if `!(sigma > 0.0)`.
template <typename G>
[[nodiscard]] inline f64 extreme_value_f64(G& rng, f64 mu = 0.0, f64 sigma = 1.0) noexcept {
    if (!(sigma > 0.0)) return Limits<f64>::quiet_nan();
    const f64 u = random_detail::draw_res53_open(rng);
    const f64 safe = (u > 0.0) ? u : Limits<f64>::kMin;
    return mu + sigma * keel::log(-keel::log(safe));
}

/// Generalized Pareto distribution with shape `k`, scale `sigma > 0`, and threshold `theta`.
/// Returns IEEE NaN if `!(sigma > 0.0)`.
template <typename G>
[[nodiscard]] inline f64 generalized_pareto_f64(G& rng, f64 k, f64 sigma = 1.0,
                                                f64 theta = 0.0) noexcept {
    if (!(sigma > 0.0)) return Limits<f64>::quiet_nan();
    f64 u = random_detail::draw_res53_open(rng);
    if (u <= 0.0) u = Limits<f64>::kMin;
    return (k == 0.0) ? (theta - sigma * keel::log(u))
                      : (theta + sigma * (keel::pow(u, -k) - 1.0) / k);
}

/// Nakagami distribution with shape `mu > 0` and spread `omega > 0`.
/// Returns IEEE NaN for invalid parameters.
template <typename G>
[[nodiscard]] inline f64 nakagami_f64(G& rng, f64 mu, f64 omega = 1.0) noexcept {
    if (!(mu > 0.0 && omega > 0.0)) return Limits<f64>::quiet_nan();
    return keel::sqrt(gamma_f64(rng, mu, omega / mu));
}

/// Rayleigh distribution with scale `b >= 0` (`b == 0` returns `0.0`, negative/NaN returns IEEE NaN).
template <typename G>
[[nodiscard]] inline f64 rayleigh_f64(G& rng, f64 b = 1.0) noexcept {
    if (!(b > 0.0)) return (b == 0.0) ? 0.0 : Limits<f64>::quiet_nan();
    const f64 z1 = random_detail::draw_session_normal(rng);
    const f64 z2 = random_detail::draw_session_normal(rng);
    return keel::sqrt(z1 * z1 + z2 * z2) * b;
}

/// Rician distribution with noncentrality `s >= 0` and scale `sigma > 0`.
/// Returns IEEE NaN for invalid parameters.
template <typename G>
[[nodiscard]] inline f64 rician_f64(G& rng, f64 s, f64 sigma = 1.0) noexcept {
    if (!(s >= 0.0 && sigma > 0.0)) return Limits<f64>::quiet_nan();
    const f64 a = normal_f64(rng, s, sigma);
    const f64 b = normal_f64(rng, 0.0, sigma);
    return keel::sqrt(a * a + b * b);
}

/// Log-normal float distribution: exp(mu + sigma * N(0, 1)).
template <typename G>
[[nodiscard]] inline f32 lognormal_f32(G& rng, f32 mu = 0.0f, f32 sigma = 1.0f) noexcept {
    return as<f32>(lognormal_f64(rng, as<f64>(mu), as<f64>(sigma)));
}

/// Exponential float distribution with rate parameter `rate > 0` (mean = 1 / rate).
template <typename G>
[[nodiscard]] inline f32 exponential_f32(G& rng, f32 rate = 1.0f) noexcept {
    return as<f32>(exponential_f64(rng, as<f64>(rate)));
}

/// Gamma(shape, scale) float distribution.
template <typename G>
[[nodiscard]] inline f32 gamma_f32(G& rng, f32 shape, f32 scale = 1.0f) noexcept {
    return as<f32>(gamma_f64(rng, as<f64>(shape), as<f64>(scale)));
}

/// Beta(a, b) float distribution on [0, 1] for a > 0, b > 0.
template <typename G>
[[nodiscard]] inline f32 beta_f32(G& rng, f32 a, f32 b) noexcept {
    return as<f32>(beta_f64(rng, as<f64>(a), as<f64>(b)));
}

/// Chi-squared float distribution with `df > 0` degrees of freedom.
template <typename G>
[[nodiscard]] inline f32 chi_squared_f32(G& rng, f32 df) noexcept {
    return as<f32>(chi_squared_f64(rng, as<f64>(df)));
}

/// Student's t float distribution with `df > 0` degrees of freedom.
template <typename G>
[[nodiscard]] inline f32 student_t_f32(G& rng, f32 df) noexcept {
    return as<f32>(student_t_f64(rng, as<f64>(df)));
}

/// Weibull float distribution with `shape > 0` (k) and `scale > 0` (lambda).
template <typename G>
[[nodiscard]] inline f32 weibull_f32(G& rng, f32 shape, f32 scale = 1.0f) noexcept {
    return as<f32>(weibull_f64(rng, as<f64>(shape), as<f64>(scale)));
}

// ============================================================================
// 6. Discrete & Combinatorial Distributions
// ============================================================================

/// Poisson distribution with mean `mean >= 0`.
/// Uses Knuth's method for mean < 30 and Hormann's PTRS for mean >= 30.
template <typename G>
[[nodiscard]] inline u64 poisson_u64(G& rng, f64 mean) noexcept {
    if (!(mean > 0.0) || !keel::is_finite(mean)) return 0ULL;
    if (mean >= 18446744073709551615.0) return Limits<u64>::kMax;

    if (mean < 30.0) {
        const f64 limit = keel::exp(-mean);
        f64 prod = 1.0;
        u64 k = 0;
        do {
            ++k;
            prod *= uniform_f64_open(rng);
        } while (prod > limit);
        return k - 1ULL;
    }

    // Hormann (1993) PTRS: Transformed Rejection with Squeeze.
    const f64 smu = keel::sqrt(mean);
    const f64 b = 0.931 + 2.53 * smu;
    const f64 a = -0.059 + 0.02483 * b;
    const f64 inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    const f64 v_r = 0.9277 - 3.6224 / (b - 2.0);
    const f64 log_mean = keel::log(mean);

    for (;;) {
        const f64 u = uniform_f64(rng) - 0.5;
        const f64 v = uniform_f64_open(rng);
        const f64 us = 0.5 - keel::abs(u);
        const f64 kf = keel::floor((2.0 * a / us + b) * u + mean + 0.43);
        if (kf < 0.0 || kf >= 18446744073709551615.0) continue;
        const u64 k = as<u64>(kf);
        if (us >= 0.07 && v <= v_r) return k;
        if (us < 0.013 && v > us) continue;
        if (keel::log(v * inv_alpha / (a / (us * us) + b)) <=
            -mean + as<f64>(k) * log_mean - random_detail::log_factorial(k)) {
            return k;
        }
    }
}

/// Binomial(n, p) count of successes in `n` trials with probability `p`.
/// Uses inverse CDF (BINV) for n*min(p, 1-p) < 10 and BTPE (Kachitvichyanukul
/// & Schmeiser 1988) for larger means.
template <typename G>
[[nodiscard]] inline u64 binomial_u64(G& rng, u64 n, f64 p) noexcept {
    if (n == 0ULL || !(p > 0.0)) return 0ULL;
    if (p >= 1.0) return n;

    const bool flipped = (p > 0.5);
    const f64 pp = flipped ? (1.0 - p) : p;
    const f64 q = 1.0 - pp;
    const f64 nf = as<f64>(n);
    const f64 np = nf * pp;

    u64 result = 0;
    if (np < 10.0) {
        // BINV: inverse CDF search.
        const f64 s = pp / q;
        const f64 a = (nf + 1.0) * s;
        f64 r = keel::pow(q, nf);
        f64 u = uniform_f64(rng);
        u64 x = 0;
        while (u > r && x < n) {
            u -= r;
            ++x;
            r *= (a / as<f64>(x) - s);
            if (r <= 0.0) break;
        }
        result = x;
    } else if (n > (u64{1} << 52)) {
        // Normal approximation for astronomically large n where f64 loses integer granularity.
        const f64 stddev = keel::sqrt(np * q);
        const f64 sample = keel::round(np + stddev * normal_f64(rng));
        if (sample <= 0.0) {
            result = 0ULL;
        } else if (sample >= nf) {
            result = n;
        } else {
            result = as<u64>(sample);
        }
    } else {
        // BTPE: Binomial Triangle-Parallelogram-Exponential rejection.
        const f64 fm = np + pp;
        const i64 m = as<i64>(fm);
        const f64 npq = np * q;
        const f64 p1 = keel::floor(2.195 * keel::sqrt(npq) - 4.6 * q) + 0.5;
        const f64 xm = as<f64>(m) + 0.5;
        const f64 xl = xm - p1;
        const f64 xr = xm + p1;
        const f64 c = 0.134 + 20.5 / (15.3 + as<f64>(m));
        const f64 al = (fm - xl) / (fm - xl * pp);
        const f64 laml = al * (1.0 + 0.5 * al);
        const f64 ar = (xr - fm) / (xr * q);
        const f64 lamr = ar * (1.0 + 0.5 * ar);
        const f64 p2 = p1 * (1.0 + c + c);
        const f64 p3 = p2 + c / laml;
        const f64 p4 = p3 + c / lamr;
        const f64 r_ratio = pp / q;
        const f64 log_pq = keel::log(r_ratio);
        const f64 g_val = (nf + 1.0) * r_ratio;

        i64 y = 0;
        for (;;) {
            const f64 u = uniform_f64(rng) * p4;
            f64 v = uniform_f64_open(rng);
            if (u <= p1) {
                y = as<i64>(keel::floor(xm - p1 * v + u));
                break;
            }
            if (u <= p2) {
                const f64 x = xl + (u - p1) / c;
                v = v * c + 1.0 - keel::abs(xm - x) / p1;
                if (v > 1.0 || v <= 0.0) continue;
                y = as<i64>(keel::floor(x));
            } else if (u <= p3) {
                const f64 yf = keel::floor(xl + keel::log(v) / laml);
                if (yf < 0.0) continue;
                y = as<i64>(yf);
                v = v * (u - p2) * laml;
            } else {
                const f64 yf = keel::floor(xr - keel::log(v) / lamr);
                if (yf > nf) continue;
                y = as<i64>(yf);
                v = v * (u - p3) * lamr;
            }

            const i64 k = (y >= m) ? (y - m) : (m - y);
            if (k <= 20 || as<f64>(k) >= 0.5 * npq - 1.0) {
                f64 f = 1.0;
                if (m < y) {
                    for (i64 i = m + 1; i <= y; ++i) {
                        f *= (g_val / as<f64>(i) - r_ratio);
                    }
                } else if (m > y) {
                    for (i64 i = y + 1; i <= m; ++i) {
                        f /= (g_val / as<f64>(i) - r_ratio);
                    }
                }
                if (v <= f) break;
            } else {
                const f64 kf = as<f64>(k);
                const f64 rho = (kf / npq) * ((kf * (kf / 3.0 + 0.625) + (1.0 / 6.0)) / npq + 0.5);
                const f64 t = -(kf * kf) / (2.0 * npq);
                const f64 log_v = keel::log(v);
                if (log_v < t - rho) break;
                if (log_v > t + rho) continue;
                const f64 log_f = (random_detail::log_factorial(as<u64>(m)) +
                                   random_detail::log_factorial(n - as<u64>(m)) -
                                   random_detail::log_factorial(as<u64>(y)) -
                                   random_detail::log_factorial(n - as<u64>(y))) +
                                  as<f64>(y - m) * log_pq;
                if (log_v <= log_f) break;
            }
        }
        result = as<u64>(y);
    }

    return flipped ? (n - result) : result;
}

/// Geometric distribution: number of failures before the first success (0-based),
/// P(X = k) = (1 - p)^k * p.
template <typename G>
[[nodiscard]] inline u64 geometric_u64(G& rng, f64 p) noexcept {
    if (!(p > 0.0)) return Limits<u64>::kMax;
    if (p >= 1.0) return 0ULL;
    const f64 val = keel::floor(keel::log(uniform_f64_open(rng)) / keel::log1p(-p));
    if (val <= 0.0) return 0ULL;
    if (val >= 18446744073709551615.0) return Limits<u64>::kMax;
    return as<u64>(val);
}

/// Discrete categorical draw from non-negative finite `weights` with at least one positive weight.
/// Returns `ErrorCode::InvalidArgument` if `weights` is empty, contains negative/non-finite values, or sums to zero.
template <typename G>
[[nodiscard]] inline Result<usize> discrete_index(G& rng, ArrayRef<f64> weights) noexcept {
    if (weights.empty()) return ErrorCode::InvalidArgument;
    f64 max_w = 0.0;
    usize last_positive = 0;
    for (usize i = 0; i < weights.size(); ++i) {
        const f64 w = weights[i];
        if (!keel::is_finite(w) || w < 0.0) {
            return ErrorCode::InvalidArgument;
        }
        if (w > 0.0) {
            if (w > max_w) max_w = w;
            last_positive = i;
        }
    }
    if (!(max_w > 0.0)) return ErrorCode::InvalidArgument;
    const f64 inv_max = 1.0 / max_w;
    f64 total = 0.0;
    for (usize i = 0; i < weights.size(); ++i) {
        const f64 w = weights[i];
        if (w > 0.0) {
            total += w * inv_max;
        }
    }
    const f64 target = uniform_f64(rng) * total;
    f64 accum = 0.0;
    for (usize i = 0; i < weights.size(); ++i) {
        const f64 w = weights[i];
        if (w > 0.0) {
            accum += w * inv_max;
            if (target < accum) return i;
        }
    }
    return last_positive;
}

/// Discrete categorical draw from non-negative finite float `weights` with at least one positive weight.
template <typename G>
[[nodiscard]] inline Result<usize> discrete_index(G& rng, ArrayRef<f32> weights) noexcept {
    if (weights.empty()) return ErrorCode::InvalidArgument;
    f64 max_w = 0.0;
    usize last_positive = 0;
    for (usize i = 0; i < weights.size(); ++i) {
        const f64 w = as<f64>(weights[i]);
        if (!keel::is_finite(w) || w < 0.0) {
            return ErrorCode::InvalidArgument;
        }
        if (w > 0.0) {
            if (w > max_w) max_w = w;
            last_positive = i;
        }
    }
    if (!(max_w > 0.0)) return ErrorCode::InvalidArgument;
    const f64 inv_max = 1.0 / max_w;
    f64 total = 0.0;
    for (usize i = 0; i < weights.size(); ++i) {
        const f64 w = as<f64>(weights[i]);
        if (w > 0.0) {
            total += w * inv_max;
        }
    }
    const f64 target = uniform_f64(rng) * total;
    f64 accum = 0.0;
    for (usize i = 0; i < weights.size(); ++i) {
        const f64 w = as<f64>(weights[i]);
        if (w > 0.0) {
            accum += w * inv_max;
            if (target < accum) return i;
        }
    }
    return last_positive;
}

/// Build a monotonic prefix CDF in `out_cdf` (same length as `weights`), scaled by `1 / max(weights)`
/// to prevent overflow on extreme weights. Returns the index of the last strictly positive weight.
template <typename W>
    requires(IsSame<W, f64> || IsSame<W, f32>)
[[nodiscard]] inline Result<usize> discrete_build_cdf(ArrayRef<W> weights, MutArrayRef<f64> out_cdf) noexcept {
    if (weights.empty() || out_cdf.size() != weights.size()) {
        return ErrorCode::InvalidArgument;
    }
    f64 max_w = 0.0;
    usize last_positive = 0;
    for (usize i = 0; i < weights.size(); ++i) {
        const f64 w = as<f64>(weights[i]);
        if (!keel::is_finite(w) || w < 0.0) {
            return ErrorCode::InvalidArgument;
        }
        if (w > 0.0) {
            if (w > max_w) max_w = w;
            last_positive = i;
        }
    }
    if (!(max_w > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const f64 inv_max = 1.0 / max_w;
    f64 accum = 0.0;
    f64* dst = out_cdf.data();
    for (usize i = 0; i < weights.size(); ++i) {
        const f64 w = as<f64>(weights[i]);
        if (w > 0.0) {
            accum += w * inv_max;
        }
        dst[i] = accum;
    }
    return last_positive;
}

/// Draw `out.size()` categorical 0-based indices in O(K log N) from a precomputed prefix CDF
/// produced by `discrete_build_cdf`.
template <typename G>
inline void discrete_sample_cdf(G& rng, ArrayRef<f64> cdf, usize last_positive, MutArrayRef<usize> out) noexcept {
    if (out.empty() || cdf.empty() || last_positive >= cdf.size()) return;
    const f64* cp = cdf.data();
    const f64 total = cp[last_positive];
    usize* dst = out.data();
    for (usize i = 0; i < out.size(); ++i) {
        const f64 target = uniform_f64(rng) * total;
        if (target >= total) {
            dst[i] = last_positive;
            continue;
        }
        usize lo = 0;
        usize hi = last_positive;
        while (lo < hi) {
            const usize mid = lo + (hi - lo) / 2;
            if (cp[mid] <= target) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        dst[i] = lo;
    }
}

/// Batch categorical sampling with replacement in O(N + K log N) using thread-local scratch memory.
template <typename G, typename W>
    requires(IsSame<W, f64> || IsSame<W, f32>)
[[nodiscard]] inline Error discrete_sample_n(G& rng, ArrayRef<W> weights, MutArrayRef<usize> out,
                                             Allocator* conflict_alloc = nullptr) noexcept {
    if (weights.empty()) return ErrorCode::InvalidArgument;
    ArenaTemp scratch = get_scratch(conflict_alloc);
    MutArrayRef<f64> cdf = scratch.alloc_slice<f64>(weights.size());
    if (cdf.size() != weights.size()) return ErrorCode::Overflow;
    const Result<usize> last_pos = discrete_build_cdf(weights, cdf);
    if (last_pos.is_err()) return last_pos.error();
    discrete_sample_cdf(rng, ArrayRef<f64>(cdf.data(), cdf.size()), *last_pos, out);
    return ErrorCode::Ok;
}

namespace random_detail {
struct WeightedSampleKey {
    f64 key;
    usize index;
};
} // namespace random_detail

/// Weighted sampling without replacement via Efraimidis-Spirakis (2006) exponential race keys in O(N log N).
/// Writes `take = min(out.size(), positive_weight_count)` distinct 0-based indices into `out` and returns `take`.
template <typename G, typename W>
    requires(IsSame<W, f64> || IsSame<W, f32>)
[[nodiscard]] inline Result<usize> discrete_sample_without_replacement(
    G& rng, ArrayRef<W> weights, MutArrayRef<usize> out, Allocator* conflict_alloc = nullptr) noexcept {
    if (weights.empty()) return ErrorCode::InvalidArgument;
    usize pos_count = 0;
    for (usize i = 0; i < weights.size(); ++i) {
        const f64 w = as<f64>(weights[i]);
        if (!keel::is_finite(w) || w < 0.0) {
            return ErrorCode::InvalidArgument;
        }
        if (w > 0.0) {
            ++pos_count;
        }
    }
    if (pos_count == 0) return ErrorCode::InvalidArgument;
    const usize take = (out.size() < pos_count) ? out.size() : pos_count;
    if (take == 0) return usize{0};

    ArenaTemp scratch = get_scratch(conflict_alloc);
    MutArrayRef<random_detail::WeightedSampleKey> keyed =
        scratch.alloc_slice<random_detail::WeightedSampleKey>(pos_count);
    if (keyed.size() != pos_count) return ErrorCode::Overflow;

    usize cursor = 0;
    for (usize i = 0; i < weights.size(); ++i) {
        const f64 w = as<f64>(weights[i]);
        if (w > 0.0) {
            const f64 e = keel::max(exponential_f64(rng, 1.0), 1e-300);
            keyed[cursor++] = {-e / w, i};
        }
    }
    keel::partial_sort(keyed.begin(), keyed.begin() + take, keyed.end(),
                       [](const random_detail::WeightedSampleKey& a,
                          const random_detail::WeightedSampleKey& b) noexcept { return a.key > b.key; });
    for (usize k = 0; k < take; ++k) {
        out[k] = keyed[k].index;
    }
    return take;
}

/// In-place Fisher-Yates shuffle.
template <typename G, typename T>
inline void shuffle(G& rng, MutArrayRef<T> data) noexcept {
    for (usize i = data.size(); i > 1; --i) {
        const usize j = as<usize>(uniform_u64_bound(rng, as<u64>(i)));
        if (j != i - 1) {
            T tmp = static_cast<T&&>(data[i - 1]);
            data[i - 1] = static_cast<T&&>(data[j]);
            data[j] = static_cast<T&&>(tmp);
        }
    }
}

/// Uniformly sample `k = min(n, out.size())` distinct indices from [0, n)
/// without replacement in random order (zero heap allocations).
/// Returns the number of indices written into `out`.
template <typename G>
[[nodiscard]] inline usize sample_indices(G& rng, usize n, MutArrayRef<usize> out) noexcept {
    const usize k = (n < out.size()) ? n : out.size();
    if (k == 0) return 0;
    for (usize i = 0; i < k; ++i) {
        out[i] = i;
    }
    for (usize i = k; i < n; ++i) {
        const usize j = as<usize>(uniform_u64_bound(rng, as<u64>(i + 1)));
        if (j < k) {
            out[j] = i;
        }
    }
    shuffle(rng, MutArrayRef<usize>(out.data(), k));
    return k;
}

// ============================================================================
// 7. High-Throughput Batch Array Generators
// ============================================================================

/// Fill `out` with uniform floats in `[low, high)`. Writes `low` if `!(low < high)`.
template <typename G>
inline void fill_uniform(G& rng, MutArrayRef<f32> out, f32 low = 0.0f, f32 high = 1.0f) noexcept {
    if (out.empty()) return;
    if constexpr (IsSame<G, Xoshiro256PlusPlus>) {
        random_detail::fill_uniform_xoshiro_f32(rng, out, low, high);
    } else {
        const usize n = out.size();
        f32* dst = out.data();
        if (!(low < high)) {
            for (usize i = 0; i < n; ++i) {
                dst[i] = low;
            }
            return;
        }
        if (low == 0.0f && high == 1.0f) {
            for (usize i = 0; i < n; ++i) {
                dst[i] = uniform_f32(rng);
            }
            return;
        }
        const f32 max_below = keel::nextafter(high, low);
        const f32 span = high - low;
        if (keel::is_finite(span)) {
            for (usize i = 0; i < n; ++i) {
                const f32 v = low + span * uniform_f32(rng);
                dst[i] = (v < high) ? v : max_below;
            }
        } else {
            for (usize i = 0; i < n; ++i) {
                const f32 u = uniform_f32(rng);
                const f32 v = (1.0f - u) * low + u * high;
                dst[i] = (v < high) ? v : max_below;
            }
        }
    }
}

/// Fill `out` with uniform doubles in `[low, high)`. Writes `low` if `!(low < high)`.
template <typename G>
inline void fill_uniform(G& rng, MutArrayRef<f64> out, f64 low = 0.0, f64 high = 1.0) noexcept {
    if (out.empty()) return;
    if constexpr (IsSame<G, Xoshiro256PlusPlus>) {
        random_detail::fill_uniform_xoshiro_f64(rng, out, low, high);
    } else {
        const usize n = out.size();
        f64* dst = out.data();
        if (!(low < high)) {
            for (usize i = 0; i < n; ++i) {
                dst[i] = low;
            }
            return;
        }
        if (low == 0.0 && high == 1.0) {
            for (usize i = 0; i < n; ++i) {
                dst[i] = uniform_f64(rng);
            }
            return;
        }
        const f64 max_below = keel::nextafter(high, low);
        const f64 span = high - low;
        if (keel::is_finite(span)) {
            for (usize i = 0; i < n; ++i) {
                const f64 v = low + span * uniform_f64(rng);
                dst[i] = (v < high) ? v : max_below;
            }
        } else {
            for (usize i = 0; i < n; ++i) {
                const f64 u = uniform_f64(rng);
                const f64 v = (1.0 - u) * low + u * high;
                dst[i] = (v < high) ? v : max_below;
            }
        }
    }
}

/// Fill `out` with normal floats `N(mean, stddev^2)`.
template <typename G>
inline void fill_normal(G& rng, MutArrayRef<f32> out, f32 mean = 0.0f, f32 stddev = 1.0f) noexcept {
    if (out.empty()) return;
    if constexpr (IsSame<G, Xoshiro256PlusPlus>) {
        random_detail::fill_normal_xoshiro_f32(rng, out, mean, stddev);
    } else {
        const usize n = out.size();
        f32* dst = out.data();
        for (usize i = 0; i < n; ++i) {
            dst[i] = mean + stddev * as<f32>(normal_f64(rng));
        }
    }
}

/// Fill `out` with normal doubles `N(mean, stddev^2)`.
template <typename G>
inline void fill_normal(G& rng, MutArrayRef<f64> out, f64 mean = 0.0, f64 stddev = 1.0) noexcept {
    if (out.empty()) return;
    if constexpr (IsSame<G, Xoshiro256PlusPlus>) {
        random_detail::fill_normal_xoshiro_f64(rng, out, mean, stddev);
    } else {
        const usize n = out.size();
        f64* dst = out.data();
        for (usize i = 0; i < n; ++i) {
            dst[i] = mean + stddev * normal_f64(rng);
        }
    }
}

// ============================================================================
// 8. Session RNG & Legacy Stream Compatibility
// ============================================================================

/// Seedable session random-number stream encapsulating MT19937 and legacy v4/v5 generators.
class SessionRng {
public:
    using result_type = u32;
    static constexpr u32 min() noexcept { return 0u; }
    static constexpr u32 max() noexcept { return 0xFFFFFFFFu; }

    SessionRng() noexcept { seed(0ULL); }

    [[nodiscard]] u32 operator()() noexcept { return next_u32(); }
    [[nodiscard]] u32 next_u32() noexcept { return m_mt.next_u32(); }
    [[nodiscard]] f64 next_res53() noexcept { return m_mt.next_f64_open(); }
    [[nodiscard]] f64 next_uniform() noexcept;
    [[nodiscard]] f64 next_f64() noexcept { return next_uniform(); }
    [[nodiscard]] f64 next_normal() noexcept;

    void seed(u64 s) noexcept;
    void shuffle() noexcept;
    [[nodiscard]] String serialize_state(Allocator* alloc = nullptr) const;
    [[nodiscard]] Error deserialize_state(StringRef blob) noexcept;

    [[nodiscard]] Mt19937& mt() noexcept { return m_mt; }
    [[nodiscard]] const Mt19937& mt() const noexcept { return m_mt; }

    void enter_legacy_mode() noexcept;
    void set_legacy_v4_rand(u64 s) noexcept;
    void set_legacy_v4_randn(u64 s) noexcept;
    void set_legacy_v4(u64 s) noexcept;
    void set_legacy_twister_rand(u64 s) noexcept;
    void set_legacy_twister_rand_state(ArrayRef<u32> state, i32 idx) noexcept;
    void set_legacy_v5_rand(u64 s) noexcept;
    void set_legacy_v5_rand_state(ArrayRef<f64> z32, usize idx, f64 borrow, u32 j) noexcept;
    void set_legacy_v5_randn(u64 s) noexcept;
    void set_legacy_v5_randn_state(u32 icng, u32 jsr) noexcept;

    [[nodiscard]] u64 legacy_rand_seed() const noexcept { return m_v4_rand_seed; }
    [[nodiscard]] u64 legacy_randn_seed() const noexcept { return m_v4_randn_seed; }
    [[nodiscard]] u32 v5_randn_icng() const noexcept { return m_v5_icng; }
    [[nodiscard]] u32 v5_randn_jsr() const noexcept { return m_v5_jsr; }
    [[nodiscard]] bool legacy_v4() const noexcept { return m_legacy_mode && (m_legacy_v4_rand || m_legacy_v4_randn); }
    [[nodiscard]] ArrayRef<f64> v5_swb_z() const noexcept { return m_v5_swb_z.as_ref(); }
    [[nodiscard]] usize v5_swb_idx() const noexcept { return m_v5_swb_idx; }
    [[nodiscard]] f64 v5_swb_borrow() const noexcept { return m_v5_swb_borrow; }
    [[nodiscard]] u32 v5_swb_j() const noexcept { return m_v5_swb_j; }

    [[nodiscard]] f64 v4_uniform() noexcept;
    [[nodiscard]] f64 v5_uniform() noexcept;
    [[nodiscard]] f64 v4_randn_uniform() noexcept;
    [[nodiscard]] f64 v4_normal() noexcept;
    [[nodiscard]] f64 v5_normal() noexcept;

private:
    [[nodiscard]] u32 shr3_step() noexcept;

    Mt19937 m_mt{};
    bool m_legacy_mode = false;
    bool m_legacy_v4_rand = false;
    bool m_legacy_v5_rand = false;
    bool m_legacy_v4_randn = false;
    StaticArray<f64, 32> m_v5_swb_z{};
    usize m_v5_swb_idx = 0;
    f64 m_v5_swb_borrow = 0.0;
    u32 m_v5_swb_j = 0x80000000u;
    u64 m_v4_rand_seed = 0ULL;
    u64 m_v4_rand_state = 1144108930ULL;
    u64 m_v4_randn_seed = 0ULL;
    u64 m_v4_randn_state = 1144108930ULL;
    u32 m_v5_icng = 362436069u;
    u32 m_v5_jsr = 521288629u;
};

/// Fill `dst` with session-aware uniform U(0, 1) draws.
void fill_session_uniform(SessionRng& rng, MutArrayRef<f64> dst) noexcept;

/// Fill `dst` with N(0, sigma^2) draws from the session normal stream.
void fill_session_normal(SessionRng& rng, MutArrayRef<f64> dst, f64 sigma = 1.0) noexcept;

/// Fill `dst` with independent (re, im) ~ N(0, sigma^2) draws per element.
void fill_complex_normal(SessionRng& rng, MutArrayRef<c64> dst, f64 sigma = 1.0) noexcept;

/// Fill `dst` with CN(0, 1): draws all real components first, then all imaginary components, scaled by sqrt(0.5).
void fill_rayleigh_cn01(SessionRng& rng, MutArrayRef<c64> dst, Allocator* scratch_alloc = nullptr) noexcept;

/// Fill `dst` with canonical 53-bit MT19937 uniforms in (0, 1).
void fill_res53(SessionRng& rng, MutArrayRef<f64> dst) noexcept;

/// Fill `dst` using a fresh local MT19937 seeded via `seed_zero_default(seed)`.
void fill_res53_seeded(u32 seed, MutArrayRef<f64> dst) noexcept;

/// Fill `dst` with uniform integers in `[lo, hi]` stored as `f64`. Returns `InvalidArgument` if `lo > hi`.
[[nodiscard]] Error fill_uniform_int_f64(SessionRng& rng, i64 lo, i64 hi, MutArrayRef<f64> dst) noexcept;

/// 1-arg permutation of `1..dst.size()` via `[~, p] = stable_sort(u)`.
void randperm_sort_1based(SessionRng& rng, MutArrayRef<f64> dst, Allocator* scratch_alloc = nullptr);

/// 2-arg k-permutation of `1..n` into `dst[0..k)` using session uniform draws.
[[nodiscard]] Error randperm_k_1based(SessionRng& rng, usize n, usize k, MutArrayRef<f64> dst,
                                      Allocator* scratch_alloc = nullptr);

} // namespace keel::random
