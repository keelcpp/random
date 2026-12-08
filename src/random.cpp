#include "keel/random.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/format.h"
#include "keel/hash_map.h"
#include "keel/time.h"

namespace keel::random {

// ============================================================================
// 1. Mt19937 (Matsumoto-Nishimura 1998)
// ============================================================================

namespace {
constexpr usize kMtN = Mt19937::kStateSize;
constexpr usize kMtM = 397;
constexpr u32 kMtMatrixA = 0x9908b0dfu;
constexpr u32 kMtUpperMask = 0x80000000u;
constexpr u32 kMtLowerMask = 0x7fffffffu;
} // namespace

Mt19937::Mt19937(u32 s) noexcept {
    seed(s);
}

void Mt19937::seed(u32 s) noexcept {
    m_mt[0] = s;
    for (usize i = 1; i < kMtN; ++i) {
        m_mt[i] = 1812433253u * (m_mt[i - 1] ^ (m_mt[i - 1] >> 30)) + as<u32>(i);
    }
    m_mti = kMtN;
}

void Mt19937::seed_array(ArrayRef<u32> key) noexcept {
    if (key.empty()) {
        seed(5489u);
        return;
    }
    seed(19650218u);
    usize i = 1;
    usize j = 0;
    usize k = (kMtN > key.size()) ? kMtN : key.size();
    for (; k > 0; --k) {
        m_mt[i] = (m_mt[i] ^ ((m_mt[i - 1] ^ (m_mt[i - 1] >> 30)) * 1664525u)) + key[j] + as<u32>(j);
        ++i;
        ++j;
        if (i >= kMtN) {
            m_mt[0] = m_mt[kMtN - 1];
            i = 1;
        }
        if (j >= key.size()) {
            j = 0;
        }
    }
    for (k = kMtN - 1; k > 0; --k) {
        m_mt[i] = (m_mt[i] ^ ((m_mt[i - 1] ^ (m_mt[i - 1] >> 30)) * 1566083941u)) - as<u32>(i);
        ++i;
        if (i >= kMtN) {
            m_mt[0] = m_mt[kMtN - 1];
            i = 1;
        }
    }
    m_mt[0] = kMtUpperMask; // Assures non-zero initial array.
    m_mti = kMtN;
}

void Mt19937::twist() noexcept {
    static constexpr u32 kMag01[2] = {0u, kMtMatrixA};
    usize kk = 0;
    for (; kk < kMtN - kMtM; ++kk) {
        const u32 y = (m_mt[kk] & kMtUpperMask) | (m_mt[kk + 1] & kMtLowerMask);
        m_mt[kk] = m_mt[kk + kMtM] ^ (y >> 1) ^ kMag01[y & 1u];
    }
    for (; kk < kMtN - 1; ++kk) {
        const u32 y = (m_mt[kk] & kMtUpperMask) | (m_mt[kk + 1] & kMtLowerMask);
        m_mt[kk] = m_mt[kk + (kMtM - kMtN)] ^ (y >> 1) ^ kMag01[y & 1u];
    }
    const u32 y = (m_mt[kMtN - 1] & kMtUpperMask) | (m_mt[0] & kMtLowerMask);
    m_mt[kMtN - 1] = m_mt[kMtM - 1] ^ (y >> 1) ^ kMag01[y & 1u];
    m_mti = 0;
}

u32 Mt19937::next_u32() noexcept {
    if (m_mti >= kMtN) {
        twist();
    }
    u32 y = m_mt[m_mti++];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= (y >> 18);
    return y;
}

u64 Mt19937::next_u64() noexcept {
    const u64 hi = as<u64>(next_u32());
    const u64 lo = as<u64>(next_u32());
    return (hi << 32) | lo;
}

f64 Mt19937::next_f64() noexcept {
    const u32 a = next_u32() >> 5;
    const u32 b = next_u32() >> 6;
    return (as<f64>(a) * 67108864.0 + as<f64>(b)) * (1.0 / 9007199254740992.0);
}

f64 Mt19937::next_f64_open() noexcept {
    for (u32 tries = 0; tries < 1024u; ++tries) {
        const u32 a = next_u32() >> 5;
        const u32 b = next_u32() >> 6;
        if ((a | b) != 0u) {
            return (as<f64>(a) * 67108864.0 + as<f64>(b)) * (1.0 / 9007199254740992.0);
        }
    }
    seed(5489u);
    const u32 a = next_u32() >> 5;
    const u32 b = next_u32() >> 6;
    return (as<f64>(a) * 67108864.0 + as<f64>(b)) * (1.0 / 9007199254740992.0);
}

f32 Mt19937::next_f32() noexcept {
    return as<f32>(next_u32() >> 8) * (1.0f / 16777216.0f);
}

Result<usize> Mt19937::get_state(MutArrayRef<u32> out_state) const noexcept {
    if (out_state.size() < kMtN) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < kMtN; ++i) {
        out_state[i] = m_mt[i];
    }
    return m_mti;
}

Error Mt19937::set_state(ArrayRef<u32> in_state, usize in_index) noexcept {
    if (in_state.size() < kMtN || in_index > kMtN) {
        return ErrorCode::InvalidArgument;
    }
    bool any_non_zero = ((in_state[0] & kMtUpperMask) != 0u);
    for (usize i = 0; i < kMtN; ++i) {
        m_mt[i] = in_state[i];
        if (i > 0 && in_state[i] != 0u) {
            any_non_zero = true;
        }
    }
    if (!any_non_zero) {
        m_mt[0] = kMtUpperMask; // Prevent absorbing all-zero MT19937 state.
    }
    m_mti = in_index;
    return Error::ok();
}

String Mt19937::serialize_state(Allocator* alloc) const {
    String out(alloc);
    out.reserve(kMtN * 11 + 24);
    out.append("mt19937");
    for (usize i = 0; i < kMtN; ++i) {
        keel::format_into(out, " {}", m_mt[i]);
    }
    keel::format_into(out, " {}", m_mti);
    return out;
}

Error Mt19937::deserialize_state(StringRef blob) noexcept {
    const char* p = blob.data();
    const char* end = p + blob.size();
    auto is_space = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    };
    auto next_token = [&]() noexcept -> StringRef {
        while (p < end && is_space(*p)) ++p;
        const char* start = p;
        while (p < end && !is_space(*p)) ++p;
        return StringRef(start, as<usize>(p - start));
    };
    auto parse_u32 = [](StringRef tok, u32& out) noexcept -> bool {
        if (tok.empty()) return false;
        usize pos = 0;
        if (tok[0] == '+') {
            pos = 1;
            if (pos == tok.size()) return false;
        }
        u64 acc = 0;
        for (; pos < tok.size(); ++pos) {
            const char c = tok[pos];
            if (c < '0' || c > '9') return false;
            acc = acc * 10ULL + as<u64>(c - '0');
            if (acc > 0xFFFFFFFFULL) return false;
        }
        out = as<u32>(acc);
        return true;
    };
    auto parse_i32 = [](StringRef tok, i32& out) noexcept -> bool {
        if (tok.empty()) return false;
        usize pos = 0;
        bool neg = false;
        if (tok[0] == '-' || tok[0] == '+') {
            neg = (tok[0] == '-');
            pos = 1;
            if (pos == tok.size()) return false;
        }
        u64 acc = 0;
        for (; pos < tok.size(); ++pos) {
            const char c = tok[pos];
            if (c < '0' || c > '9') return false;
            acc = acc * 10ULL + as<u64>(c - '0');
            if (acc > 0x7FFFFFFFULL) return false;
        }
        out = neg ? -as<i32>(acc) : as<i32>(acc);
        return true;
    };

    if (next_token() != "mt19937") {
        return ErrorCode::InvalidArgument;
    }
    StaticArray<u32, kStateSize> state{};
    for (usize i = 0; i < kMtN; ++i) {
        if (!parse_u32(next_token(), state[i])) {
            return ErrorCode::InvalidArgument;
        }
    }
    i32 idx = 0;
    if (!parse_i32(next_token(), idx) || idx < 0 || idx > as<i32>(kStateSize)) {
        return ErrorCode::InvalidArgument;
    }
    if (!next_token().empty()) {
        return ErrorCode::InvalidArgument;
    }
    bool any_non_zero = ((state[0] & kMtUpperMask) != 0u);
    for (usize i = 1; i < kMtN && !any_non_zero; ++i) {
        if (state[i] != 0u) {
            any_non_zero = true;
        }
    }
    if (!any_non_zero) {
        return ErrorCode::InvalidArgument;
    }
    return set_state(state.as_ref(), as<usize>(idx));
}

// ============================================================================
// 2. 256-Layer Marsaglia-Tsang Ziggurat Tables for N(0, 1)
// ============================================================================

namespace random_detail {

const StaticArray<f64, 257> kZigguratX = {{
    0x0.0p+0, 0x1.b8d0be3fdf611p-3, 0x1.250af3c2c5b75p-2, 0x1.57cb938443b37p-2,
    0x1.801fce82fa6ecp-2, 0x1.a230c2e4cd0a4p-2, 0x1.c004d2f3861e9p-2, 0x1.dac2f5a747259p-2,
    0x1.f32482d4cd5bep-2, 0x1.04d32278ebba4p-1, 0x1.0f5053b025d3fp-1, 0x1.192a697413673p-1,
    0x1.227a28f7a1aeap-1, 0x1.2b52e3863d879p-1, 0x1.33c3fc05791ebp-1, 0x1.3bd9ec1a2b127p-1,
    0x1.439ef8dff9b50p-1, 0x1.4b1bb363dfea6p-1, 0x1.52575621ad373p-1, 0x1.59580a707ce95p-1,
    0x1.60231cfd97eecp-1, 0x1.66bd261a37c3ap-1, 0x1.6d2a29200056ep-1, 0x1.736dad346f8a8p-1,
    0x1.798ad10b32a78p-1, 0x1.7f845ad46f546p-1, 0x1.855cc53430a73p-1, 0x1.8b1649e7b769ep-1,
    0x1.90b2ea94ecf94p-1, 0x1.96347822c1eeep-1, 0x1.9b9c98e38c542p-1, 0x1.a0eccdca4a72fp-1,
    0x1.a62676d77cd55p-1, 0x1.ab4ad6e10162cp-1, 0x1.b05b16d136c99p-1, 0x1.b558487427a28p-1,
    0x1.ba4368e529f38p-1, 0x1.bf1d62abf8232p-1, 0x1.c3e70f9594ef3p-1, 0x1.c8a13a5323b61p-1,
    0x1.cd4c9fe722688p-1, 0x1.d1e9f0e80b747p-1, 0x1.d679d29e41f0ep-1, 0x1.dafce0023b8bep-1,
    0x1.df73aa9f17655p-1, 0x1.e3debb5d2edfep-1, 0x1.e83e9337a6f04p-1, 0x1.ec93abdf982cdp-1,
    0x1.f0de784f06226p-1, 0x1.f51f654d8f686p-1, 0x1.f956d9e87d7aep-1, 0x1.fd8537dfa2ea8p-1,
    0x1.00d56e04234e1p+0, 0x1.02e40f5398fb0p+0, 0x1.04eea9e16a5ecp+0, 0x1.06f565b729ffap+0,
    0x1.08f869071f40bp+0, 0x1.0af7d84bc611bp+0, 0x1.0cf3d664bcc83p+0, 0x1.0eec84b160858p+0,
    0x1.10e20329515e6p+0, 0x1.12d4707310fd2p+0, 0x1.14c3e9f8e9132p+0, 0x1.16b08bfc42021p+0,
    0x1.189a71a78da30p+0, 0x1.1a81b51ee6d8cp+0, 0x1.1c666f8f82ab5p+0, 0x1.1e48b93e0d41ap+0,
    0x1.2028a9940a093p+0, 0x1.2206572c4c6dbp+0, 0x1.23e1d7de9c31cp+0, 0x1.25bb40ca96c02p+0,
    0x1.2792a661dd38cp+0, 0x1.29681c719d716p+0, 0x1.2b3bb62b82ecdp+0, 0x1.2d0d862e1b84cp+0,
    0x1.2edd9e8cba99fp+0, 0x1.30ac10d6e48d1p+0, 0x1.3278ee1f4b92cp+0, 0x1.3444470265e9dp+0,
    0x1.360e2baca52dbp+0, 0x1.37d6abe055865p+0, 0x1.399dd6fb2b263p+0, 0x1.3b63bbfb83d17p+0,
    0x1.3d28698561defp+0, 0x1.3eebede725a92p+0, 0x1.40ae571e09e82p+0, 0x1.426fb2da6744cp+0,
    0x1.44300e83c30a8p+0, 0x1.45ef773cac76fp+0, 0x1.47adf9e66c341p+0, 0x1.496ba32488f20p+0,
    0x1.4b287f6024168p+0, 0x1.4ce49acb311e9p+0, 0x1.4ea001638a601p+0, 0x1.505abef5e5561p+0,
    0x1.5214df20a8b6dp+0, 0x1.53ce6d56a6663p+0, 0x1.558774e1bb2c9p+0, 0x1.574000e555f67p+0,
    0x1.58f81c60e8522p+0, 0x1.5aafd23241b44p+0, 0x1.5c672d17d7331p+0, 0x1.5e1e37b2f8ce6p+0,
    0x1.5fd4fc89f5e4ap+0, 0x1.618b860a31fd9p+0, 0x1.6341de8a2b0b5p+0, 0x1.64f8104b72608p+0,
    0x1.66ae257c9966fp+0, 0x1.6864283b1313ep+0, 0x1.6a1a22950b2aep+0, 0x1.6bd01e8b343c2p+0,
    0x1.6d8626128d366p+0, 0x1.6f3c43161f84cp+0, 0x1.70f27f78b68dap+0, 0x1.72a8e516914d9p+0,
    0x1.745f7dc70eedcp+0, 0x1.7616535e57334p+0, 0x1.77cd6faeff44cp+0, 0x1.7984dc8babda8p+0,
    0x1.7b3ca3c8b1416p+0, 0x1.7cf4cf3db2307p+0, 0x1.7ead68c73ded7p+0, 0x1.80667a486ea0ep+0,
    0x1.82200dac88670p+0, 0x1.83da2ce899f01p+0, 0x1.8594e1fd1f5c7p+0, 0x1.875036f7a7ebcp+0,
    0x1.890c35f47f71cp+0, 0x1.8ac8e9205c03cp+0, 0x1.8c865aba10c8ep+0, 0x1.8e44951446a38p+0,
    0x1.9003a2973b57bp+0, 0x1.91c38dc288338p+0, 0x1.9384612ef0b0ep+0, 0x1.954627903a28fp+0,
    0x1.9708ebb70d5ecp+0, 0x1.98ccb892e2a3bp+0, 0x1.9a919933f99acp+0, 0x1.9c5798cd5d92dp+0,
    0x1.9e1ec2b6f73fbp+0, 0x1.9fe7226fad238p+0, 0x1.a1b0c39f93686p+0, 0x1.a37bb21a2c869p+0,
    0x1.a547f9e0bbb80p+0, 0x1.a715a724aa9b9p+0, 0x1.a8e4c64a03134p+0, 0x1.aab563e9ff0f1p+0,
    0x1.ac878cd5af5b9p+0, 0x1.ae5b4e18bb326p+0, 0x1.b030b4fc3a103p+0, 0x1.b207cf09a9855p+0,
    0x1.b3e0aa0e00bf3p+0, 0x1.b5bb541ce3cfcp+0, 0x1.b797db93f891ap+0, 0x1.b9764f1e5f726p+0,
    0x1.bb56bdb852560p+0, 0x1.bd3936b2ec09bp+0, 0x1.bf1dc9b81ae78p+0, 0x1.c10486cec1699p+0,
    0x1.c2ed7e5f07a2cp+0, 0x1.c4d8c136e0d23p+0, 0x1.c6c6608ec86f8p+0, 0x1.c8b66e0eba610p+0,
    0x1.caa8fbd36a2a0p+0, 0x1.cc9e1c73bd68fp+0, 0x1.ce95e3068e033p+0, 0x1.d0906328b8f62p+0,
    0x1.d28db1037ef06p+0, 0x1.d48de1533c655p+0, 0x1.d691096e7f132p+0, 0x1.d8973f4d7fb8cp+0,
    0x1.daa0999206e66p+0, 0x1.dcad2f8fc48f9p+0, 0x1.debd195522e43p+0, 0x1.e0d06fb49d22cp+0,
    0x1.e2e74c4ea46e6p+0, 0x1.e501c99c1d171p+0, 0x1.e72002f97fe26p+0, 0x1.e94214b2abefap+0,
    0x1.eb681c0f76f10p+0, 0x1.ed9237610a720p+0, 0x1.efc086101ec94p+0, 0x1.f1f328ac25328p+0,
    0x1.f42a40fb74d7cp+0, 0x1.f665f20c9015ap+0, 0x1.f8a6604899785p+0, 0x1.faebb187122cep+0,
    0x1.fd360d22fe78ep+0, 0x1.ff859c118f60dp+0, 0x1.00ed447d3a078p+1, 0x1.021a8028fc93ep+1,
    0x1.034a983a902a2p+1, 0x1.047da4e3ef5cap+1, 0x1.05b3bf6adb37bp+1, 0x1.06ed023a72664p+1,
    0x1.082988f632e13p+1, 0x1.0969708e8a24ep+1, 0x1.0aacd7571c0bbp+1, 0x1.0bf3dd1eed445p+1,
    0x1.0d3ea34aa3d38p+1, 0x1.0e8d4cf11658dp+1, 0x1.0fdffefa69fb0p+1, 0x1.1136e0420704ap+1,
    0x1.129219bbb5d39p+1, 0x1.13f1d69c40975p+1, 0x1.1556448602e40p+1, 0x1.16bf93b9deeeep+1,
    0x1.182df74d21260p+1, 0x1.19a1a564eebb5p+1, 0x1.1b1ad777f2f8dp+1, 0x1.1c99ca971a694p+1,
    0x1.1e1ebfbe4ae37p+1, 0x1.1fa9fc2e2d903p+1, 0x1.213bc9d04cc87p+1, 0x1.22d477a6fd3ebp+1,
    0x1.24745a4ac9c20p+1, 0x1.261bcc77658d8p+1, 0x1.27cb2faa8592ap+1, 0x1.2982ecd770e72p+1,
    0x1.2b437532a0a56p+1, 0x1.2d0d43196db8dp+1, 0x1.2ee0db1a978f3p+1, 0x1.30becd256aee1p+1,
    0x1.32a7b5e68a4a9p+1, 0x1.349c405ae12a4p+1, 0x1.369d27a33a848p+1, 0x1.38ab392564101p+1,
    0x1.3ac7570ae88efp+1, 0x1.3cf27b317049fp+1, 0x1.3f2dbaa60f47cp+1, 0x1.417a49cb9e5d1p+1,
    0x1.43d9815545e8bp+1, 0x1.464ce44a73a0fp+1, 0x1.48d62759c43b4p+1, 0x1.4b7739d6b5a30p+1,
    0x1.4e3250dcd88fbp+1, 0x1.5109f53e9ac3cp+1, 0x1.54011523a7e3cp+1, 0x1.571b1a94ae410p+1,
    0x1.5a5c08b718dd4p+1, 0x1.5dc8a243ad0fbp+1, 0x1.61669cf861e54p+1, 0x1.653ce7b006af0p+1,
    0x1.69540be9fe5bbp+1, 0x1.6db6b8d09e227p+1, 0x1.72728f05f7a2ep+1, 0x1.7799556090677p+1,
    0x1.7d42df4d6ce84p+1, 0x1.839030529f22bp+1, 0x1.8ab0fbfaa7c0cp+1, 0x1.92ee0946f4494p+1,
    0x1.9cbee014057a7p+1, 0x1.a8fdc78947763p+1, 0x1.b981f3878fdadp+1, 0x1.d3bb48209ad36p+1,
    0x1.f493b7815d98bp+1,
}};

const StaticArray<f64, 257> kZigguratF = {{
    0x1.0000000000000p+0, 0x1.f446ac979f090p-1, 0x1.eb7545b6ca91ep-1, 0x1.e3f11e027f07ep-1,
    0x1.dd36fa704de9bp-1, 0x1.d70920657bcf6p-1, 0x1.d144978a119dfp-1, 0x1.cbd33a8a72df1p-1,
    0x1.c6a5ecea97880p-1, 0x1.c1b1cd9eebaeep-1, 0x1.bceeb4ee1dc84p-1, 0x1.b85653a8ff554p-1,
    0x1.b3e3a8234dd15p-1, 0x1.af92a3f6ce8a5p-1, 0x1.ab5fef17a2509p-1, 0x1.a748bd550c9e5p-1,
    0x1.a34aafdf5af11p-1, 0x1.9f63bee651fd9p-1, 0x1.9b9228d240681p-1, 0x1.97d4657617ac2p-1,
    0x1.94291c21b7a46p-1, 0x1.908f1bd317151p-1, 0x1.8d0554fe60aa9p-1, 0x1.898ad48badf01p-1,
    0x1.861ebfc37bcabp-1, 0x1.82c050f56cf6cp-1, 0x1.7f6ed4b20e2cep-1, 0x1.7c29a779c6855p-1,
    0x1.78f033ca0b0d8p-1, 0x1.75c1f0770d854p-1, 0x1.729e5f43f6d14p-1, 0x1.6f850baea7aecp-1,
    0x1.6c7589e635a8cp-1, 0x1.696f75e513b2cp-1, 0x1.667272a92e325p-1, 0x1.637e298550c19p-1,
    0x1.6092498802666p-1, 0x1.5dae86f4aff6ap-1, 0x1.5ad29acc85c89p-1, 0x1.57fe4264c8d8fp-1,
    0x1.55313f08d9e48p-1, 0x1.526b55a656cd5p-1, 0x1.4fac4e820b668p-1, 0x1.4cf3f4f494ec3p-1,
    0x1.4a42172dc5276p-1, 0x1.479685fdf5012p-1, 0x1.44f114a493676p-1, 0x1.425198a355fe3p-1,
    0x1.3fb7e99585b82p-1, 0x1.3d23e10af31a4p-1, 0x1.3a955a662cd0ep-1, 0x1.380c32bda00d8p-1,
    0x1.358848bf550f6p-1, 0x1.33097c9703a1bp-1, 0x1.308fafd643903p-1, 0x1.2e1ac55ea3c08p-1,
    0x1.2baaa14d7954ap-1, 0x1.293f28e93cd0bp-1, 0x1.26d84290504e8p-1, 0x1.2475d5a90db9bp-1,
    0x1.2217ca92ff7fbp-1, 0x1.1fbe0a9929608p-1, 0x1.1d687fe54997bp-1, 0x1.1b171573fd10dp-1,
    0x1.18c9b709b3c55p-1, 0x1.16805128639d5p-1, 0x1.143ad105ea9b6p-1, 0x1.11f9248311f50p-1,
    0x1.0fbb3a2325921p-1, 0x1.0d810104142b0p-1, 0x1.0b4a68d70d9b1p-1, 0x1.091761d995d79p-1,
    0x1.06e7dccf03c26p-1, 0x1.04bbcafa63f33p-1, 0x1.02931e18b8239p-1, 0x1.006dc85b8cacdp-1,
    0x1.fc9778c7bbd79p-2, 0x1.f859da7a900d9p-2, 0x1.f4229cb2f7afdp-2, 0x1.eff1a717e8f9fp-2,
    0x1.ebc6e20bd1f46p-2, 0x1.e7a236a4ec3d0p-2, 0x1.e3838ea5f9b87p-2, 0x1.df6ad477639dbp-2,
    0x1.db57f320b568fp-2, 0x1.d74ad6426de10p-2, 0x1.d3436a1021060p-2, 0x1.cf419b4ae5b94p-2,
    0x1.cb45573c0a83fp-2, 0x1.c74e8bb00d79ep-2, 0x1.c35d26f1d2ca0p-2, 0x1.bf7117c616a38p-2,
    0x1.bb8a4d6716d78p-2, 0x1.b7a8b780712fep-2, 0x1.b3cc462b331d2p-2, 0x1.aff4e9ea18554p-2,
    0x1.ac2293a5f5a74p-2, 0x1.a85534aa4d854p-2, 0x1.a48cbea20c04ap-2, 0x1.a0c9239468463p-2,
    0x1.9d0a55e1e93c0p-2, 0x1.995048418c0f3p-2, 0x1.959aedbe09fadp-2, 0x1.91ea39b33caeep-2,
    0x1.8e3e1fcb9f0efp-2, 0x1.8a9693fde9159p-2, 0x1.86f38a8ac5a8dp-2, 0x1.8354f7faa0de0p-2,
    0x1.7fbad11b8d917p-2, 0x1.7c250aff414a1p-2, 0x1.78939af9252f1p-2, 0x1.7506769c7b1dep-2,
    0x1.717d93ba96123p-2, 0x1.6df8e86124cbap-2, 0x1.6a786ad88de44p-2, 0x1.66fc11a25cbbcp-2,
    0x1.6383d377be515p-2, 0x1.600fa7480d29fp-2, 0x1.5c9f84376c23ep-2, 0x1.5933619d6ee95p-2,
    0x1.55cb3703d00e5p-2, 0x1.5266fc2533bd6p-2, 0x1.4f06a8ebf6db1p-2, 0x1.4baa357109cc3p-2,
    0x1.485199fad6ae1p-2, 0x1.44fccefc32524p-2, 0x1.41abcd1357a06p-2, 0x1.3e5e8d08ed2edp-2,
    0x1.3b1507cf143cep-2, 0x1.37cf368081386p-2, 0x1.348d125f9d1b8p-2, 0x1.314e94d5af610p-2,
    0x1.2e13b7721078cp-2, 0x1.2adc73e963ff8p-2, 0x1.27a8c414db0fdp-2, 0x1.2478a1f17de7fp-2,
    0x1.214c079f7cca1p-2, 0x1.1e22ef6188105p-2, 0x1.1afd539c2f071p-2, 0x1.17db2ed5454e7p-2,
    0x1.14bc7bb34ee8ep-2, 0x1.11a134fcf2443p-2, 0x1.0e895598709d8p-2, 0x1.0b74d88b242c2p-2,
    0x1.0863b8f904343p-2, 0x1.0555f2242e9b7p-2, 0x1.024b7f6c7748cp-2, 0x1.fe88b89df9410p-3,
    0x1.f88108cb8327ap-3, 0x1.f27fe6ce99907p-3, 0x1.ec854a4c99c8dp-3, 0x1.e6912b2283cf0p-3,
    0x1.e0a38164571adp-3, 0x1.dabc455c79021p-3, 0x1.d4db6f8b25179p-3, 0x1.cf00f8a5e7011p-3,
    0x1.c92cd9971df7dp-3, 0x1.c35f0b7d89d5cp-3, 0x1.bd9787abe18c2p-3, 0x1.b7d647a8731c0p-3,
    0x1.b21b452ccd13ep-3, 0x1.ac667a25717f3p-3, 0x1.a6b7e0b1926a4p-3, 0x1.a10f7322d7e50p-3,
    0x1.9b6d2bfd2fe7ap-3, 0x1.95d105f6a7c28p-3, 0x1.903afbf74fa74p-3, 0x1.8aab09192817dp-3,
    0x1.852128a819a81p-3, 0x1.7f9d5621f714ep-3, 0x1.7a1f8d368a2fap-3, 0x1.74a7c9c7ab5eap-3,
    0x1.6f3607e96472fp-3, 0x1.69ca43e21f293p-3, 0x1.64647a2adf17dp-3, 0x1.5f04a76f883d0p-3,
    0x1.59aac88f31d96p-3, 0x1.5456da9c86870p-3, 0x1.4f08dade31fbfp-3, 0x1.49c0c6cf5ce55p-3,
    0x1.447e9c20375c2p-3, 0x1.3f4258b6931ecp-3, 0x1.3a0bfaae8d81fp-3, 0x1.34db805b4ab77p-3,
    0x1.2fb0e847c2a43p-3, 0x1.2a8c3137a073bp-3, 0x1.256d5a2835eb0p-3, 0x1.2054625183c12p-3,
    0x1.1b41492757d2ep-3, 0x1.16340e5a82d5ep-3, 0x1.112cb1da26eadp-3, 0x1.0c2b33d5209e0p-3,
    0x1.072f94bb8bfaap-3, 0x1.0239d54067d1ep-3, 0x1.fa93ecb6b2244p-4, 0x1.f0bff29520e3bp-4,
    0x1.e6f7bf29aa56ap-4, 0x1.dd3b56176e8c0p-4, 0x1.d38abb9bd9226p-4, 0x1.c9e5f493b7423p-4,
    0x1.c04d0680b0fddp-4, 0x1.b6bff78f2e25cp-4, 0x1.ad3ece9caf65ep-4, 0x1.a3c9933ea6248p-4,
    0x1.9a604dc9d5afcp-4, 0x1.9103075a4a076p-4, 0x1.87b1c9dbf2830p-4, 0x1.7e6ca013eeff7p-4,
    0x1.753395aaa117bp-4, 0x1.6c06b73694a13p-4, 0x1.62e6124854d1dp-4, 0x1.59d1b577466a4p-4,
    0x1.50c9b06fa2bb9p-4, 0x1.47ce1401b2209p-4, 0x1.3edef23269a65p-4, 0x1.35fc5e4d93e81p-4,
    0x1.2d266cf9b3126p-4, 0x1.245d344dd0dbap-4, 0x1.1ba0cbe978991p-4, 0x1.12f14d0f217bbp-4,
    0x1.0a4ed2c159612p-4, 0x1.01b979e30e4c7p-4, 0x1.f262c2b6c6e49p-5, 0x1.e16d547b251f6p-5,
    0x1.d092efeadf12cp-5, 0x1.bfd3e0f282a25p-5, 0x1.af30790385f30p-5, 0x1.9ea90f92955aap-5,
    0x1.8e3e02a68b5ffp-5, 0x1.7defb77af2751p-5, 0x1.6dbe9b398d030p-5, 0x1.5dab23cf2ae13p-5,
    0x1.4db5d0e112799p-5, 0x1.3ddf2ce98eef0p-5, 0x1.2e27ce83df4c9p-5, 0x1.1e9059f1f6a89p-5,
    0x1.0f1982e968037p-5, 0x1.ff881d718a5f8p-6, 0x1.e121adb828cb1p-6, 0x1.c301983cd0980p-6,
    0x1.a529f4e22ec26p-6, 0x1.879d1b600c125p-6, 0x1.6a5daf40bbf44p-6, 0x1.4d6eaf2fbb038p-6,
    0x1.30d388dab5e4ap-6, 0x1.1490334603057p-6, 0x1.f152a4f72dd8fp-7, 0x1.ba48d274f8f82p-7,
    0x1.841040d8da4bbp-7, 0x1.4eb96421ad029p-7, 0x1.1a59229952fc7p-7, 0x1.ce160f8ec684dp-8,
    0x1.69ea8d90cb884p-8, 0x1.08a1f03b0b1bfp-8, 0x1.55f9f43c1b08cp-9, 0x1.4a605b6b9f6f0p-10,
    0x1.f4a946f1383a9p-12,
}};

namespace {

#if defined(_MSC_VER)
#define KEEL_RANDOM_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define KEEL_RANDOM_NOINLINE __attribute__((noinline))
#else
#define KEEL_RANDOM_NOINLINE
#endif

constexpr f32 kInv24F = 1.0f / 16777216.0f;
constexpr f64 kInv53D = 1.0 / 9007199254740992.0;
constexpr f64 kInv52D = 1.0 / 4503599627370496.0;

struct Xoshiro4x {
    StaticArray<u64, 4> s0{};
    StaticArray<u64, 4> s1{};
    StaticArray<u64, 4> s2{};
    StaticArray<u64, 4> s3{};

    // Derive 4 statistically independent sub-streams from `rng` via SplitMix64
    // while deterministically advancing `rng` along its canonical 2^256-1 orbit.
    explicit Xoshiro4x(Xoshiro256PlusPlus& rng) noexcept {
        for (usize lane = 0; lane < 4; ++lane) {
            SplitMix64 sm(rng.next_u64());
            s0[lane] = sm.next_u64();
            s1[lane] = sm.next_u64();
            s2[lane] = sm.next_u64();
            s3[lane] = sm.next_u64();
            if ((s0[lane] | s1[lane] | s2[lane] | s3[lane]) == 0ULL) {
                s0[lane] = 0x9e3779b97f4a7c15ULL;
            }
        }
    }

    inline void next4(StaticArray<u64, 4>& out) noexcept {
        for (usize l = 0; l < 4; ++l) {
            const u64 a = s0[l];
            const u64 d = s3[l];
            out[l] = rotl(a + d, 23) + a;
        }
        for (usize l = 0; l < 4; ++l) {
            const u64 t = s1[l] << 17;
            s2[l] ^= s0[l];
            s3[l] ^= s1[l];
            s1[l] ^= s2[l];
            s0[l] ^= s3[l];
            s2[l] ^= t;
            s3[l] = rotl(s3[l], 45);
        }
    }

    [[nodiscard]] inline u64 next_lane(usize l) noexcept {
        const u64 res = rotl(s0[l] + s3[l], 23) + s0[l];
        const u64 t = s1[l] << 17;
        s2[l] ^= s0[l];
        s3[l] ^= s1[l];
        s1[l] ^= s2[l];
        s0[l] ^= s3[l];
        s2[l] ^= t;
        s3[l] = rotl(s3[l], 45);
        return res;
    }
};

[[nodiscard]] inline f64 draw_open_lane(Xoshiro4x& lanes, usize lane) noexcept {
    for (;;) {
        const u64 bits = lanes.next_lane(lane) >> 11;
        if (bits != 0ULL) {
            return as<f64>(bits) * kInv53D;
        }
    }
}

KEEL_RANDOM_NOINLINE f64 ziggurat_slow_lane(Xoshiro4x& lanes, usize lane, usize k, i64 u53, f64 z) noexcept {
    for (;;) {
        if (k == 255u) {
            constexpr f64 kR = 0x1.d3bb48209ad36p+1;
            constexpr f64 kInvR = 1.0 / kR;
            for (;;) {
                const f64 tx = -keel::log(draw_open_lane(lanes, lane)) * kInvR;
                const f64 ty = -keel::log(draw_open_lane(lanes, lane));
                if (ty + ty >= tx * tx) {
                    return (u53 >= 0) ? (kR + tx) : -(kR + tx);
                }
            }
        } else {
            const f64 u = as<f64>(lanes.next_lane(lane) >> 11) * kInv53D;
            const f64 y = (kZigguratF[k] - kZigguratF[k + 1]) * u;
            if (y < keel::exp(-0.5 * z * z) - kZigguratF[k + 1]) {
                return z;
            }
        }

        const u64 bits = lanes.next_lane(lane);
        k = as<usize>(bits >> 56);
        u53 = as<i64>(bits & 0x001FFFFFFFFFFFFFULL) - (i64{1} << 52);
        z = (as<f64>(u53) * kInv52D) * kZigguratX[k + 1];
        if (keel::abs(z) < kZigguratX[k]) {
            return z;
        }
    }
}

[[nodiscard]] inline f64 sample_ziggurat_bits(Xoshiro4x& lanes, usize lane, u64 bits) noexcept {
    const usize k = as<usize>(bits >> 56);
    const i64 u53 = as<i64>(bits & 0x001FFFFFFFFFFFFFULL) - (i64{1} << 52);
    const f64 z = (as<f64>(u53) * kInv52D) * kZigguratX[k + 1];
    if (keel::abs(z) < kZigguratX[k]) {
        return z;
    }
    return ziggurat_slow_lane(lanes, lane, k, u53, z);
}

} // namespace

void fill_uniform_xoshiro_f32(Xoshiro256PlusPlus& rng, MutArrayRef<f32> out, f32 low, f32 high) noexcept {
    const usize n = out.size();
    if (n == 0) return;
    f32* dst = out.data();
    if (!(low < high)) {
        for (usize i = 0; i < n; ++i) {
            dst[i] = low;
        }
        return;
    }

    const bool unit = (low == 0.0f && high == 1.0f);
    const f32 max_below = keel::nextafter(high, low);
    const f32 span = high - low;
    const bool finite_span = keel::is_finite(span);

    auto clamp_hi_f32 = [high, max_below](f32 v) noexcept -> f32 {
        return (v < high) ? v : max_below;
    };

    if (n < 16) {
        if (unit) {
            for (usize i = 0; i < n; ++i) dst[i] = rng.next_f32();
        } else if (finite_span) {
            for (usize i = 0; i < n; ++i) dst[i] = clamp_hi_f32(low + span * rng.next_f32());
        } else {
            for (usize i = 0; i < n; ++i) {
                const f32 u = rng.next_f32();
                dst[i] = clamp_hi_f32((1.0f - u) * low + u * high);
            }
        }
        return;
    }

    Xoshiro4x lanes(rng);
    StaticArray<u64, 4> w{};
    usize i = 0;

    if (unit) {
        for (; i + 8 <= n; i += 8) {
            lanes.next4(w);
            dst[i + 0] = as<f32>(as<u32>(w[0]) >> 8) * kInv24F;
            dst[i + 1] = as<f32>(as<u32>(w[0] >> 32) >> 8) * kInv24F;
            dst[i + 2] = as<f32>(as<u32>(w[1]) >> 8) * kInv24F;
            dst[i + 3] = as<f32>(as<u32>(w[1] >> 32) >> 8) * kInv24F;
            dst[i + 4] = as<f32>(as<u32>(w[2]) >> 8) * kInv24F;
            dst[i + 5] = as<f32>(as<u32>(w[2] >> 32) >> 8) * kInv24F;
            dst[i + 6] = as<f32>(as<u32>(w[3]) >> 8) * kInv24F;
            dst[i + 7] = as<f32>(as<u32>(w[3] >> 32) >> 8) * kInv24F;
        }
        for (; i < n; ++i) {
            dst[i] = as<f32>(as<u32>(lanes.next_lane(i & 3u) >> 32) >> 8) * kInv24F;
        }
    } else if (finite_span) {
        const f32 scale = span * kInv24F;
        for (; i + 8 <= n; i += 8) {
            lanes.next4(w);
            dst[i + 0] = clamp_hi_f32(low + scale * as<f32>(as<u32>(w[0]) >> 8));
            dst[i + 1] = clamp_hi_f32(low + scale * as<f32>(as<u32>(w[0] >> 32) >> 8));
            dst[i + 2] = clamp_hi_f32(low + scale * as<f32>(as<u32>(w[1]) >> 8));
            dst[i + 3] = clamp_hi_f32(low + scale * as<f32>(as<u32>(w[1] >> 32) >> 8));
            dst[i + 4] = clamp_hi_f32(low + scale * as<f32>(as<u32>(w[2]) >> 8));
            dst[i + 5] = clamp_hi_f32(low + scale * as<f32>(as<u32>(w[2] >> 32) >> 8));
            dst[i + 6] = clamp_hi_f32(low + scale * as<f32>(as<u32>(w[3]) >> 8));
            dst[i + 7] = clamp_hi_f32(low + scale * as<f32>(as<u32>(w[3] >> 32) >> 8));
        }
        for (; i < n; ++i) {
            const f32 u = as<f32>(as<u32>(lanes.next_lane(i & 3u) >> 32) >> 8) * kInv24F;
            dst[i] = clamp_hi_f32(low + span * u);
        }
    } else {
        for (; i < n; ++i) {
            const f32 u = as<f32>(as<u32>(lanes.next_lane(i & 3u) >> 32) >> 8) * kInv24F;
            dst[i] = clamp_hi_f32((1.0f - u) * low + u * high);
        }
    }
}

void fill_uniform_xoshiro_f64(Xoshiro256PlusPlus& rng, MutArrayRef<f64> out, f64 low, f64 high) noexcept {
    const usize n = out.size();
    if (n == 0) return;
    f64* dst = out.data();
    if (!(low < high)) {
        for (usize i = 0; i < n; ++i) {
            dst[i] = low;
        }
        return;
    }

    const bool unit = (low == 0.0 && high == 1.0);
    const f64 max_below = keel::nextafter(high, low);
    const f64 span = high - low;
    const bool finite_span = keel::is_finite(span);

    auto clamp_hi_f64 = [high, max_below](f64 v) noexcept -> f64 {
        return (v < high) ? v : max_below;
    };

    if (n < 16) {
        if (unit) {
            for (usize i = 0; i < n; ++i) dst[i] = rng.next_f64();
        } else if (finite_span) {
            for (usize i = 0; i < n; ++i) dst[i] = clamp_hi_f64(low + span * rng.next_f64());
        } else {
            for (usize i = 0; i < n; ++i) {
                const f64 u = rng.next_f64();
                dst[i] = clamp_hi_f64((1.0 - u) * low + u * high);
            }
        }
        return;
    }

    Xoshiro4x lanes(rng);
    StaticArray<u64, 4> w{};
    usize i = 0;

    if (unit) {
        for (; i + 4 <= n; i += 4) {
            lanes.next4(w);
            dst[i + 0] = as<f64>(w[0] >> 11) * kInv53D;
            dst[i + 1] = as<f64>(w[1] >> 11) * kInv53D;
            dst[i + 2] = as<f64>(w[2] >> 11) * kInv53D;
            dst[i + 3] = as<f64>(w[3] >> 11) * kInv53D;
        }
        for (; i < n; ++i) {
            dst[i] = as<f64>(lanes.next_lane(i & 3u) >> 11) * kInv53D;
        }
    } else if (finite_span) {
        const f64 scale = span * kInv53D;
        for (; i + 4 <= n; i += 4) {
            lanes.next4(w);
            dst[i + 0] = clamp_hi_f64(low + scale * as<f64>(w[0] >> 11));
            dst[i + 1] = clamp_hi_f64(low + scale * as<f64>(w[1] >> 11));
            dst[i + 2] = clamp_hi_f64(low + scale * as<f64>(w[2] >> 11));
            dst[i + 3] = clamp_hi_f64(low + scale * as<f64>(w[3] >> 11));
        }
        for (; i < n; ++i) {
            const f64 u = as<f64>(lanes.next_lane(i & 3u) >> 11) * kInv53D;
            dst[i] = clamp_hi_f64(low + span * u);
        }
    } else {
        for (; i < n; ++i) {
            const f64 u = as<f64>(lanes.next_lane(i & 3u) >> 11) * kInv53D;
            dst[i] = clamp_hi_f64((1.0 - u) * low + u * high);
        }
    }
}

void fill_normal_xoshiro_f32(Xoshiro256PlusPlus& rng, MutArrayRef<f32> out, f32 mean, f32 stddev) noexcept {
    const usize n = out.size();
    if (n == 0) return;
    f32* dst = out.data();

    if (n < 16) {
        for (usize i = 0; i < n; ++i) {
            dst[i] = mean + stddev * as<f32>(normal_f64(rng));
        }
        return;
    }

    Xoshiro4x lanes(rng);
    StaticArray<u64, 4> w{};
    usize i = 0;

    if (mean == 0.0f && stddev == 1.0f) {
        for (; i + 4 <= n; i += 4) {
            lanes.next4(w);
            dst[i + 0] = as<f32>(sample_ziggurat_bits(lanes, 0, w[0]));
            dst[i + 1] = as<f32>(sample_ziggurat_bits(lanes, 1, w[1]));
            dst[i + 2] = as<f32>(sample_ziggurat_bits(lanes, 2, w[2]));
            dst[i + 3] = as<f32>(sample_ziggurat_bits(lanes, 3, w[3]));
        }
        for (; i < n; ++i) {
            const usize lane = i & 3u;
            dst[i] = as<f32>(sample_ziggurat_bits(lanes, lane, lanes.next_lane(lane)));
        }
    } else {
        for (; i + 4 <= n; i += 4) {
            lanes.next4(w);
            dst[i + 0] = mean + stddev * as<f32>(sample_ziggurat_bits(lanes, 0, w[0]));
            dst[i + 1] = mean + stddev * as<f32>(sample_ziggurat_bits(lanes, 1, w[1]));
            dst[i + 2] = mean + stddev * as<f32>(sample_ziggurat_bits(lanes, 2, w[2]));
            dst[i + 3] = mean + stddev * as<f32>(sample_ziggurat_bits(lanes, 3, w[3]));
        }
        for (; i < n; ++i) {
            const usize lane = i & 3u;
            dst[i] = mean + stddev * as<f32>(sample_ziggurat_bits(lanes, lane, lanes.next_lane(lane)));
        }
    }
}

void fill_normal_xoshiro_f64(Xoshiro256PlusPlus& rng, MutArrayRef<f64> out, f64 mean, f64 stddev) noexcept {
    const usize n = out.size();
    if (n == 0) return;
    f64* dst = out.data();

    if (n < 16) {
        for (usize i = 0; i < n; ++i) {
            dst[i] = mean + stddev * normal_f64(rng);
        }
        return;
    }

    Xoshiro4x lanes(rng);
    StaticArray<u64, 4> w{};
    usize i = 0;

    if (mean == 0.0 && stddev == 1.0) {
        for (; i + 4 <= n; i += 4) {
            lanes.next4(w);
            dst[i + 0] = sample_ziggurat_bits(lanes, 0, w[0]);
            dst[i + 1] = sample_ziggurat_bits(lanes, 1, w[1]);
            dst[i + 2] = sample_ziggurat_bits(lanes, 2, w[2]);
            dst[i + 3] = sample_ziggurat_bits(lanes, 3, w[3]);
        }
        for (; i < n; ++i) {
            const usize lane = i & 3u;
            dst[i] = sample_ziggurat_bits(lanes, lane, lanes.next_lane(lane));
        }
    } else {
        for (; i + 4 <= n; i += 4) {
            lanes.next4(w);
            dst[i + 0] = mean + stddev * sample_ziggurat_bits(lanes, 0, w[0]);
            dst[i + 1] = mean + stddev * sample_ziggurat_bits(lanes, 1, w[1]);
            dst[i + 2] = mean + stddev * sample_ziggurat_bits(lanes, 2, w[2]);
            dst[i + 3] = mean + stddev * sample_ziggurat_bits(lanes, 3, w[3]);
        }
        for (; i < n; ++i) {
            const usize lane = i & 3u;
            dst[i] = mean + stddev * sample_ziggurat_bits(lanes, lane, lanes.next_lane(lane));
        }
    }
}

} // namespace random_detail

f64 Mt19937::next_normal_f64() noexcept {
    for (;;) {
        const u32 w0 = next_u32();
        const u32 w1 = next_u32();
        const usize k = as<usize>((w1 >> 24) & 0xFFu);
        const i64 u53 =
            as<i64>((as<u64>(w0 >> 3) << 24) | as<u64>(w1 & 0x00FFFFFFu)) - (i64{1} << 52);
        const f64 u = as<f64>(u53) * (1.0 / 4503599627370496.0);
        const f64 z = u * random_detail::kZigguratX[k + 1];
        if (keel::abs(z) < random_detail::kZigguratX[k]) {
            return z;
        }

        if (k == 255u) {
            constexpr f64 kR = 0x1.d3bb48209ad36p+1; // kZigguratX[255]
            constexpr f64 kInvR = 1.0 / kR;
            for (;;) {
                const f64 tx = -keel::log(next_f64_open()) * kInvR;
                const f64 ty = -keel::log(next_f64_open());
                if (ty + ty >= tx * tx) {
                    return (u53 >= 0) ? (kR + tx) : -(kR + tx);
                }
            }
        } else {
            if ((random_detail::kZigguratF[k] - random_detail::kZigguratF[k + 1]) * next_f64_open() <
                keel::exp(-0.5 * z * z) - random_detail::kZigguratF[k + 1]) {
                return z;
            }
        }
    }
}

// ============================================================================
// 3. SessionRng & Legacy Stream Compatibility
// ============================================================================

f64 SessionRng::next_uniform() noexcept {
    if (m_legacy_mode) {
        if (m_legacy_v4_rand) return v4_uniform();
        if (m_legacy_v5_rand) return v5_uniform();
    }
    return m_mt.next_f64_open();
}

f64 SessionRng::next_normal() noexcept {
    if (m_legacy_mode) {
        return m_legacy_v4_randn ? v4_normal() : v5_normal();
    }
    return m_mt.next_normal_f64();
}

void SessionRng::seed(u64 s) noexcept {
    m_legacy_mode = false;
    m_legacy_v4_rand = false;
    m_legacy_v5_rand = false;
    m_legacy_v4_randn = false;
    m_mt.seed_zero_default(as<u32>(s));
}

void SessionRng::shuffle() noexcept {
    m_legacy_mode = false;
    m_legacy_v4_rand = false;
    m_legacy_v5_rand = false;
    m_legacy_v4_randn = false;
    const Result<u32> r = os_random_u32();
    m_mt.seed_zero_default(r.is_ok() ? r.value() : as<u32>(keel::monotonic_ns()));
}

String SessionRng::serialize_state(Allocator* alloc) const {
    return m_mt.serialize_state(alloc);
}

Error SessionRng::deserialize_state(StringRef blob) noexcept {
    const Error err = m_mt.deserialize_state(blob);
    if (err.is_ok()) {
        m_legacy_mode = false;
        m_legacy_v4_rand = false;
        m_legacy_v5_rand = false;
        m_legacy_v4_randn = false;
    }
    return err;
}

void SessionRng::enter_legacy_mode() noexcept {
    if (!m_legacy_mode) {
        m_legacy_mode = true;
        m_legacy_v4_rand = false;
        m_legacy_v5_rand = false;
        m_mt.seed_zero_default(0u);
        set_legacy_v5_randn(0ULL);
    }
}

void SessionRng::set_legacy_v4_rand(u64 s) noexcept {
    enter_legacy_mode();
    m_legacy_mode = true;
    m_legacy_v4_rand = true;
    m_legacy_v5_rand = false;
    m_v4_rand_seed = s;
    m_v4_rand_state = (s != 0ULL) ? (s * 65536ULL) : 1144108930ULL;
}

void SessionRng::set_legacy_v4_randn(u64 s) noexcept {
    enter_legacy_mode();
    m_legacy_mode = true;
    m_legacy_v4_randn = true;
    m_v4_randn_seed = s;
    m_v4_randn_state = (s != 0ULL) ? (s * 65536ULL) : 1144108930ULL;
}

void SessionRng::set_legacy_v4(u64 s) noexcept {
    set_legacy_v4_rand(s);
    set_legacy_v4_randn(s);
}

void SessionRng::set_legacy_twister_rand(u64 s) noexcept {
    enter_legacy_mode();
    m_legacy_mode = true;
    m_legacy_v4_rand = false;
    m_legacy_v5_rand = false;
    m_mt.seed_zero_default(as<u32>(s));
}

void SessionRng::set_legacy_twister_rand_state(ArrayRef<u32> state, i32 idx) noexcept {
    enter_legacy_mode();
    m_legacy_mode = true;
    m_legacy_v4_rand = false;
    m_legacy_v5_rand = false;
    const usize clamped_idx = (idx < 0) ? Mt19937::kStateSize : as<usize>(idx);
    (void)m_mt.set_state(state, clamped_idx);
}

void SessionRng::set_legacy_v5_rand(u64 s) noexcept {
    enter_legacy_mode();
    m_legacy_v4_rand = false;
    m_legacy_v5_rand = true;
    u32 j = as<u32>(s);
    if (j == 0u) j = 0x80000000u;
    m_v5_swb_j = j;
    for (usize i = 0; i < 32; ++i) {
        f64 sum = 0.0;
        f64 t = 0.5;
        for (i32 b = 0; b < 53; ++b) {
            j ^= (j << 13);
            j ^= (j >> 17);
            j ^= (j << 5);
            if (((j >> 19) & 1u) != 0u) {
                sum += t;
            }
            t *= 0.5;
        }
        m_v5_swb_z[i] = sum;
    }
    m_v5_swb_idx = 0;
    m_v5_swb_borrow = 0.0;
}

void SessionRng::set_legacy_v5_rand_state(ArrayRef<f64> z32, usize idx, f64 borrow, u32 j) noexcept {
    enter_legacy_mode();
    m_legacy_v4_rand = false;
    m_legacy_v5_rand = true;
    const usize copy_n = (z32.size() < 32) ? z32.size() : 32;
    for (usize i = 0; i < copy_n; ++i) {
        m_v5_swb_z[i] = z32[i];
    }
    for (usize i = copy_n; i < 32; ++i) {
        m_v5_swb_z[i] = 0.0;
    }
    m_v5_swb_idx = idx & 31u;
    m_v5_swb_borrow = borrow;
    m_v5_swb_j = (j == 0u) ? 0x80000000u : j;
}

void SessionRng::set_legacy_v5_randn(u64 s) noexcept {
    enter_legacy_mode();
    m_legacy_v4_randn = false;
    m_v5_icng = 362436069u;
    const u32 s32 = as<u32>(s);
    m_v5_jsr = (s32 == 0u) ? 521288629u : s32;
}

void SessionRng::set_legacy_v5_randn_state(u32 icng, u32 jsr) noexcept {
    enter_legacy_mode();
    m_legacy_v4_randn = false;
    m_v5_icng = icng;
    m_v5_jsr = (jsr == 0u) ? 521288629u : jsr;
}

f64 SessionRng::v4_uniform() noexcept {
    m_v4_rand_state = 16807ULL * m_v4_rand_state % 2147483647ULL;
    return as<f64>(m_v4_rand_state) / 2147483647.0;
}

f64 SessionRng::v5_uniform() noexcept {
    const usize i = m_v5_swb_idx;
    f64 x = m_v5_swb_z[(i + 20) & 31] - m_v5_swb_z[(i + 5) & 31] - m_v5_swb_borrow;
    if (x < 0.0) {
        x += 1.0;
        m_v5_swb_borrow = 1.1102230246251565e-16; // 2^-53
    } else {
        m_v5_swb_borrow = 0.0;
    }
    m_v5_swb_z[i] = x;
    m_v5_swb_idx = (i + 1) & 31;
    const u32 j_prev = m_v5_swb_j;
    u32 j = j_prev;
    j ^= (j << 13);
    j ^= (j >> 17);
    j ^= (j << 5);
    m_v5_swb_j = j;
    u64 xb = keel::bit_cast<u64>(x);
    const u64 mask = (as<u64>(j & 0xFFFFFu) << 32) | as<u64>(j_prev);
    xb ^= mask;
    return keel::bit_cast<f64>(xb);
}

f64 SessionRng::v4_randn_uniform() noexcept {
    m_v4_randn_state = 16807ULL * m_v4_randn_state % 2147483647ULL;
    return as<f64>(m_v4_randn_state) / 2147483647.0;
}

f64 SessionRng::v4_normal() noexcept {
    for (;;) {
        const f64 v1 = 2.0 * v4_randn_uniform() - 1.0;
        const f64 v2 = 2.0 * v4_randn_uniform() - 1.0;
        const f64 s = v1 * v1 + v2 * v2;
        if (s > 0.0 && s < 1.0) {
            return v1 * keel::sqrt(-2.0 * keel::log(s) / s);
        }
    }
}

u32 SessionRng::shr3_step() noexcept {
    m_v5_icng = 69069u * m_v5_icng + 1234567u;
    m_v5_jsr ^= (m_v5_jsr << 13);
    m_v5_jsr ^= (m_v5_jsr >> 17);
    m_v5_jsr ^= (m_v5_jsr << 5);
    return m_v5_icng + m_v5_jsr;
}

f64 SessionRng::v5_normal() noexcept {
    static constexpr f64 kVt[65] = {
        0.3409450, 0.4573146, 0.5397793, 0.6062427, 0.6631691, 0.7136975, 0.7596125, 0.8020356,
        0.8417227, 0.8792102, 0.9148948, 0.9490791, 0.9820005, 1.0138492, 1.0447810, 1.0749254,
        1.1043917, 1.1332738, 1.1616530, 1.1896010, 1.2171815, 1.2444516, 1.2714635, 1.2982650,
        1.3249008, 1.3514125, 1.3778399, 1.4042211, 1.4305929, 1.4569915, 1.4834527, 1.5100122,
        1.5367061, 1.5635712, 1.5906454, 1.6179680, 1.6455802, 1.6735255, 1.7018503, 1.7306045,
        1.7598422, 1.7896223, 1.8200099, 1.8510770, 1.8829044, 1.9155831, 1.9492166, 1.9839239,
        2.0198431, 2.0571356, 2.0959930, 2.1366450, 2.1793713, 2.2245175, 2.2725186, 2.3239338,
        2.3795008, 2.4402218, 2.5075117, 2.5834658, 2.6713916, 2.7769942, 2.7769942, 2.7769942,
        2.7769942
    };
    const u32 w = shr3_step();
    const i32 hz = as<i32>(w);
    const u32 iz = w & 63u;
    const f64 x = as<f64>(hz) * kVt[iz + 1] * 4.6566128730773926e-10;
    if (keel::abs(x) < kVt[iz]) {
        return x;
    }

    const f64 y = 0.4878992 * (kVt[iz + 1] - keel::abs(x)) / (kVt[iz + 1] - kVt[iz]);
    const f64 u1 = 0.5 + as<f64>(as<i32>(shr3_step())) * 2.3283064365386963e-10;
    const f64 f0 = keel::exp(-0.5 * kVt[iz] * kVt[iz]);
    const f64 f1 = keel::exp(-0.5 * kVt[iz + 1] * kVt[iz + 1]);
    if (u1 < (keel::exp(-0.5 * x * x) - f1) / (f0 - f1)) {
        return x;
    }

    const f64 fv0 = keel::exp(-0.5 * kVt[0] * kVt[0]);
    if ((1.0 - u1) < 12.37598359 * (keel::exp(-0.5 * y * y) - fv0)) {
        return (x < 0.0) ? -y : y;
    }

    for (;;) {
        const f64 u2 = 0.5 + as<f64>(as<i32>(shr3_step())) * 2.3283064365386963e-10;
        const f64 u3 = 0.5 + as<f64>(as<i32>(shr3_step())) * 2.3283064365386963e-10;
        const f64 tx = -keel::log(u2) / 2.776994;
        if (-2.0 * keel::log(u3) > tx * tx) {
            const f64 res = 2.776994 + tx;
            return (x < 0.0) ? -res : res;
        }
    }
}

void fill_session_uniform(SessionRng& rng, MutArrayRef<f64> dst) noexcept {
    for (usize i = 0; i < dst.size(); ++i) {
        dst[i] = rng.next_uniform();
    }
}

void fill_session_normal(SessionRng& rng, MutArrayRef<f64> dst, f64 sigma) noexcept {
    for (usize i = 0; i < dst.size(); ++i) {
        dst[i] = sigma * rng.next_normal();
    }
}

void fill_complex_normal(SessionRng& rng, MutArrayRef<c64> dst, f64 sigma) noexcept {
    for (usize i = 0; i < dst.size(); ++i) {
        const f64 re = sigma * rng.next_normal();
        const f64 im = sigma * rng.next_normal();
        dst[i] = c64(re, im);
    }
}

void fill_rayleigh_cn01(SessionRng& rng, MutArrayRef<c64> dst, Allocator* scratch_alloc) noexcept {
    if (dst.empty()) return;
    const f64 s = keel::sqrt(0.5);
    ArenaTemp scratch = get_scratch(scratch_alloc);
    Array<f64> re(dst.size(), 0.0, scratch.allocator());
    for (usize i = 0; i < dst.size(); ++i) {
        re[i] = s * rng.next_normal();
    }
    for (usize i = 0; i < dst.size(); ++i) {
        dst[i] = c64(re[i], s * rng.next_normal());
    }
}

void fill_res53(SessionRng& rng, MutArrayRef<f64> dst) noexcept {
    for (usize i = 0; i < dst.size(); ++i) {
        dst[i] = rng.next_res53();
    }
}

void fill_res53_seeded(u32 seed, MutArrayRef<f64> dst) noexcept {
    Mt19937 local;
    local.seed_zero_default(seed);
    for (usize i = 0; i < dst.size(); ++i) {
        dst[i] = local.next_f64_open();
    }
}

Error fill_uniform_int_f64(SessionRng& rng, i64 lo, i64 hi, MutArrayRef<f64> dst) noexcept {
    if (lo > hi) {
        return ErrorCode::InvalidArgument;
    }
    const u64 u_span = as<u64>(hi) - as<u64>(lo) + 1ULL;
    const f64 span = (u_span == 0ULL) ? 18446744073709551616.0 : as<f64>(u_span);
    for (usize i = 0; i < dst.size(); ++i) {
        const f64 u = rng.next_uniform();
        dst[i] = as<f64>(lo) + keel::floor(u * span);
    }
    return ErrorCode::Ok;
}

void randperm_sort_1based(SessionRng& rng, MutArrayRef<f64> dst, Allocator* scratch_alloc) {
    const usize n = dst.size();
    if (n == 0) return;

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Array<f64> u(n, scratch.allocator());
    Array<usize> idx(n, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        u[i] = rng.next_uniform();
        idx[i] = i;
    }
    keel::stable_sort(idx.begin(), idx.end(), [&](usize a, usize b) noexcept {
        return u[a] < u[b];
    });
    for (usize i = 0; i < n; ++i) {
        dst[i] = as<f64>(idx[i] + 1);
    }
}

Error randperm_k_1based(SessionRng& rng, usize n, usize k, MutArrayRef<f64> dst, Allocator* scratch_alloc) {
    if (k > n || dst.size() < k) {
        return ErrorCode::InvalidArgument;
    }
    if (k == 0) {
        return ErrorCode::Ok;
    }

    if (k == n) {
        dst[0] = 1.0;
        for (usize i = 1; i < n; ++i) {
            const usize j = as<usize>(keel::floor(rng.next_uniform() * as<f64>(i + 1)));
            if (j != i) {
                dst[i] = dst[j];
            }
            dst[j] = as<f64>(i + 1);
        }
        return ErrorCode::Ok;
    }

    if (k <= (n - 1) / 4) {
        ArenaTemp scratch = get_scratch(scratch_alloc);
        HashMap<usize, usize> h(scratch.allocator());
        h.reserve(k * 2);
        for (usize i = 0; i < k; ++i) {
            const usize m = n - i;
            const usize j = 1 + as<usize>(keel::floor(rng.next_uniform() * as<f64>(m)));
            const usize* pj = h.get(j);
            const usize val_j = pj ? *pj : j;
            const usize* pm = h.get(m);
            const usize val_m = pm ? *pm : m;
            dst[i] = as<f64>(val_j);
            h.put(j, val_m);
        }
        return ErrorCode::Ok;
    }

    usize t = 0;
    f64 nrem = as<f64>(n);
    f64 krem = as<f64>(k);
    for (usize i = 0; i < k; ++i) {
        const f64 v = 1.0 - rng.next_uniform();
        usize s = 0;
        f64 quot = (nrem - krem) / nrem;
        while (quot > v) {
            ++s;
            nrem -= 1.0;
            quot *= (nrem - krem) / nrem;
        }
        t += s + 1;
        nrem -= 1.0;
        krem -= 1.0;
        const usize j = as<usize>(keel::floor(rng.next_uniform() * as<f64>(i + 1)));
        if (j != i) {
            dst[i] = dst[j];
        }
        dst[j] = as<f64>(t);
    }
    return ErrorCode::Ok;
}

} // namespace keel::random
