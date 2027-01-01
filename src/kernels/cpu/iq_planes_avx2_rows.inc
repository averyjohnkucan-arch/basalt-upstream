// src/kernels/cpu/iq_planes_avx2_rows.inc - Q4X 4-bit nibble backend for IQ2_XXS on AVX2 / AVX-VNNI (iq_planes.hpp).
// Adapted from Project Maya 1.2.16 (MIT).  Every byte in iq2xxs_grid[256] is in {8, 25, 43}; with sign, every IQ2_XXS
// weight takes one of 6 signed values {+8, +25, +43, -8, -25, -43} (codes 0..5), packed two 32-weight sub-blocks per
// 32-byte vector (low nibble = sub-block 2p, high nibble = sub-block 2p+1), followed by 8 odd int8 sub-block scales
// and the fp16 super-block scale d (138 bytes per 256-weight super-block).  Bit-exact to ggml_vec_dot_iq2_xxs_q8_K.

namespace basalt::kernels::cpu {
namespace {

constexpr size_t kQ4xBlock = 138;     // 128 B nibble codes + 8 B odd sub-block scales + 2 B fp16 d
constexpr size_t kIq2xxsBlock = 66;   // raw GGML_TYPE_IQ2_XXS block bytes
constexpr int kQ4xTok = 8;
constexpr int kPrefetchAhead = 2048;

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline void put64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }

inline float hsum8_ggml(__m256 x) {
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

inline __m256i q4x_acc(__m256i acc, __m256i prod16, __m256i scale16) {
#if BASALT_IQ_PLANES_VNNI
    return _mm256_dpwssd_avx_epi32(acc, prod16, scale16);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, scale16));
#endif
}

// Compile-time sign offset table: byte k is 3 when bit k of ksigns_iq2xs[i] is set (negative weight), 0 otherwise.
struct Q4xSigns {
    uint64_t v[128];
    constexpr Q4xSigns() : v{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const int s = i | (par << 7);
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) {
                if ((s >> k) & 1) r |= 3ull << (8 * k);
            }
            v[i] = r;
        }
    }
};
static constexpr Q4xSigns kQ4xSigns{};

struct Q4xMags {
    uint64_t v[256];
};

// Built lazily on first call (never in a static constructor before main()).
inline const Q4xMags& q4x_mags() {
    static const Q4xMags m = [] {
        Q4xMags out{};
        for (int i = 0; i < 256; ++i) {
            const uint64_t g = iq2xxs_grid[i];
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) {
                const uint8_t b = (uint8_t) ((g >> (8 * k)) & 0xffu);
                const uint64_t c = b == 0x08u ? 0ull : b == 0x19u ? 1ull : 2ull;
                r |= c << (8 * k);
            }
            out.v[i] = r;
        }
        return out;
    }();
    return m;
}

inline void fill_row_q4x(const uint8_t* w, int nb, uint8_t* o) {
    const uint64_t* q4m = q4x_mags().v;
    const uint64_t* q4s = kQ4xSigns.v;
    for (int i = 0; i < nb; ++i, w += kIq2xxsBlock, o += kQ4xBlock) {
        _mm_prefetch((const char*) w + 1024, _MM_HINT_T0);
        for (int p = 0; p < 4; ++p) {
            const uint8_t* q = w + 2 + 16 * p;
            const uint32_t w0a = u32(q + 0), w1a = u32(q + 4);
            const uint32_t w0b = u32(q + 8), w1b = u32(q + 12);
            const uint64_t lo0 = q4m[w0a & 255u] + q4s[w1a & 127u];
            const uint64_t hi0 = q4m[w0b & 255u] + q4s[w1b & 127u];
            put64(o + 32 * p + 0, lo0 | (hi0 << 4));
            const uint64_t lo1 = q4m[(w0a >> 8) & 255u] + q4s[(w1a >> 7) & 127u];
            const uint64_t hi1 = q4m[(w0b >> 8) & 255u] + q4s[(w1b >> 7) & 127u];
            put64(o + 32 * p + 8, lo1 | (hi1 << 4));
            const uint64_t lo2 = q4m[(w0a >> 16) & 255u] + q4s[(w1a >> 14) & 127u];
            const uint64_t hi2 = q4m[(w0b >> 16) & 255u] + q4s[(w1b >> 14) & 127u];
            put64(o + 32 * p + 16, lo2 | (hi2 << 4));
            const uint64_t lo3 = q4m[w0a >> 24] + q4s[(w1a >> 21) & 127u];
            const uint64_t hi3 = q4m[w0b >> 24] + q4s[(w1b >> 21) & 127u];
            put64(o + 32 * p + 24, lo3 | (hi3 << 4));
            o[128 + 2 * p] = (uint8_t) (2u * (w1a >> 28) + 1u);
            o[128 + 2 * p + 1] = (uint8_t) (2u * (w1b >> 28) + 1u);
        }
        std::memcpy(o + 136, w, 2);
    }
}

template <int NT>
inline void q4x_dot(const uint8_t* row, int nb, const block_q8_K* const* y, float* res) {
    const __m256i tbl = _mm256_setr_epi8(8, 25, 43, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                         8, 25, 43, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i k80 = _mm256_set1_epi8((char) 0x80);
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = row + (size_t) i * kQ4xBlock;
        _mm_prefetch((const char*) b + kPrefetchAhead, _MM_HINT_T0);
        _mm_prefetch((const char*) b + kPrefetchAhead + 64, _MM_HINT_T0);
        if constexpr (NT == 1) {
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            const int8_t* q8 = y[0][i].qs;
            for (int p = 0; p < 4; ++p) {
                const __m256i x = _mm256_loadu_si256((const __m256i*) (b + 32 * p));
                const __m256i v1 = _mm256_shuffle_epi8(tbl, _mm256_and_si256(x, m0f));
                const __m256i v2 = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f));
                const __m256i s1 = _mm256_maddubs_epi16(k80, v1);
                const __m256i s2 = _mm256_maddubs_epi16(k80, v2);
                const __m256i u1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) (q8 + 64 * p)), k80);
                const __m256i u2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) (q8 + 64 * p + 32)), k80);
                const __m256i d1 = _mm256_sub_epi16(_mm256_maddubs_epi16(u1, v1), s1);
                const __m256i d2 = _mm256_sub_epi16(_mm256_maddubs_epi16(u2, v2), s2);
                const __m256i sc1 = _mm256_set1_epi16((short) (int8_t) b[128 + 2 * p]);
                const __m256i sc2 = _mm256_set1_epi16((short) (int8_t) b[128 + 2 * p + 1]);
                acc0 = q4x_acc(acc0, d1, sc1);
                acc1 = q4x_acc(acc1, d2, sc2);
            }
            const float d = h2f(u16(b + 136)) * y[0][i].d;
            accf[0] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(acc0, acc1)), accf[0]);
        } else {
            __m256i acc[NT];
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_si256();
            __m256i bias = _mm256_setzero_si256();
            for (int p = 0; p < 4; ++p) {
                const __m256i x = _mm256_loadu_si256((const __m256i*) (b + 32 * p));
                const __m256i v1 = _mm256_shuffle_epi8(tbl, _mm256_and_si256(x, m0f));
                const __m256i sc1 = _mm256_set1_epi16((short) (int8_t) b[128 + 2 * p]);
                bias = q4x_acc(bias, _mm256_maddubs_epi16(k80, v1), sc1);
                for (int t = 0; t < NT; ++t) {
                    const __m256i u = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * p)), k80);
                    acc[t] = q4x_acc(acc[t], _mm256_maddubs_epi16(u, v1), sc1);
                }
                const __m256i v2 = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f));
                const __m256i sc2 = _mm256_set1_epi16((short) (int8_t) b[128 + 2 * p + 1]);
                bias = q4x_acc(bias, _mm256_maddubs_epi16(k80, v2), sc2);
                for (int t = 0; t < NT; ++t) {
                    const __m256i u = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) (y[t][i].qs + 64 * p + 32)), k80);
                    acc[t] = q4x_acc(acc[t], _mm256_maddubs_epi16(u, v2), sc2);
                }
            }
            const float dw = h2f(u16(b + 136));
            for (int t = 0; t < NT; ++t) {
                const __m256i sumi = _mm256_sub_epi32(acc[t], bias);
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y[t][i].d), _mm256_cvtepi32_ps(sumi), accf[t]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = 0.125f * hsum8_ggml(accf[t]);
}

inline void q4x_dots(const uint8_t* row, int nb, const block_q8_K* const* y, int nt, float* res) {
    for (; nt > 0; nt -= 4, y += 4, res += 4)
        switch (nt) {
            case 1: q4x_dot<1>(row, nb, y, res); return;
            case 2: q4x_dot<2>(row, nb, y, res); return;
            case 3: q4x_dot<3>(row, nb, y, res); return;
            default: q4x_dot<4>(row, nb, y, res);
        }
}

}  // namespace

void BASALT_IQ_PLANES_EXPORT(iq_planes_gu_rows)(const NativeFmt& f, const uint8_t* blob, uint8_t* planes, bool fill,
                                                const void* const* act, int nt, float* const* ff, int r0, int r1) {
    const IqPlanesLayout g = iq_planes_layout(f);
    const block_q8_K* const* y = (const block_q8_K* const*) act;
    const int nb = (int) (f.n_embd / QK_K);
    const float limit = f.swiglu_limit;
    float gt[kQ4xTok], u[kQ4xTok];
    for (int r = r0; r < r1; ++r) {
        uint8_t* pg = planes + (size_t) r * g.gu_row;
        uint8_t* pu = pg + g.up_off;
        if (fill) {
            fill_row_q4x(blob + (size_t) r * f.gu_row, nb, pg);
            fill_row_q4x(blob + f.up_off + (size_t) r * f.gu_row, nb, pu);
        }
        for (int t0 = 0; t0 < nt; t0 += kQ4xTok) {
            const int m = nt - t0 < kQ4xTok ? nt - t0 : kQ4xTok;
            q4x_dots(pg, nb, y + t0, m, gt);
            q4x_dots(pu, nb, y + t0, m, u);
            for (int t = 0; t < m; ++t) {
                if (limit > 0.f) {
                    gt[t] = std::fmin(gt[t], limit);
                    u[t] = std::fmax(std::fmin(u[t], limit), -limit);
                }
                ff[t0 + t][r] = (gt[t] / (1.f + std::exp(-gt[t]))) * u[t];
            }
        }
    }
}

void BASALT_IQ_PLANES_EXPORT(iq_planes_down_rows)(const NativeFmt& f, const uint8_t* blob, uint8_t* planes, bool fill,
                                                  const void* const* hq, int nt, float* const* out, int r0, int r1) {
    const IqPlanesLayout g = iq_planes_layout(f);
    const block_q8_K* const* y = (const block_q8_K* const*) hq;
    const int nb = (int) (f.n_ffk / QK_K);
    float res[kQ4xTok];
    for (int r = r0; r < r1; ++r) {
        uint8_t* p = planes + g.down_off + (size_t) r * g.down_row;
        if (fill) fill_row_q4x(blob + f.down_off + (size_t) r * f.d_row, nb, p);
        for (int t0 = 0; t0 < nt; t0 += kQ4xTok) {
            const int m = nt - t0 < kQ4xTok ? nt - t0 : kQ4xTok;
            q4x_dots(p, nb, y + t0, m, res);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = res[t];
        }
    }
}

}  // namespace basalt::kernels::cpu
