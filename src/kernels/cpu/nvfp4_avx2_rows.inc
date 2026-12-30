// src/kernels/cpu/nvfp4_avx2_rows.inc - NVFP4 expert rows against Q8_0 activations, several tokens at once, in 256-bit
// lanes.
//
// Included by nvfp4_avx2.cpp (BASALT_NVFP4_VNNI_INT8 0, BASALT_NVFP4_VNNI 0: `vpsignb` + `vpmaddubsw` + `vpmaddwd`),
// nvfp4_avx2_dpbusd.cpp (BASALT_NVFP4_VNNI 1: the same products and four-wise sums by AVX-VNNI `vpdpbusd`) and
// nvfp4_avx2_vnni.cpp (BASALT_NVFP4_VNNI_INT8 1: AVX-VNNI-INT8 `vpdpbssd` directly on the signed bytes), which name
// the exported functions through BASALT_NVFP4_EXPORT.
//
// The ggml dot (ggml_vec_dot_nvfp4_q8_0, AVX2 branch) is single-token: every token re-decodes the codes, the sign
// pattern and the four UE4M3 scales of each block.  Here a block is decoded once and every token applies it.  Per token
// and row the arithmetic is the ggml dot's: the same int32 sums per sub-block, the same fp32 products d_y * scale, the
// same two accumulators and the same final reduction, so results are bitwise equal.

namespace basalt::kernels::cpu {
namespace {

// UE4M3 scale as ggml's dot decodes it (nvfp4_scale in ggml_cpu_dots.c), one entry per 7-bit code.  Built at compile
// time: this file is compiled with vector extensions, and a static constructor here would run before the CPU is checked.
struct ScaleLut {
    float v[128];
    constexpr ScaleLut() : v{} {
        for (uint32_t x = 0; x < 128; ++x) {
            const uint32_t e = x >> 3, m = x & 7;
            if (x == 0 || x == 0x7F) v[x] = 0.0f;
            else if (e == 0) v[x] = (float) m * (1.0f / 1024.0f);
            else v[x] = std::bit_cast<float>((uint32_t) (((e + 119) << 23) | (m << 20)));
        }
    }
};
constexpr ScaleLut kLut{};

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;
// Fuse 2 rows only while both halves stay single-pass (2*R*NT <= 8, i.e. NT <= 2); NT = 3..4 stay single-pass R=1
// (no double weight decode), and NT = 5..8 run two spill-free passes at R=1.
constexpr int kFusedGuTokens = 2;
constexpr int kPrefetchAhead = 2048;
#if BASALT_NVFP4_VNNI && !BASALT_NVFP4_VNNI_INT8
// Biased unsigned FP4 values (w + 12 in [0, 24]) avoid per-(row, token) vpsignb and separate magnitude LUTs.
// Worst-case pair sum is 2 * 24 * 128 = 6144 < INT16_MAX, so vpdpbusd(seed, w + 12, y) with seed = -12 * sum4(y)
// matches the exact int32 sub-block sums bit-for-bit even at y = -128.
alignas(16) static constexpr uint8_t kValuesBiasedFp4[16] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};
#endif

constexpr int kMaxHalfBlks = kMaxT * kMaxN / 64;

// Pre-unpacked Q8_0 activation halves for one NVFP4 block (64 weights = 2 Q8_0 blocks):
// sub-blocks (0, 2) in half A and sub-blocks (1, 3) in half B, stored in separate contiguous arrays so two-pass
// multi-token sweeps stream sequentially with half the L1D footprint per pass.
struct alignas(32) HalfTok {
    __m256i y;
#if BASALT_NVFP4_VNNI && !BASALT_NVFP4_VNNI_INT8
    __m256i s;
#endif
};

struct alignas(32) TokBuf {
    HalfTok a[kMaxHalfBlks];
    HalfTok b[kMaxHalfBlks];
    float d0[kMaxHalfBlks];
    float d1[kMaxHalfBlks];
};

TokBuf* tok_buf() {
    alignas(32) static thread_local TokBuf buf;
    return &buf;
}

inline __m256 pair_bcast(float a, float b) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(a)), _mm_set1_ps(b), 1);
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

// the same reduction order as ggml's hsum_float_8
inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// One decoded weight block: sub-blocks (0, 2) and (1, 3) and the matching scales.
struct Blk {
#if !BASALT_NVFP4_VNNI_INT8 && !BASALT_NVFP4_VNNI
    __m256i aa, ab;
#endif
    __m256i wa, wb;
    __m256 sa, sb;
};

#if !BASALT_NVFP4_VNNI_INT8 && !BASALT_NVFP4_VNNI
// Magnitude lookup matching |kvalues_fp4[i]| so aa/ab shuffle in parallel with wa/wb (no dependent vpsignb).
static constexpr int8_t kabs_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12};
#endif

template <bool UseAbsLut>
inline Blk decode(const block_nvfp4* x) {
#if BASALT_NVFP4_VNNI && !BASALT_NVFP4_VNNI_INT8
    const __m256i values = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*) kValuesBiasedFp4));
#else
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_fp4));
#endif
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
    const __m256i lo = _mm256_and_si256(q, m4b);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
    const __m256i ia = _mm256_unpacklo_epi64(lo, hi);
    const __m256i ib = _mm256_unpackhi_epi64(lo, hi);
    Blk b;
    b.wa = _mm256_shuffle_epi8(values, ia);
    b.wb = _mm256_shuffle_epi8(values, ib);
#if !BASALT_NVFP4_VNNI_INT8 && !BASALT_NVFP4_VNNI
    if constexpr (UseAbsLut) {
        const __m256i abs_vals = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kabs_fp4));
        b.aa = _mm256_shuffle_epi8(abs_vals, ia);
        b.ab = _mm256_shuffle_epi8(abs_vals, ib);
    } else {
        b.aa = _mm256_sign_epi8(b.wa, b.wa);
        b.ab = _mm256_sign_epi8(b.wb, b.wb);
    }
#endif
    const float s0 = kLut.v[x->d[0] & 0x7F], s1 = kLut.v[x->d[1] & 0x7F], s2 = kLut.v[x->d[2] & 0x7F],
                s3 = kLut.v[x->d[3] & 0x7F];
    b.sa = pair_bcast(s0, s2);
    b.sb = pair_bcast(s1, s3);
    return b;
}

// One half of a decoded weight block: sub-blocks (0, 2) or (1, 3) and the matching scales.
struct HalfBlk {
#if !BASALT_NVFP4_VNNI_INT8 && !BASALT_NVFP4_VNNI
    __m256i a;
#endif
    __m256i w;
    __m256 s;
};

template <int Half, bool UseAbsLut>
inline HalfBlk decode_half(const block_nvfp4* x) {
#if BASALT_NVFP4_VNNI && !BASALT_NVFP4_VNNI_INT8
    const __m256i values = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*) kValuesBiasedFp4));
#else
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_fp4));
#endif
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
    const __m256i lo = _mm256_and_si256(q, m4b);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
    const __m256i idx = Half == 0 ? _mm256_unpacklo_epi64(lo, hi) : _mm256_unpackhi_epi64(lo, hi);
    HalfBlk b;
    b.w = _mm256_shuffle_epi8(values, idx);
#if !BASALT_NVFP4_VNNI_INT8 && !BASALT_NVFP4_VNNI
    if constexpr (UseAbsLut) {
        const __m256i abs_vals = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kabs_fp4));
        b.a = _mm256_shuffle_epi8(abs_vals, idx);
    } else {
        b.a = _mm256_sign_epi8(b.w, b.w);
    }
#endif
    if constexpr (Half == 0) {
        b.s = pair_bcast(kLut.v[x->d[0] & 0x7F], kLut.v[x->d[2] & 0x7F]);
    } else {
        b.s = pair_bcast(kLut.v[x->d[1] & 0x7F], kLut.v[x->d[3] & 0x7F]);
    }
    return b;
}

template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int nb, TokBuf* tb) {
#if BASALT_NVFP4_VNNI && !BASALT_NVFP4_VNNI_INT8
    const __m256i bias = _mm256_set1_epi8(12);
    const __m256i zero = _mm256_setzero_si256();
#endif
    for (int ib = 0; ib < nb; ++ib) {
        const size_t base = (size_t) ib * NT;
        for (int t = 0; t < NT; ++t) {
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) y[t][2 * ib].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) y[t][2 * ib + 1].qs);
            const __m256i ya = _mm256_permute2x128_si256(y0, y1, 0x20);
            const __m256i yb = _mm256_permute2x128_si256(y0, y1, 0x31);
            tb->a[base + t].y = ya;
            tb->b[base + t].y = yb;
#if BASALT_NVFP4_VNNI && !BASALT_NVFP4_VNNI_INT8
            tb->a[base + t].s = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, bias, ya));
            tb->b[base + t].s = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, bias, yb));
#endif
            tb->d0[base + t] = h2f(y[t][2 * ib].d);
            tb->d1[base + t] = h2f(y[t][2 * ib + 1].d);
        }
    }
}

template <int R, int NT, int Half>
inline void rows_dot_half(const block_nvfp4* const* w, int nb, const HalfTok* htk, const float* d0_all,
                          const float* d1_all, __m256 (*acc_out)[NT]) {
#if BASALT_NVFP4_VNNI_INT8
    const __m256i zero = _mm256_setzero_si256();
#elif !BASALT_NVFP4_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    __m256 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        HalfBlk b[R];
        for (int k = 0; k < R; ++k) {
            if constexpr (Half == 0) _mm_prefetch((const char*) (w[k] + ib) + kPrefetchAhead, _MM_HINT_T0);
            b[k] = decode_half<Half, (NT >= 2)>(w[k] + ib);
        }
        const size_t base = (size_t) ib * NT;
        const HalfTok* tk = htk + base;
        const float* d0 = d0_all + base;
        const float* d1 = d1_all + base;
        for (int t = 0; t < NT; ++t) {
            const __m256i y = tk[t].y;
            const __m256 d = pair_bcast(d0[t], d1[t]);
            for (int k = 0; k < R; ++k) {
#if BASALT_NVFP4_VNNI_INT8
                const __m256i p = _mm256_dpbssd_epi32(zero, b[k].w, y);
#elif BASALT_NVFP4_VNNI
                const __m256i p = _mm256_dpbusd_avx_epi32(tk[t].s, b[k].w, y);
#else
                const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(b[k].a, _mm256_sign_epi8(y, b[k].w)), ones);
#endif
                acc[k][t] = _mm256_fmadd_ps(_mm256_mul_ps(d, b[k].s), _mm256_cvtepi32_ps(p), acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc_out[k][t] = acc[k][t];
}

// R rows (each its own block pointer) against NT tokens: res[k][t].
template <int R, int NT>
inline void rows_dot(const block_nvfp4* const* w, int nb, const TokBuf* tb, float (*res)[kMaxT]) {
    if constexpr (2 * R * NT <= 8) {
#if BASALT_NVFP4_VNNI_INT8
        const __m256i zero = _mm256_setzero_si256();
#elif !BASALT_NVFP4_VNNI
        const __m256i ones = _mm256_set1_epi16(1);
#endif
        __m256 acc1[R][NT], acc2[R][NT];
        for (int k = 0; k < R; ++k)
            for (int t = 0; t < NT; ++t) acc1[k][t] = acc2[k][t] = _mm256_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            Blk b[R];
            for (int k = 0; k < R; ++k) {
                _mm_prefetch((const char*) (w[k] + ib) + kPrefetchAhead, _MM_HINT_T0);
                b[k] = decode<(NT >= 2)>(w[k] + ib);
            }
            const size_t base = (size_t) ib * NT;
            const HalfTok* tka = tb->a + base;
            const HalfTok* tkb = tb->b + base;
            const float* d0 = tb->d0 + base;
            const float* d1 = tb->d1 + base;
            for (int t = 0; t < NT; ++t) {
                const __m256i ya = tka[t].y;
                const __m256i yb = tkb[t].y;
                const __m256 d = pair_bcast(d0[t], d1[t]);
                for (int k = 0; k < R; ++k) {
#if BASALT_NVFP4_VNNI_INT8
                    const __m256i pa = _mm256_dpbssd_epi32(zero, b[k].wa, ya);
                    const __m256i pb = _mm256_dpbssd_epi32(zero, b[k].wb, yb);
#elif BASALT_NVFP4_VNNI
                    const __m256i pa = _mm256_dpbusd_avx_epi32(tka[t].s, b[k].wa, ya);
                    const __m256i pb = _mm256_dpbusd_avx_epi32(tkb[t].s, b[k].wb, yb);
#else
                    const __m256i pa = _mm256_madd_epi16(_mm256_maddubs_epi16(b[k].aa, _mm256_sign_epi8(ya, b[k].wa)), ones);
                    const __m256i pb = _mm256_madd_epi16(_mm256_maddubs_epi16(b[k].ab, _mm256_sign_epi8(yb, b[k].wb)), ones);
#endif
                    acc1[k][t] = _mm256_fmadd_ps(_mm256_mul_ps(d, b[k].sa), _mm256_cvtepi32_ps(pa), acc1[k][t]);
                    acc2[k][t] = _mm256_fmadd_ps(_mm256_mul_ps(d, b[k].sb), _mm256_cvtepi32_ps(pb), acc2[k][t]);
                }
            }
        }
        for (int k = 0; k < R; ++k)
            for (int t = 0; t < NT; ++t) res[k][t] = hsum8(_mm256_add_ps(acc1[k][t], acc2[k][t]));
    } else {
        // Two spill-free passes (sub-blocks 0,2 then 1,3): at most R*NT <= 8 accumulators live per pass.
        alignas(32) __m256 acc1[R][NT], acc2[R][NT];
        rows_dot_half<R, NT, 0>(w, nb, tb->a, tb->d0, tb->d1, acc1);
        rows_dot_half<R, NT, 1>(w, nb, tb->b, tb->d0, tb->d1, acc2);
        for (int k = 0; k < R; ++k)
            for (int t = 0; t < NT; ++t) res[k][t] = hsum8(_mm256_add_ps(acc1[k][t], acc2[k][t]));
    }
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
             const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    TokBuf* tb = tok_buf();
    prep_tokens<NT>(y, nb, tb);
    float res[2][kMaxT];
    for (int r = r0; r < r1; ++r) {
        const block_nvfp4* w[2] = {(const block_nvfp4*) (blob + (size_t) r * gu_row),
                                   (const block_nvfp4*) (blob + up_off + (size_t) r * gu_row)};
        if constexpr (NT <= kFusedGuTokens) {
            rows_dot<2, NT>(w, nb, tb, res);
        } else {
            rows_dot<1, NT>(&w[0], nb, tb, &res[0]);
            rows_dot<1, NT>(&w[1], nb, tb, &res[1]);
        }
        for (int t = 0; t < NT; ++t) {
            ff[t][r] = swiglu(glu, res[0][t] * sg, res[1][t] * su);
        }
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, float sd, const void* const* act, float* const* out, int r0,
               int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    TokBuf* tb = tok_buf();
    prep_tokens<NT>(y, nb, tb);
    float res[2][kMaxT];
    int r = r0;
    if constexpr (NT <= kFusedGuTokens) {
        for (; r + 2 <= r1; r += 2) {
            const block_nvfp4* w[2] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes),
                                       (const block_nvfp4*) (w0 + (size_t) (r + 1) * row_bytes)};
            rows_dot<2, NT>(w, nb, tb, res);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = res[0][t] * sd;
                out[t][r + 1] = res[1][t] * sd;
            }
        }
    }
    for (; r < r1; ++r) {
        const block_nvfp4* w[1] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes)};
        rows_dot<1, NT>(w, nb, tb, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t] * sd;
    }
}

}  // namespace

void BASALT_NVFP4_EXPORT(nvfp4_256_gu_rows)(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg,
                                            float su, const SwiGlu& glu, const void* const* act, int nt, float* const* ff,
                                            int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 8: gu_rows<8>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
        }
    }
}

void BASALT_NVFP4_EXPORT(nvfp4_256_down_rows)(const uint8_t* w, size_t row_bytes, int n, float sd,
                                              const void* const* act, int nt, float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 5: down_rows<5>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 6: down_rows<6>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 7: down_rows<7>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 8: down_rows<8>(w, row_bytes, n, sd, a, o, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu

