// tests/kernels/zonoflash_test.cu - certification, parity, and 32K/64K/128K skip-rate tests for ZonoFlash.
//
// Modes:
//   --cpu-only   Run all mathematical certification tests, RoPE phase-invariance tests, edge-case GQA tests,
//                adversarial needle tests, and 32K/64K/128K realistic peaked attention tests on CPU without
//                touching the CUDA runtime.
//   (default)    Run CPU suite plus GPU envelope/decode parity and GPU 32K/64K/128K skip-rate/speedup microbench
//                (exits 77 if no GPU is present).
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/zonoflash.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace bk = basalt::kernels;

namespace {

constexpr float kCertifiedEps = bk::kZonoDefaultEps;  // 5e-4f

void apply_rope_2d(float* vec, int rope_dim, int pos, float base = 10000.0f) {
    const int n_pairs = rope_dim >> 1;
    for (int j = 0; j < n_pairs; ++j) {
        const float freq = std::pow(base, -2.0f * static_cast<float>(j) / static_cast<float>(rope_dim));
        const float theta = static_cast<float>(pos) * freq;
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float x = vec[2 * j];
        const float y = vec[2 * j + 1];
        vec[2 * j] = x * c - y * s;
        vec[2 * j + 1] = x * s + y * c;
    }
}

float max_head_l1_error(const std::vector<float>& a, const std::vector<float>& b, int n_head, int head_dim) {
    float worst = 0.0f;
    for (int h = 0; h < n_head; ++h) {
        double l1 = 0.0;
        const size_t base = static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        for (int d = 0; d < head_dim; ++d) {
            l1 += std::fabs(static_cast<double>(a[base + d]) - static_cast<double>(b[base + d]));
        }
        if (static_cast<float>(l1) > worst) worst = static_cast<float>(l1);
    }
    return worst;
}

struct SyntheticCase {
    int seq_len = 0;
    int n_head = 0;
    int n_kv = 0;
    int head_dim = 0;
    int rope_dim = 0;
    int page_size = bk::kZonoDefaultPageSize;
    std::vector<float> q;
    std::vector<uint16_t> k_fp16;
    std::vector<uint16_t> v_fp16;
};

// Generates realistic peaked long-context GQA decode inputs:
//   - Attention sinks in page 0 (positions 0..3) aligned with query
//   - Recent local tokens in the last page partially aligned with query
//   - Sparse mid-context needle pages (every ~1/16th of context or specific pages)
//   - Background pages with clustered low-freq/NoPE keys + RoPE-rotated high-freq keys
SyntheticCase make_peaked_case(int seq_len, int n_head, int n_kv, int head_dim, int rope_dim, int page_size,
                               uint32_t seed, bool with_needles = true) {
    SyntheticCase sc;
    sc.seq_len = seq_len;
    sc.n_head = n_head;
    sc.n_kv = n_kv;
    sc.head_dim = head_dim;
    sc.rope_dim = rope_dim;
    sc.page_size = page_size;

    const size_t kv_elems = static_cast<size_t>(seq_len) * static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim);
    sc.q.resize(static_cast<size_t>(n_head) * static_cast<size_t>(head_dim));
    sc.k_fp16.resize(kv_elems);
    sc.v_fp16.resize(kv_elems);

    std::mt19937 rng(seed);
    std::normal_distribution<float> norm01(0.0f, 1.0f);
    std::uniform_real_distribution<float> unif(-1.0f, 1.0f);

    const int group_size = n_head / n_kv;
    std::vector<float> kv_anchor(static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim));
    for (int kv_h = 0; kv_h < n_kv; ++kv_h) {
        float* anchor = kv_anchor.data() + static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);
        for (int d = 0; d < head_dim; ++d) {
            // Concentrated energy on NoPE / low-frequency dimensions + modest RoPE energy.
            const float mag = (d < rope_dim) ? 0.35f : 1.45f;
            anchor[d] = norm01(rng) * mag;
        }
        for (int g = 0; g < group_size; ++g) {
            const int h = kv_h * group_size + g;
            float* qr = sc.q.data() + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
            for (int d = 0; d < head_dim; ++d) {
                qr[d] = anchor[d] * 1.15f + norm01(rng) * 0.12f;
            }
            apply_rope_2d(qr, rope_dim, seq_len);
        }
    }

    const int num_pages = bk::zonoflash_num_pages(seq_len, page_size);

    std::vector<float> k_tmp(static_cast<size_t>(head_dim));
    for (int p = 0; p < num_pages; ++p) {
        const int t0 = p * page_size;
        const int t1 = std::min(t0 + page_size, seq_len);
        // ~10% of middle pages contain semantically relevant / needle tokens that must not be skipped.
        const bool is_needle_page = with_needles && num_pages >= 10 && (p > 0 && p < num_pages - 1) && ((p % 10) == 3);

        for (int kv_h = 0; kv_h < n_kv; ++kv_h) {
            const float* anchor = kv_anchor.data() + static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);
            // Page-level low-frequency/NoPE cluster center (anti-correlated or orthogonal to anchor).
            std::vector<float> page_bias(static_cast<size_t>(head_dim));
            const float align = is_needle_page ? 0.2f : (-0.35f + 0.15f * unif(rng));
            for (int d = 0; d < head_dim; ++d) {
                page_bias[d] = (d < rope_dim) ? (norm01(rng) * 0.15f) : (align * anchor[d] + norm01(rng) * 0.08f);
            }

            for (int t = t0; t < t1; ++t) {
                const bool is_sink = (t < 4);
                const bool is_recent = (t >= seq_len - 4);
                const bool is_needle_tok = is_needle_page && (t == t0 + (page_size / 2));

                for (int d = 0; d < head_dim; ++d) {
                    if (is_sink || is_needle_tok) {
                        k_tmp[d] = anchor[d] * 2.1f + norm01(rng) * 0.05f;
                    } else if (is_recent) {
                        k_tmp[d] = anchor[d] * 1.4f + norm01(rng) * 0.10f;
                    } else {
                        const float jitter = (d < rope_dim) ? 0.12f : 0.04f;
                        k_tmp[d] = page_bias[d] + norm01(rng) * jitter;
                    }
                }
                if (is_sink || is_needle_tok) {
                    // Align RoPE phase with query position so peak logits reach realistic ~25..35.
                    apply_rope_2d(k_tmp.data(), rope_dim, seq_len);
                } else {
                    apply_rope_2d(k_tmp.data(), rope_dim, t);
                }

                const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(n_kv) + static_cast<size_t>(kv_h)) *
                                    static_cast<size_t>(head_dim);
                for (int d = 0; d < head_dim; ++d) {
                    sc.k_fp16[base + d] = bk::f16_from_f32(k_tmp[d]);
                    sc.v_fp16[base + d] = bk::f16_from_f32(norm01(rng) * 0.15f);
                }
            }
        }
    }
    return sc;
}

bool test_rope_phase_invariance_cpu() {
    constexpr int seq_len = 512;
    constexpr int n_kv = 2;
    constexpr int head_dim = 128;
    constexpr int rope_dim = 64;
    constexpr int page_size = 64;
    const int num_pages = bk::zonoflash_num_pages(seq_len, page_size);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<uint16_t> k_pre(static_cast<size_t>(seq_len) * n_kv * head_dim);
    std::vector<uint16_t> v_pre(static_cast<size_t>(seq_len) * n_kv * head_dim);
    for (size_t i = 0; i < k_pre.size(); ++i) {
        k_pre[i] = bk::f16_from_f32(dist(rng));
        v_pre[i] = bk::f16_from_f32(dist(rng) * 0.2f);
    }

    // Build envelope on pre-RoPE keys.
    std::vector<bk::ZonoPairBound> bounds(bk::zonoflash_pair_bound_count(num_pages, n_kv, head_dim));
    std::vector<float> v_l1(bk::zonoflash_v_bound_count(num_pages, n_kv));
    bk::zonoflash_build_envelopes_cpu(k_pre.data(), v_pre.data(), seq_len, n_kv, head_dim, page_size, bounds.data(),
                                      v_l1.data());

    bk::ZonoConfig cfg_strict;
    cfg_strict.scale = scale;
    cfg_strict.page_size = page_size;
    cfg_strict.rope_dim = rope_dim;
    cfg_strict.strict_phase_invariant = true;

    std::vector<float> q_base(head_dim), q_rot(head_dim), k_rot(head_dim);
    for (int d = 0; d < head_dim; ++d) q_base[d] = dist(rng);

    // Check 1: strict_phase_invariant holds for arbitrary independent RoPE angles on Q and K!
    int violations = 0;
    const int positions[4] = {0, 17, 4096, 131071};
    for (int q_pos : positions) {
        q_rot = q_base;
        apply_rope_2d(q_rot.data(), rope_dim, q_pos);
        for (int p = 0; p < num_pages; ++p) {
            const bk::ZonoPairBound* p_bounds =
                bounds.data() + (static_cast<size_t>(p) * n_kv + 0) * (head_dim / 2);
            const float u_bound = bk::zonoflash_page_upper_bound_cpu(q_rot.data(), p_bounds, head_dim, cfg_strict);
            for (int t = p * page_size; t < std::min((p + 1) * page_size, seq_len); ++t) {
                const uint16_t* kr = k_pre.data() + (static_cast<size_t>(t) * n_kv + 0) * head_dim;
                for (int d = 0; d < head_dim; ++d) k_rot[d] = bk::f32_from_f16(kr[d]);
                apply_rope_2d(k_rot.data(), rope_dim, t * 7 + 13);
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += q_rot[d] * k_rot[d];
                const float logit = scale * dot;
                if (logit > u_bound + 1e-4f) {
                    if (violations++ < 4) {
                        std::printf("FAIL strict RoPE bound: q_pos=%d p=%d t=%d logit=%.6f > U=%.6f\n", q_pos, p, t,
                                    logit, u_bound);
                    }
                }
            }
        }
    }

    // Check 2: post-RoPE keys with tighter centered-disk + radial min bound have 0 violations.
    std::vector<uint16_t> k_post = k_pre;
    for (int t = 0; t < seq_len; ++t) {
        for (int kv_h = 0; kv_h < n_kv; ++kv_h) {
            uint16_t* kr = k_post.data() + (static_cast<size_t>(t) * n_kv + kv_h) * head_dim;
            for (int d = 0; d < head_dim; ++d) k_rot[d] = bk::f32_from_f16(kr[d]);
            apply_rope_2d(k_rot.data(), rope_dim, t);
            for (int d = 0; d < head_dim; ++d) kr[d] = bk::f16_from_f32(k_rot[d]);
        }
    }
    bk::zonoflash_build_envelopes_cpu(k_post.data(), v_pre.data(), seq_len, n_kv, head_dim, page_size, bounds.data(),
                                      v_l1.data());
    bk::ZonoConfig cfg_tight = cfg_strict;
    cfg_tight.strict_phase_invariant = false;
    q_rot = q_base;
    apply_rope_2d(q_rot.data(), rope_dim, seq_len);
    for (int p = 0; p < num_pages; ++p) {
        const bk::ZonoPairBound* p_bounds = bounds.data() + (static_cast<size_t>(p) * n_kv + 0) * (head_dim / 2);
        const float u_bound = bk::zonoflash_page_upper_bound_cpu(q_rot.data(), p_bounds, head_dim, cfg_tight);
        for (int t = p * page_size; t < std::min((p + 1) * page_size, seq_len); ++t) {
            const uint16_t* kr = k_post.data() + (static_cast<size_t>(t) * n_kv + 0) * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) dot += q_rot[d] * bk::f32_from_f16(kr[d]);
            const float logit = scale * dot;
            if (logit > u_bound + 1e-4f) {
                if (violations++ < 4) {
                    std::printf("FAIL post-RoPE tight bound: p=%d t=%d logit=%.6f > U=%.6f\n", p, t, logit, u_bound);
                }
            }
        }
    }

    std::printf("[CPU] RoPE phase-invariance & tight bound check: %s (%d violations)\n", violations == 0 ? "OK" : "FAIL",
                violations);
    return violations == 0;
}

bool test_edge_cases_cpu() {
    struct Shape {
        int seq_len;
        int n_head;
        int n_kv;
        int head_dim;
        int rope_dim;
        int page_size;
    };
    const Shape shapes[] = {
        {1, 4, 2, 64, 64, 64},
        {63, 4, 2, 128, 64, 64},
        {64, 8, 2, 128, 128, 64},
        {65, 4, 1, 256, 128, 64},
        {513, 8, 2, 128, 64, 32},
        {1024, 4, 2, 128, 64, 64},
    };

    for (size_t idx = 0; idx < sizeof(shapes) / sizeof(shapes[0]); ++idx) {
        const Shape& s = shapes[idx];
        const SyntheticCase sc = make_peaked_case(s.seq_len, s.n_head, s.n_kv, s.head_dim, s.rope_dim, s.page_size,
                                                  100u + static_cast<uint32_t>(idx), true);
        const int num_pages = bk::zonoflash_num_pages(s.seq_len, s.page_size);
        std::vector<bk::ZonoPairBound> bounds(bk::zonoflash_pair_bound_count(num_pages, s.n_kv, s.head_dim));
        std::vector<float> v_l1(bk::zonoflash_v_bound_count(num_pages, s.n_kv));
        bk::zonoflash_build_envelopes_cpu(sc.k_fp16.data(), sc.v_fp16.data(), s.seq_len, s.n_kv, s.head_dim,
                                          s.page_size, bounds.data(), v_l1.data());

        bk::ZonoPageEnv env{bounds.data(), v_l1.data(), num_pages, s.page_size, s.n_kv, s.head_dim};
        std::vector<float> out_exact(static_cast<size_t>(s.n_head) * s.head_dim);
        std::vector<float> out_dense(static_cast<size_t>(s.n_head) * s.head_dim);
        std::vector<float> out_zono(static_cast<size_t>(s.n_head) * s.head_dim);

        bk::zonoflash_exact_attn_cpu(sc.q.data(), sc.k_fp16.data(), sc.v_fp16.data(), s.seq_len, s.n_head, s.n_kv,
                                     s.head_dim, 0.0f, out_exact.data());

        // Exact mode (eps = 0) must skip 0 pages and match FP64 exact reference.
        bk::ZonoConfig cfg_dense;
        cfg_dense.eps = 0.0f;
        cfg_dense.page_size = s.page_size;
        cfg_dense.rope_dim = s.rope_dim;
        bk::ZonoStats stats_dense{};
        bk::zonoflash_decode_attn_cpu(sc.q.data(), sc.k_fp16.data(), sc.v_fp16.data(), env, s.seq_len, s.n_head, s.n_kv,
                                      s.head_dim, cfg_dense, out_dense.data(), &stats_dense);
        const float l1_dense = max_head_l1_error(out_dense, out_exact, s.n_head, s.head_dim);
        const float dense_tol = std::max(1e-4f, 2e-6f * static_cast<float>(s.head_dim));
        if (stats_dense.pages_skipped != 0 || l1_dense > dense_tol) {
            std::printf("FAIL edge shape %zu dense: skipped=%llu l1=%.3e (tol=%.3e)\n", idx,
                        static_cast<unsigned long long>(stats_dense.pages_skipped), l1_dense, dense_tol);
            return false;
        }

        // Certified skipping mode (eps = 5e-4).
        bk::ZonoConfig cfg_zono = cfg_dense;
        cfg_zono.eps = kCertifiedEps;
        bk::ZonoStats stats_zono{};
        bk::zonoflash_decode_attn_cpu(sc.q.data(), sc.k_fp16.data(), sc.v_fp16.data(), env, s.seq_len, s.n_head, s.n_kv,
                                      s.head_dim, cfg_zono, out_zono.data(), &stats_zono);
        const float l1_zono = max_head_l1_error(out_zono, out_exact, s.n_head, s.head_dim);
        if (l1_zono > kCertifiedEps) {
            std::printf("FAIL edge shape %zu certified L1: %.3e > %.3e\n", idx, l1_zono, kCertifiedEps);
            return false;
        }
    }

    // Uniform (non-peaked) attention: must still satisfy L1 <= 5e-4 even if skip rate is 0%.
    {
        constexpr int seq_len = 512, n_head = 4, n_kv = 2, head_dim = 128, page_size = 64;
        const int num_pages = bk::zonoflash_num_pages(seq_len, page_size);
        std::mt19937 rng(777);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> q(static_cast<size_t>(n_head) * head_dim);
        std::vector<uint16_t> k(static_cast<size_t>(seq_len) * n_kv * head_dim);
        std::vector<uint16_t> v(static_cast<size_t>(seq_len) * n_kv * head_dim);
        for (float& x : q) x = dist(rng);
        for (size_t i = 0; i < k.size(); ++i) {
            k[i] = bk::f16_from_f32(dist(rng));
            v[i] = bk::f16_from_f32(dist(rng));
        }
        std::vector<bk::ZonoPairBound> bounds(bk::zonoflash_pair_bound_count(num_pages, n_kv, head_dim));
        std::vector<float> v_l1(bk::zonoflash_v_bound_count(num_pages, n_kv));
        bk::zonoflash_build_envelopes_cpu(k.data(), v.data(), seq_len, n_kv, head_dim, page_size, bounds.data(),
                                          v_l1.data());
        bk::ZonoPageEnv env{bounds.data(), v_l1.data(), num_pages, page_size, n_kv, head_dim};
        bk::ZonoConfig cfg;
        cfg.eps = kCertifiedEps;
        cfg.page_size = page_size;
        cfg.rope_dim = 64;
        std::vector<float> out_exact(static_cast<size_t>(n_head) * head_dim);
        std::vector<float> out_zono(static_cast<size_t>(n_head) * head_dim);
        bk::zonoflash_exact_attn_cpu(q.data(), k.data(), v.data(), seq_len, n_head, n_kv, head_dim, 0.0f,
                                     out_exact.data());
        bk::zonoflash_decode_attn_cpu(q.data(), k.data(), v.data(), env, seq_len, n_head, n_kv, head_dim, cfg,
                                      out_zono.data());
        const float l1 = max_head_l1_error(out_zono, out_exact, n_head, head_dim);
        if (l1 > kCertifiedEps) {
            std::printf("FAIL uniform attention L1: %.3e > %.3e\n", l1, kCertifiedEps);
            return false;
        }
    }

    std::printf("[CPU] Edge shapes, GQA, exact-mode, and uniform-attention certification: OK\n");
    return true;
}

bool test_long_context_cpu() {
    const int contexts[3] = {32768, 65536, 131072};
    constexpr int n_head = 4;
    constexpr int n_kv = 2;
    constexpr int head_dim = 128;
    constexpr int rope_dim = 64;
    constexpr int page_size = 64;

    for (int ci = 0; ci < 3; ++ci) {
        const int seq_len = contexts[ci];
        const int num_pages = bk::zonoflash_num_pages(seq_len, page_size);
        const SyntheticCase sc = make_peaked_case(seq_len, n_head, n_kv, head_dim, rope_dim, page_size,
                                                  2027u + static_cast<uint32_t>(ci), true);

        std::vector<bk::ZonoPairBound> bounds(bk::zonoflash_pair_bound_count(num_pages, n_kv, head_dim));
        std::vector<float> v_l1(bk::zonoflash_v_bound_count(num_pages, n_kv));
        bk::zonoflash_build_envelopes_cpu(sc.k_fp16.data(), sc.v_fp16.data(), seq_len, n_kv, head_dim, page_size,
                                          bounds.data(), v_l1.data());

        bk::ZonoPageEnv env{bounds.data(), v_l1.data(), num_pages, page_size, n_kv, head_dim};
        bk::ZonoConfig cfg;
        cfg.eps = kCertifiedEps;
        cfg.page_size = page_size;
        cfg.rope_dim = rope_dim;

        std::vector<float> out_exact(static_cast<size_t>(n_head) * head_dim);
        std::vector<float> out_zono(static_cast<size_t>(n_head) * head_dim);
        bk::ZonoStats stats{};

        const auto t0 = std::chrono::steady_clock::now();
        bk::zonoflash_exact_attn_cpu(sc.q.data(), sc.k_fp16.data(), sc.v_fp16.data(), seq_len, n_head, n_kv, head_dim,
                                     0.0f, out_exact.data());
        const auto t1 = std::chrono::steady_clock::now();
        bk::zonoflash_decode_attn_cpu(sc.q.data(), sc.k_fp16.data(), sc.v_fp16.data(), env, seq_len, n_head, n_kv,
                                      head_dim, cfg, out_zono.data(), &stats);
        const auto t2 = std::chrono::steady_clock::now();

        const double exact_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double zono_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        const float l1_err = max_head_l1_error(out_zono, out_exact, n_head, head_dim);
        const double skip_pct =
            100.0 * static_cast<double>(stats.pages_skipped) / static_cast<double>(stats.pages_total);

        std::printf("[CPU] ctx=%6d pages=%4d skipped=%4llu/%4llu (%.2f%%) max_L1=%.3e (bound %.1e) "
                    "exact=%.2fms zono=%.2fms speedup=%.2fx\n",
                    seq_len, num_pages, static_cast<unsigned long long>(stats.pages_skipped),
                    static_cast<unsigned long long>(stats.pages_total), skip_pct, l1_err, kCertifiedEps, exact_ms,
                    zono_ms, (zono_ms > 0.0) ? (exact_ms / zono_ms) : 0.0);

        if (l1_err > kCertifiedEps) {
            std::printf("FAIL ctx=%d: certified L1 bound violated (%.3e > %.3e)\n", seq_len, l1_err, kCertifiedEps);
            return false;
        }
        if (skip_pct < 80.0 || skip_pct > 95.0) {
            std::printf("FAIL ctx=%d: skip rate %.2f%% outside expected 80-95%% peaked range\n", seq_len, skip_pct);
            return false;
        }
    }
    return true;
}

bool test_zero_len_and_late_needle_cpu() {
    // 1. seq_len = 0 validation + null envelope guard when eps > 0.
    if (bk::zonoflash_num_pages(0, 64) != 0) {
        std::printf("FAIL zonoflash_num_pages(0, 64) != 0\n");
        return false;
    }
    bool threw_build = false;
    try {
        bk::zonoflash_build_envelopes_cpu(nullptr, nullptr, 0, 1, 64, 64, nullptr, nullptr);
    } catch (const std::invalid_argument&) {
        threw_build = true;
    }
    bool threw_decode = false;
    try {
        bk::ZonoPageEnv env{nullptr, nullptr, 0, 64, 1, 64};
        bk::ZonoConfig cfg;
        bk::zonoflash_decode_attn_cpu(nullptr, nullptr, nullptr, env, 0, 1, 1, 64, cfg, nullptr);
    } catch (const std::invalid_argument&) {
        threw_decode = true;
    }
    bool threw_null_env = false;
    try {
        bk::ZonoPageEnv env{nullptr, nullptr, 1, 64, 1, 64};
        bk::ZonoConfig cfg;
        cfg.eps = kCertifiedEps;
        bk::zonoflash_decode_attn_cpu(nullptr, nullptr, nullptr, env, 64, 1, 1, 64, cfg, nullptr);
    } catch (const std::invalid_argument&) {
        threw_null_env = true;
    }
    if (!threw_build || !threw_decode || !threw_null_env) {
        std::printf("FAIL validation throws: build=%d decode=%d null_env=%d\n", threw_build, threw_decode,
                    threw_null_env);
        return false;
    }

    // 2. Adversarial late-needle case:
    //    Pages 0 and (num_pages - 1) have moderate logits (strong enough that early middle pages 1..p_needle-1
    //    are skipped and accumulate non-zero skipped_err), while a late middle page (p_needle = num_pages - 3)
    //    contains a very strong needle forcing a large mid-scan m_run jump and `skipped_err *= alpha` rescaling.
    constexpr int seq_len = 2048;
    constexpr int n_head = 4;
    constexpr int n_kv = 2;
    constexpr int head_dim = 128;
    constexpr int rope_dim = 64;
    constexpr int page_size = 64;
    const int num_pages = bk::zonoflash_num_pages(seq_len, page_size);
    const int late_needle_page = num_pages - 3;

    std::mt19937 rng(314159u);
    std::normal_distribution<float> norm01(0.0f, 1.0f);
    std::vector<float> q(static_cast<size_t>(n_head) * head_dim);
    std::vector<uint16_t> k_fp16(static_cast<size_t>(seq_len) * n_kv * head_dim);
    std::vector<uint16_t> v_fp16(static_cast<size_t>(seq_len) * n_kv * head_dim);

    const int group_size = n_head / n_kv;
    std::vector<float> kv_dir(static_cast<size_t>(n_kv) * head_dim);
    for (int kv_h = 0; kv_h < n_kv; ++kv_h) {
        float* dir = kv_dir.data() + static_cast<size_t>(kv_h) * head_dim;
        for (int d = 0; d < head_dim; ++d) dir[d] = (d < rope_dim) ? (norm01(rng) * 0.25f) : (norm01(rng) * 1.4f);
        for (int g = 0; g < group_size; ++g) {
            float* qr = q.data() + static_cast<size_t>(kv_h * group_size + g) * head_dim;
            for (int d = 0; d < head_dim; ++d) qr[d] = dir[d];
            apply_rope_2d(qr, rope_dim, seq_len);
        }
    }

    std::vector<float> k_tmp(head_dim);
    for (int p = 0; p < num_pages; ++p) {
        const int t0 = p * page_size;
        const int t1 = std::min(t0 + page_size, seq_len);
        for (int kv_h = 0; kv_h < n_kv; ++kv_h) {
            const float* dir = kv_dir.data() + static_cast<size_t>(kv_h) * head_dim;
            for (int t = t0; t < t1; ++t) {
                const bool is_anchor = (p == 0 && t == 0) || (p == num_pages - 1 && t == seq_len - 1);
                const bool is_late_needle = (p == late_needle_page && t == t0 + 17);
                for (int d = 0; d < head_dim; ++d) {
                    if (is_late_needle) {
                        // Huge needle logit (~45) forcing a massive mid-scan m_run jump.
                        k_tmp[d] = dir[d] * 3.8f;
                    } else if (is_anchor) {
                        // Moderate anchor logit (~18) so early anti-aligned pages skip first.
                        k_tmp[d] = dir[d] * 1.4f;
                    } else {
                        k_tmp[d] = (d < rope_dim) ? (norm01(rng) * 0.1f) : (-0.5f * dir[d] + norm01(rng) * 0.03f);
                    }
                }
                apply_rope_2d(k_tmp.data(), rope_dim, (is_anchor || is_late_needle) ? seq_len : t);
                const size_t base = (static_cast<size_t>(t) * n_kv + kv_h) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    k_fp16[base + d] = bk::f16_from_f32(k_tmp[d]);
                    // Distinct V vector on the late needle so skipping it would cause a massive L1 error.
                    const float vv = is_late_needle ? ((d & 1) ? 0.5f : -0.5f) : (norm01(rng) * 0.12f);
                    v_fp16[base + d] = bk::f16_from_f32(vv);
                }
            }
        }
    }

    std::vector<bk::ZonoPairBound> bounds(bk::zonoflash_pair_bound_count(num_pages, n_kv, head_dim));
    std::vector<float> v_l1(bk::zonoflash_v_bound_count(num_pages, n_kv));
    bk::zonoflash_build_envelopes_cpu(k_fp16.data(), v_fp16.data(), seq_len, n_kv, head_dim, page_size, bounds.data(),
                                      v_l1.data());
    bk::ZonoPageEnv env{bounds.data(), v_l1.data(), num_pages, page_size, n_kv, head_dim};
    bk::ZonoConfig cfg;
    cfg.eps = kCertifiedEps;
    cfg.page_size = page_size;
    cfg.rope_dim = rope_dim;

    std::vector<float> out_exact(static_cast<size_t>(n_head) * head_dim);
    std::vector<float> out_zono(static_cast<size_t>(n_head) * head_dim);
    bk::ZonoStats stats{};
    bk::zonoflash_exact_attn_cpu(q.data(), k_fp16.data(), v_fp16.data(), seq_len, n_head, n_kv, head_dim, 0.0f,
                                 out_exact.data());
    bk::zonoflash_decode_attn_cpu(q.data(), k_fp16.data(), v_fp16.data(), env, seq_len, n_head, n_kv, head_dim, cfg,
                                  out_zono.data(), &stats);
    const float l1_err = max_head_l1_error(out_zono, out_exact, n_head, head_dim);
    if (stats.pages_skipped == 0 || l1_err > kCertifiedEps) {
        std::printf("FAIL late-needle rescaling: skipped=%llu/%llu max_L1=%.3e\n",
                    static_cast<unsigned long long>(stats.pages_skipped),
                    static_cast<unsigned long long>(stats.pages_total), l1_err);
        return false;
    }
    std::printf("[CPU] seq_len=0 validation & adversarial late-needle rescaling: OK "
                "(skipped=%llu/%llu max_L1=%.3e)\n",
                static_cast<unsigned long long>(stats.pages_skipped),
                static_cast<unsigned long long>(stats.pages_total), l1_err);
    return true;
}

bool check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::printf("FAIL CUDA %s: %s\n", what, cudaGetErrorString(err));
        return false;
    }
    return true;
}

bool run_gpu_parity_and_bench() {
    // 1. GPU vs CPU envelope & decode parity at 4096 context with needles.
    {
        constexpr int seq_len = 4096, n_head = 8, n_kv = 2, head_dim = 128, rope_dim = 64, page_size = 64;
        const int num_pages = bk::zonoflash_num_pages(seq_len, page_size);
        const SyntheticCase sc = make_peaked_case(seq_len, n_head, n_kv, head_dim, rope_dim, page_size, 9001u, true);

        const size_t pair_cnt = bk::zonoflash_pair_bound_count(num_pages, n_kv, head_dim);
        const size_t v_cnt = bk::zonoflash_v_bound_count(num_pages, n_kv);
        std::vector<bk::ZonoPairBound> cpu_bounds(pair_cnt), gpu_bounds(pair_cnt);
        std::vector<float> cpu_vl1(v_cnt), gpu_vl1(v_cnt);
        bk::zonoflash_build_envelopes_cpu(sc.k_fp16.data(), sc.v_fp16.data(), seq_len, n_kv, head_dim, page_size,
                                          cpu_bounds.data(), cpu_vl1.data());

        float *d_q = nullptr, *d_out = nullptr, *d_vl1 = nullptr;
        uint16_t *d_k = nullptr, *d_v = nullptr;
        bk::ZonoPairBound* d_bounds = nullptr;
        bk::ZonoStats* d_stats = nullptr;

        if (!check_cuda(cudaMalloc(&d_q, sc.q.size() * sizeof(float)), "malloc d_q") ||
            !check_cuda(cudaMalloc(&d_out, sc.q.size() * sizeof(float)), "malloc d_out") ||
            !check_cuda(cudaMalloc(&d_k, sc.k_fp16.size() * sizeof(uint16_t)), "malloc d_k") ||
            !check_cuda(cudaMalloc(&d_v, sc.v_fp16.size() * sizeof(uint16_t)), "malloc d_v") ||
            !check_cuda(cudaMalloc(&d_bounds, pair_cnt * sizeof(bk::ZonoPairBound)), "malloc d_bounds") ||
            !check_cuda(cudaMalloc(&d_vl1, v_cnt * sizeof(float)), "malloc d_vl1") ||
            !check_cuda(cudaMalloc(&d_stats, sizeof(bk::ZonoStats)), "malloc d_stats") ||
            !check_cuda(cudaMemcpy(d_q, sc.q.data(), sc.q.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D q") ||
            !check_cuda(cudaMemcpy(d_k, sc.k_fp16.data(), sc.k_fp16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
                        "H2D k") ||
            !check_cuda(cudaMemcpy(d_v, sc.v_fp16.data(), sc.v_fp16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
                        "H2D v") ||
            !check_cuda(cudaMemset(d_stats, 0, sizeof(bk::ZonoStats)), "memset d_stats")) {
            return false;
        }

        bk::zonoflash_build_envelopes(d_k, d_v, seq_len, n_kv, head_dim, page_size, d_bounds, d_vl1);
        if (!check_cuda(cudaGetLastError(), "zonoflash_build_envelopes") ||
            !check_cuda(cudaMemcpy(gpu_bounds.data(), d_bounds, pair_cnt * sizeof(bk::ZonoPairBound),
                                   cudaMemcpyDeviceToHost),
                        "D2H bounds") ||
            !check_cuda(cudaMemcpy(gpu_vl1.data(), d_vl1, v_cnt * sizeof(float), cudaMemcpyDeviceToHost), "D2H vl1")) {
            return false;
        }

        float max_env_diff = 0.0f;
        for (size_t i = 0; i < pair_cnt; ++i) {
            max_env_diff = std::max(max_env_diff, std::fabs(cpu_bounds[i].cx - gpu_bounds[i].cx));
            max_env_diff = std::max(max_env_diff, std::fabs(cpu_bounds[i].cy - gpu_bounds[i].cy));
            max_env_diff = std::max(max_env_diff, std::fabs(cpu_bounds[i].rad_c - gpu_bounds[i].rad_c));
            max_env_diff = std::max(max_env_diff, std::fabs(cpu_bounds[i].rad_0 - gpu_bounds[i].rad_0));
        }
        for (size_t i = 0; i < v_cnt; ++i) {
            max_env_diff = std::max(max_env_diff, std::fabs(cpu_vl1[i] - gpu_vl1[i]));
        }

        bk::ZonoPageEnv env_dev{d_bounds, d_vl1, num_pages, page_size, n_kv, head_dim};
        bk::ZonoPageEnv env_cpu{cpu_bounds.data(), cpu_vl1.data(), num_pages, page_size, n_kv, head_dim};
        bk::ZonoConfig cfg;
        cfg.eps = kCertifiedEps;
        cfg.page_size = page_size;
        cfg.rope_dim = rope_dim;

        bk::zonoflash_decode_attn(d_q, d_k, d_v, env_dev, seq_len, n_head, n_kv, head_dim, cfg, d_out, d_stats);

        std::vector<float> out_gpu(sc.q.size()), out_cpu(sc.q.size()), out_exact(sc.q.size());
        bk::ZonoStats gpu_stats{}, cpu_stats{};
        if (!check_cuda(cudaGetLastError(), "zonoflash_decode_attn") ||
            !check_cuda(cudaMemcpy(out_gpu.data(), d_out, out_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost),
                        "D2H out") ||
            !check_cuda(cudaMemcpy(&gpu_stats, d_stats, sizeof(bk::ZonoStats), cudaMemcpyDeviceToHost), "D2H stats")) {
            return false;
        }

        bk::zonoflash_decode_attn_cpu(sc.q.data(), sc.k_fp16.data(), sc.v_fp16.data(), env_cpu, seq_len, n_head, n_kv,
                                      head_dim, cfg, out_cpu.data(), &cpu_stats);
        bk::zonoflash_exact_attn_cpu(sc.q.data(), sc.k_fp16.data(), sc.v_fp16.data(), seq_len, n_head, n_kv, head_dim,
                                     0.0f, out_exact.data());

        const float l1_gpu_vs_cpu = max_head_l1_error(out_gpu, out_cpu, n_head, head_dim);
        const float l1_gpu_vs_exact = max_head_l1_error(out_gpu, out_exact, n_head, head_dim);

        cudaFree(d_q);
        cudaFree(d_out);
        cudaFree(d_k);
        cudaFree(d_v);
        cudaFree(d_bounds);
        cudaFree(d_vl1);
        cudaFree(d_stats);

        std::printf("[GPU] Parity ctx=%d: max_env_diff=%.3e gpu_vs_cpu_L1=%.3e gpu_vs_exact_L1=%.3e "
                    "skipped=%llu/%llu\n",
                    seq_len, max_env_diff, l1_gpu_vs_cpu, l1_gpu_vs_exact,
                    static_cast<unsigned long long>(gpu_stats.pages_skipped),
                    static_cast<unsigned long long>(gpu_stats.pages_total));

        if (max_env_diff > 1e-4f || l1_gpu_vs_cpu > 1e-4f || l1_gpu_vs_exact > kCertifiedEps) {
            std::printf("FAIL GPU parity check\n");
            return false;
        }
    }

    // 2. GPU skip-rate & speedup microbench at 32K / 64K / 128K context.
    const int contexts[3] = {32768, 65536, 131072};
    constexpr int n_head = 32, n_kv = 8, head_dim = 128, rope_dim = 64, page_size = 64;
    constexpr int kBenchIters = 20;

    cudaStream_t bench_stream = nullptr;
    if (!check_cuda(cudaStreamCreateWithFlags(&bench_stream, cudaStreamNonBlocking), "stream create")) return false;

    for (int ci = 0; ci < 3; ++ci) {
        const int seq_len = contexts[ci];
        const int num_pages = bk::zonoflash_num_pages(seq_len, page_size);
        const SyntheticCase sc = make_peaked_case(seq_len, n_head, n_kv, head_dim, rope_dim, page_size,
                                                  5000u + static_cast<uint32_t>(ci), true);
        const size_t pair_cnt = bk::zonoflash_pair_bound_count(num_pages, n_kv, head_dim);
        const size_t v_cnt = bk::zonoflash_v_bound_count(num_pages, n_kv);

        float *d_q = nullptr, *d_out_dense = nullptr, *d_out_zono = nullptr, *d_vl1 = nullptr;
        uint16_t *d_k = nullptr, *d_v = nullptr;
        bk::ZonoPairBound* d_bounds = nullptr;
        bk::ZonoStats* d_stats = nullptr;

        if (!check_cuda(cudaMalloc(&d_q, sc.q.size() * sizeof(float)), "bench malloc d_q") ||
            !check_cuda(cudaMalloc(&d_out_dense, sc.q.size() * sizeof(float)), "bench malloc d_out_dense") ||
            !check_cuda(cudaMalloc(&d_out_zono, sc.q.size() * sizeof(float)), "bench malloc d_out_zono") ||
            !check_cuda(cudaMalloc(&d_k, sc.k_fp16.size() * sizeof(uint16_t)), "bench malloc d_k") ||
            !check_cuda(cudaMalloc(&d_v, sc.v_fp16.size() * sizeof(uint16_t)), "bench malloc d_v") ||
            !check_cuda(cudaMalloc(&d_bounds, pair_cnt * sizeof(bk::ZonoPairBound)), "bench malloc d_bounds") ||
            !check_cuda(cudaMalloc(&d_vl1, v_cnt * sizeof(float)), "bench malloc d_vl1") ||
            !check_cuda(cudaMalloc(&d_stats, sizeof(bk::ZonoStats)), "bench malloc d_stats") ||
            !check_cuda(cudaMemcpy(d_q, sc.q.data(), sc.q.size() * sizeof(float), cudaMemcpyHostToDevice),
                        "bench H2D q") ||
            !check_cuda(cudaMemcpy(d_k, sc.k_fp16.data(), sc.k_fp16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
                        "bench H2D k") ||
            !check_cuda(cudaMemcpy(d_v, sc.v_fp16.data(), sc.v_fp16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
                        "bench H2D v")) {
            cudaStreamDestroy(bench_stream);
            return false;
        }
        bk::zonoflash_build_envelopes(d_k, d_v, seq_len, n_kv, head_dim, page_size, d_bounds, d_vl1);

        bk::ZonoPageEnv env_dev{d_bounds, d_vl1, num_pages, page_size, n_kv, head_dim};
        bk::ZonoConfig cfg_dense;
        cfg_dense.eps = 0.0f;
        cfg_dense.page_size = page_size;
        cfg_dense.rope_dim = rope_dim;
        bk::ZonoConfig cfg_zono = cfg_dense;
        cfg_zono.eps = kCertifiedEps;

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (!check_cuda(cudaEventCreate(&ev0), "eventCreate ev0") ||
            !check_cuda(cudaEventCreate(&ev1), "eventCreate ev1") ||
            !check_cuda(cudaMemset(d_stats, 0, sizeof(bk::ZonoStats)), "bench memset d_stats")) {
            cudaStreamDestroy(bench_stream);
            return false;
        }

        // Warmup & verify.
        bk::zonoflash_decode_attn(d_q, d_k, d_v, env_dev, seq_len, n_head, n_kv, head_dim, cfg_dense, d_out_dense);
        bk::zonoflash_decode_attn(d_q, d_k, d_v, env_dev, seq_len, n_head, n_kv, head_dim, cfg_zono, d_out_zono,
                                  d_stats);

        std::vector<float> h_dense(sc.q.size()), h_zono(sc.q.size());
        bk::ZonoStats stats{};
        if (!check_cuda(cudaMemcpy(h_dense.data(), d_out_dense, h_dense.size() * sizeof(float), cudaMemcpyDeviceToHost),
                        "bench D2H dense") ||
            !check_cuda(cudaMemcpy(h_zono.data(), d_out_zono, h_zono.size() * sizeof(float), cudaMemcpyDeviceToHost),
                        "bench D2H zono") ||
            !check_cuda(cudaMemcpy(&stats, d_stats, sizeof(bk::ZonoStats), cudaMemcpyDeviceToHost), "bench D2H stats")) {
            cudaStreamDestroy(bench_stream);
            return false;
        }

        if (!check_cuda(cudaEventRecord(ev0, bench_stream), "eventRecord dense start")) {
            cudaStreamDestroy(bench_stream);
            return false;
        }
        for (int it = 0; it < kBenchIters; ++it) {
            bk::zonoflash_decode_attn(d_q, d_k, d_v, env_dev, seq_len, n_head, n_kv, head_dim, cfg_dense, d_out_dense,
                                      nullptr, bench_stream);
        }
        float dense_ms = 0.0f;
        if (!check_cuda(cudaEventRecord(ev1, bench_stream), "eventRecord dense stop") ||
            !check_cuda(cudaEventSynchronize(ev1), "eventSync dense") ||
            !check_cuda(cudaEventElapsedTime(&dense_ms, ev0, ev1), "eventElapsed dense")) {
            cudaStreamDestroy(bench_stream);
            return false;
        }
        dense_ms /= kBenchIters;

        if (!check_cuda(cudaEventRecord(ev0, bench_stream), "eventRecord zono start")) {
            cudaStreamDestroy(bench_stream);
            return false;
        }
        for (int it = 0; it < kBenchIters; ++it) {
            bk::zonoflash_decode_attn(d_q, d_k, d_v, env_dev, seq_len, n_head, n_kv, head_dim, cfg_zono, d_out_zono,
                                      nullptr, bench_stream);
        }
        float zono_ms = 0.0f;
        if (!check_cuda(cudaEventRecord(ev1, bench_stream), "eventRecord zono stop") ||
            !check_cuda(cudaEventSynchronize(ev1), "eventSync zono") ||
            !check_cuda(cudaEventElapsedTime(&zono_ms, ev0, ev1), "eventElapsed zono")) {
            cudaStreamDestroy(bench_stream);
            return false;
        }
        zono_ms /= kBenchIters;

        const float l1_err = max_head_l1_error(h_zono, h_dense, n_head, head_dim);
        const double skip_pct =
            100.0 * static_cast<double>(stats.pages_skipped) / static_cast<double>(stats.pages_total);
        std::printf("[GPU] Bench ctx=%6d skip=%.2f%% max_L1=%.3e dense=%.3fms zono=%.3fms speedup=%.2fx\n", seq_len,
                    skip_pct, l1_err, dense_ms, zono_ms, (zono_ms > 0.0f) ? (dense_ms / zono_ms) : 0.0f);

        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaFree(d_q);
        cudaFree(d_out_dense);
        cudaFree(d_out_zono);
        cudaFree(d_k);
        cudaFree(d_v);
        cudaFree(d_bounds);
        cudaFree(d_vl1);
        cudaFree(d_stats);

        if (l1_err > kCertifiedEps || skip_pct < 80.0) {
            std::printf("FAIL GPU bench ctx=%d: l1=%.3e skip=%.2f%%\n", seq_len, l1_err, skip_pct);
            cudaStreamDestroy(bench_stream);
            return false;
        }
    }
    cudaStreamDestroy(bench_stream);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }

    if (!test_rope_phase_invariance_cpu()) return 1;
    if (!test_edge_cases_cpu()) return 1;
    if (!test_zero_len_and_late_needle_cpu()) return 1;
    if (!test_long_context_cpu()) return 1;

    if (cpu_only) {
        std::printf("OK (cpu-only)\n");
        return 0;
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return 77;
    if (!run_gpu_parity_and_bench()) return 1;
    std::printf("OK (cpu+gpu)\n");
    return 0;
}
