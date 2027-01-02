// include/basalt/kernels/zonoflash.hpp - RoPE-phase-invariant spectral zonotope KV attention skipping.
//
// Each KV cache page of `page_size` tokens stores a compact per-2D-pair envelope (`ZonoPairBound`):
//   - Origin-centered radial bound `rad_0 = max_{t in p} ||k_{t,(2j,2j+1)}||_2`, invariant under any 2D RoPE
//     rotation R(theta) in SO(2) because ||R(theta) x||_2 == ||x||_2.
//   - Centered disk bound `(cx, cy, rad_c)` with `rad_c = max_{t in p} ||k_{t,(2j,2j+1)} - (cx, cy)||_2`, which
//     is strictly tighter for NoPE and low-frequency RoPE pairs whose phase varies slowly across a page.
//
// Together with `v_l1_max[p] = max_{t in p} ||v_t||_1`, the certified logit upper bound `U_p(q)` drives an exact
// online page-skipping rule:
//   skip page p iff page_len * exp(U_p(q) - running_max) <= eps_budget
// guaranteeing certified output L1 error ||o_zono - o_exact||_1 <= eps (default 5e-4).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

inline constexpr int kZonoMaxHeadDim = 256;
inline constexpr int kZonoMaxPageSize = 256;
inline constexpr int kZonoDefaultPageSize = 64;
inline constexpr float kZonoDefaultEps = 5e-4f;

/// Per-2D-pair spectral zonotope / radial envelope for one KV cache page (16 bytes, float4-aligned).
struct alignas(16) ZonoPairBound {
    float cx;     ///< 2D bounding-box center x for pair (2j, 2j+1)
    float cy;     ///< 2D bounding-box center y for pair (2j, 2j+1)
    float rad_c;  ///< certified max_{t in page} ||k_{t,j} - (cx, cy)||_2
    float rad_0;  ///< certified max_{t in page} ||k_{t,j}||_2 (RoPE-phase-invariant)
};

/// Non-owning view of precomputed ZonoFlash page envelopes for one layer (device or host memory).
/// Layouts:
///   pair_bounds: [num_pages][n_kv][head_dim / 2] ZonoPairBound
///   v_l1_max:    [num_pages][n_kv] float
struct ZonoPageEnv {
    ZonoPairBound* pair_bounds = nullptr;
    float* v_l1_max = nullptr;
    int num_pages = 0;
    int page_size = kZonoDefaultPageSize;
    int n_kv = 0;
    int head_dim = 0;
};

/// Configuration for certified ZonoFlash decode attention.
struct ZonoConfig {
    float scale = 0.0f;                   ///< logit scale (0 -> 1 / sqrt(head_dim))
    float eps = kZonoDefaultEps;          ///< certified output L1 error bound (<= 0 disables skipping)
    int page_size = kZonoDefaultPageSize; ///< tokens per KV page (1..kZonoMaxPageSize)
    int rope_dim = 0;                     ///< leading RoPE dimensions [0, rope_dim), even and <= head_dim
    bool strict_phase_invariant = false;  ///< if true, pairs [0, rope_dim/2) use radial bound rad_0 only
};

/// Optional page-skipping telemetry accumulated across heads in a launch.
struct ZonoStats {
    uint64_t pages_total = 0;
    uint64_t pages_skipped = 0;
};

constexpr int zonoflash_num_pages(int seq_len, int page_size) {
    return (seq_len > 0 && page_size > 0) ? ((seq_len + page_size - 1) / page_size) : 0;
}

constexpr size_t zonoflash_pair_bound_count(int num_pages, int n_kv, int head_dim) {
    return static_cast<size_t>(num_pages) * static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim / 2);
}

constexpr size_t zonoflash_v_bound_count(int num_pages, int n_kv) {
    return static_cast<size_t>(num_pages) * static_cast<size_t>(n_kv);
}

/// Build per-page spectral zonotope envelopes on GPU from FP16 KV cache `[seq_len][n_kv][head_dim]`.
void zonoflash_build_envelopes(const uint16_t* k_cache, const uint16_t* v_cache, int seq_len, int n_kv, int head_dim,
                               int page_size, ZonoPairBound* pair_bounds, float* v_l1_max, void* stream = nullptr);

/// Certified page-skipping GQA decode attention on GPU.
/// `q` and `out` are FP32 `[n_head][head_dim]`; `k_cache` and `v_cache` are FP16 `[seq_len][n_kv][head_dim]`.
/// `stats_dev` (optional, device memory) is atomically incremented if non-null.
void zonoflash_decode_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const ZonoPageEnv& env,
                           int seq_len, int n_head, int n_kv, int head_dim, const ZonoConfig& cfg, float* out,
                           ZonoStats* stats_dev = nullptr, void* stream = nullptr);

/// CPU reference: build per-page spectral zonotope envelopes from FP16 KV cache `[seq_len][n_kv][head_dim]`.
void zonoflash_build_envelopes_cpu(const uint16_t* k_cache, const uint16_t* v_cache, int seq_len, int n_kv,
                                   int head_dim, int page_size, ZonoPairBound* pair_bounds, float* v_l1_max);

/// CPU reference: certified upper bound U_p(q) on max_{t in page} scale * <q_head, k_t>.
float zonoflash_page_upper_bound_cpu(const float* q_head, const ZonoPairBound* page_pairs, int head_dim,
                                     const ZonoConfig& cfg);

/// CPU reference: certified page-skipping GQA decode attention mirroring `zonoflash_decode_attn`.
void zonoflash_decode_attn_cpu(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const ZonoPageEnv& env,
                               int seq_len, int n_head, int n_kv, int head_dim, const ZonoConfig& cfg, float* out,
                               ZonoStats* stats = nullptr);

/// CPU exact FP32 GQA decode attention reference (no page skipping) for L1 error verification.
void zonoflash_exact_attn_cpu(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int seq_len, int n_head,
                              int n_kv, int head_dim, float scale, float* out);

}  // namespace basalt::kernels
