// src/kernels/cuda/zonoflash.cu - RoPE-phase-invariant spectral zonotope KV attention skipping.
//
// Both GPU kernels (`zonoflash_build_envelopes_kernel` and `zonoflash_decode_attn_kernel`) keep all per-pair state
// in scalar registers across 128 threads (one 2D coordinate pair per thread for head_dim <= 256) with a 4-float
// shared-memory warp-reduction scratchpad, guaranteeing LOCAL:0 STACK:0 on sm_120.
#include "basalt/kernels/zonoflash.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>

namespace basalt::kernels {
namespace {

constexpr int kBlockThreads = 128;
constexpr int kWarps = kBlockThreads / 32;
constexpr float kBoundRelMargin = 1.0f + 1e-5f;
constexpr float kBoundAbsMargin = 1e-6f;
constexpr float kEpsSafetyFactor = 0.99f;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) total += smem[w];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float block_max(float v, float* smem) {
    v = warp_max(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float best = smem[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) best = fmaxf(best, smem[w]);
    __syncthreads();
    return best;
}

__device__ __forceinline__ float2 load_f16_pair(const uint16_t* row, int pair_idx) {
    const uint16_t h0 = row[2 * pair_idx];
    const uint16_t h1 = row[2 * pair_idx + 1];
    return make_float2(__half2float(__ushort_as_half(h0)), __half2float(__ushort_as_half(h1)));
}

__global__ void __launch_bounds__(kBlockThreads)
zonoflash_build_envelopes_kernel(const uint16_t* __restrict__ k_cache, const uint16_t* __restrict__ v_cache,
                                 int seq_len, int n_kv, int head_dim, int page_size,
                                 ZonoPairBound* __restrict__ pair_bounds, float* __restrict__ v_l1_max) {
    __shared__ float smem[kWarps];

    const int p = static_cast<int>(blockIdx.x);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int n_pairs = head_dim >> 1;
    const int t0 = p * page_size;
    const int t1 = (t0 + page_size < seq_len) ? (t0 + page_size) : seq_len;
    const size_t row_stride = static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim);
    const size_t kv_off = static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);

    float min_x = FLT_MAX;
    float max_x = -FLT_MAX;
    float min_y = FLT_MAX;
    float max_y = -FLT_MAX;
    float rad0_sq = 0.0f;

    // Pass 1: bounding box per 2D pair and origin-centered radial bound (RoPE-phase-invariant).
    if (tid < n_pairs) {
        for (int t = t0; t < t1; ++t) {
            const uint16_t* k_row = k_cache + static_cast<size_t>(t) * row_stride + kv_off;
            const float2 kv = load_f16_pair(k_row, tid);
            min_x = fminf(min_x, kv.x);
            max_x = fmaxf(max_x, kv.x);
            min_y = fminf(min_y, kv.y);
            max_y = fmaxf(max_y, kv.y);
            rad0_sq = fmaxf(rad0_sq, fmaf(kv.x, kv.x, kv.y * kv.y));
        }
    }

    const float cx = (tid < n_pairs && t0 < t1) ? (0.5f * (min_x + max_x)) : 0.0f;
    const float cy = (tid < n_pairs && t0 < t1) ? (0.5f * (min_y + max_y)) : 0.0f;
    float radc_sq = 0.0f;

    // Pass 2: centered disk radius around (cx, cy) and per-token V L1 norm upper bound.
    float v_max = 0.0f;
    for (int t = t0; t < t1; ++t) {
        float v_abs = 0.0f;
        if (tid < n_pairs) {
            const uint16_t* k_row = k_cache + static_cast<size_t>(t) * row_stride + kv_off;
            const float2 kv = load_f16_pair(k_row, tid);
            const float dx = kv.x - cx;
            const float dy = kv.y - cy;
            radc_sq = fmaxf(radc_sq, fmaf(dx, dx, dy * dy));

            const uint16_t* v_row = v_cache + static_cast<size_t>(t) * row_stride + kv_off;
            const float2 vv = load_f16_pair(v_row, tid);
            v_abs = fabsf(vv.x) + fabsf(vv.y);
        }
        const float v_l1 = block_sum(v_abs, smem);
        if (tid == 0) v_max = fmaxf(v_max, v_l1);
    }

    const size_t page_kv = static_cast<size_t>(p) * static_cast<size_t>(n_kv) + static_cast<size_t>(kv_h);
    if (tid < n_pairs) {
        const float rad_c = sqrtf(radc_sq) * kBoundRelMargin + kBoundAbsMargin;
        const float rad_0 = sqrtf(rad0_sq) * kBoundRelMargin + kBoundAbsMargin;
        reinterpret_cast<float4*>(pair_bounds)[page_kv * static_cast<size_t>(n_pairs) + static_cast<size_t>(tid)] =
            make_float4(cx, cy, rad_c, rad_0);
    }
    if (tid == 0) {
        v_l1_max[page_kv] = (v_max > 0.0f) ? (v_max * kBoundRelMargin + kBoundAbsMargin) : 0.0f;
    }
}

__global__ void __launch_bounds__(kBlockThreads)
zonoflash_decode_attn_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_cache,
                             const uint16_t* __restrict__ v_cache, const ZonoPairBound* __restrict__ pair_bounds,
                             const float* __restrict__ v_l1_max, int seq_len, int num_pages, int page_size, int n_head,
                             int n_kv, int head_dim, float scale, float eps_safe, int rope_pairs,
                             int strict_phase_inv, float* __restrict__ out, ZonoStats* __restrict__ stats_dev) {
    __shared__ float smem[kWarps];

    const int h = static_cast<int>(blockIdx.x);
    if (h >= n_head) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int n_pairs = head_dim >> 1;
    const int group_size = n_head / n_kv;
    const int kv_h = h / group_size;

    // Load this thread's 2D query pair into scalar registers.
    float qx = 0.0f;
    float qy = 0.0f;
    float q_norm = 0.0f;
    if (tid < n_pairs) {
        const float* q_row = q + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        qx = q_row[2 * tid];
        qy = q_row[2 * tid + 1];
        q_norm = sqrtf(fmaf(qx, qx, qy * qy));
    }

    // Global certified max ||v_t||_1 across all pages of this KV head (only needed when skipping is enabled).
    float v_global_l1 = 0.0f;
    if (eps_safe > 0.0f) {
        float v_local_max = 0.0f;
        for (int p = tid; p < num_pages; p += kBlockThreads) {
            const float vp = v_l1_max[static_cast<size_t>(p) * static_cast<size_t>(n_kv) + static_cast<size_t>(kv_h)];
            v_local_max = fmaxf(v_local_max, vp);
        }
        v_global_l1 = block_max(v_local_max, smem);
    }

    const size_t row_stride = static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim);
    const size_t kv_off = static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);

    float m_run = -FLT_MAX;
    float z_run = 0.0f;
    float skipped_err = 0.0f;
    float acc_x = 0.0f;
    float acc_y = 0.0f;
    unsigned int local_skipped = 0u;

    // Sweep order: evaluate most recent page (num_pages - 1) and sink page (0) first to seed running_max,
    // then sweep middle pages 1 .. num_pages - 2 with certified zonotope skipping.
    for (int step = 0; step < num_pages; ++step) {
        int p = 0;
        if (step == 0) {
            p = num_pages - 1;
        } else if (step == 1) {
            p = 0;
        } else {
            p = step - 1;
        }

        const int t0 = p * page_size;
        const int t1 = (t0 + page_size < seq_len) ? (t0 + page_size) : seq_len;
        const int plen = t1 - t0;
        const size_t page_kv = static_cast<size_t>(p) * static_cast<size_t>(n_kv) + static_cast<size_t>(kv_h);

        if (step >= 2 && eps_safe > 0.0f && z_run > 0.0f) {
            float u_pair = 0.0f;
            if (tid < n_pairs) {
                const float4 b = reinterpret_cast<const float4*>(
                    pair_bounds)[page_kv * static_cast<size_t>(n_pairs) + static_cast<size_t>(tid)];
                const float u_radial = q_norm * b.w;
                if (strict_phase_inv && tid < rope_pairs) {
                    u_pair = u_radial;
                } else {
                    const float u_disk = fmaf(qx, b.x, qy * b.y) + q_norm * b.z;
                    u_pair = fminf(u_radial, u_disk);
                }
            }
            const float u_page = scale * block_sum(u_pair, smem);
            if (u_page < m_run) {
                const float w_page = static_cast<float>(plen) * expf(u_page - m_run);
                const float v_factor = v_l1_max[page_kv] + v_global_l1;
                const float err_page = w_page * v_factor;
                if (v_factor == 0.0f || err_page <= (eps_safe * z_run - skipped_err)) {
                    skipped_err += err_page;
                    local_skipped += 1u;
                    continue;
                }
            }
        }

        // Exact evaluation of all tokens in page p.
        for (int t = t0; t < t1; ++t) {
            float dot_pair = 0.0f;
            if (tid < n_pairs) {
                const uint16_t* k_row = k_cache + static_cast<size_t>(t) * row_stride + kv_off;
                const float2 kv = load_f16_pair(k_row, tid);
                dot_pair = fmaf(qx, kv.x, qy * kv.y);
            }
            const float logit = scale * block_sum(dot_pair, smem);
            const float m_new = fmaxf(m_run, logit);
            const float alpha = (m_run == -FLT_MAX) ? 0.0f : expf(m_run - m_new);
            const float w = expf(logit - m_new);
            z_run = fmaf(z_run, alpha, w);
            skipped_err *= alpha;
            m_run = m_new;

            if (tid < n_pairs) {
                const uint16_t* v_row = v_cache + static_cast<size_t>(t) * row_stride + kv_off;
                const float2 vv = load_f16_pair(v_row, tid);
                acc_x = fmaf(acc_x, alpha, w * vv.x);
                acc_y = fmaf(acc_y, alpha, w * vv.y);
            }
        }
    }

    const float inv_z = (z_run > 0.0f) ? (1.0f / z_run) : 0.0f;
    if (tid < n_pairs) {
        float* o_row = out + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        o_row[2 * tid] = acc_x * inv_z;
        o_row[2 * tid + 1] = acc_y * inv_z;
    }
    if (tid == 0 && stats_dev != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats_dev->pages_total),
                  static_cast<unsigned long long>(num_pages));
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats_dev->pages_skipped),
                  static_cast<unsigned long long>(local_skipped));
    }
}

void validate_envelope_args(int seq_len, int n_kv, int head_dim, int page_size) {
    if (seq_len <= 0) basalt::throw_invalid("zonoflash: seq_len must be positive");
    if (n_kv <= 0) basalt::throw_invalid("zonoflash: n_kv must be positive");
    if (head_dim <= 0 || (head_dim & 1) != 0 || head_dim > kZonoMaxHeadDim) {
        basalt::throw_invalid("zonoflash: head_dim must be even and in [2, %d]", kZonoMaxHeadDim);
    }
    if (page_size <= 0 || page_size > kZonoMaxPageSize) {
        basalt::throw_invalid("zonoflash: page_size must be in [1, %d]", kZonoMaxPageSize);
    }
}

void validate_decode_args(int seq_len, int n_head, int n_kv, int head_dim, const ZonoPageEnv& env,
                          const ZonoConfig& cfg) {
    validate_envelope_args(seq_len, n_kv, head_dim, cfg.page_size);
    if (n_head <= 0 || (n_head % n_kv) != 0) {
        basalt::throw_invalid("zonoflash: n_head (%d) must be a positive multiple of n_kv (%d)", n_head, n_kv);
    }
    const int need_pages = zonoflash_num_pages(seq_len, cfg.page_size);
    if (env.num_pages < need_pages || env.page_size != cfg.page_size || env.n_kv != n_kv || env.head_dim != head_dim) {
        basalt::throw_invalid("zonoflash: ZonoPageEnv geometry mismatch");
    }
    if (cfg.eps > 0.0f && (env.pair_bounds == nullptr || env.v_l1_max == nullptr)) {
        basalt::throw_invalid("zonoflash: ZonoPageEnv pointers must be non-null when eps > 0");
    }
    if (cfg.rope_dim < 0 || (cfg.rope_dim & 1) != 0 || cfg.rope_dim > head_dim) {
        basalt::throw_invalid("zonoflash: rope_dim must be even and in [0, head_dim]");
    }
}

float resolve_scale(float scale, int head_dim) {
    return (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
}

}  // namespace

void zonoflash_build_envelopes(const uint16_t* k_cache, const uint16_t* v_cache, int seq_len, int n_kv, int head_dim,
                               int page_size, ZonoPairBound* pair_bounds, float* v_l1_max, void* stream) {
    validate_envelope_args(seq_len, n_kv, head_dim, page_size);
    const int num_pages = zonoflash_num_pages(seq_len, page_size);
    const dim3 grid(static_cast<unsigned int>(num_pages), static_cast<unsigned int>(n_kv));
    zonoflash_build_envelopes_kernel<<<grid, kBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        k_cache, v_cache, seq_len, n_kv, head_dim, page_size, pair_bounds, v_l1_max);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void zonoflash_decode_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const ZonoPageEnv& env,
                           int seq_len, int n_head, int n_kv, int head_dim, const ZonoConfig& cfg, float* out,
                           ZonoStats* stats_dev, void* stream) {
    validate_decode_args(seq_len, n_head, n_kv, head_dim, env, cfg);
    const int num_pages = zonoflash_num_pages(seq_len, cfg.page_size);
    const float scale = resolve_scale(cfg.scale, head_dim);
    const float eps_safe = (cfg.eps > 0.0f) ? (cfg.eps * kEpsSafetyFactor) : 0.0f;
    const int rope_pairs = cfg.rope_dim >> 1;
    const int strict_inv = cfg.strict_phase_invariant ? 1 : 0;
    zonoflash_decode_attn_kernel<<<static_cast<unsigned int>(n_head), kBlockThreads, 0,
                                   static_cast<cudaStream_t>(stream)>>>(
        q, k_cache, v_cache, env.pair_bounds, env.v_l1_max, seq_len, num_pages, cfg.page_size, n_head, n_kv, head_dim,
        scale, eps_safe, rope_pairs, strict_inv, out, stats_dev);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void zonoflash_build_envelopes_cpu(const uint16_t* k_cache, const uint16_t* v_cache, int seq_len, int n_kv,
                                   int head_dim, int page_size, ZonoPairBound* pair_bounds, float* v_l1_max) {
    validate_envelope_args(seq_len, n_kv, head_dim, page_size);
    const int num_pages = zonoflash_num_pages(seq_len, page_size);
    const int n_pairs = head_dim >> 1;
    const size_t row_stride = static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim);

    for (int p = 0; p < num_pages; ++p) {
        const int t0 = p * page_size;
        const int t1 = (t0 + page_size < seq_len) ? (t0 + page_size) : seq_len;
        for (int kv_h = 0; kv_h < n_kv; ++kv_h) {
            const size_t kv_off = static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);
            const size_t page_kv = static_cast<size_t>(p) * static_cast<size_t>(n_kv) + static_cast<size_t>(kv_h);
            ZonoPairBound* dst = pair_bounds + page_kv * static_cast<size_t>(n_pairs);

            for (int j = 0; j < n_pairs; ++j) {
                float min_x = FLT_MAX;
                float max_x = -FLT_MAX;
                float min_y = FLT_MAX;
                float max_y = -FLT_MAX;
                float rad0_sq = 0.0f;
                for (int t = t0; t < t1; ++t) {
                    const uint16_t* k_row = k_cache + static_cast<size_t>(t) * row_stride + kv_off;
                    const float kx = f32_from_f16(k_row[2 * j]);
                    const float ky = f32_from_f16(k_row[2 * j + 1]);
                    if (kx < min_x) min_x = kx;
                    if (kx > max_x) max_x = kx;
                    if (ky < min_y) min_y = ky;
                    if (ky > max_y) max_y = ky;
                    const float r2 = kx * kx + ky * ky;
                    if (r2 > rad0_sq) rad0_sq = r2;
                }
                const float cx = 0.5f * (min_x + max_x);
                const float cy = 0.5f * (min_y + max_y);
                float radc_sq = 0.0f;
                for (int t = t0; t < t1; ++t) {
                    const uint16_t* k_row = k_cache + static_cast<size_t>(t) * row_stride + kv_off;
                    const float dx = f32_from_f16(k_row[2 * j]) - cx;
                    const float dy = f32_from_f16(k_row[2 * j + 1]) - cy;
                    const float d2 = dx * dx + dy * dy;
                    if (d2 > radc_sq) radc_sq = d2;
                }
                dst[j] = ZonoPairBound{
                    cx,
                    cy,
                    std::sqrt(radc_sq) * kBoundRelMargin + kBoundAbsMargin,
                    std::sqrt(rad0_sq) * kBoundRelMargin + kBoundAbsMargin,
                };
            }

            float v_max = 0.0f;
            for (int t = t0; t < t1; ++t) {
                const uint16_t* v_row = v_cache + static_cast<size_t>(t) * row_stride + kv_off;
                float v_l1 = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    v_l1 += std::fabs(f32_from_f16(v_row[d]));
                }
                if (v_l1 > v_max) v_max = v_l1;
            }
            v_l1_max[page_kv] = (v_max > 0.0f) ? (v_max * kBoundRelMargin + kBoundAbsMargin) : 0.0f;
        }
    }
}

float zonoflash_page_upper_bound_cpu(const float* q_head, const ZonoPairBound* page_pairs, int head_dim,
                                     const ZonoConfig& cfg) {
    const int n_pairs = head_dim >> 1;
    const int rope_pairs = cfg.rope_dim >> 1;
    const float scale = resolve_scale(cfg.scale, head_dim);
    float sum = 0.0f;
    for (int j = 0; j < n_pairs; ++j) {
        const float qx = q_head[2 * j];
        const float qy = q_head[2 * j + 1];
        const float q_norm = std::sqrt(qx * qx + qy * qy);
        const ZonoPairBound& b = page_pairs[j];
        const float u_radial = q_norm * b.rad_0;
        float u_pair = u_radial;
        if (!cfg.strict_phase_invariant || j >= rope_pairs) {
            const float u_disk = (qx * b.cx + qy * b.cy) + q_norm * b.rad_c;
            if (u_disk < u_pair) u_pair = u_disk;
        }
        sum += u_pair;
    }
    return scale * sum;
}

void zonoflash_decode_attn_cpu(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const ZonoPageEnv& env,
                               int seq_len, int n_head, int n_kv, int head_dim, const ZonoConfig& cfg, float* out,
                               ZonoStats* stats) {
    validate_decode_args(seq_len, n_head, n_kv, head_dim, env, cfg);
    const int num_pages = zonoflash_num_pages(seq_len, cfg.page_size);
    const int n_pairs = head_dim >> 1;
    const int group_size = n_head / n_kv;
    const float scale = resolve_scale(cfg.scale, head_dim);
    const float eps_safe = (cfg.eps > 0.0f) ? (cfg.eps * kEpsSafetyFactor) : 0.0f;
    const size_t row_stride = static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim);

    for (int h = 0; h < n_head; ++h) {
        const int kv_h = h / group_size;
        const size_t kv_off = static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);
        const float* q_row = q + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        float* o_row = out + static_cast<size_t>(h) * static_cast<size_t>(head_dim);

        float v_global_l1 = 0.0f;
        if (eps_safe > 0.0f) {
            for (int p = 0; p < num_pages; ++p) {
                const float vp = env.v_l1_max[static_cast<size_t>(p) * static_cast<size_t>(n_kv) +
                                              static_cast<size_t>(kv_h)];
                if (vp > v_global_l1) v_global_l1 = vp;
            }
        }

        float m_run = -FLT_MAX;
        float z_run = 0.0f;
        float skipped_err = 0.0f;
        float acc[kZonoMaxHeadDim] = {};
        uint64_t local_skipped = 0;

        for (int step = 0; step < num_pages; ++step) {
            int p = 0;
            if (step == 0) {
                p = num_pages - 1;
            } else if (step == 1) {
                p = 0;
            } else {
                p = step - 1;
            }

            const int t0 = p * cfg.page_size;
            const int t1 = (t0 + cfg.page_size < seq_len) ? (t0 + cfg.page_size) : seq_len;
            const int plen = t1 - t0;
            const size_t page_kv = static_cast<size_t>(p) * static_cast<size_t>(n_kv) + static_cast<size_t>(kv_h);

            if (step >= 2 && eps_safe > 0.0f && z_run > 0.0f) {
                const ZonoPairBound* page_pairs = env.pair_bounds + page_kv * static_cast<size_t>(n_pairs);
                const float u_page = zonoflash_page_upper_bound_cpu(q_row, page_pairs, head_dim, cfg);
                if (u_page < m_run) {
                    const float w_page = static_cast<float>(plen) * std::exp(u_page - m_run);
                    const float v_factor = env.v_l1_max[page_kv] + v_global_l1;
                    const float err_page = w_page * v_factor;
                    if (v_factor == 0.0f || err_page <= (eps_safe * z_run - skipped_err)) {
                        skipped_err += err_page;
                        local_skipped += 1;
                        continue;
                    }
                }
            }

            for (int t = t0; t < t1; ++t) {
                const uint16_t* k_row = k_cache + static_cast<size_t>(t) * row_stride + kv_off;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q_row[d] * f32_from_f16(k_row[d]);
                }
                const float logit = scale * dot;
                const float m_new = (logit > m_run) ? logit : m_run;
                const float alpha = (m_run == -FLT_MAX) ? 0.0f : std::exp(m_run - m_new);
                const float w = std::exp(logit - m_new);
                z_run = z_run * alpha + w;
                skipped_err *= alpha;
                m_run = m_new;

                const uint16_t* v_row = v_cache + static_cast<size_t>(t) * row_stride + kv_off;
                for (int d = 0; d < head_dim; ++d) {
                    acc[d] = acc[d] * alpha + w * f32_from_f16(v_row[d]);
                }
            }
        }

        const float inv_z = (z_run > 0.0f) ? (1.0f / z_run) : 0.0f;
        for (int d = 0; d < head_dim; ++d) o_row[d] = acc[d] * inv_z;
        if (stats != nullptr) {
            stats->pages_total += static_cast<uint64_t>(num_pages);
            stats->pages_skipped += local_skipped;
        }
    }
}

void zonoflash_exact_attn_cpu(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int seq_len, int n_head,
                              int n_kv, int head_dim, float scale, float* out) {
    validate_envelope_args(seq_len, n_kv, head_dim, 1);
    if (n_head <= 0 || (n_head % n_kv) != 0) {
        basalt::throw_invalid("zonoflash: n_head (%d) must be a positive multiple of n_kv (%d)", n_head, n_kv);
    }
    const float sc = resolve_scale(scale, head_dim);
    const int group_size = n_head / n_kv;
    const size_t row_stride = static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim);

    for (int h = 0; h < n_head; ++h) {
        const int kv_h = h / group_size;
        const size_t kv_off = static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);
        const float* q_row = q + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        float* o_row = out + static_cast<size_t>(h) * static_cast<size_t>(head_dim);

        double m_run = -1e300;
        double z_run = 0.0;
        double acc[kZonoMaxHeadDim] = {};

        for (int t = 0; t < seq_len; ++t) {
            const uint16_t* k_row = k_cache + static_cast<size_t>(t) * row_stride + kv_off;
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(q_row[d]) * static_cast<double>(f32_from_f16(k_row[d]));
            }
            const double logit = static_cast<double>(sc) * dot;
            const double m_new = (logit > m_run) ? logit : m_run;
            const double alpha = (t == 0) ? 0.0 : std::exp(m_run - m_new);
            const double w = std::exp(logit - m_new);
            z_run = z_run * alpha + w;
            m_run = m_new;

            const uint16_t* v_row = v_cache + static_cast<size_t>(t) * row_stride + kv_off;
            for (int d = 0; d < head_dim; ++d) {
                acc[d] = acc[d] * alpha + w * static_cast<double>(f32_from_f16(v_row[d]));
            }
        }

        const double inv_z = (z_run > 0.0) ? (1.0 / z_run) : 0.0;
        for (int d = 0; d < head_dim; ++d) o_row[d] = static_cast<float>(acc[d] * inv_z);
    }
}

}  // namespace basalt::kernels
