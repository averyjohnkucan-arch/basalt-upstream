// src/models/glm5next/kernels/kda_anisowy.cu - Midpoint-Anchored Tensor-Core Chunkwise WY Linear Attention
// (AnisoWY-KDA) for GLM-5.3's KDA prompt scan (dk == dv == 128, sm_80+).
//
// Mathematical mechanism:
//   KDA applies per-channel exponential decay g[t, j] in (0, 1] with cumulative log-decay G[t, j] = sum_{r<=t} log g[r, j] <= 0.
//   Naive chunkwise WY factors exp(G[t, j] - G[s, j]) = exp(G[t, j]) * exp(-G[s, j]), where exp(-G[s, j]) overflows FP32
//   (exp(+500) = inf) under fast decay. AnisoWY-KDA eliminates ALL positive exponents:
//     - Every intra-chunk causal factor exp(G[t, j] - G[s, j]) for s <= t has argument <= 0 -> value in (0, 1].
//     - The C = 32 chunk is split at midpoint anchor m = 15:
//         * Diagonal 16x16 causal triangles (A x A, B x B) evaluate exp(G[t, j] - G[s, j]) directly in FP32.
//         * Cross-half 16x16 off-diagonal blocks (B x A) factor through m = 15:
//             exp(G[t, j] - G[s, j]) = exp(G[t, j] - G[15, j]) * exp(G[15, j] - G[s, j])
//           where BOTH exponents are <= 0, enabling pure TF32 Tensor Core mma.sync GEMMs with zero overflow.
//     - Inter-chunk state projections (K_dec S^T, Q_dec S^T), WY solve application (T_wy R, P U), and state update
//       (S <- S diag(exp(G_end)) + U^T K_end) run on TF32 Tensor Cores (mma.sync.aligned.m16n8k8) with the [32 x 128]
//       state tile resident in registers (32 floats/thread, zero local spills) across all chunks.
#include "models/glm5next/kernels/kda.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace basalt::models::glm5next {
namespace {

constexpr int kDk = 128;
constexpr int kDv = 128;
constexpr int kBv = 32;          // value rows owned per CTA (4 CTAs per head)
constexpr int kThreads = 128;    // 4 warps per CTA

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

constexpr int kChunk = 32;
constexpr int kHalf = 16;
constexpr int kSmemKStride = 132;  // 128 + 4 floats for bank-conflict-free access
constexpr int kSmemCStride = 36;   // 32 + 4 floats for bank-conflict-free access

__device__ __forceinline__ uint32_t f32_to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_tf32_m16n8k8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Shuffle a [8 x 8] sub-tile of register-resident state S (stored in MMA C/D layout: lane(g,t) holds cols 2t, 2t+1)
// into MMA B^T operand layout (lane(g,t) holds cols t, t+4) for X @ S^T.
__device__ __forceinline__ void shfl_state_to_b(float r0, float r1, int lane, int t, uint32_t& b0, uint32_t& b1) {
    const int base = lane & ~3;
    const int src_lo = base | (t >> 1);
    const int src_hi = base | (2 + (t >> 1));
    const float v0_lo = __shfl_sync(0xffffffffu, r0, src_lo);
    const float v1_lo = __shfl_sync(0xffffffffu, r1, src_lo);
    const float v0_hi = __shfl_sync(0xffffffffu, r0, src_hi);
    const float v1_hi = __shfl_sync(0xffffffffu, r1, src_hi);
    b0 = f32_to_tf32((t & 1) ? v1_lo : v0_lo);
    b1 = f32_to_tf32((t & 1) ? v1_hi : v0_hi);
}

// Compute partial [32 x 16] product s_X[0:32, 64*wc:64*wc+64] @ S[16*wr:16*wr+16, 64*wc:64*wc+64]^T in registers.
__device__ __forceinline__ void project_state_partial(const float (&s_X)[kChunk][kSmemKStride],
                                                      const float (&s_reg)[8][4], int wc, int lane, int g, int t,
                                                      float (&acc)[2][2][4]) {
#pragma unroll
    for (int mh = 0; mh < 2; ++mh)
#pragma unroll
        for (int nh = 0; nh < 2; ++nh)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mh][nh][e] = 0.0f;

    const int k_base = 64 * wc;
#pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        const int k0 = k_base + 8 * tile;
        uint32_t b0_0, b1_0, b0_1, b1_1;
        shfl_state_to_b(s_reg[tile][0], s_reg[tile][1], lane, t, b0_0, b1_0);
        shfl_state_to_b(s_reg[tile][2], s_reg[tile][3], lane, t, b0_1, b1_1);
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            const int m_base = 16 * mh;
            const uint32_t a0 = f32_to_tf32(s_X[m_base + g][k0 + t]);
            const uint32_t a1 = f32_to_tf32(s_X[m_base + g + 8][k0 + t]);
            const uint32_t a2 = f32_to_tf32(s_X[m_base + g][k0 + t + 4]);
            const uint32_t a3 = f32_to_tf32(s_X[m_base + g + 8][k0 + t + 4]);
            mma_tf32_m16n8k8(acc[mh][0], a0, a1, a2, a3, b0_0, b1_0);
            mma_tf32_m16n8k8(acc[mh][1], a0, a1, a2, a3, b0_1, b1_1);
        }
    }
}

// Compute [16 x 16] cross-half Gram block s_X[16:32, 0:128] @ s_X[0:16, 0:128]^T into dst[16:32, 0:16].
__device__ __forceinline__ void gram_cross_half(const float (&s_X)[kChunk][kSmemKStride],
                                                float (&dst)[kChunk][kSmemCStride], int warp, int g, int t) {
    if (warp >= 2) return;
    const int col_base = 8 * warp;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int k0 = 0; k0 < kDk; k0 += 8) {
        const uint32_t a0 = f32_to_tf32(s_X[kHalf + g][k0 + t]);
        const uint32_t a1 = f32_to_tf32(s_X[kHalf + g + 8][k0 + t]);
        const uint32_t a2 = f32_to_tf32(s_X[kHalf + g][k0 + t + 4]);
        const uint32_t a3 = f32_to_tf32(s_X[kHalf + g + 8][k0 + t + 4]);
        const uint32_t b0 = f32_to_tf32(s_X[col_base + g][k0 + t]);
        const uint32_t b1 = f32_to_tf32(s_X[col_base + g][k0 + t + 4]);
        mma_tf32_m16n8k8(acc, a0, a1, a2, a3, b0, b1);
    }
    dst[kHalf + g][col_base + 2 * t] = acc[0];
    dst[kHalf + g][col_base + 2 * t + 1] = acc[1];
    dst[kHalf + g + 8][col_base + 2 * t] = acc[2];
    dst[kHalf + g + 8][col_base + 2 * t + 1] = acc[3];
}

// Warp-parallel 32x32 @ 32x32 TF32 GEMM: each warp (wr, wc) computes its [16 x 16] quadrant into acc[2][4].
__device__ __forceinline__ void gemm_32x32_quad(const float (&A)[kChunk][kSmemCStride],
                                                const float (&B)[kChunk][kSmemCStride], int wr, int wc, int g, int t,
                                                float (&acc)[2][4]) {
    const int m_base = 16 * wr;
    const int n_base = 16 * wc;
#pragma unroll
    for (int k0 = 0; k0 < kChunk; k0 += 8) {
        const uint32_t a0 = f32_to_tf32(A[m_base + g][k0 + t]);
        const uint32_t a1 = f32_to_tf32(A[m_base + g + 8][k0 + t]);
        const uint32_t a2 = f32_to_tf32(A[m_base + g][k0 + t + 4]);
        const uint32_t a3 = f32_to_tf32(A[m_base + g + 8][k0 + t + 4]);
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            const int c_base = n_base + 8 * nh;
            const uint32_t b0 = f32_to_tf32(B[k0 + t][c_base + g]);
            const uint32_t b1 = f32_to_tf32(B[k0 + t + 4][c_base + g]);
            mma_tf32_m16n8k8(acc[nh], a0, a1, a2, a3, b0, b1);
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

__global__ void __launch_bounds__(kThreads)
kda_anisowy_kernel(float* __restrict__ state, const float* __restrict__ fronts, float* __restrict__ out, int rows,
                   int n_heads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) float s_G[kChunk][kSmemKStride];
    __shared__ __align__(16) float s_X[kChunk][kSmemKStride];
    __shared__ __align__(16) float s_M[kChunk][kSmemCStride];
    __shared__ __align__(16) float s_P[kChunk][kSmemCStride];
    __shared__ __align__(16) float s_U[kChunk][kSmemCStride];
    __shared__ float s_beta[kChunk];

    const int head = blockIdx.x;
    const int v_base = blockIdx.y * kBv;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wr = warp >> 1;   // 0 or 1: selects 16 value rows within [v_base, v_base + 32)
    const int wc = warp & 1;    // 0 or 1: selects 64 key cols within [0, 128)
    const int g = lane >> 2;    // [0, 7]
    const int t = lane & 3;     // [0, 3]

    const size_t n = (size_t) n_heads * kDk;
    const size_t front_stride = 4 * n + 2 * (size_t) n_heads;
    const size_t nv = (size_t) n_heads * kDv;
    const size_t head_off = (size_t) head * kDk;

    // 0. Load [32 x 128] state tile into registers (32 floats/thread across 4 warps).
    float s_reg[8][4];
    const int v_row0 = v_base + 16 * wr + g;
    const int v_row1 = v_row0 + 8;
    const int k_base = 64 * wc;
#pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        const int j0 = k_base + 8 * tile + 2 * t;
        const float* r0 = state + ((size_t) head * kDv + v_row0) * kDk + j0;
        const float* r1 = state + ((size_t) head * kDv + v_row1) * kDk + j0;
        s_reg[tile][0] = r0[0];
        s_reg[tile][1] = r0[1];
        s_reg[tile][2] = r1[0];
        s_reg[tile][3] = r1[1];
    }

    for (int t0 = 0; t0 < rows; t0 += kChunk) {
        const int len = (rows - t0 < kChunk) ? (rows - t0) : kChunk;

        // 1. Load K into s_X, beta into s_beta, and prefix-sum log(g) into s_G (all <= 0).
        {
            const int j = tid;
            float cum = 0.0f;
            for (int tau = 0; tau < kChunk; ++tau) {
                if (tau < len) {
                    const float* f = fronts + (size_t) (t0 + tau) * front_stride;
                    s_X[tau][j] = f[n + head_off + j];
                    const float g_clamped = fminf(fmaxf(f[3 * n + head_off + j], 1e-38f), 1.0f);
                    cum += logf(g_clamped);
                    s_G[tau][j] = cum;
                } else {
                    s_X[tau][j] = 0.0f;
                    s_G[tau][j] = cum;
                }
            }
            if (tid < kChunk) {
                s_beta[tid] = (tid < len) ? fronts[(size_t) (t0 + tid) * front_stride + 4 * n + head] : 0.0f;
            }
        }
        __syncthreads();

        // 2. Diagonal 16x16 causal triangles of M and P in exact FP32 (exponents G[tau] - G[s] <= 0).
        {
            const int half = wr;       // warp 0,1 -> [0, 16); warp 2,3 -> [16, 32)
            const int r_start = wc;    // interleaved rows for balanced triangle work
            for (int r = r_start; r < kHalf; r += 2) {
                const int tau = half * kHalf + r;
                if (lane > tau) {
                    s_M[tau][lane] = 0.0f;
                    s_P[tau][lane] = 0.0f;
                }
                float qt[4], kt[4], gt[4];
                const float* q_row = (tau < len) ? (fronts + (size_t) (t0 + tau) * front_stride + head_off) : nullptr;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int j = lane + 32 * c;
                    qt[c] = q_row ? q_row[j] : 0.0f;
                    kt[c] = s_X[tau][j];
                    gt[c] = s_G[tau][j];
                }
                for (int sl = 0; sl <= r; ++sl) {
                    const int s = half * kHalf + sl;
                    float acc_m = 0.0f, acc_p = 0.0f;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int j = lane + 32 * c;
                        const float ks = s_X[s][j];
                        const float d = __expf(gt[c] - s_G[s][j]);
                        acc_m = fmaf(kt[c] * d, ks, acc_m);
                        acc_p = fmaf(qt[c] * d, ks, acc_p);
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        acc_m += __shfl_xor_sync(0xffffffffu, acc_m, off);
                        acc_p += __shfl_xor_sync(0xffffffffu, acc_p, off);
                    }
                    if (lane == 0) {
                        s_M[tau][s] = (s < tau) ? acc_m : 0.0f;
                        s_P[tau][s] = acc_p;
                    }
                }
            }
        }
        __syncthreads();

        // 3. Midpoint-anchored (m = 15) TF32 Tensor-Core GEMMs for off-diagonal 16x16 blocks M[16:32,0:16], P[16:32,0:16].
        {
            const int j = tid;
            const float g_mid = s_G[kHalf - 1][j];
            for (int s = 0; s < kHalf; ++s) {
                s_X[s][j] *= __expf(g_mid - s_G[s][j]);
            }
            for (int tau = kHalf; tau < kChunk; ++tau) {
                s_X[tau][j] *= __expf(s_G[tau][j] - g_mid);
            }
        }
        __syncthreads();
        gram_cross_half(s_X, s_M, warp, g, t);
        __syncthreads();

        // Overwrite upper half s_X[16:32] with midpoint-decayed Q^(B); s_X[0:16] still holds K_hat^(A).
        {
            const int j = tid;
            const float g_mid = s_G[kHalf - 1][j];
            for (int tau = kHalf; tau < kChunk; ++tau) {
                const float qv = (tau < len) ? fronts[(size_t) (t0 + tau) * front_stride + head_off + j] : 0.0f;
                s_X[tau][j] = qv * __expf(s_G[tau][j] - g_mid);
            }
        }
        __syncthreads();
        gram_cross_half(s_X, s_P, warp, g, t);
        __syncthreads();

        // 4. Form L = diag(beta) M and invert (I + L) -> T_wy = (I + L)^-1 diag(beta) in s_M.
        for (int idx = tid; idx < kChunk * kChunk; idx += kThreads) {
            const int r = idx >> 5, c = idx & 31;
            s_M[r][c] *= s_beta[r];
        }
        __syncthreads();
        if (warp == 0) {
            const int c = lane;
            for (int r = 0; r < c; ++r) s_U[r][c] = 0.0f;
            s_U[c][c] = 1.0f;
            for (int r = c + 1; r < kChunk; ++r) {
                float sum = 0.0f;
                for (int k = c; k < r; ++k) sum = fmaf(s_M[r][k], s_U[k][c], sum);
                s_U[r][c] = -sum;
            }
        }
        __syncthreads();
        for (int idx = tid; idx < kChunk * kChunk; idx += kThreads) {
            const int r = idx >> 5, c = idx & 31;
            s_M[r][c] = s_U[r][c] * s_beta[c];
        }
        __syncthreads();

        // 5. Compute V_state = K_dec S^T via TF32 MMA and R = V - V_state into s_U[32][32].
        {
            const int j = tid;
            for (int tau = 0; tau < kChunk; ++tau) {
                const float kv = (tau < len) ? fronts[(size_t) (t0 + tau) * front_stride + n + head_off + j] : 0.0f;
                s_X[tau][j] = kv * __expf(s_G[tau][j]);
            }
        }
        __syncthreads();
        {
            float v_acc[2][2][4];
            project_state_partial(s_X, s_reg, wc, lane, g, t, v_acc);
            if (wc == 0) {
#pragma unroll
                for (int mh = 0; mh < 2; ++mh)
#pragma unroll
                    for (int nh = 0; nh < 2; ++nh) {
                        const int r0 = 16 * mh + g;
                        const int c0 = 16 * wr + 8 * nh + 2 * t;
                        s_U[r0][c0] = v_acc[mh][nh][0];
                        s_U[r0][c0 + 1] = v_acc[mh][nh][1];
                        s_U[r0 + 8][c0] = v_acc[mh][nh][2];
                        s_U[r0 + 8][c0 + 1] = v_acc[mh][nh][3];
                    }
            }
            __syncthreads();
            if (wc == 1) {
#pragma unroll
                for (int mh = 0; mh < 2; ++mh)
#pragma unroll
                    for (int nh = 0; nh < 2; ++nh) {
                        const int r0 = 16 * mh + g;
                        const int r1 = r0 + 8;
                        const int c0 = 16 * wr + 8 * nh + 2 * t;
                        const float* v0 = (r0 < len) ? (fronts + (size_t) (t0 + r0) * front_stride + 2 * n + head_off)
                                                     : nullptr;
                        const float* v1 = (r1 < len) ? (fronts + (size_t) (t0 + r1) * front_stride + 2 * n + head_off)
                                                     : nullptr;
                        s_U[r0][c0] = (v0 ? v0[v_base + c0] : 0.0f) - (s_U[r0][c0] + v_acc[mh][nh][0]);
                        s_U[r0][c0 + 1] = (v0 ? v0[v_base + c0 + 1] : 0.0f) - (s_U[r0][c0 + 1] + v_acc[mh][nh][1]);
                        s_U[r1][c0] = (v1 ? v1[v_base + c0] : 0.0f) - (s_U[r1][c0] + v_acc[mh][nh][2]);
                        s_U[r1][c0 + 1] = (v1 ? v1[v_base + c0 + 1] : 0.0f) - (s_U[r1][c0 + 1] + v_acc[mh][nh][3]);
                    }
            }
        }
        __syncthreads();

        // 6. Compute U = T_wy R (s_M @ s_U) via TF32 MMA and write U into s_U.
        {
            float u_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            gemm_32x32_quad(s_M, s_U, wr, wc, g, t, u_acc);
            __syncthreads();
            const int m_base = 16 * wr, n_base = 16 * wc;
#pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                const int c0 = n_base + 8 * nh + 2 * t;
                s_U[m_base + g][c0] = u_acc[nh][0];
                s_U[m_base + g][c0 + 1] = u_acc[nh][1];
                s_U[m_base + g + 8][c0] = u_acc[nh][2];
                s_U[m_base + g + 8][c0 + 1] = u_acc[nh][3];
            }
        }
        __syncthreads();

        // 7. Compute O = Q_dec S^T + P U via TF32 MMA and store directly to global `out` (reusing s_M for O_state).
        {
            const int j = tid;
            for (int tau = 0; tau < kChunk; ++tau) {
                const float qv = (tau < len) ? fronts[(size_t) (t0 + tau) * front_stride + head_off + j] : 0.0f;
                s_X[tau][j] = qv * __expf(s_G[tau][j]);
            }
        }
        __syncthreads();
        {
            float o_part[2][2][4];
            project_state_partial(s_X, s_reg, wc, lane, g, t, o_part);
            if (wc == 0) {
#pragma unroll
                for (int mh = 0; mh < 2; ++mh)
#pragma unroll
                    for (int nh = 0; nh < 2; ++nh) {
                        const int r0 = 16 * mh + g;
                        const int c0 = 16 * wr + 8 * nh + 2 * t;
                        s_M[r0][c0] = o_part[mh][nh][0];
                        s_M[r0][c0 + 1] = o_part[mh][nh][1];
                        s_M[r0 + 8][c0] = o_part[mh][nh][2];
                        s_M[r0 + 8][c0 + 1] = o_part[mh][nh][3];
                    }
            }
            __syncthreads();
            if (wc == 1) {
#pragma unroll
                for (int mh = 0; mh < 2; ++mh)
#pragma unroll
                    for (int nh = 0; nh < 2; ++nh) {
                        const int r0 = 16 * mh + g;
                        const int c0 = 16 * wr + 8 * nh + 2 * t;
                        s_M[r0][c0] += o_part[mh][nh][0];
                        s_M[r0][c0 + 1] += o_part[mh][nh][1];
                        s_M[r0 + 8][c0] += o_part[mh][nh][2];
                        s_M[r0 + 8][c0 + 1] += o_part[mh][nh][3];
                    }
            }
        }
        __syncthreads();
        {
            const int m_base = 16 * wr, n_base = 16 * wc;
            float o_acc[2][4];
#pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                const int c0 = n_base + 8 * nh + 2 * t;
                o_acc[nh][0] = s_M[m_base + g][c0];
                o_acc[nh][1] = s_M[m_base + g][c0 + 1];
                o_acc[nh][2] = s_M[m_base + g + 8][c0];
                o_acc[nh][3] = s_M[m_base + g + 8][c0 + 1];
            }
            gemm_32x32_quad(s_P, s_U, wr, wc, g, t, o_acc);
            const int r0 = m_base + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                const int vc0 = v_base + n_base + 8 * nh + 2 * t;
                if (r0 < len) {
                    float* dst0 = out + (size_t) (t0 + r0) * nv + (size_t) head * kDv + vc0;
                    dst0[0] = o_acc[nh][0];
                    dst0[1] = o_acc[nh][1];
                }
                if (r1 < len) {
                    float* dst1 = out + (size_t) (t0 + r1) * nv + (size_t) head * kDv + vc0;
                    dst1[0] = o_acc[nh][2];
                    dst1[1] = o_acc[nh][3];
                }
            }
        }

        // 8. Update state in registers: S <- S diag(exp(G_end)) + U^T K_end via TF32 MMA.
        {
            const int j = tid;
            const float g_end = s_G[kChunk - 1][j];
            for (int tau = 0; tau < kChunk; ++tau) {
                const float kv = (tau < len) ? fronts[(size_t) (t0 + tau) * front_stride + n + head_off + j] : 0.0f;
                s_X[tau][j] = kv * __expf(g_end - s_G[tau][j]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int tile = 0; tile < 8; ++tile) {
            const int j0 = k_base + 8 * tile + 2 * t;
            const float d0 = __expf(s_G[kChunk - 1][j0]);
            const float d1 = __expf(s_G[kChunk - 1][j0 + 1]);
            s_reg[tile][0] *= d0;
            s_reg[tile][1] *= d1;
            s_reg[tile][2] *= d0;
            s_reg[tile][3] *= d1;
        }
        {
            const int v_off = 16 * wr;
#pragma unroll
            for (int k0 = 0; k0 < kChunk; k0 += 8) {
                const uint32_t a0 = f32_to_tf32(s_U[k0 + t][v_off + g]);
                const uint32_t a1 = f32_to_tf32(s_U[k0 + t][v_off + g + 8]);
                const uint32_t a2 = f32_to_tf32(s_U[k0 + t + 4][v_off + g]);
                const uint32_t a3 = f32_to_tf32(s_U[k0 + t + 4][v_off + g + 8]);
#pragma unroll
                for (int tile = 0; tile < 8; ++tile) {
                    const int j_tile = k_base + 8 * tile;
                    const uint32_t b0 = f32_to_tf32(s_X[k0 + t][j_tile + g]);
                    const uint32_t b1 = f32_to_tf32(s_X[k0 + t + 4][j_tile + g]);
                    mma_tf32_m16n8k8(s_reg[tile], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // 9. Store updated [32 x 128] state tile back to global memory.
#pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        const int j0 = k_base + 8 * tile + 2 * t;
        float* r0 = state + ((size_t) head * kDv + v_row0) * kDk + j0;
        float* r1 = state + ((size_t) head * kDv + v_row1) * kDk + j0;
        r0[0] = s_reg[tile][0];
        r0[1] = s_reg[tile][1];
        r1[0] = s_reg[tile][2];
        r1[1] = s_reg[tile][3];
    }
#else
    (void) state;
    (void) fronts;
    (void) out;
    (void) rows;
    (void) n_heads;
#endif
}

bool device_supports_tf32_mma() {
    static std::atomic<int8_t> cached[32]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
    if (dev < 32) {
        const int8_t v = cached[dev].load(std::memory_order_relaxed);
        if (v != 0) return v > 0;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    const bool ok = major >= 8;
    if (dev < 32) cached[dev].store(ok ? int8_t{1} : int8_t{-1}, std::memory_order_relaxed);
    return ok;
}

}  // namespace

bool kda_scan_anisowy(float* state, const float* fronts, float* out, int rows, int n_heads, int dk, int dv,
                      cudaStream_t stream) {
    if (rows <= 0 || n_heads <= 0 || dk != kDk || dv != kDv) return false;
    if (!device_supports_tf32_mma()) return false;
    const dim3 grid((unsigned) n_heads, (unsigned) (kDv / kBv));
    kda_anisowy_kernel<<<grid, kThreads, 0, stream>>>(state, fronts, out, rows, n_heads);
    return true;
}

}  // namespace basalt::models::glm5next
