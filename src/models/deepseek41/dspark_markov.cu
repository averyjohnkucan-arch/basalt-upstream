// src/models/deepseek41/dspark_markov.cu - fused Markov gather, confidence, Q8_0 bias and argmax kernels for the
// DSpark drafter (see dspark_kernels.hpp).
#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"
#include "models/deepseek41/dspark_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kMarkovRank = 256;
constexpr int kQ8Blocks = kMarkovRank / 32;
constexpr int kQ8BlockBytes = 34;
constexpr int kQ8RowBytes = kQ8Blocks * kQ8BlockBytes;   // 272 bytes/row
constexpr int kTileRows = 32;
constexpr int kTileBytes = kTileRows * kQ8RowBytes;      // 8704 bytes/tile
constexpr int kTileU4 = kTileBytes / 16;                 // 544 uint4s/tile
constexpr int kMaxMarkovBlocks = 512;

static_assert(kQ8RowBytes == kMarkovQ8RowBytes);
static_assert(kTileBytes % 16 == 0);

struct FusedMarkovWs {
    float val[kDsparkMaxBatchSlots][kMaxMarkovBlocks];
    int32_t idx[kDsparkMaxBatchSlots][kMaxMarkovBlocks];
    alignas(16) uint16_t w1_row[kDsparkMaxBatchSlots][kMarkovRank];
    unsigned done;
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* scratch) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += scratch[i];
    return t;
}

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__device__ __forceinline__ bool argmax_better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ void stage_w1_row_warp(const uint16_t* __restrict__ w1, int32_t tok, int lane,
                                                  uint16_t* __restrict__ dst) {
    reinterpret_cast<uint4*>(dst)[lane] =
        *reinterpret_cast<const uint4*>(w1 + (size_t) tok * kMarkovRank + lane * 8);
}

__device__ __forceinline__ void load_q8_tile(const uint8_t* __restrict__ w2, int i0, int nr, int tid,
                                             uint8_t* __restrict__ sw) {
    const uint8_t* src_b = w2 + (size_t) i0 * kQ8RowBytes;
    if (nr == kTileRows) {
        const uint4* src = reinterpret_cast<const uint4*>(src_b);
        uint4* dst = reinterpret_cast<uint4*>(sw);
#pragma unroll
        for (int k = tid; k < kTileU4; k += 256) dst[k] = __ldcs(src + k);
    } else {
        const int nbytes = nr * kQ8RowBytes;
        for (int k = tid; k < nbytes; k += 256) sw[k] = src_b[k];
    }
}

__device__ __forceinline__ void load_q8_qs_packed(const uint8_t* __restrict__ qs_bytes, uint32_t (&qp)[8]) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(qs_bytes);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qp[i] = (uint32_t) p16[2 * i] | ((uint32_t) p16[2 * i + 1] << 16);
    }
}

__device__ __forceinline__ float q8_block_dot_packed(float d_val, bool valid, const uint32_t (&qp)[8],
                                                     const float* __restrict__ mx, int base) {
    float s_val = 0.0f;
    if (valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t w = qp[i];
            s_val = fmaf((float) (int8_t) (w & 0xffu), mx[4 * i + 0], s_val);
            s_val = fmaf((float) (int8_t) ((w >> 8) & 0xffu), mx[4 * i + 1], s_val);
            s_val = fmaf((float) (int8_t) ((w >> 16) & 0xffu), mx[4 * i + 2], s_val);
            s_val = fmaf((float) (int8_t) (w >> 24), mx[4 * i + 3], s_val);
        }
    }
    float mb = 0.0f;
#pragma unroll
    for (int bb = 0; bb < kQ8Blocks; ++bb) {
        const float db = __shfl_sync(0xffffffffu, d_val, base | bb);
        const float sb = __shfl_sync(0xffffffffu, s_val, base | bb);
        mb = fmaf(db, sb, mb);
    }
    return mb;
}

__device__ __forceinline__ void finalize_batch_argmax(const float (&sv)[kDsparkMaxBatchSlots][8],
                                                      const int32_t (&si)[kDsparkMaxBatchSlots][8], int n_slots,
                                                      int warp, int lane, const uint16_t* __restrict__ w1_next,
                                                      int32_t* __restrict__ dtok_batch, int tok_stride, int step_i,
                                                      FusedMarkovWs* __restrict__ ws, bool& last) {
    if (warp < n_slots) {
        const int s = warp;
        float bvs = lane < 8 ? sv[s][lane] : -INFINITY;
        int bis = lane < 8 ? si[s][lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bvs, o);
            const int oi = __shfl_down_sync(0xffffffffu, bis, o);
            if (argmax_better(ov, oi, bvs, bis)) bvs = ov, bis = oi;
        }
        if (lane == 0) {
            ws->val[s][blockIdx.x] = bvs;
            ws->idx[s][blockIdx.x] = bis;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicInc(&ws->done, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last || warp >= n_slots) return;
    __threadfence();
    const int s = warp;
    float bvs = -INFINITY;
    int bis = 0x7fffffff;
    for (int b = lane; b < (int) gridDim.x; b += 32) {
        const float v_b = *(volatile float*) &ws->val[s][b];
        const int i_b = *(volatile int32_t*) &ws->idx[s][b];
        if (argmax_better(v_b, i_b, bvs, bis)) bvs = v_b, bis = i_b;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bvs, o);
        const int oi = __shfl_down_sync(0xffffffffu, bis, o);
        if (argmax_better(ov, oi, bvs, bis)) bvs = ov, bis = oi;
    }
    const int32_t pick = __shfl_sync(0xffffffffu, bis == 0x7fffffff ? 0 : bis, 0);
    if (lane == 0) dtok_batch[(size_t) s * tok_stride + step_i + 1] = pick;
    if (w1_next) stage_w1_row_warp(w1_next, pick, lane, ws->w1_row[s]);
}

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("%s: %s", what, cudaGetErrorString(e));
}

// Precomputes per-lane partial sums of conf_w[0..n_hidden) . hcout[s, i] so the fused Markov kernel completes
// confidence with the exact same floating-point accumulation order as k_conf / k_conf_batch.
__global__ void __launch_bounds__(256) k_conf_h(const float* __restrict__ w, const float* __restrict__ hcout,
                                                int h_rows_per_slot, int n_hidden, int conf_stride,
                                                float* __restrict__ conf_hp) {
    kernels::pdl_wait();
    const int i = (int) blockIdx.x, s = (int) blockIdx.y;
    const float* h = hcout + ((size_t) s * h_rows_per_slot + i) * n_hidden;
    float acc = 0.f;
    for (int j = (int) threadIdx.x; j < n_hidden; j += 256) acc += w[j] * h[j];
    kernels::pdl_launch_dependents();
    conf_hp[((size_t) s * conf_stride + i) * kMarkovRank + threadIdx.x] = acc;
}

__global__ void __launch_bounds__(32) k_markov_stage_w1(const uint16_t* __restrict__ w1,
                                                        const int32_t* __restrict__ dtok, int tok_stride, int step_i,
                                                        FusedMarkovWs* __restrict__ ws) {
    kernels::pdl_wait();
    const int s = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const int32_t tok = dtok[(size_t) s * tok_stride + step_i];
    kernels::pdl_launch_dependents();
    stage_w1_row_warp(w1, tok, lane, ws->w1_row[s]);
}

__global__ void __launch_bounds__(256) k_markov_step_greedy(const uint16_t* __restrict__ w1_next,
                                                            const uint8_t* __restrict__ w2,
                                                            const float* __restrict__ logits,
                                                            const float* __restrict__ conf_w_tail,
                                                            const float* __restrict__ conf_hp_row, int n_vocab,
                                                            int32_t* __restrict__ tok_out, float* __restrict__ conf_out,
                                                            FusedMarkovWs* __restrict__ ws) {
    kernels::pdl_wait();
    __shared__ float sm_me[kMarkovRank];
    __shared__ alignas(16) uint8_t sw[kTileBytes];
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ float red[8];
    __shared__ bool last;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int r = tid >> 3, sub = tid & 7, base = lane & ~7;

    sm_me[tid] = bf16f(ws->w1_row[0][tid]);
    __syncthreads();

    if (blockIdx.x == 0 && conf_out) {
        float cs = conf_hp_row[tid] + conf_w_tail[tid] * sm_me[tid];
        cs = block_sum(cs, red);
        if (tid == 0) *conf_out = 1.f / (1.f + expf(-cs));
    }

    float bv = -INFINITY;
    int bi = 0x7fffffff;
    const int tile_stride = (int) gridDim.x * kTileRows;
    for (int i0 = (int) blockIdx.x * kTileRows; i0 < n_vocab; i0 += tile_stride) {
        const int nr = min(kTileRows, n_vocab - i0);
        load_q8_tile(w2, i0, nr, tid, sw);
        __syncthreads();
        const bool valid = r < nr;
        float d_val = 0.0f;
        uint32_t qp[8];
        if (valid) {
            const uint8_t* blk = sw + r * kQ8RowBytes + sub * kQ8BlockBytes;
            d_val = __half2float(*reinterpret_cast<const __half*>(blk));
            load_q8_qs_packed(blk + 2, qp);
        }
        const float mb = q8_block_dot_packed(d_val, valid, qp, sm_me + sub * 32, base);
        if (valid && sub == 0) {
            const int v = i0 + r;
            const float val = __ldg(logits + v) + mb;
            if (argmax_better(val, v, bv, bi)) bv = val, bi = v;
        }
        __syncthreads();
    }

    kernels::pdl_launch_dependents();
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        bv = lane < 8 ? sv[lane] : -INFINITY;
        bi = lane < 8 ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (lane == 0) {
            ws->val[0][blockIdx.x] = bv;
            ws->idx[0][blockIdx.x] = bi;
            __threadfence();
            last = atomicInc(&ws->done, gridDim.x - 1) == gridDim.x - 1;
        }
    }
    __syncthreads();
    if (!last || warp != 0) return;
    __threadfence();
    bv = -INFINITY;
    bi = 0x7fffffff;
    for (int b = lane; b < (int) gridDim.x; b += 32) {
        const float v_b = *(volatile float*) &ws->val[0][b];
        const int i_b = *(volatile int32_t*) &ws->idx[0][b];
        if (argmax_better(v_b, i_b, bv, bi)) bv = v_b, bi = i_b;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    const int32_t pick = __shfl_sync(0xffffffffu, bi == 0x7fffffff ? 0 : bi, 0);
    if (lane == 0) *tok_out = pick;
    if (w1_next) stage_w1_row_warp(w1_next, pick, lane, ws->w1_row[0]);
}

// Register-accumulated batched fused Q8_0 Markov + conf + argmax for small slot counts (NSLOTS in 2..4).
template <int NSLOTS>
__global__ void __launch_bounds__(256) k_markov_step_greedy_batch_reg(
    const uint16_t* __restrict__ w1_next, const uint8_t* __restrict__ w2, const float* __restrict__ logits,
    const float* __restrict__ conf_w_tail, const float* __restrict__ conf_hp, int32_t* __restrict__ dtok_batch,
    int tok_stride, int step_i, int n_vocab, int slot_logit_rows, int conf_stride, float* __restrict__ dconf_batch,
    FusedMarkovWs* __restrict__ ws) {
    kernels::pdl_wait();
    __shared__ float sp[NSLOTS][kMarkovRank];
    __shared__ alignas(16) uint8_t sw[kTileBytes];
    __shared__ float sv[kDsparkMaxBatchSlots][8];
    __shared__ int32_t si[kDsparkMaxBatchSlots][8];
    __shared__ float red[8];
    __shared__ bool last;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int r = tid >> 3, sub = tid & 7, base = lane & ~7;
#pragma unroll
    for (int s = 0; s < NSLOTS; ++s) sp[s][tid] = bf16f(ws->w1_row[s][tid]);
    __syncthreads();

    if ((int) blockIdx.x < NSLOTS && dconf_batch) {
        const int s = (int) blockIdx.x;
        const float* chp = conf_hp + ((size_t) s * conf_stride + step_i) * kMarkovRank;
        float cs = chp[tid] + conf_w_tail[tid] * sp[s][tid];
        cs = block_sum(cs, red);
        if (tid == 0) dconf_batch[(size_t) s * conf_stride + step_i] = 1.f / (1.f + expf(-cs));
    }

    float bv[NSLOTS];
    int bi[NSLOTS];
#pragma unroll
    for (int s = 0; s < NSLOTS; ++s) {
        bv[s] = -INFINITY;
        bi[s] = 0x7fffffff;
    }

    const size_t log_stride = (size_t) slot_logit_rows * n_vocab;
    const int tile_stride = (int) gridDim.x * kTileRows;
    for (int i0 = (int) blockIdx.x * kTileRows; i0 < n_vocab; i0 += tile_stride) {
        const int nr = min(kTileRows, n_vocab - i0);
        load_q8_tile(w2, i0, nr, tid, sw);
        __syncthreads();
        const bool valid = r < nr;
        float d_val = 0.0f;
        uint32_t qp[8];
        if (valid) {
            const uint8_t* blk = sw + r * kQ8RowBytes + sub * kQ8BlockBytes;
            d_val = __half2float(*reinterpret_cast<const __half*>(blk));
            load_q8_qs_packed(blk + 2, qp);
        }
        const int v = i0 + r;
        const float* log_p = logits + ((size_t) step_i * n_vocab + v);
#pragma unroll
        for (int s = 0; s < NSLOTS; ++s) {
            const float mb = q8_block_dot_packed(d_val, valid, qp, sp[s] + sub * 32, base);
            if (valid && sub == 0) {
                const float val = __ldg(log_p) + mb;
                if (argmax_better(val, v, bv[s], bi[s])) bv[s] = val, bi[s] = v;
            }
            log_p += log_stride;
        }
        __syncthreads();
    }

    kernels::pdl_launch_dependents();
#pragma unroll
    for (int s = 0; s < NSLOTS; ++s) {
        float bvs = bv[s];
        int bis = bi[s];
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bvs, o);
            const int oi = __shfl_down_sync(0xffffffffu, bis, o);
            if (argmax_better(ov, oi, bvs, bis)) bvs = ov, bis = oi;
        }
        if (lane == 0) {
            sv[s][warp] = bvs;
            si[s][warp] = bis;
        }
    }
    __syncthreads();
    finalize_batch_argmax(sv, si, NSLOTS, warp, lane, w1_next, dtok_batch, tok_stride, step_i, ws, last);
}

// Lane-owned batched fused Q8_0 Markov + conf + argmax for n_slots in 5..8 (also handles 1..8): sub-lane s of each
// 8-lane row group owns (my_bv, my_bi) for slot s, keeping register usage minimal and avoiding spills.
__global__ void __launch_bounds__(256) k_markov_step_greedy_batch_lane(
    const uint16_t* __restrict__ w1_next, const uint8_t* __restrict__ w2, const float* __restrict__ logits,
    const float* __restrict__ conf_w_tail, const float* __restrict__ conf_hp, int32_t* __restrict__ dtok_batch,
    int tok_stride, int step_i, int n_vocab, int n_slots, int slot_logit_rows, int conf_stride,
    float* __restrict__ dconf_batch, FusedMarkovWs* __restrict__ ws) {
    kernels::pdl_wait();
    __shared__ float sp[kDsparkMaxBatchSlots][kMarkovRank];
    __shared__ alignas(16) uint8_t sw[kTileBytes];
    __shared__ float sv[kDsparkMaxBatchSlots][8];
    __shared__ int32_t si[kDsparkMaxBatchSlots][8];
    __shared__ float red[8];
    __shared__ bool last;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int r = tid >> 3, sub = tid & 7, base = lane & ~7;
    for (int s = 0; s < n_slots; ++s) sp[s][tid] = bf16f(ws->w1_row[s][tid]);
    __syncthreads();

    if ((int) blockIdx.x < n_slots && dconf_batch) {
        const int s = (int) blockIdx.x;
        const float* chp = conf_hp + ((size_t) s * conf_stride + step_i) * kMarkovRank;
        float cs = chp[tid] + conf_w_tail[tid] * sp[s][tid];
        cs = block_sum(cs, red);
        if (tid == 0) dconf_batch[(size_t) s * conf_stride + step_i] = 1.f / (1.f + expf(-cs));
    }

    float my_bv = -INFINITY;
    int my_bi = 0x7fffffff;
    const float* my_log_base =
        sub < n_slots ? (logits + ((size_t) sub * slot_logit_rows + step_i) * n_vocab) : nullptr;

    const int tile_stride = (int) gridDim.x * kTileRows;
    for (int i0 = (int) blockIdx.x * kTileRows; i0 < n_vocab; i0 += tile_stride) {
        const int nr = min(kTileRows, n_vocab - i0);
        load_q8_tile(w2, i0, nr, tid, sw);
        __syncthreads();
        const bool valid = r < nr;
        float d_val = 0.0f;
        uint32_t qp[8];
        if (valid) {
            const uint8_t* blk = sw + r * kQ8RowBytes + sub * kQ8BlockBytes;
            d_val = __half2float(*reinterpret_cast<const __half*>(blk));
            load_q8_qs_packed(blk + 2, qp);
        }
        for (int s = 0; s < n_slots; ++s) {
            const float mb = q8_block_dot_packed(d_val, valid, qp, sp[s] + sub * 32, base);
            if (valid && sub == s) {
                const int v = i0 + r;
                const float val = __ldg(my_log_base + v) + mb;
                if (argmax_better(val, v, my_bv, my_bi)) my_bv = val, my_bi = v;
            }
        }
        __syncthreads();
    }

    kernels::pdl_launch_dependents();
    // Reduce across the 4 row groups within each warp (stride 16 then 8) so lane s holds slot s's warp winner.
#pragma unroll
    for (int o = 16; o >= 8; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, my_bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, my_bi, o);
        if (argmax_better(ov, oi, my_bv, my_bi)) my_bv = ov, my_bi = oi;
    }
    if (lane < n_slots) {
        sv[lane][warp] = my_bv;
        si[lane][warp] = my_bi;
    }
    __syncthreads();
    finalize_batch_argmax(sv, si, n_slots, warp, lane, w1_next, dtok_batch, tok_stride, step_i, ws, last);
}

// Fused confidence + Q8_0 Markov bias writing `col` for stochastic sampling (solo), reading staged `w1` from `ws`.
__global__ void __launch_bounds__(256) k_markov_bias_conf(const uint8_t* __restrict__ w2,
                                                          const float* __restrict__ logits,
                                                          const float* __restrict__ conf_w_tail,
                                                          const float* __restrict__ conf_hp_row, int n_vocab,
                                                          float* __restrict__ col, float* __restrict__ conf_out,
                                                          const FusedMarkovWs* __restrict__ ws) {
    kernels::pdl_wait();
    __shared__ float sm_me[kMarkovRank];
    __shared__ alignas(16) uint8_t sw[kTileBytes];
    __shared__ float red[8];

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int r = tid >> 3, sub = tid & 7, base = lane & ~7;

    sm_me[tid] = bf16f(ws->w1_row[0][tid]);
    __syncthreads();

    if (blockIdx.x == 0 && conf_out) {
        float cs = conf_hp_row[tid] + conf_w_tail[tid] * sm_me[tid];
        cs = block_sum(cs, red);
        if (tid == 0) *conf_out = 1.f / (1.f + expf(-cs));
    }

    const int tile_stride = (int) gridDim.x * kTileRows;
    for (int i0 = (int) blockIdx.x * kTileRows; i0 < n_vocab; i0 += tile_stride) {
        const int nr = min(kTileRows, n_vocab - i0);
        load_q8_tile(w2, i0, nr, tid, sw);
        __syncthreads();
        const bool valid = r < nr;
        float d_val = 0.0f;
        uint32_t qp[8];
        if (valid) {
            const uint8_t* blk = sw + r * kQ8RowBytes + sub * kQ8BlockBytes;
            d_val = __half2float(*reinterpret_cast<const __half*>(blk));
            load_q8_qs_packed(blk + 2, qp);
        }
        const float mb = q8_block_dot_packed(d_val, valid, qp, sm_me + sub * 32, base);
        if (valid && sub == 0) {
            const int v = i0 + r;
            col[v] = __ldg(logits + v) + mb;
        }
        __syncthreads();
    }
    kernels::pdl_launch_dependents();
}

// Fused confidence + Q8_0 Markov bias writing `col_batch` for stochastic sampling (batched), reading staged `w1` from `ws`.
__global__ void __launch_bounds__(256) k_markov_bias_conf_batch(
    const uint8_t* __restrict__ w2, const float* __restrict__ logits, const float* __restrict__ conf_w_tail,
    const float* __restrict__ conf_hp, int step_i, int n_vocab, int n_slots, int slot_logit_rows, int conf_stride,
    float* __restrict__ col_batch, float* __restrict__ dconf_batch, const FusedMarkovWs* __restrict__ ws) {
    kernels::pdl_wait();
    __shared__ float sp[kDsparkMaxBatchSlots][kMarkovRank];
    __shared__ alignas(16) uint8_t sw[kTileBytes];
    __shared__ float red[8];

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int r = tid >> 3, sub = tid & 7, base = lane & ~7;

    for (int s = 0; s < n_slots; ++s) sp[s][tid] = bf16f(ws->w1_row[s][tid]);
    __syncthreads();

    if ((int) blockIdx.x < n_slots && dconf_batch) {
        const int s = (int) blockIdx.x;
        const float* chp = conf_hp + ((size_t) s * conf_stride + step_i) * kMarkovRank;
        float cs = chp[tid] + conf_w_tail[tid] * sp[s][tid];
        cs = block_sum(cs, red);
        if (tid == 0) dconf_batch[(size_t) s * conf_stride + step_i] = 1.f / (1.f + expf(-cs));
    }

    const size_t log_stride = (size_t) slot_logit_rows * n_vocab;
    const int tile_stride = (int) gridDim.x * kTileRows;
    for (int i0 = (int) blockIdx.x * kTileRows; i0 < n_vocab; i0 += tile_stride) {
        const int nr = min(kTileRows, n_vocab - i0);
        load_q8_tile(w2, i0, nr, tid, sw);
        __syncthreads();
        const bool valid = r < nr;
        float d_val = 0.0f;
        uint32_t qp[8];
        if (valid) {
            const uint8_t* blk = sw + r * kQ8RowBytes + sub * kQ8BlockBytes;
            d_val = __half2float(*reinterpret_cast<const __half*>(blk));
            load_q8_qs_packed(blk + 2, qp);
        }
        const int v = i0 + r;
        const float* log_p = logits + ((size_t) step_i * n_vocab + v);
        float* col_p = col_batch + v;
        for (int s = 0; s < n_slots; ++s) {
            const float mb = q8_block_dot_packed(d_val, valid, qp, sp[s] + sub * 32, base);
            if (valid && sub == 0) *col_p = __ldg(log_p) + mb;
            log_p += log_stride;
            col_p += (size_t) n_vocab;
        }
        __syncthreads();
    }
    kernels::pdl_launch_dependents();
}

}  // namespace

size_t dspark_markov_workspace_bytes() { return sizeof(FusedMarkovWs); }

void dspark_conf_h(const float* w, const float* hcout, int h_rows_per_slot, int n_steps, int n_hidden, int n_slots,
                   int conf_stride, float* conf_hp, void* stream) {
    if (n_steps <= 0 || n_slots <= 0) return;
    kernels::launch_pdl(k_conf_h, dim3((unsigned) n_steps, (unsigned) n_slots), dim3(256), 0, (cudaStream_t) stream, w,
                        hcout, h_rows_per_slot, n_hidden, conf_stride, conf_hp);
    check_cuda("dspark_conf_h");
}

void dspark_markov_stage_w1(const uint16_t* w1, const int32_t* dtok, int tok_stride, int step_i, int n_slots,
                            void* workspace, void* stream) {
    if (n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        basalt::throw_invalid("dspark_markov_stage_w1: n_slots");
    kernels::launch_pdl(k_markov_stage_w1, dim3((unsigned) n_slots), dim3(32), 0, (cudaStream_t) stream, w1, dtok,
                        tok_stride, step_i, static_cast<FusedMarkovWs*>(workspace));
    check_cuda("dspark_markov_stage_w1");
}

void dspark_markov_step_greedy(const uint16_t* w1_next, const uint8_t* w2, const float* logits,
                               const float* conf_w_tail, const float* conf_hp_row, int n_vocab, int32_t* tok_out,
                               float* conf_out, void* workspace, void* stream) {
    if (n_vocab <= 0) basalt::throw_invalid("dspark_markov_step_greedy: empty vocab");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(1, (n_vocab + kTileRows - 1) / kTileRows));
    kernels::launch_pdl(k_markov_step_greedy, dim3((unsigned) blocks), dim3(256), 0, (cudaStream_t) stream, w1_next, w2,
                        logits, conf_w_tail, conf_hp_row, n_vocab, tok_out, conf_out,
                        static_cast<FusedMarkovWs*>(workspace));
    check_cuda("dspark_markov_step_greedy");
}

void dspark_markov_step_greedy_batch(const uint16_t* w1_next, const uint8_t* w2, const float* logits,
                                     const float* conf_w_tail, const float* conf_hp, int32_t* dtok_batch,
                                     int tok_stride, int step_i, int n_vocab, int n_slots, int slot_logit_rows,
                                     int conf_stride, float* dconf_batch, void* workspace, void* stream) {
    if (n_vocab <= 0 || n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        basalt::throw_invalid("dspark_markov_step_greedy_batch: shape");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(n_slots, (n_vocab + kTileRows - 1) / kTileRows));
    auto* ws = static_cast<FusedMarkovWs*>(workspace);
    auto st = (cudaStream_t) stream;
    if (n_slots == 2) {
        kernels::launch_pdl(k_markov_step_greedy_batch_reg<2>, dim3((unsigned) blocks), dim3(256), 0, st, w1_next, w2,
                            logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, slot_logit_rows,
                            conf_stride, dconf_batch, ws);
    } else if (n_slots == 3) {
        kernels::launch_pdl(k_markov_step_greedy_batch_reg<3>, dim3((unsigned) blocks), dim3(256), 0, st, w1_next, w2,
                            logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, slot_logit_rows,
                            conf_stride, dconf_batch, ws);
    } else if (n_slots == 4) {
        kernels::launch_pdl(k_markov_step_greedy_batch_reg<4>, dim3((unsigned) blocks), dim3(256), 0, st, w1_next, w2,
                            logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, slot_logit_rows,
                            conf_stride, dconf_batch, ws);
    } else {
        kernels::launch_pdl(k_markov_step_greedy_batch_lane, dim3((unsigned) blocks), dim3(256), 0, st, w1_next, w2,
                            logits, conf_w_tail, conf_hp, dtok_batch, tok_stride, step_i, n_vocab, n_slots,
                            slot_logit_rows, conf_stride, dconf_batch, ws);
    }
    check_cuda("dspark_markov_step_greedy_batch");
}

void dspark_markov_bias_conf(const uint8_t* w2, const float* logits, const float* conf_w_tail,
                             const float* conf_hp_row, int n_vocab, float* col, float* conf_out,
                             const void* workspace, void* stream) {
    if (n_vocab <= 0) basalt::throw_invalid("dspark_markov_bias_conf: empty vocab");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(1, (n_vocab + kTileRows - 1) / kTileRows));
    kernels::launch_pdl(k_markov_bias_conf, dim3((unsigned) blocks), dim3(256), 0, (cudaStream_t) stream, w2, logits,
                        conf_w_tail, conf_hp_row, n_vocab, col, conf_out,
                        static_cast<const FusedMarkovWs*>(workspace));
    check_cuda("dspark_markov_bias_conf");
}

void dspark_markov_bias_conf_batch(const uint8_t* w2, const float* logits, const float* conf_w_tail,
                                   const float* conf_hp, int step_i, int n_vocab, int n_slots, int slot_logit_rows,
                                   int conf_stride, float* col_batch, float* dconf_batch, const void* workspace,
                                   void* stream) {
    if (n_vocab <= 0 || n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        basalt::throw_invalid("dspark_markov_bias_conf_batch: shape");
    const int blocks = std::min(kMaxMarkovBlocks, std::max(n_slots, (n_vocab + kTileRows - 1) / kTileRows));
    kernels::launch_pdl(k_markov_bias_conf_batch, dim3((unsigned) blocks), dim3(256), 0, (cudaStream_t) stream, w2,
                        logits, conf_w_tail, conf_hp, step_i, n_vocab, n_slots, slot_logit_rows, conf_stride,
                        col_batch, dconf_batch, static_cast<const FusedMarkovWs*>(workspace));
    check_cuda("dspark_markov_bias_conf_batch");
}

}  // namespace basalt::models::deepseek41
