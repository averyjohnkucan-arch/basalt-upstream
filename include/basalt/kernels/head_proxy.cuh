// include/basalt/kernels/head_proxy.cuh - the 2-bit copy of a draft head's rows (n_in values each, a multiple of 256) that
// screens its argmax: the copy's layout, the fit and packing of one 32-weight group, the approximate scoring of a tile of
// rows (a block's stage), and the pick among the rows the head's own arithmetic rescored exactly.  Device code only: each
// head's .cu wraps the stages in its kernels.  MAPPED: `map` names the token of each copy row (a subset head); else row r
// is token r.  PROB: the pick's probability is made too.
#pragma once

#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::px {
namespace {

constexpr int kPer = 4;           // candidates kept per tile of 32 rows
constexpr int kMaxCand = 64;      // rows rescored exactly
constexpr float kDelta = 5.0f;    // a row is rescored when its approximate score is within this of the best

__host__ __device__ inline int64_t tiles(int64_t n_cap) { return (n_cap + 31) / 32; }
__host__ __device__ constexpr int nw4(int n_in) { return n_in / 64; }   // uint4 of weight words per row

inline size_t bytes(int64_t n_cap, int n_in) { return (size_t) tiles(n_cap) * nw4(n_in) * 32 * (16 + 4); }
inline size_t scratch_bytes(int64_t n_cap) { return (size_t) tiles(n_cap) * (kPer + 1) * sizeof(float2); }
inline uint16_t* scales(void* proxy, int64_t n_cap, int n_in) {
    return (uint16_t*) ((char*) proxy + (size_t) tiles(n_cap) * nw4(n_in) * 32 * 16);
}

struct X81 {
    half2 ds;
    int8_t qs[32];
};

// The level (0..3) of weight w at quantization step sh.
__device__ __forceinline__ int level(float w, float sh) {
    if (sh == 0.0f) return 2;   // A rounded-zero step reconstructs every level as zero.
    return min(3, max(0, (int) floorf(w / sh + 2.0f)));
}

// One 32-weight group's scale: four levels with the scale (of a few candidates) that leaves the least squared error.
// `sh` gets the step the levels are taken at; the result is the stored scale.  UNSHRINK: the stored scale is then
// multiplied by sqrt(|w|^2 / <w, w_hat>); the least-squares copy scores the rows near the best low, which inflates
// the draft probability, and half the full correction leaves it close to the exact one.
template <bool UNSHRINK = false>
__device__ __forceinline__ __half fit_group(const float* w, float& sh_out) {
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) amax = fmaxf(amax, fabsf(w[l]));
    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * (float) t);
        const float sh = __half2float(__float2half(s));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) level(w[l], sh) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) { best_e = e; best_s = s; }
    }
    __half hs = __float2half(best_s);
    const float sh = __half2float(hs);
    sh_out = sh;
    if constexpr (UNSHRINK) {
        float ww = 0.0f, wr = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) level(w[l], sh) - 1.5f) * sh;
            ww += w[l] * w[l];
            wr += w[l] * r;
        }
        if (wr > 0.0f) hs = __float2half(sh * sqrtf(ww / wr));
    }
    return hs;
}

// Group g (32 weights, dequantized) of row `row` into a copy of rows of N_IN values.
template <int N_IN, bool UNSHRINK = false>
__device__ __forceinline__ void pack_group(const float* w, int64_t row, int g, uint4* __restrict__ wq,
                                           uint16_t* __restrict__ sc) {
    constexpr int kNw4 = nw4(N_IN);
    float sh;
    const __half hs = fit_group<UNSHRINK>(w, sh);
    const int tile = (int) (row >> 5), lane = (int) (row & 31), w4 = g / 2, h = g & 1;
    uint32_t words[2] = {0u, 0u};
    for (int c = 0; c < 2; ++c)
        for (int ii = 0; ii < 4; ++ii)
            for (int bb = 0; bb < 4; ++bb) words[c] |= (uint32_t) level(w[c * 16 + 4 * ii + bb], sh) << (8 * bb + 2 * ii);
    uint32_t* wd = reinterpret_cast<uint32_t*>(wq) + (((size_t) tile * kNw4 + w4) * 32 + lane) * 4 + 2 * h;
    wd[0] = words[0];
    wd[1] = words[1];
    sc[(((size_t) tile * kNw4 + w4) * 32 + lane) * 2 + h] = __half_as_ushort(hs);
}

// The scoring stage's shared state (a kernel declares it __shared__): the activation's codes, its blocks' scales and
// scaled sums, the warps' partial scores.
template <int N_IN>
struct alignas(16) ScoreShared {
    int xi[N_IN / 4];
    float xs[N_IN / 32], xdd[N_IN / 32];
    float red[4][32];
};

// Tile `tile` (32 rows) by a block of 128 threads: four warps split the row length, lane = row.  Writes the tile's best
// kPer approximate scores and the tile's softmax partial (max, sum of exp(score - max)).
template <int N_IN, bool MAPPED>
__device__ __forceinline__ void score_tile(ScoreShared<N_IN>& sh, int tile, const uint4* __restrict__ wq,
                                           const uint32_t* __restrict__ sc, const X81* x, int n_rows,
                                           const int32_t* __restrict__ map, float2* __restrict__ cand,
                                           float2* __restrict__ part) {
    constexpr int kNw4 = nw4(N_IN), NW = kNw4 / 4, NB = N_IN / 32;
    static_assert(N_IN % 256 == 0 && NB <= 128, "rows of whole uint4 quarters, one q8_1 block a thread");
    int* xi = sh.xi;
    float *xs = sh.xs, *xdd = sh.xdd;
    float (*red)[32] = sh.red;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
    uint4 w[NW];
    uint32_t s[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) {   // constant data: read before the wait
        w[j] = __ldcs(wq + base + (size_t) j * 32);
        s[j] = __ldcs(sc + base + (size_t) j * 32);
    }
    const int row = tile * 32 + lane;
    const int32_t id = (MAPPED && warp == 0 && row < n_rows) ? __ldg(map + row) : 0;
    pdl_wait();
    for (int i = tid; i < N_IN / 4; i += 128) xi[i] = reinterpret_cast<const int*>(x[i / 8].qs)[i % 8];
    if (tid < NB) {
        const int* q = reinterpret_cast<const int*>(x[tid].qs);
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum = DP4A(0x01010101, q[i], sum);
        const float d8 = __low2float(x[tid].ds);
        xdd[tid] = d8;
        xs[tid] = d8 * (float) sum;
    }
    __syncthreads();
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int w4 = warp * NW + j;
        const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * w4 + h;
            int P = 0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t v = ww[2 * h + c];
                const int4 x0 = *reinterpret_cast<const int4*>(&xi[g * 8 + c * 4]);
                P = DP4A((int) (v & 0x03030303u), x0.x, P);
                P = DP4A((int) ((v >> 2) & 0x03030303u), x0.y, P);
                P = DP4A((int) ((v >> 4) & 0x03030303u), x0.z, P);
                P = DP4A((int) ((v >> 6) & 0x03030303u), x0.w, P);
            }
            const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (s[j] >> 16) : (s[j] & 0xffff))));
            acc += sg * (xdd[g] * (float) P - 1.5f * xs[g]);
        }
    }
    red[warp][lane] = acc;
    __syncthreads();
    if (warp != 0) return;
    float v = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
    if (row >= n_rows || id < 0) v = __int_as_float(0xff800000);
    float m = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float e = v > __int_as_float(0xff800000) ? __expf(v - m) : 0.0f;
#pragma unroll
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if (lane == 0) part[tile] = make_float2(m, e);
    for (int k = 0; k < kPer; ++k) {
        float bv = v;
        int bi = lane;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) cand[tile * kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
        if (lane == bi) v = __int_as_float(0xff800000);
    }
}

// 16x8x32 int8 tensor-core dot product for 2-bit levels (0..3 in each byte of `a`) against int8 activations (`b0, b1`):
// D[row, col] = sum_{k=0..31} A[row, k] * B[k, col], 100% bit-exact between SM80+ mma.m16n8k32.s8 and scalar DP4A.
__device__ __forceinline__ void mma_m16n8k32_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
#else
    const int lane = threadIdx.x & 31;
    const int r = lane >> 2, t = lane & 3;
    const int col0 = 2 * t, col1 = 2 * t + 1;
    int s00 = 0, s01 = 0, s10 = 0, s11 = 0;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const uint32_t a0_lo = __shfl_sync(0xffffffffu, a[0], r * 4 + kt);
        const uint32_t a0_hi = __shfl_sync(0xffffffffu, a[2], r * 4 + kt);
        const uint32_t a1_lo = __shfl_sync(0xffffffffu, a[1], r * 4 + kt);
        const uint32_t a1_hi = __shfl_sync(0xffffffffu, a[3], r * 4 + kt);
        const int b0_lo = (int) __shfl_sync(0xffffffffu, b0, col0 * 4 + kt);
        const int b0_hi = (int) __shfl_sync(0xffffffffu, b1, col0 * 4 + kt);
        const int b1_lo = (int) __shfl_sync(0xffffffffu, b0, col1 * 4 + kt);
        const int b1_hi = (int) __shfl_sync(0xffffffffu, b1, col1 * 4 + kt);
        s00 = DP4A((int) a0_lo, b0_lo, s00);
        s00 = DP4A((int) a0_hi, b0_hi, s00);
        s01 = DP4A((int) a0_lo, b1_lo, s01);
        s01 = DP4A((int) a0_hi, b1_hi, s01);
        s10 = DP4A((int) a1_lo, b0_lo, s10);
        s10 = DP4A((int) a1_hi, b0_hi, s10);
        s11 = DP4A((int) a1_lo, b1_lo, s11);
        s11 = DP4A((int) a1_hi, b1_hi, s11);
    }
    c[0] = s00;
    c[1] = s01;
    c[2] = s10;
    c[3] = s11;
#endif
}

// Shared state for persistent multi-column 2-bit scoring (up to 8 * kGroups columns per launch).
template <int N_IN, int kGroups>
struct alignas(16) ScoreColsShared {
    static constexpr int kCols = 8 * kGroups;
    static constexpr int kNb = N_IN / 32;
    float xs[kNb][kCols];
    float xdd[kNb][kCols];
    float red[4][kCols][32];
};

// Persistent multi-column 2-bit scoring: four warps split the row length, streaming the 2-bit copy once for up to
// 8 * kGroups columns (1-pass mma.m16n8k32.s8 per 8-column group on SM80+, exact DP4A fallback otherwise), writing
// each 32-row tile's best kTopPer approximate scores per column (the lower row on a tie).
template <int N_IN, int kGroups, bool MAPPED, int kTopPer = 8>
__device__ __forceinline__ void score_cols(ScoreColsShared<N_IN, kGroups>& sh, const uint4* __restrict__ wq,
                                           const uint32_t* __restrict__ sc, const X81* x, const int32_t* map, int nc,
                                           int n_rows, int64_t n_tiles, float2* __restrict__ cand) {
    constexpr int kCols = 8 * kGroups, kNw4 = nw4(N_IN), NW = kNw4 / 4, NB = N_IN / 32;
    static_assert(N_IN % 256 == 0 && NB <= 128, "rows of whole uint4 quarters");
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int tile = (int) blockIdx.x;
    size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
    const size_t tile_stride = (size_t) gridDim.x * kNw4 * 32;
    uint4 w[NW];
    uint32_t s[NW];
    if (tile < n_tiles) {
#pragma unroll
        for (int j = 0; j < NW; ++j) {   // constant data: read before the wait
            w[j] = __ldcs(wq + base + (size_t) j * 32);
            s[j] = __ldcs(sc + base + (size_t) j * 32);
        }
    }
    pdl_wait();
    for (int i = tid; i < nc * NB; i += 128) {
        const int c = i / NB, b = i % NB;
        const int* q = reinterpret_cast<const int*>(x[c * NB + b].qs);
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
        const float d8 = __low2float(x[c * NB + b].ds);
        sh.xdd[b][c] = d8;
        sh.xs[b][c] = d8 * (float) sum;
    }
    for (int i = tid + nc * NB; i < kCols * NB; i += 128) {
        const int c = i / NB, b = i % NB;
        sh.xdd[b][c] = 0.0f;
        sh.xs[b][c] = 0.0f;
    }
    __syncthreads();
    const int r = lane >> 2, t = lane & 3;
    for (; tile < n_tiles; tile += (int) gridDim.x) {
        const bool more = tile + (int) gridDim.x < n_tiles;
        base += tile_stride;
        float acc[kGroups][2][2][2];
#pragma unroll
        for (int cg = 0; cg < kGroups; ++cg)
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int i = 0; i < 2; ++i) acc[cg][mi][i][0] = acc[cg][mi][i][1] = 0.0f;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int w4 = warp * NW + j;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * w4 + h;
                const uint32_t wa = h ? w[j].z : w[j].x, wb = h ? w[j].w : w[j].y;
                uint32_t a[2][4];
                float sg[2][2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int src = 16 * mi + 8 * i + r;
                        const uint32_t v0 = __shfl_sync(0xffffffffu, wa, src), v1 = __shfl_sync(0xffffffffu, wb, src);
                        a[mi][i] = (v0 >> (2 * t)) & 0x03030303u;
                        a[mi][2 + i] = (v1 >> (2 * t)) & 0x03030303u;
                        const uint32_t sw = __shfl_sync(0xffffffffu, s[j], src);
                        sg[mi][i] = __half2float(__ushort_as_half((unsigned short) (h ? (sw >> 16) : (sw & 0xffff))));
                    }
#pragma unroll
                for (int cg = 0; cg < kGroups; ++cg) {
                    const int col = cg * 8 + r;
                    uint32_t bw0 = 0u, bw1 = 0u;
                    if (col < nc) {
                        const uint32_t* q = reinterpret_cast<const uint32_t*>(x[col * NB + g].qs);
                        bw0 = q[t];
                        bw1 = q[4 + t];
                    }
                    const float2 dd = *reinterpret_cast<const float2*>(&sh.xdd[g][cg * 8 + 2 * t]);
                    const float2 xx = *reinterpret_cast<const float2*>(&sh.xs[g][cg * 8 + 2 * t]);
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        int d[4];
                        mma_m16n8k32_s8(d, a[mi], bw0, bw1);
                        acc[cg][mi][0][0] += sg[mi][0] * (dd.x * (float) d[0] - 1.5f * xx.x);
                        acc[cg][mi][0][1] += sg[mi][0] * (dd.y * (float) d[1] - 1.5f * xx.y);
                        acc[cg][mi][1][0] += sg[mi][1] * (dd.x * (float) d[2] - 1.5f * xx.x);
                        acc[cg][mi][1][1] += sg[mi][1] * (dd.y * (float) d[3] - 1.5f * xx.y);
                    }
                }
            }
            if constexpr (kGroups * NW < 48) {
                if (more) {
                    w[j] = __ldcs(wq + base + (size_t) j * 32);
                    s[j] = __ldcs(sc + base + (size_t) j * 32);
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc)
#pragma unroll
                    for (int cg = 0; cg < kGroups; ++cg)
                        sh.red[warp][cg * 8 + 2 * t + cc][16 * mi + 8 * i + r] = acc[cg][mi][i][cc];
        __syncthreads();
        const int row = tile * 32 + lane;
        const int32_t id = (MAPPED && map != nullptr && row < n_rows) ? map[row] : row;
        const float ninf = __int_as_float(0xff800000);
        for (int c = warp; c < nc; c += 4) {
            float v = (row < n_rows && (!MAPPED || id >= 0))
                          ? (sh.red[0][c][lane] + sh.red[1][c][lane] + sh.red[2][c][lane] + sh.red[3][c][lane])
                          : ninf;
            float2* out = cand + ((size_t) c * (size_t) n_tiles + (size_t) tile) * kTopPer;
            int rank = 0;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float vj = __shfl_sync(0xffffffffu, v, j);
                rank += (vj > v) || (vj == v && j < lane);
            }
            const int nf = __popc(__ballot_sync(0xffffffffu, v > ninf));
            if (v > ninf && rank < kTopPer) out[rank] = make_float2(v, __int_as_float(row));
            if (lane < kTopPer && lane >= nf) out[lane] = make_float2(ninf, __int_as_float(tile * 32));
        }
        __syncthreads();   // the next tile's red[] writes follow this tile's reads
        if constexpr (kGroups * NW >= 48) {
            if (more) {
#pragma unroll
                for (int j = 0; j < NW; ++j) {
                    w[j] = __ldcs(wq + base + (size_t) j * 32);
                    s[j] = __ldcs(sc + base + (size_t) j * 32);
                }
            }
        }
    }
}

// The final kernel's shared state (one block of 512 threads).
struct Final {
    float wmax[16];
    int list[kMaxCand];
    float lp[kMaxCand], ex[kMaxCand];
    int cnt;
    int hist[256];
    unsigned long long want;
    int need;
};

// A candidate's selection key: its approximate score, then the lower row on a tie.  Keys of distinct rows differ.
__device__ __forceinline__ unsigned long long cand_key(float2 c) {
    const unsigned u = __float_as_uint(c.x);
    const unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) o << 32) | (unsigned) (0xffffffffu - (unsigned) __float_as_int(c.y));
}

// The kMaxCand-th largest key among the nc candidates within kDelta of m (more than kMaxCand of them): a radix
// select over the key's bytes, most significant first.
__device__ __forceinline__ unsigned long long kth_key(Final& f, int nc, const float2* __restrict__ cand, float m) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    if (tid == 0) { f.want = 0ull; f.need = kMaxCand; }
    unsigned long long mask = 0ull;
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) f.hist[tid] = 0;
        __syncthreads();
        const unsigned long long want = f.want;
        const int need = f.need;   // snapshot before the histogram barrier and winning lane's update
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (!(c.x > ninf && c.x >= m - kDelta)) continue;
            const unsigned long long k = cand_key(c);
            if ((k & mask) == want) atomicAdd(&f.hist[(int) ((k >> shift) & 255u)], 1);
        }
        __syncthreads();
        if (warp == 0) {   // lane l holds bins 255 - 8l .. 248 - 8l; the digit is the bin where the count from the top reaches need
            int b[8], s = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { b[j] = f.hist[255 - 8 * lane - j]; s += b[j]; }
            int incl = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            const int excl = incl - s;
            if (excl < need && incl >= need) {
                int acc = excl, j = 0;
                while (acc + b[j] < need) acc += b[j++];
                f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                f.need = acc + b[j] == need ? 0 : need - acc;
            }
        }
        mask |= 255ull << shift;
        __syncthreads();
        // If this whole bucket completes `need` (including count == 1), all lower bits of the inclusive cutoff stay zero.
        if (f.need == 0) break;
    }
    return f.want;
}

// After pdl_wait, with f.cnt zeroed by thread 0: the best approximate score, then the rows within kDelta of it into
// f.list in ascending row order; when more than kMaxCand qualify, the kMaxCand best by approximate score (the lower row
// on a tie).  The list depends on the scores alone, never on the order threads arrive in.  Returns the number listed;
// 0 when every row is masked (the pick, and with PROB its probability, are then written here).
template <bool MAPPED, bool PROB>
__device__ __forceinline__ int collect(Final& f, int n_tiles, const int32_t* __restrict__ map,
                                       const float2* __restrict__ cand, int* __restrict__ out_id,
                                       float* __restrict__ out_prob) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nc = n_tiles * kPer;
    float m = __int_as_float(0xff800000);
    for (int i = tid; i < nc; i += 512) m = fmaxf(m, __ldcg(&cand[i].x));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) f.wmax[warp] = m;
    __syncthreads();
    m = f.wmax[0];
    for (int i = 1; i < 16; ++i) m = fmaxf(m, f.wmax[i]);
    const float ninf = __int_as_float(0xff800000);
    if (m == ninf) {   // every row is masked
        if (tid == 0) {
            if constexpr (MAPPED) *out_id = map[0] < 0 ? 0 : map[0];
            else *out_id = 0;
            if constexpr (PROB) *out_prob = 1.0f;
        }
        return 0;
    }
    for (int i = tid; i < nc; i += 512) {
        const float2 c = __ldcg(&cand[i]);
        if (c.x > ninf && c.x >= m - kDelta) {
            const int p = atomicAdd(&f.cnt, 1);
            if (p < kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
        }
    }
    __syncthreads();
    const int total = f.cnt;
    if (total > kMaxCand) {
        const unsigned long long kth = kth_key(f, nc, cand, m);
        if (tid == 0) f.cnt = 0;
        __syncthreads();
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (c.x > ninf && c.x >= m - kDelta && cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
            }
        }
        __syncthreads();
    }
    const int n = total < kMaxCand ? total : kMaxCand;
    int row = 0, rank = 0;
    float lp = 0.0f;
    if (tid < n) {
        row = f.list[tid];
        lp = f.lp[tid];
        for (int j = 0; j < n; ++j) rank += f.list[j] < row;
    }
    __syncthreads();
    if (tid < n) { f.list[rank] = row; f.lp[rank] = lp; }
    __syncthreads();
    return n;
}

// Warp 0, after f.ex holds the n listed rows' exact scores: the largest exact score (the lowest row on a tie) is the
// pick; with PROB its probability is the tiles' softmax sums with the rescored rows' approximate terms swapped for exact
// ones.
template <bool MAPPED, bool PROB>
__device__ __forceinline__ void pick(const Final& f, int n, int n_tiles, const int32_t* __restrict__ map,
                                     const float2* __restrict__ part, int* __restrict__ out_id,
                                     float* __restrict__ out_prob) {
    const int lane = threadIdx.x & 31;
    const float ninf = __int_as_float(0xff800000);
    float bv = ninf;
    int bi = 0x7fffffff;
    for (int c = lane; c < n; c += 32)
        if (f.ex[c] > bv || (f.ex[c] == bv && f.list[c] < bi)) { bv = f.ex[c]; bi = f.list[c]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if constexpr (!PROB) {
        if (lane == 0) {
            if constexpr (MAPPED) {
                const int32_t id = map[bi < 0x7fffffff ? bi : 0];
                *out_id = id < 0 ? 0 : id;
            } else {
                *out_id = bi < 0x7fffffff ? bi : 0;
            }
        }
        return;
    }
    float sum = 0.0f;
    for (int t = lane; t < n_tiles; t += 32) {
        const float2 p = __ldcg(&part[t]);
        if (p.y > 0.0f) sum += p.y * __expf(p.x - bv);
    }
    for (int c = lane; c < n; c += 32) sum += __expf(f.ex[c] - bv) - __expf(f.lp[c] - bv);
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) {
        float one = 0.0f;   // the pick's own term is exactly 1
        for (int c = 0; c < n; ++c) if (f.list[c] == bi) one = 1.0f;
        sum = fmaxf(sum, one);
        if constexpr (MAPPED) {
            const int32_t id = map[bi < 0x7fffffff ? bi : 0];
            *out_id = id < 0 ? 0 : id;
        } else {
            *out_id = bi < 0x7fffffff ? bi : 0;
        }
        *out_prob = bi < 0x7fffffff && sum > 0.0f ? 1.0f / sum : 1.0f;
    }
}

// pick<MAPPED, true> on one shard of a vocab-sharded head (warp 0, after f.ex holds the n listed rows' exact scores): the
// same pick and the same sum, which stays relative to the shard's own best (with the pick's own term at least 1), as
// the four 32-bit words of an MxScreenPartial {token, best exact score, the sum's reference (that score), the sum}.  No
// valid pick (every listed exact score -inf or NaN): {0, -inf, -inf, 0}, an empty shard.
template <bool MAPPED>
__device__ __forceinline__ void pick_partial(const Final& f, int n, int n_tiles, const int32_t* __restrict__ map,
                                             const float2* __restrict__ part, int4* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const float ninf = __int_as_float(0xff800000);
    float bv = ninf;
    int bi = 0x7fffffff;
    for (int c = lane; c < n; c += 32)
        if (f.ex[c] > bv || (f.ex[c] == bv && f.list[c] < bi)) { bv = f.ex[c]; bi = f.list[c]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    float sum = 0.0f;
    for (int t = lane; t < n_tiles; t += 32) {
        const float2 p = __ldcg(&part[t]);
        if (p.y > 0.0f) sum += p.y * __expf(p.x - bv);
    }
    for (int c = lane; c < n; c += 32) sum += __expf(f.ex[c] - bv) - __expf(f.lp[c] - bv);
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane != 0) return;
    if (bi == 0x7fffffff) {
        *out = make_int4(0, __float_as_int(ninf), __float_as_int(ninf), 0);
        return;
    }
    float one = 0.0f;   // the pick's own term is exactly 1
    for (int c = 0; c < n; ++c) if (f.list[c] == bi) one = 1.0f;
    sum = fmaxf(sum, one);
    int32_t id = bi;
    if constexpr (MAPPED) {
        id = map[bi];
        id = id < 0 ? 0 : id;
    }
    *out = make_int4(id, __float_as_int(bv), __float_as_int(bv), __float_as_int(sum));
}

// pick_topk<MAPPED, true> on one shard (warp 0, after f.ex holds the exact scores): pick_partial's best and sum
// (lse_m = best, lse_sum = sum, empty shard {0, -inf, -inf, 0} as there), plus the top 4 exact candidates by
// (score desc, lower row): three int4s {top ids (mapped), top exact scores, {lse_m, lse_sum, 0, 0}} — the layout of
// MxScreenTopkPartial (mx_screen.hpp). Slots past the valid candidates carry id 0 and score -inf.
template <bool MAPPED>
__device__ __forceinline__ void pick_topk_partial(const Final& f, int n, int n_tiles, const int32_t* __restrict__ map,
                                                  const float2* __restrict__ part, int4* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const float ninf = __int_as_float(0xff800000);
    float bv = ninf;
    int bi = 0x7fffffff;
    for (int c = lane; c < n; c += 32)
        if (f.ex[c] > bv || (f.ex[c] == bv && f.list[c] < bi)) { bv = f.ex[c]; bi = f.list[c]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    float sum = 0.0f;
    for (int t = lane; t < n_tiles; t += 32) {
        const float2 p = __ldcg(&part[t]);
        if (p.y > 0.0f) sum += p.y * __expf(p.x - bv);
    }
    for (int c = lane; c < n; c += 32) sum += __expf(f.ex[c] - bv) - __expf(f.lp[c] - bv);
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane != 0) return;
    if (bi == 0x7fffffff) {
        out[0] = make_int4(0, 0, 0, 0);
        out[1] = make_int4(__int_as_float(0xff800000), __int_as_float(0xff800000), __int_as_float(0xff800000),
                           __int_as_float(0xff800000));
        out[2] = make_int4(__int_as_float(0xff800000), 0, 0, 0);
        return;
    }
    float one = 0.0f;   // the pick's own term is exactly 1
    for (int c = 0; c < n; ++c) if (f.list[c] == bi) one = 1.0f;
    sum = fmaxf(sum, one);
    // Top 4 by (exact score desc, lower row), excluding chosen rows (3 more warp argmaxes over <= kMaxCand).
    int32_t top_id[4] = {bi, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    float top_ex[4] = {bv, ninf, ninf, ninf};
    for (int s = 1; s < 4; ++s) {
        float sv = ninf;
        int si = 0x7fffffff;
        for (int c = 0; c < n; ++c) {
            bool chosen = false;
            for (int u = 0; u < s; ++u) chosen |= f.list[c] == top_id[u];
            if (!chosen && (f.ex[c] > sv || (f.ex[c] == sv && f.list[c] < si))) { sv = f.ex[c]; si = f.list[c]; }
        }
        top_id[s] = si;
        top_ex[s] = sv;
    }
    int32_t ids[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        ids[s] = top_id[s] == 0x7fffffff || !isfinite(top_ex[s]) ? 0 : top_id[s];
        if constexpr (MAPPED) {
            ids[s] = top_id[s] == 0x7fffffff || !isfinite(top_ex[s]) ? 0 : (map[top_id[s]] < 0 ? 0 : map[top_id[s]]);
        }
    }
    out[0] = make_int4(ids[0], ids[1], ids[2], ids[3]);
    out[1] = make_int4(__float_as_int(top_ex[0]), __float_as_int(top_ex[1]), __float_as_int(top_ex[2]),
                       __float_as_int(top_ex[3]));
    out[2] = make_int4(__float_as_int(bv), __float_as_int(sum), 0, 0);
}

// pick<MAPPED, true> on the whole block (every thread calls it, after f.ex holds the n listed rows' exact scores): the same
// pick, its probability's sum over the tiles spread over the block's 512 threads (a different order of addition).
template <bool MAPPED>
__device__ __forceinline__ void pick_block(Final& f, int n, int n_tiles, const int32_t* __restrict__ map,
                                           const float2* __restrict__ part, int* __restrict__ out_id, float* __restrict__ out_prob) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    if (warp == 0) {
        float bv = ninf;
        int bi = 0x7fffffff;
        for (int c = lane; c < n; c += 32)
            if (f.ex[c] > bv || (f.ex[c] == bv && f.list[c] < bi)) { bv = f.ex[c]; bi = f.list[c]; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { f.wmax[0] = bv; f.cnt = bi; }
    }
    __syncthreads();
    const float bv = f.wmax[0];
    const int bi = f.cnt;
    float sum = 0.0f;
    for (int t = tid; t < n_tiles; t += 512) {
        const float2 p = __ldcg(&part[t]);
        if (p.y > 0.0f) sum += p.y * __expf(p.x - bv);
    }
    for (int c = tid; c < n; c += 512) sum += __expf(f.ex[c] - bv) - __expf(f.lp[c] - bv);
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __syncthreads();   // f.wmax is free again
    if (lane == 0) f.wmax[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        sum = 0.0f;
        for (int w = 0; w < 16; ++w) sum += f.wmax[w];
        float one = 0.0f;   // the pick's own term is exactly 1
        for (int c = 0; c < n; ++c) if (f.list[c] == bi) one = 1.0f;
        sum = fmaxf(sum, one);
        if constexpr (MAPPED) {
            const int32_t id = map[bi < 0x7fffffff ? bi : 0];
            *out_id = id < 0 ? 0 : id;
        } else {
            *out_id = bi < 0x7fffffff ? bi : 0;
        }
        *out_prob = bi < 0x7fffffff && sum > 0.0f ? 1.0f / sum : 1.0f;
    }
}

}  // namespace
}  // namespace basalt::kernels::px
