// src/models/glm5next/vision_encoder.cu - GLM-5.3-Flash (`glm5v`) GPU vision encoder with 2-layer weight streaming
// and tiled FlashAttention (`vision/attention.cuh`). Follows HuggingFace Glm5NextVisionModel op-for-op.
#include "models/glm5next/vision_encoder.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "vision/attention.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::glm5next {
namespace {

constexpr int kE = 1024;
constexpr int kH = 16;
constexpr int kD = 64;
constexpr int kHalfD = kD / 2;
constexpr int kQuarterD = kHalfD / 2;
constexpr int kQkv = 3 * kE;
constexpr int kChunkRows = 4096;
constexpr int kMergeChunk = 1024;
constexpr size_t kAlign = 256;
constexpr size_t kBlasWorkspace = 32u << 20;

size_t up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }
int blocks(size_t n, int t = 256) { return (int) ((n + (size_t) t - 1) / (size_t) t); }

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

__device__ __forceinline__ float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

// RMSNorm on [rows][cols] FP32 -> BF16 and/or FP32 (256 threads/block). Safe when x == of (in-place).
__global__ void k_rmsnorm(const float* x, const float* __restrict__ w, __nv_bfloat16* __restrict__ ob,
                          float* of, int cols, float eps) {
    __shared__ float red[8];
    const float* r = x + (size_t) blockIdx.x * cols;
    float s = 0.f;
    for (int i = threadIdx.x; i < cols; i += 256) s += r[i] * r[i];
#pragma unroll
    for (int m = 16; m; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) t += red[i];
    const float inv = rsqrtf(t / (float) cols + eps);
    for (int i = threadIdx.x; i < cols; i += 256) {
        const float v = r[i] * inv * w[i];
        if (ob) ob[(size_t) blockIdx.x * cols + i] = __float2bfloat16_rn(v);
        if (of) of[(size_t) blockIdx.x * cols + i] = v;
    }
}

// Full LayerNorm (eps = 1e-5) + exact erf GELU -> BF16 for mm.post_norm on [rows][cols].
__global__ void k_layernorm_gelu_bf16(const float* __restrict__ x, const float* __restrict__ w,
                                      const float* __restrict__ b, __nv_bfloat16* __restrict__ y, int cols, float eps) {
    __shared__ float red_mean[8];
    __shared__ float red_var[8];
    const float* r = x + (size_t) blockIdx.x * cols;
    float s = 0.f;
    for (int i = threadIdx.x; i < cols; i += 256) s += r[i];
#pragma unroll
    for (int m = 16; m; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
    if ((threadIdx.x & 31) == 0) red_mean[threadIdx.x >> 5] = s;
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += red_mean[i];
    const float mean = sum / (float) cols;
    float q = 0.f;
    for (int i = threadIdx.x; i < cols; i += 256) {
        const float d = r[i] - mean;
        q += d * d;
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) q += __shfl_xor_sync(0xffffffffu, q, m);
    if ((threadIdx.x & 31) == 0) red_var[threadIdx.x >> 5] = q;
    __syncthreads();
    float var = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) var += red_var[i];
    const float inv = rsqrtf(var / (float) cols + eps);
    __nv_bfloat16* dst = y + (size_t) blockIdx.x * cols;
    for (int i = threadIdx.x; i < cols; i += 256) {
        const float v = (r[i] - mean) * inv * w[i] + b[i];
        dst[i] = __float2bfloat16_rn(gelu_erf(v));
    }
}

__global__ void k_bias_add(float* __restrict__ x, const float* __restrict__ bias, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += bias[i % cols];
}

__global__ void k_bias_residual(float* __restrict__ x, const float* __restrict__ g, const float* __restrict__ bias,
                                size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += g[i] + (bias ? bias[i % cols] : 0.f);
}

__global__ void k_to_bf16(const float* __restrict__ a, __nv_bfloat16* __restrict__ b, size_t total) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) b[i] = __float2bfloat16_rn(a[i]);
}

// Clamped SwiGLU with optional gate/up biases: gate = min(g + bg, clamp), up = clamp(u + bu, -clamp, clamp),
// y = bf16(silu(gate) * up). If clamp <= 0, no clamping is applied.
__global__ void k_clamped_swiglu(const float* __restrict__ gate, const float* __restrict__ up_in,
                                 const float* __restrict__ bgate, const float* __restrict__ bup,
                                 __nv_bfloat16* __restrict__ y, size_t total, int cols, float clamp_lim) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = (int) (i % (size_t) cols);
    float gv = gate[i] + (bgate ? bgate[c] : 0.f);
    float uv = up_in[i] + (bup ? bup[c] : 0.f);
    if (clamp_lim > 0.f) {
        gv = fminf(gv, clamp_lim);
        uv = fminf(fmaxf(uv, -clamp_lim), clamp_lim);
    }
    const float e = __expf(-fabsf(gv));
    const float sig = gv >= 0.f ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
    y[i] = __float2bfloat16_rn(gv * sig * uv);
}

// 2D axial RoPE cos/sin table [N][64]: [cos_h(16), cos_w(16), sin_h(16), sin_w(16)] in merge-block order.
__global__ void k_rope_table(float* __restrict__ tab, int n, int gx, int merge, float theta) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const int ow = gx / merge;
    const int m2 = merge * merge;
    const int grp = t / m2, rem = t % m2;
    const int by = grp / ow, bx = grp % ow;
    const int dy = rem / merge, dx = rem % merge;
    const float h = (float) (by * merge + dy);
    const float w = (float) (bx * merge + dx);
    float* row = tab + (size_t) t * 2 * kHalfD;
#pragma unroll
    for (int k = 0; k < kQuarterD; ++k) {
        const float inv = powf(theta, -(float) k / (float) kQuarterD);
        float sh, ch, sw, cw;
        sincosf(h * inv, &sh, &ch);
        sincosf(w * inv, &sw, &cw);
        row[k] = ch;
        row[kQuarterD + k] = cw;
        row[kHalfD + k] = sh;
        row[kHalfD + kQuarterD + k] = sw;
    }
}

// QKV + bias -> per-head RMSNorm on Q and K -> 2D axial rotate_half RoPE -> head-major FP16 [H][N][64].
// Grid: (chunk_rows, H), Block: 32 threads (1 warp per row-head; lane p handles cols p and p + 32).
__global__ void k_qkv_norm_rope(const float* __restrict__ g, const float* __restrict__ bias,
                                const float* __restrict__ qn, const float* __restrict__ kn,
                                const float* __restrict__ rope, __half* __restrict__ qh, __half* __restrict__ kh,
                                __half* __restrict__ vh, int n_total, int r0, float eps) {
    const int t = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int p = (int) threadIdx.x;   // 0..31
    const int i = r0 + t;
    const float* row = g + (size_t) t * kQkv;
    const float* rp = rope + (size_t) i * 2 * kHalfD;
    const float cs = rp[p];
    const float sn = rp[kHalfD + p];

    // Q: bias -> RMSNorm(D=64) -> rotate_half -> fp16
    const int qb = h * kD;
    const float q0 = row[qb + p] + bias[qb + p];
    const float q1 = row[qb + p + kHalfD] + bias[qb + p + kHalfD];
    float qs = q0 * q0 + q1 * q1;
#pragma unroll
    for (int m = 16; m; m >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, m);
    const float qinv = rsqrtf(qs * (1.0f / (float) kD) + eps);
    const float qn0 = q0 * qinv * qn[p];
    const float qn1 = q1 * qinv * qn[p + kHalfD];
    __half* qdst = qh + ((size_t) h * n_total + i) * kD;
    qdst[p] = __float2half_rn(qn0 * cs - qn1 * sn);
    qdst[p + kHalfD] = __float2half_rn(qn1 * cs + qn0 * sn);

    // K: bias -> RMSNorm(D=64) -> rotate_half -> fp16
    const int kb = kE + h * kD;
    const float k0 = row[kb + p] + bias[kb + p];
    const float k1 = row[kb + p + kHalfD] + bias[kb + p + kHalfD];
    float ks = k0 * k0 + k1 * k1;
#pragma unroll
    for (int m = 16; m; m >>= 1) ks += __shfl_xor_sync(0xffffffffu, ks, m);
    const float kinv = rsqrtf(ks * (1.0f / (float) kD) + eps);
    const float kn0 = k0 * kinv * kn[p];
    const float kn1 = k1 * kinv * kn[p + kHalfD];
    __half* kdst = kh + ((size_t) h * n_total + i) * kD;
    kdst[p] = __float2half_rn(kn0 * cs - kn1 * sn);
    kdst[p + kHalfD] = __float2half_rn(kn1 * cs + kn0 * sn);

    // V: bias -> fp16 (no norm, no RoPE)
    const int vb = 2 * kE + h * kD;
    __half* vdst = vh + ((size_t) h * n_total + i) * kD;
    vdst[p] = __float2half_rn(row[vb + p] + bias[vb + p]);
    vdst[p + kHalfD] = __float2half_rn(row[vb + p + kHalfD] + bias[vb + p + kHalfD]);
}

// Bidirectional FlashAttention (HD = 64, HDP = 64) over queries [q_begin, q_end), keys [0, n_total),
// writing BF16 output rows [q_end - q_begin][H * 64].
__global__ void __launch_bounds__(128) k_attn_glm5v(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                    const __half* __restrict__ V, __nv_bfloat16* __restrict__ O,
                                                    int n_total, int q_begin, int q_end, float scale_log2) {
    const int q0 = q_begin + (int) blockIdx.x * ::basalt::vision::attention::BQ;
    if (q0 >= q_end) return;
    ::basalt::vision::attention::run<kD, kD>(Q, K, V, O, n_total, kH, (int) blockIdx.y, q0, q_end, 0, n_total, q_begin,
                                             scale_log2);
}

// Permutes post-ViT merge-block rows [cm][2][2][E] -> [cm][E][2][2] FP32 so Conv2d(E, proj, k=2, s=2)
// runs as a single GEMM against mm.patch_merger.weight [proj][E][2][2].
__global__ void k_merge_permute(const float* __restrict__ src, float* __restrict__ dst, int cm) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) cm * (size_t) (4 * kE);
    if (idx >= total) return;
    const int row = (int) (idx / (size_t) (4 * kE));
    const int col = (int) (idx % (size_t) (4 * kE));   // c * 4 + q
    const int c = col >> 2;
    const int q = col & 3;
    dst[idx] = src[((size_t) row * 4 + (size_t) q) * (size_t) kE + (size_t) c];
}

}  // namespace

struct VisionEncoder::Impl {
    struct LayerOff {
        size_t ln1w, ln2w, qn, kn, bqkv, bo, bgate, bup, bdown, wqkv, wo, wgate, wup, wdown;
    };
    struct Layer {
        float *ln1w, *ln2w, *qn, *kn, *bqkv, *bo, *bgate, *bup, *bdown;
        __nv_bfloat16 *wqkv, *wo, *wgate, *wup, *wdown;
    };

    int layers = 0, F = 0, proj = 0, F_proj = 0;
    int patch = kVisionPatch, merge = kVisionMerge;
    int min_tokens = kVisionMinTokens, max_tokens = kVisionMaxTokens;
    float eps = 1e-5f, rope_theta = kVisionRopeTheta, swiglu_clamp = 10.0f;
    float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};

    int device = -1;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t copied[2] = {}, done[2] = {};
    cublasHandle_t blas = nullptr;

    // Staged host image (immutable after stage)
    uint8_t* host_image = nullptr;
    bool host_pinned = false;
    bool fail_pinned_weights = false;
    bool streamable = false;
    size_t o_wpatch = 0, o_bpatch = 0, o_postw = 0, o_wmerge = 0, o_bmerge = 0;
    size_t o_wfc = 0, o_pnorm_w = 0, o_pnorm_b = 0, o_wmgate = 0, o_wmup = 0, o_wmdown = 0;
    size_t o_layers = 0, layer_bytes = 0, wbytes = 0;
    std::vector<LayerOff> LO;

    // Temporary device arena (0 bytes at rest)
    uint8_t* arena = nullptr;
    size_t arena_bytes = 0;
    size_t dev_weight_bytes = 0;
    int cap_tokens = 0;
    bool layerwise = false;

    float *wpatch = nullptr, *bpatch = nullptr, *postw = nullptr, *wmerge = nullptr, *bmerge = nullptr;
    float *pnorm_w = nullptr, *pnorm_b = nullptr;
    __nv_bfloat16 *wfc = nullptr, *wmgate = nullptr, *wmup = nullptr, *wmdown = nullptr;
    std::vector<Layer> L;

    float *d_patches = nullptr, *x = nullptr, *g = nullptr, *g2 = nullptr, *rope = nullptr, *m_x = nullptr, *d_out = nullptr;
    __nv_bfloat16* act = nullptr;
    __half *qh = nullptr, *kh = nullptr, *vh = nullptr;

    struct StreamSyncOnFail {
        cudaStream_t s;
        cudaStream_t copy = nullptr;
        bool ok = false;
        ~StreamSyncOnFail() {
            if (!ok) {
                if (s) (void) cudaStreamSynchronize(s);
                if (copy) (void) cudaStreamSynchronize(copy);
                (void) cudaGetLastError();
            }
        }
    };

    ~Impl() {
        release();
        const basalt::core::OnDevice on(device);
        if (blas) { (void) cublasDestroy(blas); blas = nullptr; }
        if (stream) { (void) cudaStreamDestroy(stream); stream = nullptr; }
        if (copy_stream) { (void) cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        for (cudaEvent_t* ev : {&copied[0], &copied[1], &done[0], &done[1]})
            if (*ev) { (void) cudaEventDestroy(*ev); *ev = nullptr; }
        release_host();
    }

    void release_host() {
        if (!host_image) return;
        const basalt::core::OnDevice on(device);
        if (host_pinned) (void) cudaFreeHost(host_image);
        else std::free(host_image);
        host_image = nullptr;
        host_pinned = false;
        streamable = false;
        wbytes = o_layers = layer_bytes = 0;
        LO.clear();
    }

    void release() {
        if (!arena) return;
        const basalt::core::OnDevice on(device);
        if (stream) (void) cudaStreamSynchronize(stream);
        if (copy_stream) (void) cudaStreamSynchronize(copy_stream);
        (void) cudaFree(arena);
        arena = nullptr;
        arena_bytes = 0;
        dev_weight_bytes = 0;
        cap_tokens = 0;
        layerwise = false;
        L.clear();
    }

    bool ensure_handles(std::string& err) {
        if (stream && copy_stream && blas) return true;
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "cannot query the image encoder's CUDA device";
            return false;
        }
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS ||
            cudaEventCreateWithFlags(&copied[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&copied[1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&done[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&done[1], cudaEventDisableTiming) != cudaSuccess) {
            if (blas) { (void) cublasDestroy(blas); blas = nullptr; }
            if (stream) { (void) cudaStreamDestroy(stream); stream = nullptr; }
            if (copy_stream) { (void) cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
            for (cudaEvent_t* ev : {&copied[0], &copied[1], &done[0], &done[1]})
                if (*ev) { (void) cudaEventDestroy(*ev); *ev = nullptr; }
            (void) cudaGetLastError();
            err = "cannot create the image encoder's streams and product handle";
            return false;
        }
        device = dev;
        return true;
    }

    struct Work {
        size_t patches, x, g, g2, act, rope, q, k, v, m_x, out, blas;
        size_t total() const { return patches + x + g + g2 + act + rope + q + k + v + m_x + out + blas; }
    };

    Work work(int tokens) const {
        const size_t m = (size_t) tokens;
        const size_t N = m * (size_t) merge * (size_t) merge;
        const size_t C = std::min<size_t>(N, kChunkRows);
        const size_t CM = std::min<size_t>(m, kMergeChunk);
        const size_t pvals = (size_t) 3 * (size_t) patch * (size_t) patch;
        const size_t g_elems = std::max<size_t>({C * (size_t) std::max(kQkv, F), CM * (size_t) std::max(proj, F_proj)});
        const size_t g2_elems = std::max<size_t>(C * (size_t) F, CM * (size_t) F_proj);
        const size_t act_elems = std::max<size_t>({C * (size_t) std::max(kE, F), CM * (size_t) std::max(proj, F_proj)});
        const size_t mx_elems = CM * (size_t) std::max(4 * kE, proj);
        return {
            up(C * pvals * sizeof(float)),
            up(N * (size_t) kE * sizeof(float)),
            up(g_elems * sizeof(float)),
            up(g2_elems * sizeof(float)),
            up(act_elems * sizeof(__nv_bfloat16)),
            up(N * (size_t) (2 * kHalfD) * sizeof(float)),
            up((size_t) kH * N * (size_t) kD * sizeof(__half)),
            up((size_t) kH * N * (size_t) kD * sizeof(__half)),
            up((size_t) kH * N * (size_t) kD * sizeof(__half)),
            up(mx_elems * sizeof(float)),
            up(m * (size_t) proj * sizeof(float)),
            kBlasWorkspace,
        };
    }

    size_t placed_weights(bool stream_mode) const {
        return stream_mode ? (o_layers + 2 * layer_bytes) : wbytes;
    }

    size_t arena_needed(int tokens) const {
        return tokens > 0 ? placed_weights(streamable) + work(tokens).total() : 0;
    }

    bool gemm_bf16(const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y, int M, int N, int K) {
        const float one = 1.f, zero = 0.f;
        return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &zero, Y,
                            CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    }

    bool gemm_f32(const float* X, const float* W, float* Y, int M, int N, int K) {
        const float one = 1.f, zero = 0.f;
        return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_32F, K, X, CUDA_R_32F, K, &zero, Y,
                            CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    }

    bool stage_mmproj(const basalt::vision::Mmproj& m, int n_embd, std::string& err, bool warm_up) {
        release();
        release_host();
        const basalt::vision::Hparams& hp = m.hp();
        if (hp.embd != kE || hp.heads != kH || hp.embd / hp.heads != kD || hp.patch != kVisionPatch ||
            hp.merge != kVisionMerge || hp.layers < 1 || hp.ffn < 1 || hp.proj < 1) {
            err = "unexpected glm5v projector hyper-parameters";
            return false;
        }
        if (n_embd > 0 && hp.proj != n_embd) {
            err = "the vision projector's width (" + std::to_string(hp.proj) + ") differs from the model's (" +
                  std::to_string(n_embd) + ")";
            return false;
        }
        const basalt::vision::TensorRef* t_mgate = m.find("mm.gate.weight");
        if (!t_mgate || t_mgate->type != 30 || t_mgate->ne.size() != 2 || t_mgate->ne[0] != hp.proj || t_mgate->ne[1] <= 0) {
            err = "tensor mm.gate.weight is missing or has an unexpected type or shape";
            return false;
        }
        layers = hp.layers;
        F = hp.ffn;
        proj = hp.proj;
        F_proj = (int) t_mgate->ne[1];
        patch = hp.patch;
        merge = hp.merge;
        if (hp.eps <= 0.f) {
            err = "unexpected glm5v projector layer_norm_epsilon";
            return false;
        }
        eps = hp.eps;
        rope_theta = hp.rope_theta > 0.f ? hp.rope_theta : kVisionRopeTheta;
        swiglu_clamp = hp.swiglu_clamp > 0.f ? hp.swiglu_clamp : 10.0f;
        for (int c = 0; c < 3; ++c) {
            mean[c] = hp.mean[c];
            stdv[c] = hp.std[c];
        }
        const int factor2 = patch * merge * patch * merge;
        min_tokens = hp.min_pixels > 0 ? std::max(1, hp.min_pixels / factor2) : kVisionMinTokens;
        const int raw_max = hp.max_pixels > 0 ? hp.max_pixels / factor2 : kVisionMaxTokens;
        max_tokens = std::max(min_tokens, raw_max);

        if (!ensure_handles(err)) return false;

        const size_t pvals = (size_t) 3 * (size_t) patch * (size_t) patch;
        size_t cur = 0;
        auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
        o_wpatch = take((size_t) kE * pvals * sizeof(float));
        o_bpatch = take((size_t) kE * sizeof(float));
        o_postw = take((size_t) kE * sizeof(float));
        o_wmerge = take((size_t) proj * (size_t) (4 * kE) * sizeof(float));
        o_bmerge = take((size_t) proj * sizeof(float));
        o_wfc = take((size_t) proj * (size_t) proj * sizeof(__nv_bfloat16));
        o_pnorm_w = take((size_t) proj * sizeof(float));
        o_pnorm_b = take((size_t) proj * sizeof(float));
        o_wmgate = take((size_t) F_proj * (size_t) proj * sizeof(__nv_bfloat16));
        o_wmup = take((size_t) F_proj * (size_t) proj * sizeof(__nv_bfloat16));
        o_wmdown = take((size_t) proj * (size_t) F_proj * sizeof(__nv_bfloat16));
        o_layers = cur;
        LO.assign(layers, {});
        for (LayerOff& y : LO) {
            y.ln1w = take((size_t) kE * sizeof(float));
            y.ln2w = take((size_t) kE * sizeof(float));
            y.qn = take((size_t) kD * sizeof(float));
            y.kn = take((size_t) kD * sizeof(float));
            y.bqkv = take((size_t) kQkv * sizeof(float));
            y.bo = take((size_t) kE * sizeof(float));
            y.bgate = take((size_t) F * sizeof(float));
            y.bup = take((size_t) F * sizeof(float));
            y.bdown = take((size_t) kE * sizeof(float));
            y.wqkv = take((size_t) kQkv * (size_t) kE * sizeof(__nv_bfloat16));
            y.wo = take((size_t) kE * (size_t) kE * sizeof(__nv_bfloat16));
            y.wgate = take((size_t) F * (size_t) kE * sizeof(__nv_bfloat16));
            y.wup = take((size_t) F * (size_t) kE * sizeof(__nv_bfloat16));
            y.wdown = take((size_t) kE * (size_t) F * sizeof(__nv_bfloat16));
        }
        layer_bytes = (cur - o_layers) / (size_t) layers;
        wbytes = cur;

        const basalt::core::OnDevice on(device);
        void* hbuf = nullptr;
        const cudaError_t pin_err = fail_pinned_weights ? cudaErrorMemoryAllocation
                                                        : cudaHostAlloc(&hbuf, wbytes, cudaHostAllocDefault);
        if (pin_err == cudaSuccess) {
            host_image = static_cast<uint8_t*>(hbuf);
            host_pinned = true;
        } else {
            (void) cudaGetLastError();
            basalt::log::warn("basalt glm5next",
                              "cannot pin %.0f MiB for the image encoder weights (%s), falling back to pageable memory",
                              (double) wbytes / 1048576.0, cudaGetErrorString(pin_err));
            host_image = static_cast<uint8_t*>(std::malloc(wbytes));
            host_pinned = false;
        }
        if (!host_image) {
            err = "out of host memory for the image encoder weights";
            release_host();
            return false;
        }
        std::memset(host_image, 0, wbytes);
        streamable = host_pinned && layers > 2;

        auto read_f32_or_bf16 = [&](const std::string& name, int64_t elems, float* dst, bool add) -> bool {
            const basalt::vision::TensorRef* t = m.find(name);
            if (!t) { err = "the projector has no tensor " + name; return false; }
            if ((t->type != 0 && t->type != 30) || t->elems() != elems) {
                err = "tensor " + name + " has an unexpected type or size";
                return false;
            }
            if (t->type == 0) {
                const float* src = static_cast<const float*>(t->data);
                if (add) for (int64_t i = 0; i < elems; ++i) dst[i] += src[i];
                else std::memcpy(dst, src, (size_t) elems * sizeof(float));
            } else {
                const uint16_t* src = static_cast<const uint16_t*>(t->data);
                if (add) for (int64_t i = 0; i < elems; ++i) dst[i] += bf16_to_f32(src[i]);
                else for (int64_t i = 0; i < elems; ++i) dst[i] = bf16_to_f32(src[i]);
            }
            return true;
        };
        auto copy_t = [&](size_t off, const std::string& name, uint32_t type, int64_t elems, size_t esize) -> bool {
            const basalt::vision::TensorRef* t = m.need(name, type, elems, err);
            if (!t) return false;
            std::memcpy(host_image + off, t->data, (size_t) elems * esize);
            return true;
        };
        auto f32 = [&](size_t off, const std::string& n, int64_t c) { return copy_t(off, n, 0, c, 4); };
        auto bf = [&](size_t off, const std::string& n, int64_t c) { return copy_t(off, n, 30, c, 2); };

        // Patch embedding: 3D conv with temporal_patch_size = 2 -> sum w0 + w1 for still images.
        bool ok = read_f32_or_bf16("v.patch_embd.weight", (int64_t) kE * (int64_t) pvals,
                                   (float*) (host_image + o_wpatch), false) &&
                  read_f32_or_bf16("v.patch_embd.weight.1", (int64_t) kE * (int64_t) pvals,
                                   (float*) (host_image + o_wpatch), true) &&
                  f32(o_bpatch, "v.patch_embd.bias", kE) &&
                  f32(o_postw, "v.post_ln.weight", kE) &&
                  read_f32_or_bf16("mm.patch_merger.weight", (int64_t) proj * (int64_t) (4 * kE),
                                   (float*) (host_image + o_wmerge), false) &&
                  f32(o_bmerge, "mm.patch_merger.bias", proj) &&
                  bf(o_wfc, "mm.model.fc.weight", (int64_t) proj * (int64_t) proj) &&
                  f32(o_pnorm_w, "mm.post_norm.weight", proj) &&
                  f32(o_pnorm_b, "mm.post_norm.bias", proj) &&
                  bf(o_wmgate, "mm.gate.weight", (int64_t) F_proj * (int64_t) proj) &&
                  bf(o_wmup, "mm.up.weight", (int64_t) F_proj * (int64_t) proj) &&
                  bf(o_wmdown, "mm.down.weight", (int64_t) proj * (int64_t) F_proj);

        for (int l = 0; ok && l < layers; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            const LayerOff& y = LO[(size_t) l];
            ok = f32(y.ln1w, p + "ln1.weight", kE) &&
                 f32(y.ln2w, p + "ln2.weight", kE) &&
                 f32(y.qn, p + "attn_q_norm.weight", kD) &&
                 f32(y.kn, p + "attn_k_norm.weight", kD) &&
                 f32(y.bqkv, p + "attn_qkv.bias", kQkv) &&
                 f32(y.bo, p + "attn_out.bias", kE) &&
                 f32(y.bgate, p + "ffn_gate.bias", F) &&
                 f32(y.bup, p + "ffn_up.bias", F) &&
                 f32(y.bdown, p + "ffn_down.bias", kE) &&
                 bf(y.wqkv, p + "attn_qkv.weight", (int64_t) kQkv * (int64_t) kE) &&
                 bf(y.wo, p + "attn_out.weight", (int64_t) kE * (int64_t) kE) &&
                 bf(y.wgate, p + "ffn_gate.weight", (int64_t) F * (int64_t) kE) &&
                 bf(y.wup, p + "ffn_up.weight", (int64_t) F * (int64_t) kE) &&
                 bf(y.wdown, p + "ffn_down.weight", (int64_t) kE * (int64_t) F);
        }
        if (!ok) {
            release_host();
            return false;
        }
        if (warm_up) {
            basalt::vision::Image gray;
            gray.w = gray.h = 224;
            gray.rgb.assign((size_t) gray.w * (size_t) gray.h * 3, 128);
            ImagePlan pl;
            std::vector<float> rows;
            int n_rows = 0;
            model::ImageGrid grid{};
            const bool wok = plan_image(gray.w, gray.h, pl, err, patch, merge, min_tokens, max_tokens) &&
                             encode_image(gray, pl, rows, n_rows, grid, err);
            release();
            if (!wok) {
                release_host();
                return false;
            }
        }
        return true;
    }

    bool reserve(const ImagePlan& plan, std::string& err) {
        if (!host_image) { err = "the image encoder weights are not staged"; return false; }
        const int tokens = plan.n_tokens();
        if (tokens <= 0 || tokens > max_tokens) {
            err = "image token count " + std::to_string(tokens) + " is outside the projector's limit (" +
                  std::to_string(max_tokens) + ")";
            return false;
        }
        if (arena && cap_tokens >= tokens) return true;
        release();

        const basalt::core::OnDevice on(device);
        const bool use_stream = streamable;
        const Work w = work(tokens);
        const size_t w_dev = placed_weights(use_stream);
        const size_t total = w_dev + w.total();
        void* base = nullptr;
        if (cudaMalloc(&base, total) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "no device memory for the image encoder (" + std::to_string((unsigned long long) (total >> 20)) + " MiB)";
            return false;
        }
        arena = static_cast<uint8_t*>(base);
        arena_bytes = total;
        dev_weight_bytes = w_dev;
        cap_tokens = tokens;
        layerwise = use_stream;

        auto at = [&](size_t off) { return arena + off; };
        wpatch = (float*) at(o_wpatch);
        bpatch = (float*) at(o_bpatch);
        postw = (float*) at(o_postw);
        wmerge = (float*) at(o_wmerge);
        bmerge = (float*) at(o_bmerge);
        wfc = (__nv_bfloat16*) at(o_wfc);
        pnorm_w = (float*) at(o_pnorm_w);
        pnorm_b = (float*) at(o_pnorm_b);
        wmgate = (__nv_bfloat16*) at(o_wmgate);
        wmup = (__nv_bfloat16*) at(o_wmup);
        wmdown = (__nv_bfloat16*) at(o_wmdown);

        L.resize(layerwise ? 2 : layers);
        for (int i = 0; i < (int) L.size(); ++i) {
            LayerOff o = LO[(size_t) (layerwise ? 0 : i)];
            if (layerwise) {
                for (size_t* f : {&o.ln1w, &o.ln2w, &o.qn, &o.kn, &o.bqkv, &o.bo, &o.bgate, &o.bup, &o.bdown,
                                  &o.wqkv, &o.wo, &o.wgate, &o.wup, &o.wdown})
                    *f += (size_t) i * layer_bytes;
            }
            Layer& y = L[(size_t) i];
            y.ln1w = (float*) at(o.ln1w);
            y.ln2w = (float*) at(o.ln2w);
            y.qn = (float*) at(o.qn);
            y.kn = (float*) at(o.kn);
            y.bqkv = (float*) at(o.bqkv);
            y.bo = (float*) at(o.bo);
            y.bgate = (float*) at(o.bgate);
            y.bup = (float*) at(o.bup);
            y.bdown = (float*) at(o.bdown);
            y.wqkv = (__nv_bfloat16*) at(o.wqkv);
            y.wo = (__nv_bfloat16*) at(o.wo);
            y.wgate = (__nv_bfloat16*) at(o.wgate);
            y.wup = (__nv_bfloat16*) at(o.wup);
            y.wdown = (__nv_bfloat16*) at(o.wdown);
        }

        size_t cur = w_dev;
        auto next = [&](size_t n) { uint8_t* p = at(cur); cur += n; return p; };
        d_patches = (float*) next(w.patches);
        x = (float*) next(w.x);
        g = (float*) next(w.g);
        g2 = (float*) next(w.g2);
        act = (__nv_bfloat16*) next(w.act);
        rope = (float*) next(w.rope);
        qh = (__half*) next(w.q);
        kh = (__half*) next(w.k);
        vh = (__half*) next(w.v);
        m_x = (float*) next(w.m_x);
        d_out = (float*) next(w.out);
        uint8_t* ws = next(w.blas);

        const size_t upload_bytes = layerwise ? o_layers : wbytes;
        if (cublasSetWorkspace(blas, ws, w.blas) != CUBLAS_STATUS_SUCCESS ||
            cudaMemcpyAsync(arena, host_image, upload_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            (void) cudaGetLastError();
            release();
            err = "cannot upload the image encoder weights";
            return false;
        }
        return true;
    }

    bool encode_patches(const std::vector<float>& patches, const ImagePlan& plan, std::vector<float>& out,
                        std::string& err) {
        if (!host_image) { err = "started without --vision"; return false; }
        const int n = plan.n_patches(), m = plan.n_tokens();
        const size_t pvals = (size_t) 3 * (size_t) patch * (size_t) patch;
        if (n <= 0 || m <= 0 || plan.patch != patch || plan.merge != merge || plan.gx <= 0 || plan.gy <= 0 ||
            plan.gx % merge != 0 || plan.gy % merge != 0 || plan.ow * merge != plan.gx || plan.oh * merge != plan.gy ||
            patches.size() != (size_t) n * pvals) {
            err = "patch rows do not match the image plan";
            return false;
        }
        if (!reserve(plan, err)) return false;

        const basalt::core::OnDevice on(device);
        StreamSyncOnFail guard{stream, layerwise ? copy_stream : nullptr};

        // 1. Patch embedding (chunked FP32 GEMM + bias) -> x[n][kE]
        for (int r0 = 0; r0 < n; r0 += kChunkRows) {
            const int c = std::min(kChunkRows, n - r0);
            if (cudaMemcpyAsync(d_patches, patches.data() + (size_t) r0 * pvals, (size_t) c * pvals * sizeof(float),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                err = std::string("patch upload failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (!gemm_f32(d_patches, wpatch, x + (size_t) r0 * kE, c, kE, (int) pvals)) {
                err = "patch embedding product failed";
                return false;
            }
            k_bias_add<<<blocks((size_t) c * kE), 256, 0, stream>>>(x + (size_t) r0 * kE, bpatch, (size_t) c * kE, kE);
        }

        // 2. 2D axial RoPE table [n][64]
        k_rope_table<<<blocks((size_t) n), 256, 0, stream>>>(rope, n, plan.gx, merge, rope_theta);

        // 3. ViT layers (2-layer async streaming when layerwise)
        auto issue = [&](int l) -> bool {
            const int sl = l & 1;
            return cudaStreamWaitEvent(copy_stream, done[sl], 0) == cudaSuccess &&
                   cudaMemcpyAsync(arena + o_layers + (size_t) sl * layer_bytes,
                                   host_image + o_layers + (size_t) l * layer_bytes, layer_bytes,
                                   cudaMemcpyHostToDevice, copy_stream) == cudaSuccess &&
                   cudaEventRecord(copied[sl], copy_stream) == cudaSuccess;
        };
        if (layerwise) {
            for (int l = 0; l < std::min(layers, 2); ++l) {
                if (!issue(l)) {
                    err = "vision layer prefetch failed";
                    return false;
                }
            }
        }
        const float scale_log2 = (1.0f / std::sqrt((float) kD)) * 1.4426950408889634f;
        for (int l = 0; l < layers; ++l) {
            basalt::core::progress_beat();
            if (layerwise && cudaStreamWaitEvent(stream, copied[l & 1], 0) != cudaSuccess) {
                err = "vision layer wait failed";
                return false;
            }
            const Layer& y = L[(size_t) (layerwise ? (l & 1) : l)];

            // Pass A: norm1 -> QKV + bias -> per-head Q/K RMSNorm -> 2D RoPE -> head-major FP16 Q/K/V
            for (int r0 = 0; r0 < n; r0 += kChunkRows) {
                const int c = std::min(kChunkRows, n - r0);
                k_rmsnorm<<<c, 256, 0, stream>>>(x + (size_t) r0 * kE, y.ln1w, act, nullptr, kE, eps);
                if (!gemm_bf16(act, y.wqkv, g, c, kQkv, kE)) {
                    err = "vision QKV product failed";
                    return false;
                }
                k_qkv_norm_rope<<<dim3((unsigned) c, (unsigned) kH), 32, 0, stream>>>(
                    g, y.bqkv, y.qn, y.kn, rope, qh, kh, vh, n, r0, eps);
            }

            // Pass B: FlashAttention -> O + bias + residual -> norm2 -> clamped SwiGLU MLP + residual
            for (int r0 = 0; r0 < n; r0 += kChunkRows) {
                const int c = std::min(kChunkRows, n - r0);
                float* xr = x + (size_t) r0 * kE;
                const dim3 agrid((unsigned) ((c + ::basalt::vision::attention::BQ - 1) / ::basalt::vision::attention::BQ),
                                 (unsigned) kH);
                k_attn_glm5v<<<agrid, 128, 0, stream>>>(qh, kh, vh, act, n, r0, r0 + c, scale_log2);
                if (!gemm_bf16(act, y.wo, g, c, kE, kE)) {
                    err = "vision attention output product failed";
                    return false;
                }
                k_bias_residual<<<blocks((size_t) c * kE), 256, 0, stream>>>(xr, g, y.bo, (size_t) c * kE, kE);

                k_rmsnorm<<<c, 256, 0, stream>>>(xr, y.ln2w, act, nullptr, kE, eps);
                if (!gemm_bf16(act, y.wgate, g, c, F, kE) || !gemm_bf16(act, y.wup, g2, c, F, kE)) {
                    err = "vision FFN gate/up product failed";
                    return false;
                }
                k_clamped_swiglu<<<blocks((size_t) c * F), 256, 0, stream>>>(
                    g, g2, y.bgate, y.bup, act, (size_t) c * F, F, swiglu_clamp);
                if (!gemm_bf16(act, y.wdown, g, c, kE, F)) {
                    err = "vision FFN down product failed";
                    return false;
                }
                k_bias_residual<<<blocks((size_t) c * kE), 256, 0, stream>>>(xr, g, y.bdown, (size_t) c * kE, kE);
            }

            if (layerwise) {
                if (cudaEventRecord(done[l & 1], stream) != cudaSuccess || (l + 2 < layers && !issue(l + 2))) {
                    err = "vision layer stream advance failed";
                    return false;
                }
            }
        }

        // 4. Post-ViT RMSNorm in place on x[n][kE]
        for (int r0 = 0; r0 < n; r0 += kChunkRows) {
            const int c = std::min(kChunkRows, n - r0);
            float* xr = x + (size_t) r0 * kE;
            k_rmsnorm<<<c, 256, 0, stream>>>(xr, postw, nullptr, xr, kE, eps);
        }

        // 5. Spatial downsample (Conv2d 2x2) + PatchMerger (fc -> LayerNorm(1e-5) -> GELU_erf -> clamped SwiGLU -> down)
        for (int m0 = 0; m0 < m; m0 += kMergeChunk) {
            const int cm = std::min(kMergeChunk, m - m0);
            k_merge_permute<<<blocks((size_t) cm * (4 * kE)), 256, 0, stream>>>(
                x + (size_t) m0 * 4 * kE, m_x, cm);
            if (!gemm_f32(m_x, wmerge, g, cm, proj, 4 * kE)) {
                err = "vision patch merger downsample product failed";
                return false;
            }
            k_bias_add<<<blocks((size_t) cm * proj), 256, 0, stream>>>(g, bmerge, (size_t) cm * proj, proj);
            k_to_bf16<<<blocks((size_t) cm * proj), 256, 0, stream>>>(g, act, (size_t) cm * proj);
            if (!gemm_bf16(act, wfc, m_x, cm, proj, proj)) {
                err = "vision merger fc product failed";
                return false;
            }
            k_layernorm_gelu_bf16<<<cm, 256, 0, stream>>>(m_x, pnorm_w, pnorm_b, act, proj, 1e-5f);
            if (!gemm_bf16(act, wmgate, g, cm, F_proj, proj) || !gemm_bf16(act, wmup, g2, cm, F_proj, proj)) {
                err = "vision merger gate/up product failed";
                return false;
            }
            k_clamped_swiglu<<<blocks((size_t) cm * F_proj), 256, 0, stream>>>(
                g, g2, nullptr, nullptr, act, (size_t) cm * F_proj, F_proj, swiglu_clamp);
            if (!gemm_bf16(act, wmdown, d_out + (size_t) m0 * proj, cm, proj, F_proj)) {
                err = "vision merger down product failed";
                return false;
            }
        }

        out.resize((size_t) m * (size_t) proj);
        cudaError_t ce = cudaMemcpyAsync(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
        if (ce == cudaSuccess) ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("vision encode failed: ") + cudaGetErrorString(ce);
            return false;
        }
        guard.ok = true;
        return true;
    }

    bool encode_image(const basalt::vision::Image& img, const ImagePlan& plan, std::vector<float>& rows, int& n_rows,
                      model::ImageGrid& grid, std::string& err) {
        std::vector<float> patches;
        image_patches(img, plan, mean, stdv, patches);
        if (!encode_patches(patches, plan, rows, err)) return false;
        n_rows = plan.n_tokens();
        grid = {plan.ow, plan.oh, plan.target_w, plan.target_h};
        return true;
    }
};

VisionEncoder::VisionEncoder() : impl_(new Impl) {}
VisionEncoder::~VisionEncoder() = default;

bool VisionEncoder::stage(const core::FileRange& section, int n_embd, std::string& err) {
    if (section.empty() || section.bytes == 0) {
        err = "--vision needs the pack's vision/mmproj section (convert with --mmproj)";
        return false;
    }
    basalt::vision::Mmproj mp;
    if (!mp.open(section, err, kVisionProjector)) return false;
    const bool ok = impl_->stage_mmproj(mp, n_embd, err, /*warm_up=*/true);
    mp.release();
    return ok;
}

bool VisionEncoder::stage_mmproj(const basalt::vision::Mmproj& mp, int n_embd, std::string& err, bool warm_up) {
    return impl_->stage_mmproj(mp, n_embd, err, warm_up);
}

bool VisionEncoder::staged() const { return impl_->host_image != nullptr; }
size_t VisionEncoder::weights_bytes() const { return impl_->wbytes; }
bool VisionEncoder::weights_pinned() const { return impl_->host_pinned; }
bool VisionEncoder::streamable() const { return impl_->streamable; }
bool VisionEncoder::layers_streamed() const { return impl_->layerwise; }
size_t VisionEncoder::device_weight_bytes() const { return impl_->dev_weight_bytes; }
int VisionEncoder::width() const { return impl_->proj; }
void VisionEncoder::set_fail_pinned_weights(bool fail) { impl_->fail_pinned_weights = fail; }

bool VisionEncoder::plan_for(int w, int h, ImagePlan& plan, std::string& err) const {
    if (!staged()) { err = "started without --vision"; return false; }
    return plan_image(w, h, plan, err, impl_->patch, impl_->merge, impl_->min_tokens, impl_->max_tokens);
}

bool VisionEncoder::needs_region(const ImagePlan& plan) const {
    return !impl_->arena || impl_->cap_tokens < plan.n_tokens();
}

size_t VisionEncoder::region_bytes(const ImagePlan& plan) const {
    return staged() ? impl_->arena_needed(plan.n_tokens()) : 0;
}

bool VisionEncoder::reserve(const ImagePlan& plan, std::string& err) { return impl_->reserve(plan, err); }

bool VisionEncoder::encode(const basalt::vision::Image& img, const ImagePlan& plan, std::vector<float>& rows,
                           int& n_rows, model::ImageGrid& grid, std::string& err) {
    return impl_->encode_image(img, plan, rows, n_rows, grid, err);
}

bool VisionEncoder::encode_patches(const std::vector<float>& patches, const ImagePlan& plan, std::vector<float>& rows,
                                   std::string& err) {
    return impl_->encode_patches(patches, plan, rows, err);
}

void VisionEncoder::release() { impl_->release(); }

}  // namespace basalt::models::glm5next
