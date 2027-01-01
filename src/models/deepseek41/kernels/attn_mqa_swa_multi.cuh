// src/models/deepseek41/kernels/attn_mqa_swa_multi.cuh - Single-launch multi-conversation SWA attention kernels
// (gather -> kv_write -> single-launch TC attention -> scatter-commit) included by attn_mqa.cu so all attention
// kernels stay in one CUDA module.
//
// Design adapted from Project Maya 1.2.16 (MIT).
#pragma once

namespace basalt::models::deepseek41 {
namespace {

constexpr int kSwaCopyThreads = 64;

__device__ __forceinline__ int swa_row_bytes(LatentType t) {
    return t == LatentType::Fp8 ? kWinRowBytes : kAttnHeadDim * 2;
}

// Gather min(win, p0) prior ring entries for each run right-aligned into scratch[e0 + win - hist .. e0 + win).
__global__ void __launch_bounds__(kSwaCopyThreads) swa_multi_gather_kernel(SwaMultiKvArgs a) {
    const int k = (int) blockIdx.x;
    const int u = (int) blockIdx.y;
    if (u >= a.n_runs) return;
    const SwaMultiRun& run = a.runs[u];
    const int64_t hist = run.p0 < a.win ? run.p0 : a.win;
    if (k >= hist) return;
    const int64_t p = run.p0 - hist + k;
    int slot = (int) (p % a.win_cap);
    if (slot < 0) slot += a.win_cap;
    const int dst_row = run.e0 + (a.win - (int) hist) + k;
    const int rb = swa_row_bytes(a.win_type);
    const int n_u4 = rb >> 4;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(run.ring + (size_t) slot * rb);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(a.scratch + (size_t) dst_row * rb);
    for (int i = (int) threadIdx.x; i < n_u4; i += kSwaCopyThreads) dst[i] = src[i];
}

// Project kv_raw[t][512] -> RMSNorm -> RoPE -> pack directly into scratch[a.dst[t]] (bitwise identical to kv_window).
__global__ void __launch_bounds__(kLatent)
swa_multi_kv_write_kernel(const float* __restrict__ raw, const float* __restrict__ norm_w,
                          const int32_t* __restrict__ pos, float eps, const float* __restrict__ freq,
                          SwaMultiKvArgs a) {
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int t = (int) blockIdx.x;
    const int c = (int) threadIdx.x;
    const float v = raw[(size_t) t * kLatent + c];
    float wsum = v * v;
#pragma unroll
    for (int m = 16; m; m >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, m);
    const int lane = c & 31, warp = c >> 5;
    if (lane == 0) red[warp] = wsum;
    __syncthreads();
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < (kLatent >> 5); ++i) ss += red[i];
    const float r = 1.0f / sqrtf(ss / kLatent + eps);
    const float y = v * r * norm_w[c];
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatent - kRopeDim) {
        const int pair = (c - (kLatent - kRopeDim)) >> 1;
        float x0 = sh[kLatent - kRopeDim + 2 * pair];
        float x1 = sh[kLatent - kRopeDim + 2 * pair + 1];
        float s_ang, c_ang;
        sincosf((float) pos[t] * freq[pair], &s_ang, &c_ang);
        const float rx0 = x0 * c_ang - x1 * s_ang;
        const float rx1 = x0 * s_ang + x1 * c_ang;
        o = (c & 1) ? rx1 : rx0;
    }
    const size_t dst_row = (size_t) a.dst[t];
    if (a.win_type == LatentType::Fp8) {
        rows::put_fp8(o, c, kLatent, a.scratch + dst_row * kWinRowBytes);
    } else {
        reinterpret_cast<__half*>(a.scratch)[dst_row * kLatent + c] = __float2half(o);
    }
}

// Scatter-commit each batch row's newly written scratch KV row back into its conversation's ring.
__global__ void __launch_bounds__(kSwaCopyThreads) swa_multi_scatter_kernel(SwaMultiKvArgs a) {
    const int t = (int) blockIdx.x;
    if (t >= a.n_rows) return;
    const SwaMultiRun& run = a.runs[a.row_run[t]];
    const int64_t p = run.p0 + (int64_t) (t - run.r0);
    int slot = (int) (p % a.win_cap);
    if (slot < 0) slot += a.win_cap;
    const int rb = swa_row_bytes(a.win_type);
    const int n_u4 = rb >> 4;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(a.scratch + (size_t) a.dst[t] * rb);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(run.ring + (size_t) slot * rb);
    for (int i = (int) threadIdx.x; i < n_u4; i += kSwaCopyThreads) dst[i] = src[i];
}

// Single-launch multi-conversation SWA attention (16 heads x up to 128 contiguous scratch KV keys per block).
// Runs online softmax over all nwin[t] <= 128 keys in 16-key TC sub-chunks, folds in the attention sink,
// applies inverse RoPE in-register on warp 7, and writes F32 and/or Q8_1 outputs directly with zero workspace.
template <bool kPacked, bool kWriteF32, bool kWriteQ8>
__global__ void __launch_bounds__(kBlockThreads, 2) mqa_swa_multi_tc_kernel(SwaMultiAttnArgs a) {
    union Smem {
        struct {
            alignas(128) uint16_t qh[kTcHeads * kTcLd];
            alignas(128) uint16_t ks[kTcTile * kTcLd];
            alignas(128) uint16_t ph[kTcHeads * kTcPLd];
            float sp[4 * kTcHeads * kTcTile];
            float alpha_s[kTcHeads];
            int row_ok[kTcTile];
        } attn;
        alignas(128) float q8_stage[kTcHeads * kAttnHeadDim];
    };
    __shared__ Smem sm;

    const int g = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int head0 = g * kTcHeads;
    const int w0 = a.win0[t];
    const int nw = a.nwin[t];
    const int n_sub = (nw + kTcTile - 1) / kTcTile;

    const int w = tid >> 5, lane = tid & 31;
    const int id = lane >> 3, r8 = lane & 7;
    const int cp = w & 1;
    const int kh = w >> 1;
    const int dq = w;
    const int c_load = tid >> 4, l16 = tid & 15;
    const uint8_t* __restrict__ base = static_cast<const uint8_t*>(a.scratch_kv);

    auto load_row_raw = [&](int r, uint4& u0, uint4& u1, uint4& u2, uint4& u3, uint32_t& sc) {
        if (r < 0) return;
        if constexpr (kPacked) {
            const uint8_t* row = base + (size_t) r * kWinRowBytes;
            u0 = reinterpret_cast<const uint4*>(row)[l16 * 2];
            u1 = reinterpret_cast<const uint4*>(row)[l16 * 2 + 1];
            sc = row[kLatent + l16];
        } else {
            const uint4* src = reinterpret_cast<const uint4*>(base + (size_t) r * kAttnHeadDim * 2) + l16 * 4;
            u0 = src[0];
            u1 = src[1];
            u2 = src[2];
            u3 = src[3];
        }
    };

    auto store_ks = [&](int r, const uint4& u0, const uint4& u1, const uint4& u2, const uint4& u3, uint32_t sc) {
        uint16_t* dst = sm.attn.ks + c_load * kTcLd + l16 * 32;
        if (r >= 0) {
            if constexpr (kPacked) {
                const __half2 hs = __float2half2_rn(rows::ue8m0_value(sc));
                *reinterpret_cast<uint4*>(dst) = e4m3x8_to_h8(u0.x, u0.y, hs);
                *reinterpret_cast<uint4*>(dst + 8) = e4m3x8_to_h8(u0.z, u0.w, hs);
                *reinterpret_cast<uint4*>(dst + 16) = e4m3x8_to_h8(u1.x, u1.y, hs);
                *reinterpret_cast<uint4*>(dst + 24) = e4m3x8_to_h8(u1.z, u1.w, hs);
            } else {
                *reinterpret_cast<uint4*>(dst) = u0;
                *reinterpret_cast<uint4*>(dst + 8) = u1;
                *reinterpret_cast<uint4*>(dst + 16) = u2;
                *reinterpret_cast<uint4*>(dst + 24) = u3;
            }
        } else {
            const uint4 z = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(dst) = z;
            *reinterpret_cast<uint4*>(dst + 8) = z;
            *reinterpret_cast<uint4*>(dst + 16) = z;
            *reinterpret_cast<uint4*>(dst + 24) = z;
        }
    };

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    const int h_sm = w * 2 + (lane >> 4), k16 = lane & 15;
    float m_reg = -INFINITY, l_reg = 0.f;

    if (n_sub > 0) {
        int r_cur = (c_load < nw) ? (w0 + c_load) : -1;
        uint4 u0_cur{}, u1_cur{}, u2_cur{}, u3_cur{};
        uint32_t sc_cur = 0;
        load_row_raw(r_cur, u0_cur, u1_cur, u2_cur, u3_cur, sc_cur);

        const float4* qg4 = reinterpret_cast<const float4*>(a.q + ((size_t) t * kAttnHeads + head0) * kAttnHeadDim);
#pragma unroll
        for (int i = tid; i < kTcHeads * (kAttnHeadDim / 4); i += kBlockThreads) {
            const float4 v = qg4[i];
            const __half2 h01 = __floats2half2_rn(v.x * a.scale, v.y * a.scale);
            const __half2 h23 = __floats2half2_rn(v.z * a.scale, v.w * a.scale);
            const int h = i >> 7, e4 = i & 127;
            *reinterpret_cast<uint2*>(sm.attn.qh + h * kTcLd + e4 * 4) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }

#pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            if (sub > 0) __syncthreads();
            if (l16 == 0) sm.attn.row_ok[c_load] = r_cur >= 0 ? 1 : 0;
            store_ks(r_cur, u0_cur, u1_cur, u2_cur, u3_cur, sc_cur);

            if (sub + 1 < n_sub) {
                const int next_k = (sub + 1) * kTcTile + c_load;
                r_cur = (next_k < nw) ? (w0 + next_k) : -1;
                load_row_raw(r_cur, u0_cur, u1_cur, u2_cur, u3_cur, sc_cur);
            }
            __syncthreads();

            {
                float cf[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int kb = kh * 128 + kk * 32;
                    uint32_t b[4], ah0[4], ah1[4];
                    ldsm4(b, sm.attn.ks + (cp * 8 + r8) * kTcLd + kb + id * 8);
                    ldsm4(ah0, sm.attn.qh + ((id & 1) * 8 + r8) * kTcLd + kb + (id >> 1) * 8);
                    ldsm4(ah1, sm.attn.qh + ((id & 1) * 8 + r8) * kTcLd + kb + 16 + (id >> 1) * 8);
                    uint32_t ch[2] = {0u, 0u};
                    mma16816_hacc(ch, ah0, b[0], b[1]);
                    mma16816_hacc(ch, ah1, b[2], b[3]);
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ch[0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ch[1]));
                    cf[0] += f0.x; cf[1] += f0.y; cf[2] += f1.x; cf[3] += f1.y;
                }
                const int row = lane >> 2;
                const int col = cp * 8 + (lane & 3) * 2;
                sm.attn.sp[(kh * kTcHeads + row) * kTcTile + col] = cf[0];
                sm.attn.sp[(kh * kTcHeads + row) * kTcTile + col + 1] = cf[1];
                sm.attn.sp[(kh * kTcHeads + row + 8) * kTcTile + col] = cf[2];
                sm.attn.sp[(kh * kTcHeads + row + 8) * kTcTile + col + 1] = cf[3];
            }
            __syncthreads();

            {
                const bool valid = sm.attn.row_ok[k16] != 0;
                const float sc = valid ? ((sm.attn.sp[h_sm * kTcTile + k16] +
                                           sm.attn.sp[(kTcHeads + h_sm) * kTcTile + k16]) +
                                          (sm.attn.sp[(2 * kTcHeads + h_sm) * kTcTile + k16] +
                                           sm.attn.sp[(3 * kTcHeads + h_sm) * kTcTile + k16]))
                                       : -INFINITY;
                float mx = sc;
#pragma unroll
                for (int o = 8; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float nm = fmaxf(m_reg, mx);
                const float alpha = m_reg == -INFINITY ? 0.f : __expf(m_reg - nm);
                const float p = valid ? __expf(sc - nm) : 0.f;
                float sum = p;
#pragma unroll
                for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                l_reg = l_reg * alpha + sum;
                m_reg = nm;
                sm.attn.ph[h_sm * kTcPLd + k16] = __half_as_ushort(__float2half_rn(p));
                if (k16 == 0) sm.attn.alpha_s[h_sm] = alpha;
            }
            __syncthreads();

            {
                const float a0 = sm.attn.alpha_s[lane >> 2], a1 = sm.attn.alpha_s[(lane >> 2) + 8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[j][0] *= a0; acc[j][1] *= a0;
                    acc[j][2] *= a1; acc[j][3] *= a1;
                }
                uint32_t ah[4];
                ldsm4(ah, sm.attn.ph + ((id & 1) * 8 + r8) * kTcPLd + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    uint32_t b[4];
                    ldsm4t(b, sm.attn.ks + ((id & 1) * 8 + r8) * kTcLd + dq * 64 + jj * 16 + (id >> 1) * 8);
                    uint32_t d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
                    mma16816_hacc(d0, ah, b[0], b[1]);
                    mma16816_hacc(d1, ah, b[2], b[3]);
                    const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&d0[0]));
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&d0[1]));
                    acc[2 * jj][0] += f00.x; acc[2 * jj][1] += f00.y;
                    acc[2 * jj][2] += f01.x; acc[2 * jj][3] += f01.y;
                    const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&d1[0]));
                    const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&d1[1]));
                    acc[2 * jj + 1][0] += f10.x; acc[2 * jj + 1][1] += f10.y;
                    acc[2 * jj + 1][2] += f11.x; acc[2 * jj + 1][3] += f11.y;
                }
            }
        }
    }

    // Fold in attention sink, normalize, and apply inverse RoPE in-register.
    if (k16 == 0) {
        const float sink = a.sinks[head0 + h_sm];
        const float M = fmaxf(m_reg, sink);
        const float e_o = m_reg == -INFINITY ? 0.f : expf(m_reg - M);
        const float denom = fmaf(l_reg, e_o, expf(sink - M));
        sm.attn.alpha_s[h_sm] = e_o / denom;
    }
    __syncthreads();

    const int row0 = lane >> 2, row1 = row0 + 8;
    const float s0 = sm.attn.alpha_s[row0], s1 = sm.attn.alpha_s[row1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j][0] *= s0; acc[j][1] *= s0;
        acc[j][2] *= s1; acc[j][3] *= s1;
    }

    if (dq == 7) {
        const float p_tok = (float) a.qpos[t];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int pair = (j * 8 + (lane & 3) * 2) >> 1;
            rotate_pair(acc[j][0], acc[j][1], p_tok, a.rope.step[pair], a.rope.mscale, true);
            rotate_pair(acc[j][2], acc[j][3], p_tok, a.rope.step[pair], a.rope.mscale, true);
        }
    }

    if constexpr (kWriteF32) {
        float* o_base = a.out + ((size_t) t * kAttnHeads + head0) * kAttnHeadDim;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = dq * 64 + j * 8 + (lane & 3) * 2;
            *reinterpret_cast<float2*>(o_base + (size_t) row0 * kAttnHeadDim + col) = make_float2(acc[j][0], acc[j][1]);
            *reinterpret_cast<float2*>(o_base + (size_t) row1 * kAttnHeadDim + col) = make_float2(acc[j][2], acc[j][3]);
        }
    }

    if constexpr (kWriteQ8) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = dq * 64 + j * 8 + (lane & 3) * 2;
            *reinterpret_cast<float2*>(sm.q8_stage + (size_t) row0 * kAttnHeadDim + col) = make_float2(acc[j][0], acc[j][1]);
            *reinterpret_cast<float2*>(sm.q8_stage + (size_t) row1 * kAttnHeadDim + col) = make_float2(acc[j][2], acc[j][3]);
        }
        __syncthreads();
        auto* xq = static_cast<kernels::Q81Fm*>(a.xq_out);
        const size_t head_base = (size_t) t * kAttnHeads + head0;
        const int blk = tid >> 4;
        const int l16_q = tid & 15;
#pragma unroll
        for (int h = 0; h < kTcHeads; ++h) {
            const float2 v = reinterpret_cast<const float2*>(sm.q8_stage + (size_t) h * kAttnHeadDim)[tid];
            q8_1_store_pair_fm(v.x, v.y, xq, (head_base + (size_t) h) * (kAttnHeadDim / 32) + (size_t) blk, l16_q);
        }
    }
}

void validate_swa_kv_args(const SwaMultiKvArgs& a, const char* fn) {
    if (a.n_rows < 1 || a.n_rows > kSwaMultiMaxRows || a.n_runs < 1 || a.n_runs > kSwaMultiMaxRows)
        basalt::throw_invalid("%s: bad row/run count", fn);
    if (a.win < 1 || a.win > kAttnWindow || a.win_cap < 1 || !a.scratch)
        basalt::throw_invalid("%s: bad window or scratch", fn);
    if (a.win_type != LatentType::Fp8 && a.win_type != LatentType::F16)
        basalt::throw_invalid("%s: win_type must be Fp8 or F16", fn);
    for (int u = 0; u < a.n_runs; ++u) {
        if (!a.runs[u].ring || a.runs[u].n < 1 || a.runs[u].p0 < 0 || a.runs[u].e0 < 0 ||
            a.runs[u].e0 + a.win + a.runs[u].n > kSwaMultiScratchRows)
            basalt::throw_invalid("%s: bad run", fn);
    }
    for (int r = 0; r < a.n_rows; ++r) {
        if (a.row_run[r] >= a.n_runs || a.dst[r] < 0 || a.dst[r] >= kSwaMultiScratchRows)
            basalt::throw_invalid("%s: bad row dst/run", fn);
    }
}

template <bool kPacked>
void launch_swa_multi_tc(const SwaMultiAttnArgs& a, cudaStream_t s) {
    const dim3 g(kAttnHeads / kTcHeads, a.n_rows);
    if (a.out && a.xq_out)
        mqa_swa_multi_tc_kernel<kPacked, true, true><<<g, kBlockThreads, 0, s>>>(a);
    else if (a.xq_out)
        mqa_swa_multi_tc_kernel<kPacked, false, true><<<g, kBlockThreads, 0, s>>>(a);
    else
        mqa_swa_multi_tc_kernel<kPacked, true, false><<<g, kBlockThreads, 0, s>>>(a);
    check_launch("mqa_swa_multi_tc");
}

}  // namespace

void swa_multi_gather(const SwaMultiKvArgs& a, void* stream) {
    validate_swa_kv_args(a, "swa_multi_gather");
    swa_multi_gather_kernel<<<dim3(a.win, a.n_runs), kSwaCopyThreads, 0, (cudaStream_t) stream>>>(a);
    check_launch("swa_multi_gather");
}

void swa_multi_kv_write(const float* kv_raw, const float* norm_w, const int32_t* pos, int n_rows, float rms_eps,
                        const float* rope_freq, const SwaMultiKvArgs& a, void* stream) {
    validate_swa_kv_args(a, "swa_multi_kv_write");
    if (n_rows != a.n_rows) basalt::throw_invalid("swa_multi_kv_write: n_rows mismatch");
    swa_multi_kv_write_kernel<<<n_rows, kLatent, 0, (cudaStream_t) stream>>>(kv_raw, norm_w, pos, rms_eps, rope_freq, a);
    check_launch("swa_multi_kv_write");
}

void swa_multi_attn(const SwaMultiAttnArgs& a, void* stream) {
    if (a.n_rows < 1 || a.n_rows > kSwaMultiMaxRows) basalt::throw_invalid("swa_multi_attn: n_rows");
    if (!a.q || !a.scratch_kv || !a.sinks || !a.qpos) basalt::throw_invalid("swa_multi_attn: null inputs");
    if (!a.out && !a.xq_out) basalt::throw_invalid("swa_multi_attn: null outputs");
    for (int r = 0; r < a.n_rows; ++r) {
        if (a.nwin[r] < 0 || a.nwin[r] > kAttnWindow || a.win0[r] < 0 || a.win0[r] + a.nwin[r] > kSwaMultiScratchRows)
            basalt::throw_invalid("swa_multi_attn: bad window bounds");
    }
    cudaStream_t s = (cudaStream_t) stream;
    if (a.win_type == LatentType::Fp8) launch_swa_multi_tc<true>(a, s);
    else if (a.win_type == LatentType::F16) launch_swa_multi_tc<false>(a, s);
    else basalt::throw_invalid("swa_multi_attn: win_type must be Fp8 or F16");
}

void swa_multi_scatter(const SwaMultiKvArgs& a, void* stream) {
    validate_swa_kv_args(a, "swa_multi_scatter");
    swa_multi_scatter_kernel<<<a.n_rows, kSwaCopyThreads, 0, (cudaStream_t) stream>>>(a);
    check_launch("swa_multi_scatter");
}

}  // namespace basalt::models::deepseek41
