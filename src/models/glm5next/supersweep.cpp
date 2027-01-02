// src/models/glm5next/supersweep.cpp - Host-Pinned Layer-Major MoE Prefill (SuperSweep-LM).
//
// Inverts multi-chunk prefill from chunk-major (M cold expert sweeps per layer) to layer-major (1 cold expert sweep
// per layer). Phase A runs causal attention, FFN pre-norm, router, and shared experts across all M chunks in strict
// causal order; Phase B builds one global CSR across all N * K pairs and sweeps every active expert once; the next
// layer's Phase A fuses the previous layer's FFN hc_post on GPU to avoid extra residual H2D/D2H round-trips.
#include "models/glm5next/forward.hpp"
#include "models/glm5next/forward_scratch.hpp"
#include "models/glm5next/kernels/expert_sum.hpp"
#include "models/glm5next/model.hpp"
#include "models/glm5next/prompt_moe.hpp"
#include "models/glm5next/session.hpp"
#include "models/glm5next/supersweep_plan.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::glm5next {

namespace {

namespace mmq = basalt::prefill::mmq;
constexpr int kHcCoef = kernels::kHcCoef;
constexpr int kHcMult = kernels::kHcMult;

/// RAII host-pinned buffers allocated for the duration of one SuperSweep-LM prefill call.
struct SuperSweepHost {
    float* res = nullptr;         // [N, 4, E] 4-stream FP32 residual
    float* x_moe = nullptr;       // [N, E] FFN input activations
    float* ffn_out = nullptr;     // [N, E] FFN routed + shared output
    float* shared = nullptr;      // [N, E] shared expert output (null when no shared experts)
    float* coef_f = nullptr;      // [N, 24] mHC FFN coefficients
    int32_t* ids = nullptr;       // [N, K] router expert ids
    float* w = nullptr;           // [N, K] router weights
    int32_t* tok_stage[kPromptStages] = {};
    float* w_stage[kPromptStages] = {};
    float* x_stage = nullptr;     // [C, E] streaming gather staging (when !gpu_xq)
    float* out_stage = nullptr;   // [C, E] streaming output staging (when !gpu_acc)
    cudaStream_t sync_stream = nullptr;

    ~SuperSweepHost() { release(); }

    void release() {
        if (sync_stream) {
            cudaStreamSynchronize(sync_stream);
            sync_stream = nullptr;
        }
        auto free_h = [](auto*& p) {
            if (p) cudaFreeHost(p);
            p = nullptr;
        };
        free_h(res);
        free_h(x_moe);
        free_h(ffn_out);
        free_h(shared);
        free_h(coef_f);
        free_h(ids);
        free_h(w);
        for (int i = 0; i < kPromptStages; ++i) {
            free_h(tok_stage[i]);
            free_h(w_stage[i]);
        }
        free_h(x_stage);
        free_h(out_stage);
    }

    bool alloc(int N, int C, const Geometry& g, bool gpu_xq, bool gpu_acc) {
        const size_t E = (size_t) g.n_embd;
        const size_t K = (size_t) g.n_used;
        const bool has_shared = g.shared_ffn() * g.n_shared > 0;
        auto pin = [](auto*& p, size_t count) {
            return count == 0 || cudaHostAlloc((void**) &p, count * sizeof(*p), cudaHostAllocDefault) == cudaSuccess;
        };
        bool ok = pin(res, (size_t) N * kHcMult * E) &&
                  pin(x_moe, (size_t) N * E) &&
                  pin(ffn_out, (size_t) N * E) &&
                  (!has_shared || pin(shared, (size_t) N * E)) &&
                  pin(coef_f, (size_t) N * kHcCoef) &&
                  pin(ids, (size_t) N * K) &&
                  pin(w, (size_t) N * K);
        for (int i = 0; i < kPromptStages && ok; ++i) {
            ok = pin(tok_stage[i], (size_t) C) && pin(w_stage[i], (size_t) C);
        }
        if (ok && !gpu_xq) ok = pin(x_stage, (size_t) C * E);
        if (ok && !gpu_acc) ok = pin(out_stage, (size_t) C * E);
        if (!ok) {
            cudaGetLastError();
            release();
            return false;
        }
        return true;
    }
};

void gather_host_rows(const float* src, const int32_t* tok, int rows, int E, float* dst) {
    const size_t row_bytes = (size_t) E * sizeof(float);
    for (int r = 0; r < rows; ++r) {
        std::memcpy(dst + (size_t) r * E, src + (size_t) tok[r] * E, row_bytes);
    }
}

void accum_host_rows(const float* src, const int32_t* tok, const float* w, int rows, int E, float* dst) {
    for (int r = 0; r < rows; ++r) {
        const int32_t t = tok[r];
        if (t < 0) continue;
        const float scale = w[r];
        float* d = dst + (size_t) t * E;
        const float* s = src + (size_t) r * E;
        for (int j = 0; j < E; ++j) d[j] += scale * s[j];
    }
}

}  // namespace

void PromptMoe::products_supersweep(int il, const uint8_t* blobs, const void* const* w_gu, const void* const* w_d,
                                    const int32_t* bounds, int nb, int64_t rows, int64_t max_rows, float clamp,
                                    float* dst) {
    const Geometry& g = m_.geo();
    const int E = g.n_embd, F = g.n_ff_exp;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    mmq::Product p;
    p.w = blobs;
    p.w_ptrs = w_gu;
    p.type = el.gu_type;
    p.w_rows = 2 * (int64_t) F;
    p.w_cols = E;
    p.expert_bytes = stride_;
    p.n = nb;
    p.xq = xq1_;
    p.bounds = bounds;
    p.ids = ident_;
    p.total_rows = rows;
    p.max_rows = max_rows;
    p.dst = gu_;
    p.ld_dst = p.w_rows;
    ctx_.run(p, stream_);
    if ((F % 4) == 0) {
        mmq::ClampedTails tails;
        const bool nvfp4 = el.gu_type == GGML_TYPE_NVFP4;
        if (nvfp4) {
            tails.ptrs = reinterpret_cast<const uint8_t* const*>(w_gu);
            tails.blobs = blobs;
            tails.stride = stride_;
            tails.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
            tails.bounds = bounds;
            tails.n = nb;
        }
        mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, F, clamp, stream_, nvfp4 ? &tails : nullptr,
                                     /*exact_exp=*/clamp <= 0.f);
    } else {
        if (clamp > 0.f)
            kernels::swiglu_clamped(gu_, gu_ + F, clamp, h_, rows, F, 2 * (int64_t) F, stream_);
        else
            kernels::swiglu_scaled(gu_, gu_ + F, nullptr, nullptr, h_, rows, F, 2 * (int64_t) F, stream_);
        mmq::quantize(h_, nullptr, xq2_, el.d_type, F, F, rows, stream_);
    }
    mmq::Product d;
    d.w = blobs ? blobs + m_.expert_layout(il).down_off : nullptr;
    d.w_ptrs = w_d;
    d.type = el.d_type;
    d.w_rows = E;
    d.w_cols = F;
    d.expert_bytes = stride_;
    d.n = nb;
    d.xq = xq2_;
    d.bounds = bounds;
    d.ids = ident_;
    d.total_rows = rows;
    d.max_rows = max_rows;
    d.dst = dst;
    d.ld_dst = E;
    ctx_.run(d, stream_);
}

bool PromptMoe::routed_supersweep(int il, int N, const SuperSweepBuffers& buf, float clamp, std::string& err) {
    const Geometry& g = m_.geo();
    const int E = g.n_embd, K = g.n_used, NE = g.n_expert;
    if (cap_ <= 0) {
        err = "glm5next supersweep: prompt buffers not sized";
        return false;
    }
    supersweep::GlobalCsr csr;
    if (!supersweep::build_global_csr(N, K, NE, buf.h_ids, buf.h_w, csr, err)) return false;
    if (csr.total_pairs == 0) {
        std::memset(buf.h_ffn_out, 0, (size_t) N * E * sizeof(float));
        return true;
    }

    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    core::ExpertTier* tier = m_.tier();
    const int stage_cap = (buf.stage_cap > 0 && buf.stage_cap < cap_) ? buf.stage_cap : cap_;
    const bool gpu_acc = (int64_t) N <= (int64_t) stage_cap * (int64_t) K;
    const bool gpu_xq = gpu_acc && buf.d_xq_all != nullptr && mmq::q8_bytes(N, E) <= buf.d_xq_bytes;
    const bool zero_copy = mmq::read_past_bytes(el.gu_type, E) == 0 &&
                           mmq::read_past_bytes(el.d_type, g.n_ff_exp) == 0;
    const size_t down_off = m_.expert_layout(il).down_off;

    cudaEventSynchronize(host_done_);
    if (gpu_xq) {
        if (cudaMemcpyAsync(rows_, buf.h_x_moe, (size_t) N * E * sizeof(float), cudaMemcpyHostToDevice, stream_) !=
            cudaSuccess) {
            err = "glm5next supersweep: activation upload failed";
            return false;
        }
        mmq::quantize(rows_, nullptr, buf.d_xq_all, el.gu_type, E, E, N, stream_);
    }
    if (gpu_acc) {
        if (cudaMemsetAsync(rows_, 0, (size_t) N * E * sizeof(float), stream_) != cudaSuccess) {
            err = "glm5next supersweep: accumulator zero failed";
            return false;
        }
    } else {
        std::memset(buf.h_ffn_out, 0, (size_t) N * E * sizeof(float));
    }

    const std::vector<supersweep::ExpertLaunch> launches =
        supersweep::plan_expert_launches(csr, stage_cap, kPromptStageExperts);

    for (const supersweep::ExpertLaunch& L : launches) {
        const int bslot = (int) (launch_++ % kPromptStages);
        Stage& B = stage_[bslot];
        cudaEventSynchronize(B.done);

        const int nb = (int) L.experts.size();
        bool staged = false;
        for (int q = 0; q < nb; ++q) {
            const int e = L.experts[(size_t) q];
            if (zero_copy) {
                const core::ExpertTier::Source src = tier->locate(il, e);
                if (src.dev) {
                    B.w_gu_h[q] = src.dev;
                    B.w_d_h[q] = src.dev + down_off;
                    continue;
                }
            }
            uint8_t* dst = B.blobs + stride_ * (size_t) q;
            if (!copy_expert(il, e, dst, err)) return false;
            staged = true;
            if (zero_copy) {
                B.w_gu_h[q] = dst;
                B.w_d_h[q] = dst + down_off;
            }
        }
        if (staged) cudaEventRecord(B.copied, copy_);
        if (zero_copy) {
            cudaMemcpyAsync(B.w_gu, B.w_gu_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(B.w_d, B.w_d_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, stream_);
        }
        if (staged) cudaStreamWaitEvent(stream_, B.copied, 0);

        const uint8_t* blobs = zero_copy ? nullptr : B.blobs;
        const void* const* w_gu = zero_copy ? B.w_gu : nullptr;
        const void* const* w_d = zero_copy ? B.w_d : nullptr;

        if (!L.tiled) {
            B.host[0] = 0;
            int32_t at = 0;
            for (int q = 0; q < nb; ++q) {
                const int e = L.experts[(size_t) q];
                const int32_t s0 = csr.start[(size_t) e];
                const int32_t nr = csr.start[(size_t) e + 1] - s0;
                std::memcpy(buf.h_tok_stage[bslot] + at, csr.tok.data() + s0, (size_t) nr * sizeof(int32_t));
                std::memcpy(buf.h_w_stage[bslot] + at, csr.w.data() + s0, (size_t) nr * sizeof(float));
                at += nr;
                B.host[q + 1] = at;
            }
            cudaMemcpyAsync(B.bounds, B.host, (size_t) (nb + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(tok_, buf.h_tok_stage[bslot], (size_t) L.rows * sizeof(int32_t), cudaMemcpyHostToDevice,
                            stream_);
            cudaMemcpyAsync(buf.d_w_launch, buf.h_w_stage[bslot], (size_t) L.rows * sizeof(float),
                            cudaMemcpyHostToDevice, stream_);
            if (gpu_xq) {
                mmq::gather_q8(buf.d_xq_all, N, tok_, xq1_, L.rows, E, stream_);
            } else {
                cudaEventSynchronize(host_done_);
                gather_host_rows(buf.h_x_moe, buf.h_tok_stage[bslot], (int) L.rows, E, buf.h_x_stage);
                cudaMemcpyAsync(buf.d_x_launch, buf.h_x_stage, (size_t) L.rows * E * sizeof(float),
                                cudaMemcpyHostToDevice, stream_);
                cudaEventRecord(host_done_, stream_);
                mmq::quantize(buf.d_x_launch, nullptr, xq1_, el.gu_type, E, E, L.rows, stream_);
            }
            products_supersweep(il, blobs, w_gu, w_d, B.bounds, nb, L.rows, L.max_rows, clamp, buf.d_launch_out);
            if (gpu_acc) {
                for (int q = 0; q < nb; ++q) {
                    const int r0 = B.host[q];
                    const int nr = B.host[q + 1] - r0;
                    if (nr > 0)
                        scatter_weighted_add(buf.d_launch_out + (size_t) r0 * E, tok_ + r0, buf.d_w_launch + r0, nr, E,
                                             rows_, stream_);
                }
            } else {
                cudaMemcpyAsync(buf.h_out_stage, buf.d_launch_out, (size_t) L.rows * E * sizeof(float),
                                cudaMemcpyDeviceToHost, stream_);
                if (cudaStreamSynchronize(stream_) != cudaSuccess) {
                    err = std::string("glm5next supersweep: output download failed: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                accum_host_rows(buf.h_out_stage, buf.h_tok_stage[bslot], buf.h_w_stage[bslot], (int) L.rows, E,
                                buf.h_ffn_out);
            }
        } else {
            const int e = L.experts[0];
            const int32_t base_off = csr.start[(size_t) e];
            for (int64_t off = 0; off < L.rows; off += stage_cap) {
                const int nr = (int) std::min<int64_t>(stage_cap, L.rows - off);
                if (off > 0 || !gpu_xq) cudaEventSynchronize(host_done_);
                B.host[0] = 0;
                B.host[1] = nr;
                std::memcpy(buf.h_tok_stage[bslot], csr.tok.data() + base_off + off, (size_t) nr * sizeof(int32_t));
                std::memcpy(buf.h_w_stage[bslot], csr.w.data() + base_off + off, (size_t) nr * sizeof(float));
                cudaMemcpyAsync(B.bounds, B.host, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(tok_, buf.h_tok_stage[bslot], (size_t) nr * sizeof(int32_t), cudaMemcpyHostToDevice,
                                stream_);
                cudaMemcpyAsync(buf.d_w_launch, buf.h_w_stage[bslot], (size_t) nr * sizeof(float),
                                cudaMemcpyHostToDevice, stream_);
                if (gpu_xq) {
                    mmq::gather_q8(buf.d_xq_all, N, tok_, xq1_, nr, E, stream_);
                } else {
                    gather_host_rows(buf.h_x_moe, buf.h_tok_stage[bslot], nr, E, buf.h_x_stage);
                    cudaMemcpyAsync(buf.d_x_launch, buf.h_x_stage, (size_t) nr * E * sizeof(float),
                                    cudaMemcpyHostToDevice, stream_);
                    mmq::quantize(buf.d_x_launch, nullptr, xq1_, el.gu_type, E, E, nr, stream_);
                }
                cudaEventRecord(host_done_, stream_);
                products_supersweep(il, blobs, w_gu, w_d, B.bounds, 1, nr, nr, clamp, buf.d_launch_out);
                if (gpu_acc) {
                    scatter_weighted_add(buf.d_launch_out, tok_, buf.d_w_launch, nr, E, rows_, stream_);
                } else {
                    cudaMemcpyAsync(buf.h_out_stage, buf.d_launch_out, (size_t) nr * E * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream_);
                    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
                        err = std::string("glm5next supersweep: tiled output download failed: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    accum_host_rows(buf.h_out_stage, buf.h_tok_stage[bslot], buf.h_w_stage[bslot], nr, E,
                                    buf.h_ffn_out);
                }
            }
        }
        cudaEventRecord(B.done, stream_);
    }

    if (gpu_acc) {
        if (cudaMemcpyAsync(buf.h_ffn_out, rows_, (size_t) N * E * sizeof(float), cudaMemcpyDeviceToHost, stream_) !=
            cudaSuccess) {
            err = "glm5next supersweep: final output download failed";
            return false;
        }
    }
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        err = std::string("glm5next supersweep: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

int GlmForward::count_off_card_experts() const {
    core::ExpertTier* tier = model_.tier();
    if (!tier) return 0;
    const int NE = geo_.n_expert;
    int off = 0;
    for (int l = 0; l < geo_.n_model_layers(); ++l) {
        if (!model_.has_experts(l)) continue;
        for (int e = 0; e < NE; ++e)
            if (!tier->locate(l, e).dev) ++off;
    }
    return off;
}

GlmForward::SuperSweepStatus GlmForward::run_supersweep(int seq, const int32_t* tokens, int n_tokens, int64_t pos,
                                                        int chunk_cap, std::string& err,
                                                        const std::function<bool()>& stop) {
    logit_rows_ = 1;
    if (!ok_) {
        err = "glm5next forward: this pack is not usable";
        return SuperSweepStatus::Error;
    }
    if (n_tokens <= kExpertRows || chunk_cap <= kExpertRows || !prompt_) {
        return SuperSweepStatus::Fallback;
    }
    if (seq != 0) {
        err = "glm5next forward: the indexer's pending-window bookkeeping is kept for one sequence at a time";
        return SuperSweepStatus::Error;
    }
    const uint64_t end = (uint64_t) pos + (uint64_t) n_tokens;
    if (pos < 0 || end > session_.caches().context()) {
        err = "glm5next forward: the window reaches position " + std::to_string(end) + ", past the " +
              std::to_string(session_.caches().context()) + "-token cache";
        return SuperSweepStatus::Error;
    }

    const int E = geo_.n_embd;
    const int K = geo_.n_used;
    const int C = std::min(chunk_cap, n_tokens);
    const bool gpu_acc = (int64_t) n_tokens <= (int64_t) C * (int64_t) K;
    const bool gpu_xq = gpu_acc && mmq::q8_bytes(n_tokens, E) <= (size_t) C * kHcMult * E * sizeof(float);

    SuperSweepHost host;
    if (!host.alloc(n_tokens, C, geo_, gpu_xq, gpu_acc)) {
        return SuperSweepStatus::Fallback;
    }
    host.sync_stream = session_.stream();
    if (C > cap_ && !grow(C, err)) return SuperSweepStatus::Error;

    if (kda_first_ && pos > 0 && pos != kda_end_ && pos == kda_first_pos_ && !first_row_back(err))
        return SuperSweepStatus::Error;
    kda_first_pos_ = -1;
    kda_end_ = pos + n_tokens;
    if (core::ExpertTier* tier = model_.tier()) {
        tier->begin_token(n_tokens);
        tier->settle();
    }

    host_pos_.resize((size_t) n_tokens);
    host_len_.resize((size_t) n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        host_pos_[(size_t) t] = (int32_t) (pos + t);
        host_len_[(size_t) t] = (int32_t) (pos + t + 1);
    }

    Scratch* s = s_;
    cudaStream_t st = session_.stream();
    float* x = s->streams[0];
    float* other = s->streams[1];
    kernels::HcArgs hca;
    hca.n_embd = E;
    hca.rms_eps = geo_.rms_eps;
    hca.hc_eps = geo_.hc_eps;
    hca.sinkhorn_iters = geo_.sinkhorn_iters;

    auto clamp_of = [](const std::vector<float>& v, int l) { return l < (int) v.size() ? v[(size_t) l] : 0.f; };
    const int sh = geo_.shared_ffn() * geo_.n_shared;
    const int n_chunks = (n_tokens + C - 1) / C;

    int kda_layer = 0, mla_layer = 0;
    bool pending_ffn_post = false;

    for (int il = 0, nl = geo_.n_model_layers(); il < nl; ++il) {
        if (stop && stop()) return SuperSweepStatus::Ok;
        const bool is_mla = geo_.is_mla(il);
        const bool is_dense = il < geo_.leading_dense;
        const float* hfn = weight(il, "hc_attn_fn.weight", err);
        const float* hsc = weight(il, "hc_attn_scale.weight", err);
        const float* hbs = weight(il, "hc_attn_base.weight", err);
        const float* aw = weight(il, "attn_norm.weight", err);
        const float* ffn = weight(il, "hc_ffn_fn.weight", err);
        const float* fsc = weight(il, "hc_ffn_scale.weight", err);
        const float* fbs = weight(il, "hc_ffn_base.weight", err);
        const float* fw = weight(il, "ffn_norm.weight", err);
        if (!hfn || !hsc || !hbs || !aw || !ffn || !fsc || !fbs || !fw) return SuperSweepStatus::Error;

        const float* gate = nullptr;
        const float* bias = nullptr;
        const float clamp_exp = clamp_of(geo_.clamp_exp, il);
        const float clamp_shexp = clamp_of(geo_.clamp_shexp, il);
        if (!is_dense) {
            if (!model_.tier() || !model_.has_experts(il)) {
                err = "glm5next supersweep: layer " + std::to_string(il) + " has no expert tier";
                return SuperSweepStatus::Error;
            }
            gate = weight(il, "ffn_gate_inp.weight", err);
            bias = weight(il, "exp_probs_b.bias", err);
            if (!gate || !bias) return SuperSweepStatus::Error;
        }

        // Phase A: causal attention + FFN pre (+ dense MLP or router + shared) across all chunks in strict causal order.
        for (int c = 0; c < n_chunks; ++c) {
            const int off_c = c * C;
            const int T_c = std::min(C, n_tokens - off_c);
            const int64_t pos_c = pos + off_c;

            if (!ck(cudaMemcpyAsync(s->pos_i32, host_pos_.data() + off_c, (size_t) T_c * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st), "positions", err) ||
                !ck(cudaMemcpyAsync(s->cache_len, host_len_.data() + off_c, (size_t) T_c * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st), "cache lengths", err))
                return SuperSweepStatus::Error;

            if (il == 0) {
                if (!embed(tokens + off_c, T_c, s->normed, err)) return SuperSweepStatus::Error;
                for (int i = 0; i < kHcMult; ++i) {
                    if (!ck(cudaMemcpy2DAsync(x + (size_t) i * E, kHcMult * E * sizeof(float), s->normed,
                                              E * sizeof(float), E * sizeof(float), T_c, cudaMemcpyDeviceToDevice, st),
                            "streams", err))
                        return SuperSweepStatus::Error;
                }
            } else if (pending_ffn_post) {
                if (!ck(cudaMemcpyAsync(other, host.res + (size_t) off_c * kHcMult * E,
                                        (size_t) T_c * kHcMult * E * sizeof(float), cudaMemcpyHostToDevice, st),
                        "supersweep residual H2D", err) ||
                    !ck(cudaMemcpyAsync(s->ffn_out, host.ffn_out + (size_t) off_c * E,
                                        (size_t) T_c * E * sizeof(float), cudaMemcpyHostToDevice, st),
                        "supersweep ffn_out H2D", err) ||
                    !ck(cudaMemcpyAsync(s->coef_f, host.coef_f + (size_t) off_c * kHcCoef,
                                        (size_t) T_c * kHcCoef * sizeof(float), cudaMemcpyHostToDevice, st),
                        "supersweep coef_f H2D", err))
                    return SuperSweepStatus::Error;
                kernels::hc_post(s->ffn_out, other, s->coef_f, kHcCoef, T_c, E, x, st);
            } else {
                if (!ck(cudaMemcpyAsync(x, host.res + (size_t) off_c * kHcMult * E,
                                        (size_t) T_c * kHcMult * E * sizeof(float), cudaMemcpyHostToDevice, st),
                        "supersweep residual H2D", err))
                    return SuperSweepStatus::Error;
            }

            kernels::hc_mixes(x, hfn, hsc, hbs, T_c, hca, s->hc_ws, s->coef_a, st);
            kernels::hc_pre_rms_norm(x, s->coef_a, kHcCoef, aw, T_c, E, geo_.rms_eps, s->cur, s->normed, st);
            if (is_mla) {
                if (!mla_attention(il, mla_layer, s->normed, T_c, pos_c, err)) return SuperSweepStatus::Error;
            } else {
                if (!kda_attention(il, kda_layer, s->normed, T_c, err)) return SuperSweepStatus::Error;
            }
            kernels::hc_post(s->attn_out, x, s->coef_a, kHcCoef, T_c, E, other, st);

            kernels::hc_mixes(other, ffn, fsc, fbs, T_c, hca, s->hc_ws, s->coef_f, st);
            kernels::hc_pre_rms_norm(other, s->coef_f, kHcCoef, fw, T_c, E, geo_.rms_eps, s->cur, s->normed, st);

            if (is_dense) {
                if (!mlp(il, s->normed, T_c, err)) return SuperSweepStatus::Error;
                kernels::hc_post(s->ffn_out, other, s->coef_f, kHcCoef, T_c, E, x, st);
                if (!ck(cudaMemcpyAsync(host.res + (size_t) off_c * kHcMult * E, x,
                                        (size_t) T_c * kHcMult * E * sizeof(float), cudaMemcpyDeviceToHost, st),
                        "supersweep dense residual D2H", err))
                    return SuperSweepStatus::Error;
            } else {
                kernels::RouterArgs ra;
                ra.n_expert = geo_.n_expert;
                ra.n_embd = E;
                ra.k = K;
                ra.weight_scale = geo_.expert_scale;
                ra.gate = kernels::RouterGate::Sigmoid;
                kernels::router(s->normed, gate, bias, T_c, ra, s->rlogits, s->rids, s->rweights, st);
                if (sh > 0 && !shared_rows(il, s->normed, T_c, clamp_shexp, err)) return SuperSweepStatus::Error;

                if (!ck(cudaMemcpyAsync(host.res + (size_t) off_c * kHcMult * E, other,
                                        (size_t) T_c * kHcMult * E * sizeof(float), cudaMemcpyDeviceToHost, st),
                        "supersweep residual D2H", err) ||
                    !ck(cudaMemcpyAsync(host.coef_f + (size_t) off_c * kHcCoef, s->coef_f,
                                        (size_t) T_c * kHcCoef * sizeof(float), cudaMemcpyDeviceToHost, st),
                        "supersweep coef_f D2H", err) ||
                    !ck(cudaMemcpyAsync(host.x_moe + (size_t) off_c * E, s->normed, (size_t) T_c * E * sizeof(float),
                                        cudaMemcpyDeviceToHost, st), "supersweep x_moe D2H", err) ||
                    !ck(cudaMemcpyAsync(host.ids + (size_t) off_c * K, s->rids, (size_t) T_c * K * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, st), "supersweep rids D2H", err) ||
                    !ck(cudaMemcpyAsync(host.w + (size_t) off_c * K, s->rweights, (size_t) T_c * K * sizeof(float),
                                        cudaMemcpyDeviceToHost, st), "supersweep rweights D2H", err))
                    return SuperSweepStatus::Error;
                if (sh > 0 && !ck(cudaMemcpyAsync(host.shared + (size_t) off_c * E, s->g_d,
                                                  (size_t) T_c * E * sizeof(float), cudaMemcpyDeviceToHost, st),
                                  "supersweep shared D2H", err))
                    return SuperSweepStatus::Error;
            }
        }

        if (is_mla) ++mla_layer;
        else ++kda_layer;

        if (is_dense) {
            pending_ffn_post = false;
            continue;
        }

        // Phase B: wait for Phase A D2H, then sweep every active expert once globally across all N tokens.
        if (!ck(core::window_sync::host_sync(st), "supersweep phase A sync", err)) return SuperSweepStatus::Error;

        PromptMoe::SuperSweepBuffers sb;
        sb.stage_cap = C;
        sb.h_x_moe = host.x_moe;
        sb.h_ids = host.ids;
        sb.h_w = host.w;
        sb.h_ffn_out = host.ffn_out;
        for (int i = 0; i < kPromptStages; ++i) {
            sb.h_tok_stage[i] = host.tok_stage[i];
            sb.h_w_stage[i] = host.w_stage[i];
        }
        sb.h_x_stage = host.x_stage;
        sb.h_out_stage = host.out_stage;
        sb.d_xq_all = x;
        sb.d_xq_bytes = (size_t) C * kHcMult * E * sizeof(float);
        sb.d_x_launch = s->normed;
        sb.d_launch_out = s->ffn_out;
        sb.d_w_launch = s->rweights;

        if (!prompt_->routed_supersweep(il, n_tokens, sb, clamp_exp, err)) return SuperSweepStatus::Error;
        if (sh > 0) {
            if (!ck(core::window_sync::host_sync(st), "supersweep phase B sync", err)) return SuperSweepStatus::Error;
            const size_t total = (size_t) n_tokens * E;
            for (size_t i = 0; i < total; ++i) host.ffn_out[i] += host.shared[i];
        }
        pending_ffn_post = true;
    }

    // Output head for the final token (n_tokens - 1): fuse last layer's FFN hc_post if pending.
    const size_t last = (size_t) (n_tokens - 1);
    if (pending_ffn_post) {
        if (!ck(cudaMemcpyAsync(other, host.res + last * kHcMult * E, (size_t) kHcMult * E * sizeof(float),
                                cudaMemcpyHostToDevice, st), "supersweep head residual H2D", err) ||
            !ck(cudaMemcpyAsync(s->ffn_out, host.ffn_out + last * E, (size_t) E * sizeof(float), cudaMemcpyHostToDevice,
                                st), "supersweep head ffn_out H2D", err) ||
            !ck(cudaMemcpyAsync(s->coef_f, host.coef_f + last * kHcCoef, (size_t) kHcCoef * sizeof(float),
                                cudaMemcpyHostToDevice, st), "supersweep head coef_f H2D", err))
            return SuperSweepStatus::Error;
        kernels::hc_post(s->ffn_out, other, s->coef_f, kHcCoef, 1, E, x, st);
    } else {
        if (!ck(cudaMemcpyAsync(x, host.res + last * kHcMult * E, (size_t) kHcMult * E * sizeof(float),
                                cudaMemcpyHostToDevice, st), "supersweep head residual H2D", err))
            return SuperSweepStatus::Error;
    }

    kernels::hc_pre(x, s->hc_head, kHcMult, 1, E, s->hsum, st);
    const float* ow = weight(-1, "output_norm.weight", err);
    if (!ow) return SuperSweepStatus::Error;
    kernels::rms_norm_rows(s->hsum, ow, 1, E, geo_.rms_eps, s->normed, st);
    if (!proj(model_.tensor("output.weight"), s->normed, session_.logits(), 1, geo_.n_vocab, E, err))
        return SuperSweepStatus::Error;
    if (!ck(core::window_sync::host_sync(st), "supersweep forward pass", err)) return SuperSweepStatus::Error;
    return SuperSweepStatus::Ok;
}

}  // namespace basalt::models::glm5next
