// src/models/deepseek41/model_tp2.cpp - --gpu-mode tensor foundation for DeepSeek-V4.1:
// 2-card TP sharding of dense weights (column-sharded Q/indexer heads & shared-expert gate/up, row-sharded
// attn_output_b & shared-expert down with tp_allreduce, striped 128-row output head with tp_head_push/finish),
// whole-expert partitioning across rank 0 and rank 1, and pair sync lifecycle/recovery.
// Follows mistral5/model_tp2.cpp; adapted from Project Maya 1.2.16 (MIT).
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/tp2_plan.hpp"
#include "models/deepseek41/tp_worker.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/process.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <utility>

namespace basalt::models::deepseek41 {
namespace bk = basalt::kernels;

std::string& tensor_link_mode() {
    static std::string mode;
    return mode;
}

void DsModel::tp_abort_all() {
    for (auto* p : {tp_dec_, tp_pf_}) {
        if (p[0].valid()) bk::tp_sync_abort(p[0]);
    }
}

bool DsModel::tp_timed_out_any() const {
    for (const auto* p : {tp_dec_, tp_pf_}) {
        if (p[0].valid() && (bk::tp_sync_timed_out(p[0]) || bk::tp_sync_timed_out(p[1]))) return true;
    }
    return false;
}

bool DsModel::tp_recover_all(int wait_ms, std::string& err) {
    tp_abort_all();
    bool ok = true;
    auto rec = [&](const char* name, bk::TpSync pair[2]) {
        if (!pair[0].valid()) return;
        std::string e;
        if (!bk::tp_sync_recover(pair, wait_ms, e)) {
            ok = false;
            if (!err.empty()) err += "; ";
            err += std::string(name) + ": " + e;
        }
    };
    rec("decode", tp_dec_);
    rec("prompt", tp_pf_);
    return ok;
}

void DsModel::tp_recover_or_exit(int wait_ms) {
    std::string e;
    if (tp_recover_all(wait_ms, e)) return;
    basalt::log::error("basalt deepseek41", "tensor recovery failed: %s; exiting", e.c_str());
    basalt::platform::hard_exit(1);
}

void DsModel::tp_free_all() {
    for (int r = 0; r < 2; ++r) {
        if (dev_tp_[r].empty()) continue;
        const int dev = r == 0 ? device_ : dev1_;
        if (dev >= 0) {
            core::OnDevice here(dev);
            for (auto& [name, t] : dev_tp_[r]) {
                if (t.ptr) cudaFree(t.ptr);
            }
        }
        dev_tp_[r].clear();
    }
    if (tp_dec_[0].valid()) bk::tp_sync_free(tp_dec_);
    if (tp_pf_[0].valid()) bk::tp_sync_free(tp_pf_);
    ksplit_stage_.clear();
    ksplit_stage_.shrink_to_fit();
    ksplit_jobs_.clear();
    if (tp_worker_) {
        tp_worker_->stop();
        tp_worker_.reset();
    }
}

const DevTensor* DsModel::tensor_rank(int rank, const std::string& name) const {
    if (!tp2_) return tensor(name);
    if (rank < 0 || rank > 1) return nullptr;
    auto it = dev_tp_[(size_t) rank].find(name);
    return it == dev_tp_[(size_t) rank].end() ? nullptr : &it->second;
}

bool DsModel::upload_ksplit_tp2(std::string& err) {
    if (ksplit_jobs_.empty()) return true;
    const core::OnDevice on(device_);
    size_t max_half = 0;
    for (const KSplitJob& j : ksplit_jobs_) {
        max_half = std::max(max_half, (size_t) j.rows * (size_t) (j.row_bytes / 2));
    }
    uint8_t* h0 = nullptr;
    uint8_t* h1 = nullptr;
    if (cudaHostAlloc((void**) &h0, max_half, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &h1, max_half, cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        if (h0) cudaFreeHost(h0);
        if (h1) cudaFreeHost(h1);
        err = "cannot pin staging buffer for tensor-mode K-split weight upload";
        return false;
    }
    cudaStream_t st0 = nullptr;
    cudaStream_t st1 = nullptr;
    const bool ok0 = cudaStreamCreateWithFlags(&st0, cudaStreamNonBlocking) == cudaSuccess;
    bool ok1 = false;
    tp_worker_->run([&] { ok1 = cudaStreamCreateWithFlags(&st1, cudaStreamNonBlocking) == cudaSuccess; });
    bool ok = ok0 && ok1;
    for (const KSplitJob& j : ksplit_jobs_) {
        if (!ok) break;
        const size_t half = (size_t) (j.row_bytes / 2);
        const size_t total_half = (size_t) j.rows * half;
        const uint8_t* src = ksplit_stage_.data() + j.stage_off;
        for (uint64_t r = 0; r < j.rows; ++r) {
            const uint8_t* row = src + (size_t) r * (size_t) j.row_bytes;
            std::memcpy(h0 + (size_t) r * half, row, half);
            std::memcpy(h1 + (size_t) r * half, row + half, half);
        }
        bool e0 = false;
        bool e1 = false;
        tp_worker_->run_pair(
            [&] {
                e0 = cudaMemcpyAsync(j.dst0, h0, total_half, cudaMemcpyHostToDevice, st0) == cudaSuccess &&
                     cudaStreamSynchronize(st0) == cudaSuccess;
            },
            [&] {
                e1 = cudaMemcpyAsync(j.dst1, h1, total_half, cudaMemcpyHostToDevice, st1) == cudaSuccess &&
                     cudaStreamSynchronize(st1) == cudaSuccess;
            });
        ok = e0 && e1;
    }
    if (st0) cudaStreamDestroy(st0);
    if (st1) tp_worker_->run([&] { cudaStreamDestroy(st1); });
    cudaFreeHost(h0);
    cudaFreeHost(h1);
    ksplit_stage_.clear();
    ksplit_stage_.shrink_to_fit();
    ksplit_jobs_.clear();
    if (!ok) {
        err = std::string("tensor-mode K-split weight upload failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool DsModel::load_tp2(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    if (req.gpus.cards.size() != 2) {
        err = "--gpu-mode tensor requires exactly 2 GPUs";
        return false;
    }
    if (req.sessions > 1) {
        err = "--gpu-mode tensor supports --max-running 1 only";
        return false;
    }
    if (!tp2_geometry_ok(g, err)) return false;

    dev1_ = req.gpus.cards[1].device;
    if (dev1_ == device_) {
        err = "--gpu-mode tensor requires two distinct CUDA devices";
        return false;
    }
    tp2_ = true;
    local_geo_ = tp2_local_geometry(g);

    tp_worker_ = std::make_unique<TpWorker>();
    if (!tp_worker_->start_thread(dev1_, err)) return false;
    if (!bk::tp_link_choose(device_, dev1_, tensor_link_mode(), tp_link_, err)) return false;

    // Decode TpSync pair: 131072 floats/slot (>= 65536 enables head top-k inbox for tp_head_push/finish).
    if (!bk::tp_sync_alloc(tp_dec_, device_, dev1_, 131072, 0, tp_link_, err)) return false;

    const int dense_file = reads.file_fd(embd_fd_);
    const int devs[2] = {device_, dev1_};
    struct PendingKRead {
        uint64_t file_off = 0;
        uint64_t stage_off = 0;
        uint64_t bytes = 0;
    };
    std::vector<PendingKRead> kreads;
    uint64_t total_per_rank[2] = {0, 0};

    auto alloc_rank = [&](int r, uint64_t bytes, void*& ptr) -> bool {
        if (r == 0) {
            core::OnDevice here(devs[0]);
            return cudaMalloc(&ptr, bytes) == cudaSuccess;
        }
        bool ok = false;
        tp_worker_->run([&] { ok = cudaMalloc(&ptr, bytes) == cudaSuccess; });
        return ok;
    };

    for (const auto& [name, t] : pack_.tensors) {
        const bool narrow_router = t.type == 0 && router_bf16_.count(name) != 0;
        const Tp2TensorLayout lay = tp2_tensor_layout(name, t, g, narrow_router);
        if (lay.kind == Tp2ShardKind::Skip) continue;
        if (!lay.valid) {
            err = "tensor " + name + " has geometry incompatible with --gpu-mode tensor";
            return false;
        }
        const int eff_type = narrow_router ? 30 : t.type;
        const core::Conv conv = narrow_router ? core::Conv::Bf16High : core::Conv::Copy;

        DevTensor d[2];
        for (int r = 0; r < 2; ++r) {
            d[r].type = eff_type;
            d[r].bytes = lay.shard_bytes;
            d[r].device = devs[r];
            d[r].shape = t.shape;
            if (lay.kind == Tp2ShardKind::RowSplit || lay.kind == Tp2ShardKind::StripedHead) {
                if (d[r].shape.size() == 1) d[r].shape[0] = lay.shard_cols;
                else if (d[r].shape.size() >= 2) d[r].shape.back() /= 2;
            } else if (lay.kind == Tp2ShardKind::ColSplit) {
                d[r].shape[0] = lay.shard_cols;
            }
            if (!alloc_rank(r, d[r].bytes, d[r].ptr)) {
                err = "out of device memory loading TP2 shard of " + name + " on rank " + std::to_string(r);
                return false;
            }
            total_per_rank[r] += d[r].bytes;
        }

        if (lay.kind == Tp2ShardKind::Replicated) {
            for (int r = 0; r < 2; ++r) {
                core::LoadItem it;
                it.file = dense_file;
                it.off = t.offset;
                it.bytes = t.bytes;
                it.dev = d[r].ptr;
                it.device = devs[r];
                it.conv = conv;
                reads.add(it);
            }
        } else if (lay.kind == Tp2ShardKind::RowSplit) {
            const uint64_t half_file_bytes = t.bytes / 2;
            for (int r = 0; r < 2; ++r) {
                core::LoadItem it;
                it.file = dense_file;
                it.off = t.offset + (uint64_t) r * half_file_bytes;
                it.bytes = half_file_bytes;
                it.dev = d[r].ptr;
                it.device = devs[r];
                it.conv = conv;
                reads.add(it);
            }
        } else if (lay.kind == Tp2ShardKind::StripedHead) {
            // Alternating 128-row blocks matching basalt::kernels::tp_head_striped(n_vocab) (129280 % 256 == 0).
            const uint64_t stripes = lay.full_rows / 256;
            const uint64_t block_bytes = 128ull * lay.row_bytes;
            for (uint64_t s = 0; s < stripes; ++s) {
                for (int r = 0; r < 2; ++r) {
                    core::LoadItem it;
                    it.file = dense_file;
                    it.off = t.offset + (2ull * s + (uint64_t) r) * block_bytes;
                    it.bytes = block_bytes;
                    it.dev = static_cast<uint8_t*>(d[r].ptr) + s * block_bytes;
                    it.device = devs[r];
                    it.conv = conv;
                    reads.add(it);
                }
            }
        } else {
            // ColSplit (K-split): stage full tensor in host memory and split each row's halves onto rank 0 / rank 1.
            const uint64_t stage_off = ksplit_stage_.size();
            ksplit_stage_.resize(stage_off + t.bytes);
            ksplit_jobs_.push_back({d[0].ptr, d[1].ptr, stage_off, lay.full_rows, lay.row_bytes});
            kreads.push_back({t.offset, stage_off, t.bytes});
        }

        dev_tp_[0].emplace(name, std::move(d[0]));
        dev_tp_[1].emplace(name, std::move(d[1]));
    }

    if (!kreads.empty()) {
        reads.planned_ram_bytes += ksplit_stage_.size();
        for (const PendingKRead& kr : kreads) {
            core::LoadItem it;
            it.file = dense_file;
            it.off = kr.file_off;
            it.bytes = kr.bytes;
            it.host = ksplit_stage_.data() + kr.stage_off;
            it.part = "tp2 k-split weights";
            reads.add(it);
        }
        reads.after_reads([this](std::string& e) { return upload_ksplit_tp2(e); });
    }

    basalt::log::info("basalt deepseek41",
                      "gpu-mode tensor (GPU %d + GPU %d, link %s, striped head %s): %.2f + %.2f GiB dense, "
                      "%d heads/rank, %d routed experts/rank",
                      device_, dev1_, bk::tp_link_name(tp_link_),
                      bk::tp_head_striped(g.n_vocab) ? "on" : "off",
                      (double) total_per_rank[0] / (1024.0 * 1024.0 * 1024.0),
                      (double) total_per_rank[1] / (1024.0 * 1024.0 * 1024.0),
                      local_geo_.n_head, local_geo_.n_expert);
    return true;
}

void DsModel::tp_allreduce_f32(int rank, const float* in_local, float* out, int n_elems, void* stream) const {
    bk::tp_allreduce_f32(in_local, out, n_elems, tp_dec_[(size_t) rank], stream);
}

void DsModel::tp_allreduce_fp16(int rank, const uint16_t* in_local, uint16_t* out, int n_elems, void* stream) const {
    bk::tp_allreduce_fp16(in_local, out, n_elems, tp_dec_[(size_t) rank], stream);
}

void DsModel::tp_head_merge(int rank, float* logits_or_local, float* peer_logits_dst, int32_t* m_out,
                            const float* r1_rows, const int32_t* keep_d, int T, void* stream,
                            const float* r0_rows) const {
    const int V = pack_.geo.n_vocab;
    const int half_v = V / 2;
    const bool striped = bk::tp_head_striped(V);
    if (rank == 1) {
        const int ld_dst = (tp_link_ == bk::TpLink::P2P && striped) ? V : half_v;
        bk::tp_head_push(logits_or_local, peer_logits_dst, keep_d, T, half_v, half_v, ld_dst, tp_dec_[1], stream,
                         striped);
    } else {
        bk::tp_head_finish(logits_or_local, m_out, r1_rows, keep_d, T, half_v, V, tp_dec_[0], stream, striped,
                           r0_rows);
    }
}

}  // namespace basalt::models::deepseek41
