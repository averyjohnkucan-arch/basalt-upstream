// src/models/glm5next/prompt_moe_ahead.cpp - compact cross-layer ahead pool and direct file reads for PromptMoe.
#include "models/glm5next/prompt_moe.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/file_reads.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/glm5next/kernels/expert_sum.hpp"
#include "models/glm5next/model.hpp"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::models::glm5next {

namespace {

namespace mmq = basalt::prefill::mmq;

constexpr size_t kFileBatchCap = 16;   // experts per FileReads submission: saturates NVMe while advancing pf_ready_ early

struct FileSpan {
    uint64_t offset, bytes, skip;
};

FileSpan file_span(uint64_t section, uint64_t length, uint64_t offset, uint64_t bytes, uint64_t align) {
    if (align <= 1) return {offset, bytes, 0};
    const uint64_t skip = offset % align;
    const uint64_t start = offset - skip;
    const uint64_t whole = (skip + bytes + align - 1) / align * align;
    if (start >= section && whole <= length && start - section <= length - whole) return {start, whole, skip};
    return {offset, bytes, 0};
}

FileSpan expert_span(const Pack& p, int il, int e) {
    const ExpertLayer& el = p.experts[(size_t) il];
    const uint64_t off = p.experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
    return file_span(p.experts_range.offset, p.experts_range.bytes, off, el.blob_bytes,
                     platform::DirectFile::alignment());
}

}  // namespace

struct PromptMoe::Prefetch {
    core::FileReads reads;
    std::vector<std::vector<int32_t>> idx;
    std::vector<std::vector<int>> list;
    std::vector<int64_t> base;
    std::mutex mu;
    std::condition_variable cv;
    int64_t ready = 0;
    int64_t released = 0;
    bool failed = false;
    bool stop = false;
    bool on = false;
    std::thread th;
    std::deque<std::pair<cudaEvent_t, int64_t>> out;
    std::vector<cudaEvent_t> events;
    std::vector<core::FileReads::ReadState> short_states;
    bool short_active = false;

    ~Prefetch() {
        for (const auto& o : out)
            if (o.first) cudaEventDestroy(o.first);
        for (cudaEvent_t ev : events)
            if (ev) cudaEventDestroy(ev);
    }

    bool ensure_open(const GlmModel& m, std::string& err) {
        if (reads.is_open()) return true;
        return reads.open(m.path(), m.read_fd(), err);
    }

    void release_done(bool wait_oldest) {
        int64_t upto = -1;
        while (!out.empty()) {
            const auto [ev, end] = out.front();
            if (wait_oldest) {
                cudaEventSynchronize(ev);
                wait_oldest = false;
            } else if (cudaEventQuery(ev) != cudaSuccess) {
                break;
            }
            upto = end;
            events.push_back(ev);
            out.pop_front();
        }
        if (upto < 0) return;
        std::lock_guard<std::mutex> lk(mu);
        released = upto;
        cv.notify_all();
    }

    bool wait_ready(int64_t seq, std::string& err) {
        for (;;) {
            release_done(false);
            {
                std::unique_lock<std::mutex> lk(mu);
                if (!failed && ready <= seq && out.empty())
                    cv.wait(lk, [&] { return ready > seq || failed; });
                if (failed) {
                    err = "glm5next prompt: direct read of an expert blob failed";
                    return false;
                }
                if (ready > seq) return true;
            }
            release_done(true);
        }
    }

    void loop(const GlmModel& m, const std::vector<int>& layers) {
        uint8_t* const ring = m.prompt_ring();
        const int pieces = m.prompt_ring_pieces();
        const size_t rstride = m.prompt_ring_stride();
        const Pack& pack = m.pack();
        for (size_t li = 0; li < layers.size(); ++li) {
            const int il = layers[li];
            const std::vector<int>& ex = list[li];
            for (size_t i0 = 0; i0 < ex.size();) {
                const int64_t s0 = base[li] + (int64_t) i0;
                int64_t room = 0;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return stop || s0 < released + pieces; });
                    if (stop) return;
                    room = released + pieces - s0;
                }
                const size_t step = std::min<size_t>((size_t) room, kFileBatchCap);
                const size_t i1 = std::min(ex.size(), i0 + step);
                std::vector<core::FileReads::Blob> blobs;
                blobs.reserve(i1 - i0);
                for (size_t i = i0; i < i1; ++i) {
                    const FileSpan sp = expert_span(pack, il, ex[i]);
                    uint8_t* dst = ring + (size_t) ((base[li] + (int64_t) i) % pieces) * rstride;
                    blobs.push_back({sp.offset, sp.bytes, dst, nullptr});
                }
                reads.start(blobs);
                std::string why;
                const bool ok = reads.wait(why);
                if (!ok) basalt::log::error("basalt glm5next", "prompt file expert read: %s", why.c_str());
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (!ok) failed = true;
                    ready = base[li] + (int64_t) i1;
                }
                cv.notify_all();
                if (!ok) return;
                i0 = i1;
            }
        }
    }
};

void PromptMoe::destroy_prefetch() {
    chunk_end();
    short_file_end();
    delete pf_;
    pf_ = nullptr;
}

uint64_t PromptMoe::ring_bytes() const {
    if (ahead_layers_.empty() || stride_ == 0) return 0;
    const Geometry& g = m_.geo();
    bool all_zc = true;
    for (int il : ahead_layers_) {
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        if (mmq::read_past_bytes(el.gu_type, g.n_embd) != 0 || mmq::read_past_bytes(el.d_type, g.n_ff_exp) != 0) {
            all_zc = false;
            break;
        }
    }
    if (all_zc) return (uint64_t) kAheadBlobs * stride_;
    const uint64_t slab = (uint64_t) kPromptStageExperts * stride_ + read_past_bytes();
    return (uint64_t) kAheadGroups * slab;
}

bool PromptMoe::open_ring() {
    if (ahead_pool_) return true;
    const uint64_t bytes = ring_bytes();
    if (bytes == 0) return false;
    const Geometry& g = m_.geo();
    ahead_all_zero_copy_ = true;
    for (int il : ahead_layers_) {
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        if (mmq::read_past_bytes(el.gu_type, g.n_embd) != 0 || mmq::read_past_bytes(el.d_type, g.n_ff_exp) != 0) {
            ahead_all_zero_copy_ = false;
            break;
        }
    }
    const size_t past = read_past_bytes();
    ahead_slab_bytes_ = ahead_all_zero_copy_ ? 0 : (size_t) kPromptStageExperts * stride_ + past;
    if (cudaMalloc((void**) &ahead_pool_, bytes) != cudaSuccess) {
        cudaGetLastError();
        ahead_pool_ = nullptr;
        return false;
    }
    bool ok = true;
    if (!ahead_all_zero_copy_) {
        for (int s = 0; s < kAheadGroups && ok; ++s) {
            uint8_t* tail = ahead_pool_ + (size_t) s * ahead_slab_bytes_ + (size_t) kPromptStageExperts * stride_;
            ok = cudaMemset(tail, 0, past) == cudaSuccess;
        }
    }
    const size_t ptr_bytes = (size_t) kPromptStageExperts * sizeof(void*);
    for (int i = 0; i < kAheadDesc && ok; ++i) {
        AheadDesc& d = dstage_[i];
        ok = cudaMalloc((void**) &d.w_gu, ptr_bytes) == cudaSuccess &&
             cudaMalloc((void**) &d.w_d, ptr_bytes) == cudaSuccess &&
             cudaHostAlloc((void**) &d.w_gu_h, ptr_bytes, cudaHostAllocDefault) == cudaSuccess &&
             cudaHostAlloc((void**) &d.w_d_h, ptr_bytes, cudaHostAllocDefault) == cudaSuccess &&
             cudaEventCreateWithFlags(&d.copied, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&d.done, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventRecord(d.copied, copy_) == cudaSuccess &&
             cudaEventRecord(d.done, stream_) == cudaSuccess;
    }
    const size_t bnd_bytes = 2 * ((size_t) g.n_expert + 1) * sizeof(int32_t);
    for (int i = 0; i < 2 && ok; ++i) {
        ok = cudaMalloc((void**) &ab_dev_[i], bnd_bytes) == cudaSuccess &&
             cudaHostAlloc((void**) &ab_pin_[i], bnd_bytes, cudaHostAllocDefault) == cudaSuccess &&
             cudaEventCreateWithFlags(&ab_done_[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventRecord(ab_done_[i], stream_) == cudaSuccess;
    }
    if (!ok) {
        cudaGetLastError();
        close_ring();
        return false;
    }
    return true;
}

void PromptMoe::close_ring() {
    chunk_end();
    bool any = ahead_pool_ != nullptr || ab_dev_[0] || ab_dev_[1] || ab_pin_[0] || ab_pin_[1] ||
               ab_done_[0] || ab_done_[1];
    for (const AheadDesc& d : dstage_)
        any = any || d.w_gu || d.w_d || d.w_gu_h || d.w_d_h || d.copied || d.done;
    if (!any) return;
    if (copy_) cudaStreamSynchronize(copy_);
    if (stream_) cudaStreamSynchronize(stream_);
    if (ahead_pool_) cudaFree(ahead_pool_);
    ahead_pool_ = nullptr;
    ahead_slab_bytes_ = 0;
    for (AheadDesc& d : dstage_) {
        if (d.w_gu) cudaFree(d.w_gu);
        if (d.w_d) cudaFree(d.w_d);
        if (d.w_gu_h) cudaFreeHost(d.w_gu_h);
        if (d.w_d_h) cudaFreeHost(d.w_d_h);
        if (d.copied) cudaEventDestroy(d.copied);
        if (d.done) cudaEventDestroy(d.done);
        d = AheadDesc{};
    }
    for (int i = 0; i < 2; ++i) {
        if (ab_dev_[i]) cudaFree(ab_dev_[i]);
        if (ab_pin_[i]) cudaFreeHost(ab_pin_[i]);
        if (ab_done_[i]) cudaEventDestroy(ab_done_[i]);
        ab_dev_[i] = ab_pin_[i] = nullptr;
        ab_done_[i] = nullptr;
    }
}

void PromptMoe::chunk_end() {
    if (pf_ && pf_->th.joinable()) {
        {
            std::lock_guard<std::mutex> lk(pf_->mu);
            pf_->stop = true;
        }
        pf_->cv.notify_all();
        pf_->th.join();
    }
    if (ahead_active_ && copy_) cudaStreamSynchronize(copy_);
    if (pf_) {
        for (const auto& o : pf_->out) pf_->events.push_back(o.first);
        pf_->out.clear();
        pf_->on = false;
    }
    ahead_active_ = false;
}

void PromptMoe::chunk_begin(int T) {
    chunk_end();
    const Geometry& g = m_.geo();
    if (!ahead_pool_ || ahead_layers_.empty() || (int64_t) T * (int64_t) g.n_used < 3ll * (int64_t) g.n_expert)
        return;
    const size_t nl = ahead_layers_.size();
    const int NE = g.n_expert;
    core::ExpertTier* tier = m_.tier();
    ahead_away_.resize(nl);
    for (size_t li = 0; li < nl; ++li) plan_away(ahead_layers_[li], T, ahead_away_[li]);

    int64_t total_file = 0;
    for (size_t li = 0; li < nl; ++li) {
        const int il = ahead_layers_[li];
        for (int e = 0; e < NE; ++e) {
            if (ahead_away_[li][(size_t) e]) continue;
            const core::ExpertTier::Source src = tier->locate(il, e);
            if (!src.dev && !src.pinned && !src.peer) ++total_file;
        }
    }

    if (total_file > 0) {
        if (!m_.prompt_ring() || m_.prompt_ring_pieces() < kPromptStageExperts) return;
        if (!pf_) pf_ = new Prefetch;
        std::string err;
        if (!pf_->ensure_open(m_, err)) {
            basalt::log::warn("basalt glm5next", "ahead file reader unavailable: %s", err.c_str());
            return;
        }
        pf_->idx.assign(nl, std::vector<int32_t>((size_t) NE, -1));
        pf_->list.assign(nl, {});
        pf_->base.assign(nl + 1, 0);
        for (size_t li = 0; li < nl; ++li) {
            const int il = ahead_layers_[li];
            for (int e = 0; e < NE; ++e) {
                if (ahead_away_[li][(size_t) e]) continue;
                const core::ExpertTier::Source src = tier->locate(il, e);
                if (src.dev || src.pinned || src.peer) continue;
                pf_->idx[li][(size_t) e] = (int32_t) pf_->list[li].size();
                pf_->list[li].push_back(e);
            }
            pf_->base[li + 1] = pf_->base[li] + (int64_t) pf_->list[li].size();
        }
        cudaStreamSynchronize(copy_);
        for (const auto& o : pf_->out) pf_->events.push_back(o.first);
        pf_->out.clear();
        pf_->ready = 0;
        pf_->released = 0;
        pf_->failed = false;
        pf_->stop = false;
        pf_->on = true;
        pf_->th = std::thread([this] { pf_->loop(m_, ahead_layers_); });
    }

    issued_ = consumed_ = ahead_blob_issued_ = 0;
    std::fill(std::begin(ahead_slot_owner_), std::end(ahead_slot_owner_), -1);
    ahead_active_ = true;
    pump_ahead();
}

int PromptMoe::group_copy_blobs(int64_t seq) const {
    const int NE = m_.geo().n_expert;
    const int G = (NE + kPromptStageExperts - 1) / kPromptStageExperts;
    const int li = (int) (seq / G), gr = (int) (seq % G);
    const int il = ahead_layers_[(size_t) li];
    if (!ahead_all_zero_copy_) return kPromptStageExperts;
    core::ExpertTier* tier = m_.tier();
    int need = 0;
    for (int q = 0; q < kPromptStageExperts; ++q) {
        const int e = gr * kPromptStageExperts + q;
        if (e >= NE) break;
        if (ahead_away_[(size_t) li][(size_t) e]) continue;
        if (tier->locate(il, e).dev) continue;
        ++need;
    }
    return need;
}

bool PromptMoe::can_issue_next(bool non_blocking) const {
    if (!ahead_active_) return false;
    const int NE = m_.geo().n_expert;
    const int G = (NE + kPromptStageExperts - 1) / kPromptStageExperts;
    if (issued_ >= (int64_t) ahead_layers_.size() * G) return false;
    if (issued_ - consumed_ >= kAheadDesc) return false;
    if (ahead_all_zero_copy_) {
        const int need = group_copy_blobs(issued_);
        const int64_t in_use = issued_ > consumed_ ? (ahead_blob_issued_ - dstage_[consumed_ % kAheadDesc].blob_lo) : 0;
        if (in_use + need > kAheadBlobs) return false;
    } else if (issued_ - consumed_ >= kAheadGroups) {
        return false;
    }
    if (non_blocking && pf_ && pf_->on) {
        pf_->release_done(false);
        const int li = (int) (issued_ / G), gr = (int) (issued_ % G);
        int64_t last = -1;
        for (int q = 0; q < kPromptStageExperts && gr * kPromptStageExperts + q < NE; ++q) {
            const int32_t pi = pf_->idx[(size_t) li][(size_t) (gr * kPromptStageExperts + q)];
            if (pi >= 0) last = pf_->base[(size_t) li] + pi;
        }
        if (last >= 0) {
            std::lock_guard<std::mutex> lk(pf_->mu);
            if (!pf_->failed && pf_->ready <= last) return false;
        }
    }
    return true;
}

void PromptMoe::pump_ahead() {
    if (!ahead_active_) return;
    std::string ignored;
    while (can_issue_next(/*non_blocking=*/true))
        if (!issue_next(ignored)) break;
}

bool PromptMoe::issue_next(std::string& err) {
    const int NE = m_.geo().n_expert;
    const int G = (NE + kPromptStageExperts - 1) / kPromptStageExperts;
    const int64_t seq = issued_;
    const int li = (int) (seq / G), gr = (int) (seq % G);
    const int il = ahead_layers_[(size_t) li];
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const size_t down_off = m_.expert_layout(il).down_off;
    core::ExpertTier* tier = m_.tier();
    AheadDesc& D = dstage_[seq % kAheadDesc];

    int64_t last = -1;
    if (pf_ && pf_->on) {
        for (int q = 0; q < kPromptStageExperts && gr * kPromptStageExperts + q < NE; ++q) {
            const int32_t pi = pf_->idx[(size_t) li][(size_t) (gr * kPromptStageExperts + q)];
            if (pi >= 0) last = pf_->base[(size_t) li] + pi;
        }
        if (last >= 0 && !pf_->wait_ready(last, err)) return false;
    }

    if (seq >= kAheadDesc) {
        cudaEventSynchronize(D.copied);
        cudaStreamWaitEvent(copy_, D.done, 0);
    }

    int64_t cursor = ahead_blob_issued_;
    if (ahead_all_zero_copy_) {
        const int need = group_copy_blobs(seq);
        int64_t wait_seq = -1;
        for (int k = 0; k < need; ++k) {
            const int64_t owner = ahead_slot_owner_[(ahead_blob_issued_ + k) % kAheadBlobs];
            if (owner > wait_seq) wait_seq = owner;
        }
        if (wait_seq >= 0 && seq - wait_seq < kAheadDesc)
            cudaStreamWaitEvent(copy_, dstage_[wait_seq % kAheadDesc].done, 0);
        D.blob_lo = ahead_blob_issued_;
        D.blob_hi = ahead_blob_issued_ + need;
        D.slab = nullptr;
        ahead_blob_issued_ = D.blob_hi;
    } else {
        if (seq >= kAheadGroups)
            cudaStreamWaitEvent(copy_, dstage_[(seq - kAheadGroups) % kAheadDesc].done, 0);
        D.blob_lo = D.blob_hi = 0;
        D.slab = ahead_pool_ + (size_t) (seq % kAheadGroups) * ahead_slab_bytes_;
    }

    uint8_t* const ring = m_.prompt_ring();
    const int ring_pieces = m_.prompt_ring_pieces();
    const size_t ring_stride = m_.prompt_ring_stride();
    int nq = 0;
    for (int q = 0; q < kPromptStageExperts; ++q) {
        const int e = gr * kPromptStageExperts + q;
        if (e >= NE) break;
        nq = q + 1;
        if (ahead_away_[(size_t) li][(size_t) e]) {
            D.w_gu_h[q] = nullptr;
            D.w_d_h[q] = nullptr;
            continue;
        }
        const core::ExpertTier::Source src = tier->locate(il, e);
        if (ahead_all_zero_copy_ && src.dev) {
            D.w_gu_h[q] = src.dev;
            D.w_d_h[q] = src.dev + down_off;
            continue;
        }
        uint8_t* dst = nullptr;
        if (ahead_all_zero_copy_) {
            const int s_idx = (int) (cursor++ % kAheadBlobs);
            dst = ahead_pool_ + (size_t) s_idx * stride_;
            ahead_slot_owner_[s_idx] = seq;
        } else {
            dst = D.slab + (size_t) q * stride_;
        }
        cudaError_t ce = cudaSuccess;
        if (src.dev) {
            ce = cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
        } else if (src.pinned) {
            ce = cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
        } else if (src.peer) {
            ce = cudaMemcpyPeerAsync(dst, m_.device(), src.peer, tier->peer_for(il)->device(), el.blob_bytes, copy_);
        } else {
            const int64_t pf_seq = pf_->base[(size_t) li] + pf_->idx[(size_t) li][(size_t) e];
            const FileSpan sp = expert_span(m_.pack(), il, e);
            const uint8_t* src_pin = ring + (size_t) (pf_seq % ring_pieces) * ring_stride + sp.skip;
            ce = cudaMemcpyAsync(dst, src_pin, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
        }
        if (ce != cudaSuccess) {
            err = std::string("glm5next prompt: ahead expert copy: ") + cudaGetErrorString(ce);
            return false;
        }
        D.w_gu_h[q] = dst;
        D.w_d_h[q] = dst + down_off;
    }

    if (ahead_all_zero_copy_ && nq > 0) {
        if (cudaMemcpyAsync(D.w_gu, D.w_gu_h, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_) !=
                cudaSuccess ||
            cudaMemcpyAsync(D.w_d, D.w_d_h, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_) !=
                cudaSuccess) {
            err = std::string("glm5next prompt: ahead pointer upload: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    cudaEventRecord(D.copied, copy_);
    if (last >= 0) {
        cudaEvent_t ev = nullptr;
        if (!pf_->events.empty()) {
            ev = pf_->events.back();
            pf_->events.pop_back();
        } else if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "glm5next prompt: cannot create ahead ring event";
            return false;
        }
        cudaEventRecord(ev, copy_);
        pf_->out.emplace_back(ev, last + 1);
    }
    ++issued_;
    return true;
}

bool PromptMoe::routed_ahead(int il, int T, const float* x, const int32_t* ids, const float* w, float clamp,
                             float* out, std::string& err) {
    (void) ids;
    const Geometry& g = m_.geo();
    const int K = g.n_used, NE = g.n_expert;
    const int G = (NE + kPromptStageExperts - 1) / kPromptStageExperts;
    const int li = (il >= 0 && (size_t) il < layer_to_li_.size()) ? layer_to_li_[(size_t) il] : -1;
    if (li < 0 || consumed_ != (int64_t) li * G) {
        err = "glm5next prompt: ahead layer sequence mismatch";
        return false;
    }
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const std::vector<uint8_t>& away = ahead_away_[(size_t) li];
    auto n_rows = [&](int e) { return (int64_t) (start_[(size_t) e + 1] - start_[(size_t) e]); };
    auto here = [&](int e) { return away[(size_t) e] ? (int64_t) 0 : n_rows(e); };

    std::vector<int> peer_e;
    std::vector<int64_t> ex_start((size_t) NE + 1, 0);
    int64_t at = 0;
    for (int e = 0; e < NE; ++e) {
        if (!away[(size_t) e]) {
            for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i) {
                tok_pin_[at] = pairs_[(size_t) i] / K;
                map_pin_[pairs_[(size_t) i]] = (int32_t) at;
                ++at;
            }
        } else if (n_rows(e)) {
            peer_e.push_back(e);
        }
        ex_start[(size_t) e + 1] = at;
    }
    const int64_t main_rows = at;
    if (!start_peer(il, T, x, peer_e, at, clamp, err)) return false;

    const int buf = li & 1;
    cudaEventSynchronize(ab_done_[buf]);
    struct Range {
        int q0 = 0, q1 = 0;
        int64_t rows = 0, max_rows = 0;
        size_t bnd_off = 0;
    };
    std::vector<std::vector<Range>> granges((size_t) G);
    size_t bnd_total = 0;
    for (int gr = 0; gr < G; ++gr) {
        const int e0 = gr * kPromptStageExperts, e1 = std::min(NE, e0 + kPromptStageExperts);
        for (int q0 = e0; q0 < e1;) {
            if (here(q0) == 0) {
                ++q0;
                continue;
            }
            int q1 = q0, last_e = q0;
            int64_t rows = 0, max_rows = 0;
            while (q1 < e1 && (q1 == q0 || rows + here(q1) <= cap_)) {
                const int64_t c = here(q1);
                rows += c;
                max_rows = std::max(max_rows, c);
                if (c > 0) last_e = q1;
                ++q1;
            }
            q1 = last_e + 1;
            int32_t* const bh = ab_pin_[buf] + bnd_total;
            for (int q = q0; q <= q1; ++q) bh[q - q0] = (int32_t) (ex_start[(size_t) q] - ex_start[(size_t) q0]);
            granges[(size_t) gr].push_back({q0, q1, rows, max_rows, bnd_total});
            bnd_total += (size_t) (q1 - q0 + 1);
            q0 = q1;
        }
    }

    if (main_rows > 0 &&
        cudaMemcpyAsync(tok_, tok_pin_, (size_t) main_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) !=
            cudaSuccess) {
        err = "glm5next prompt: the row tokens' upload failed";
        return false;
    }
    if (cudaMemcpyAsync(map_, map_pin_, (size_t) T * (size_t) K * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) !=
        cudaSuccess) {
        err = "glm5next prompt: the row map's upload failed";
        return false;
    }
    if (bnd_total > 0 &&
        cudaMemcpyAsync(ab_dev_[buf], ab_pin_[buf], bnd_total * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) !=
            cudaSuccess) {
        err = "glm5next prompt: the ahead bounds upload failed";
        return false;
    }
    cudaEventRecord(host_done_, stream_);
    cudaEventRecord(ab_done_[buf], stream_);
    if (main_rows > 0) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g.n_embd, g.n_embd, T, stream_);

    const bool non_block_refill = pf_ && pf_->on;
    for (int gr = 0; gr < G; ++gr) {
        while (issued_ <= consumed_)
            if (!issue_next(err)) return false;
        AheadDesc& D = dstage_[consumed_ % kAheadDesc];
        const int e0 = gr * kPromptStageExperts;
        cudaStreamWaitEvent(stream_, D.copied, 0);
        for (const Range& rg : granges[(size_t) gr]) {
            const uint8_t* blobs = ahead_all_zero_copy_ ? nullptr : (D.slab + (size_t) (rg.q0 - e0) * stride_);
            const void* const* w_gu = ahead_all_zero_copy_ ? (D.w_gu + (rg.q0 - e0)) : nullptr;
            const void* const* w_d = ahead_all_zero_copy_ ? (D.w_d + (rg.q0 - e0)) : nullptr;
            products(il, T, blobs, w_gu, w_d, ab_dev_[buf] + rg.bnd_off, rg.q1 - rg.q0, ex_start[(size_t) rg.q0],
                     rg.rows, rg.max_rows, clamp);
        }
        cudaEventRecord(D.done, stream_);
        ++consumed_;
        while (can_issue_next(non_block_refill))
            if (!issue_next(err)) return false;
    }

    if (!peer_e.empty() && !m_.tier()->share_for(il)->join(stream_, err)) return false;
    weighted_sum_map(rows_, map_, w, T, K, g.n_embd, out, stream_);
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        err = std::string("glm5next prompt: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool PromptMoe::short_file_begin(int il, const std::vector<int>& file_e, size_t first, size_t& end, std::string& err) {
    if (!pf_) pf_ = new Prefetch;
    if (!pf_->ensure_open(m_, err)) return false;
    if (short_file_copied_ && cudaEventSynchronize(short_file_copied_) != cudaSuccess) {
        err = std::string("glm5next prompt: waiting for prior file copies: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const size_t cap = (size_t) m_.prompt_ring_pieces();
    end = std::min(file_e.size(), first + cap);
    const size_t count = end - first;
    pf_->short_states = std::vector<core::FileReads::ReadState>(count);
    std::vector<core::FileReads::Blob> blobs;
    blobs.reserve(count);
    uint8_t* const ring = m_.prompt_ring();
    const size_t rstride = m_.prompt_ring_stride();
    for (size_t i = 0; i < count; ++i) {
        const FileSpan sp = expert_span(m_.pack(), il, file_e[first + i]);
        blobs.push_back({sp.offset, sp.bytes, ring + i * rstride, &pf_->short_states[i]});
    }
    pf_->reads.start(blobs);
    pf_->short_active = true;
    return true;
}

const uint8_t* PromptMoe::short_file_take(int il, int e, size_t idx, size_t first, std::string& err) {
    const size_t slot = idx - first;
    if (!pf_ || slot >= pf_->short_states.size()) {
        err = "glm5next prompt: short file slot out of range";
        return nullptr;
    }
    if (!pf_->reads.wait_one(pf_->short_states[slot], err)) return nullptr;
    const FileSpan sp = expert_span(m_.pack(), il, e);
    return m_.prompt_ring() + slot * m_.prompt_ring_stride() + sp.skip;
}

void PromptMoe::short_file_end() {
    if (!pf_ || !pf_->short_active) return;
    std::string ignored;
    (void) pf_->reads.wait(ignored);
    pf_->short_active = false;
}

}  // namespace basalt::models::glm5next
