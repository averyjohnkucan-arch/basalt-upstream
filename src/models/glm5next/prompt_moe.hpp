// src/models/glm5next/prompt_moe.hpp - a prompt chunk's routed experts, as one batch per expert.
//
// A decode window runs its experts through the tier's lookup, eight tokens a block: the card computes the experts it
// holds and the CPU pool the rest. A prompt chunk routes to nearly every expert of a layer many times over, so the
// chunk's (token, slot) pairs are grouped by expert instead, each expert's blob is staged on the main card once - from
// its card slot, its pinned RAM place or the mapped file - and multiplied over all of its rows through the MMQ products
// (gate/up, the clamped SwiGLU, down). With `--gpu-mode peer` the second card computes its own experts and a priced
// share of the RAM ones over its own link (prefill::PeerShare), beside the main card. Every row is a card row over a
// q8_1 activation, wherever the tier keeps the expert, and the weighted sum takes a token's picks in k order.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "basalt/prefill/moe_mmq.hpp"
#include "models/glm5next/pack.hpp"

namespace basalt::models::glm5next {

class GlmModel;

/// Experts staged together for one launch of the products, and the staged sets in flight.
inline constexpr int kPromptStageExperts = 8;
inline constexpr int kPromptStages = 3;
/// Compact cross-layer ahead pool: experts held in flight ahead of the compute stream across layer boundaries.
inline constexpr int kAheadGroups = 4;
inline constexpr int kAheadBlobs = kAheadGroups * kPromptStageExperts;
inline constexpr int kAheadDesc = 16;

/// The bytes between two staged experts, the same for every layer: the largest blob rounded up to whole blocks of every
/// layer's formats and 16 bytes. The products find expert q at q times this stride counted in blocks of the matrix's
/// format, so a stride that is not a whole number of a layer's blocks reads that layer's later experts from the wrong
/// bytes.
uint64_t prompt_stage_stride(const Pack& p);

/// Whether this build and pack can run prompt chunks this way: the MMQ path is built and covers every layer's formats.
bool prompt_moe_usable(const Pack& p);

/// The device bytes the path keeps for the whole session (its staging), which the pass's footprint counts.
uint64_t prompt_moe_fixed_bytes(const Pack& p);

class PromptMoe final {
public:
    PromptMoe(const GlmModel& model, cudaStream_t stream) : m_(model), stream_(stream) {}
    ~PromptMoe();
    PromptMoe(const PromptMoe&) = delete;
    PromptMoe& operator=(const PromptMoe&) = delete;

    /// The staging buffers and the copy stream; the MMQ tiles readied on every card that runs them.
    bool init(std::string& err);

    /// The per-token buffers of a chunk of up to `tokens` tokens, each block handed to `alloc` (the pass's window
    /// scratch, so its plan bounds them and a resize frees them).
    template <class Alloc>
    bool size(int tokens, Alloc&& alloc) {
        const Need r = rows_for(tokens);
        cap_ = 0;
        if (!alloc((void**) &rows_, r.rows) || !alloc((void**) &map_, r.map) || !alloc((void**) &ident_, r.ident) ||
            !alloc((void**) &tok_, r.tok) || !alloc((void**) &gu_, r.gu) || !alloc((void**) &h_, r.h) ||
            !alloc(&xq_tok_, r.xq_tok) || !alloc(&xq1_, r.xq1) || !alloc(&xq2_, r.xq2))
            return false;
        prefill::mmq::iota(ident_, (int64_t) r.ident, stream_);
        cap_ = tokens;
        return true;
    }
    /// The window was freed: nothing of it may be used until the next `size`.
    void forget() { cap_ = 0; }
    int cap() const { return cap_; }

    /// Overlapped D2H of the router's ids [T * n_used]: start_ids queues the copy on a non-blocking stream right after
    /// the router so the shared expert can execute on the main stream before wait_ids synchronizes on the copy.
    bool start_ids(const int32_t* d_ids, int32_t* h_ids, int T, std::string& err);
    bool wait_ids(std::string& err);

    /// Compact cross-layer ahead pool allocated on demand for prompts and released at end_prompt so decode keeps full
    /// VRAM. `ring_bytes` reports its device footprint; `open_ring` allocates it (false if out of memory, falling back
    /// to per-launch staging).
    uint64_t ring_bytes() const;
    bool open_ring();
    void close_ring();
    bool ring_on() const { return ahead_pool_ != nullptr; }
    /// Starts or ends cross-layer expert prefetching for a chunk of `T` tokens; `pump_ahead` issues ready groups
    /// without blocking while dense or attention sublayers run.
    void chunk_begin(int T);
    void pump_ahead();
    void chunk_end();
    struct ChunkGuard {
        PromptMoe* pm = nullptr;
        ~ChunkGuard() {
            if (pm) pm->chunk_end();
        }
    };

    /// out[t] = sum_k w[t][k] * expert(ids[t][k])(x[t]) over T <= cap() tokens of model layer `layer`: `x` and `w` on
    /// the device, `ids` on the host. Queued on the pass's stream.
    bool routed(int layer, int T, const float* x, const int32_t* ids, const float* w, float clamp, float* out,
                std::string& err);

private:
    /// The 4-byte units each per-token buffer takes for `tokens` tokens (prefill_plan.hpp bounds the same sum).
    struct Need {
        uint64_t rows, map, ident, tok, gu, h, xq_tok, xq1, xq2;
    };
    Need rows_for(int tokens) const;
    /// Which experts of layer `il` the second card takes in a chunk of `T` tokens before its routing is known: its own,
    /// and the RAM ones its link prices lower with every expert taking an even share of the rows.
    void plan_away(int il, int T, std::vector<uint8_t>& away) const;
    size_t read_past_bytes() const;
    int group_copy_blobs(int64_t seq) const;
    bool can_issue_next(bool non_blocking) const;
    bool issue_next(std::string& err);
    bool routed_ahead(int il, int T, const float* x, const int32_t* ids, const float* w, float clamp, float* out,
                      std::string& err);
    bool short_file_begin(int il, const std::vector<int>& file_e, size_t first, size_t& end, std::string& err);
    const uint8_t* short_file_take(int il, int e, size_t idx, size_t first, std::string& err);
    void short_file_end();
    void destroy_prefetch();
    /// The second card's share of a layer: `experts` (with rows), its rows from row `at` of rows_ on.
    bool start_peer(int il, int T, const float* x, const std::vector<int>& experts, int64_t& at, float clamp,
                    std::string& err);
    void group_pairs(int T, const int32_t* ids);
    /// Queues the copy of (il, e) to `dst` on the copy stream, from wherever the tier keeps it.
    bool copy_expert(int il, int e, uint8_t* dst, std::string& err);
    /// One launch's products over the main card's rows [pos, pos + rows). When `w_gu` and `w_d` are non-null, reads
    /// per-expert device pointers directly (zero-copy VRAM experts + staged non-VRAM experts); otherwise strided `blobs`.
    void products(int il, int T, const uint8_t* blobs, const void* const* w_gu, const void* const* w_d,
                  const int32_t* bounds, int nb, int64_t pos, int64_t rows, int64_t max_rows, float clamp);
    /// The second card's rows joined, the map uploaded and the weighted sum queued.
    bool finish(int il, int T, const float* w, float* out, bool peer, std::string& err);

    struct Stage {
        uint8_t* blobs = nullptr;      // kPromptStageExperts staged experts, stride_ apart, then a zeroed tail
        int32_t* bounds = nullptr;     // device: the launch's row bounds
        int32_t* host = nullptr;       // pinned: the bounds as uploaded
        const void** w_gu = nullptr;   // device: per-expert gate/up pointers (zero-copy path)
        const void** w_d = nullptr;    // device: per-expert down pointers (zero-copy path)
        const void** w_gu_h = nullptr; // pinned: gate/up pointers as uploaded
        const void** w_d_h = nullptr;  // pinned: down pointers as uploaded
        cudaEvent_t copied = nullptr, done = nullptr;
    };

    const GlmModel& m_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t copy_ = nullptr;
    cudaStream_t ids_stream_ = nullptr;
    cudaEvent_t ids_ready_ = nullptr, ids_done_ = nullptr, host_done_ = nullptr;
    prefill::mmq::Context ctx_;
    Stage stage_[kPromptStages];
    uint64_t launch_ = 0;
    size_t stride_ = 0;
    int cap_ = 0;
    // the window's blocks, owned by the pass's scratch
    float* rows_ = nullptr;     // [T * K][n_embd] every pair's expert row, main card's first, then the second card's
    int32_t* map_ = nullptr;    // [T * K] pair -> its row in rows_ (-1: a pick nothing computes)
    int32_t* ident_ = nullptr;  // [T * K + tile] the identity row map the products write through
    int32_t* tok_ = nullptr;    // [T * K] the token of every main-card row, launch after launch
    float* gu_ = nullptr;       // [T][2 n_ff] a launch's gate and up rows
    float* h_ = nullptr;        // [T][n_ff] its SwiGLU (unfused fallback when clamp <= 0 or n_ff % 4 != 0)
    void* xq_tok_ = nullptr;    // the chunk's T activations in q8_1, quantized once per layer
    void* xq1_ = nullptr;       // a launch's activations in q8_1, gathered from xq_tok_
    void* xq2_ = nullptr;       // ... and its SwiGLU, for the down product
    int32_t* tok_pin_ = nullptr;  // pinned [kMaxChunk * K]: the main card's row tokens of a layer, uploaded once
    int32_t* map_pin_ = nullptr;  // pinned [kMaxChunk * K]: the layer's pair -> row map
    std::vector<int32_t> start_, fill_, pairs_;   // the layer's pairs grouped by expert
    std::vector<std::vector<int32_t>> peer_tok_;  // the second card's experts' row tokens
    // compact cross-layer ahead pool and file-read prefetch state (prompt_moe_ahead.cpp)
    struct AheadDesc {
        uint8_t* slab = nullptr;       // non-zero-copy slab base, null in zero-copy mode
        const void** w_gu = nullptr;   // device: per-expert gate/up pointers
        const void** w_d = nullptr;    // device: per-expert down pointers
        const void** w_gu_h = nullptr; // pinned: gate/up pointers as uploaded
        const void** w_d_h = nullptr;  // pinned: down pointers as uploaded
        cudaEvent_t copied = nullptr, done = nullptr;
        int64_t blob_lo = 0, blob_hi = 0;
    };
    struct Prefetch;
    uint8_t* ahead_pool_ = nullptr;
    size_t ahead_slab_bytes_ = 0;
    bool ahead_all_zero_copy_ = false;
    bool ahead_active_ = false;
    AheadDesc dstage_[kAheadDesc];
    int64_t ahead_slot_owner_[kAheadBlobs] = {};
    int64_t issued_ = 0, consumed_ = 0, ahead_blob_issued_ = 0;
    int32_t* ab_dev_[2] = {};
    int32_t* ab_pin_[2] = {};
    cudaEvent_t ab_done_[2] = {};
    cudaEvent_t short_file_copied_ = nullptr;
    std::vector<int> ahead_layers_;
    std::vector<int> layer_to_li_;
    std::vector<std::vector<uint8_t>> ahead_away_;
    Prefetch* pf_ = nullptr;
};

}  // namespace basalt::models::glm5next
