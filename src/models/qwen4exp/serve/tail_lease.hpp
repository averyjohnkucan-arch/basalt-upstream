// src/models/qwen4exp/serve/tail_lease.hpp - pure host policies for 2-card split batching vision eligibility,
// lazy free-VRAM vision residency, and zero-refill Vision->Prompt expert-cache tail handoff.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

/// Minimum free VRAM spare (128 MiB) kept above a lazily resident free-VRAM vision encoder arena.
inline constexpr size_t kTensorVisionSpare = (size_t) 128 << 20;

/// True when any slot currently holds a non-zero M-RoPE image position range (actively reading picture rows).
/// Multimodal sessions that have finished reading images return their range to 0 and shift the identity rows
/// on both chains, so they remain eligible for 2-card pipelined batching.
template <class Range>
bool pipe_batch_vision_blocks(const Range& vis_slots) {
    return std::any_of(vis_slots.begin(), vis_slots.end(), [](const auto& s) { return s.range != 0; });
}

/// Whether `need_bytes` fits in `free_bytes` while leaving at least `spare_bytes` free.
inline bool vision_free_vram_fits(uint64_t free_bytes, uint64_t spare_bytes, uint64_t need_bytes) {
    return free_bytes >= spare_bytes && need_bytes <= free_bytes - spare_bytes;
}

/// Whether a vision encoder arena already allocated in free VRAM may remain lazily resident after an image
/// command completes: true when live free VRAM still meets or exceeds `spare_bytes`.
inline bool vision_lazy_keep_ok(uint64_t free_bytes, uint64_t spare_bytes) {
    return free_bytes >= spare_bytes;
}

/// Whether a cache-tail vision loan (`lent_count > 0`, `lent_chunk == 0`) should defer refilling its lent
/// expert-cache slots on `images_done()` so an immediately-following prompt read (or next vision encode)
/// can hand off overlapping tail slots via `split_loan` without a tear-down/refill round-trip.
/// Only defers when the prompt path borrows from this cache (`prompt_first >= 0`); otherwise the prompt path
/// would skip the cache and leave the loan orphaned until the next decode/KV drain.
inline bool vision_defer_cache_return(int32_t prompt_first, size_t lent_count, int64_t lent_chunk) {
    return prompt_first >= 0 && lent_count > 0 && lent_chunk == 0;
}

}  // namespace basalt::models::qwen4exp::serve
