// src/core/expert_tier_catchup.cpp - post-prefill VRAM expert cache catch-up and cancellable tail page-cache warmer.
// Adapted from Project Maya 1.2.16 (MIT).
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/memory.hpp"
#include "expert_tier_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::core {

bool ExpertTier::can_warm_page_cache() const {
    const bool has_backing = s_.fd >= 0 || file_.data() != nullptr;
    return tail_warm_eligible(homes_.file, s_.diag_tier_frozen, reads_.is_open(), reads_.unbuffered(), has_backing);
}

void ExpertTier::record_prefill_routes(int layer, const int32_t* ids, int T, int k) {
    if (s_.diag_tier_frozen || tier_failed_ || n_layers_ <= 0 || n_expert_ <= 0) return;
    if (layer < 0 || layer >= n_layers_ || !ids || T <= 0 || k <= 0) return;
    const bool want_counts = !all_on_main() || lent_bytes_ > 0 || lent_per_layer_ > 0 || ext_per_layer_ < ext_n_;
    const bool want_tail = can_warm_page_cache();
    if (!want_counts && !want_tail) return;
    prefill_acc_.record(layer, n_layers_, n_expert_, ids, T, k, want_counts, want_tail);
}

void ExpertTier::catchup_after_prefill(int budget_ms, const std::function<bool()>& cancel) {
    if (s_.diag_tier_frozen || tier_failed_ || !copy_stream_ || n_layers_ <= 0 || n_expert_ <= 0) return;
    if (!prefill_acc_.has_counts()) return;
    if (all_on_main()) {
        prefill_acc_.counts.clear();
        return;
    }

    const core::OnDevice on(device_);
    land_all();
    if (tier_failed_) {
        prefill_acc_.counts.clear();
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    fold_prefill_heat(n_layers_, n_expert_, prefill_acc_.counts, looks_, stamp_, tick_);

    const int saved_cap = claim_cap_;
    claim_cap_ = (int) kMaxPending;
    const bool allow_homes = homes_.main > 0;
    const auto is_eligible = [&](int l, int e) -> bool {
        if (live_n(l) + ext_live_n(l) <= 0 || live_n(l) + ext_live_n(l) >= n_expert_) return false;
        const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (res_[idx] >= 0) return false;
        if (!pinned(l, e) || !cuda_pinned(l)) return false;
        if (!peers_.empty() && peer_blob(l, e) != nullptr) return false;
        return !ram_in_flight(l, e);
    };
    const auto victim_count = [&](int l, int e) -> int64_t {
        uint64_t best = ~0ull;
        const int32_t slot = oldest_slot(l, allow_homes, best, blob_bytes_at(l, e));
        if (slot < 0 || best == tick_) return -2;
        const int32_t v = owner_[(size_t) slot];
        if (v < 0) return -1;
        return (int64_t) prefill_acc_.counts[(size_t) l * (size_t) n_expert_ + (size_t) v];
    };
    const auto do_swap = [&](int l, int e) -> bool {
        if (free_events_.empty()) land_all();
        if (tier_failed_) return false;
        return claim(l, e, blob_of(l, e), copy_stream_, allow_homes, /*whole=*/true, /*later=*/false) >= 0;
    };
    const auto flush_batch = [&] { land_all(); };
    const auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    const auto is_cancelled = [&]() -> bool { return tier_failed_ || (cancel && cancel()); };

    const CatchupStats st =
        run_catchup_rounds(n_layers_, n_expert_, prefill_acc_.counts, budget_ms, kCatchupBatchSwaps, is_eligible,
                           victim_count, do_swap, flush_batch, elapsed_ms, is_cancelled);

    claim_cap_ = saved_cap;
    ++tick_;
    prefill_acc_.counts.clear();

    if (st.swaps > 0) {
        const double ms = elapsed_ms();
        basalt::log::info(s_.area.c_str(), "post-prefill VRAM catch-up: %d experts in %d rounds (%.1f ms%s)",
                          st.swaps, st.rounds, ms,
                          st.cancelled ? ", cancelled" : st.budget_hit ? ", budget" : "");
    }
}

void ExpertTier::cancel_warm() {
    warm_cancel_.store(true, std::memory_order_release);
    if (warm_thread_.joinable()) warm_thread_.join();
}

void ExpertTier::start_tail_warm() {
    cancel_warm();
    if (!prefill_acc_.has_tail() || !can_warm_page_cache() || tier_failed_) {
        prefill_acc_.tail_ids.clear();
        prefill_acc_.tail_k.clear();
        return;
    }

    const uint64_t avail = platform::available_memory();
    const uint64_t margin = std::max(platform::ram_reserve(), kTailWarmMinMarginBytes);
    const uint64_t budget = tail_warm_budget_bytes(avail, margin);
    if (budget == 0) {
        prefill_acc_.tail_ids.clear();
        prefill_acc_.tail_k.clear();
        return;
    }

    const uint8_t* const mapped_base = file_.data();
    const uint64_t mapped_size = file_.size();
    std::vector<TailWarmItem> plan = build_tail_warm_plan(
        prefill_acc_,
        [&](int l, int e) -> bool {
            const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
            if (res_[idx] >= 0 || pinned(l, e)) return false;
            if (!peers_.empty() && peer_blob(l, e) != nullptr) return false;
            return true;
        },
        [&](int l, int e) -> TailWarmItem {
            const uint64_t off = blob_off_at(l, e);
            const uint64_t bytes = blob_bytes_at(l, e);
            const void* ptr = (mapped_base != nullptr && off + bytes <= mapped_size) ? (mapped_base + off) : nullptr;
            return {off, bytes, ptr};
        });

    prefill_acc_.tail_ids.clear();
    prefill_acc_.tail_k.clear();
    if (plan.empty()) return;

    const int fd = s_.fd;
    warm_cancel_.store(false, std::memory_order_release);
    warm_thread_ = std::thread([this, plan = std::move(plan), budget, fd]() {
        (void) execute_tail_warm(
            plan, budget,
            [](const TailWarmItem& item) -> bool {
                return item.mapped != nullptr && platform::in_memory(item.mapped, item.bytes);
            },
            [fd](const TailWarmItem& item) {
                if (item.mapped != nullptr) platform::advise_willneed(item.mapped, item.bytes);
                else if (fd >= 0) platform::advise_willneed(fd, item.off, item.bytes);
            },
            [this]() -> bool { return warm_cancel_.load(std::memory_order_acquire); });
    });
}

}  // namespace basalt::core
