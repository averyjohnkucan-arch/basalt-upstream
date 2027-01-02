// tests/models/qwen4exp/serve/tail_lease_test.cpp - host-only tests for TailLease-Unify:
// 2-card split batching vision eligibility (range != 0 vs !imgs.empty()), lazy free-VRAM vision residency,
// and zero-refill Vision->Prompt / Vision->Vision expert-cache tail handoff via split_loan.
#include "basalt/program/image_loan.hpp"
#include "models/qwen4exp/serve/loan_moves.hpp"
#include "models/qwen4exp/serve/tail_lease.hpp"

#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* msg, int line) {
    if (ok) return;
    ++g_fail;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct FakeSlotVision {
    int range = 0;
    int32_t off = 0;
    std::vector<int> imgs;
};

}  // namespace

int main() {
    using basalt::models::qwen4exp::serve::LentEntry;
    using basalt::models::qwen4exp::serve::LoanSplit;
    using basalt::models::qwen4exp::serve::pipe_batch_vision_blocks;
    using basalt::models::qwen4exp::serve::split_loan;
    using basalt::models::qwen4exp::serve::vision_defer_cache_return;
    using basalt::models::qwen4exp::serve::vision_free_vram_fits;
    using basalt::models::qwen4exp::serve::vision_lazy_keep_ok;
    using basalt::program::image_loan_owed;
    using basalt::program::prompt_loan_out;
    using basalt::program::return_loan;

    // 1. 2-card split batching eligibility: s.range != 0 (not !s.imgs.empty()).
    {
        std::vector<FakeSlotVision> slots(4);
        CHECK(!pipe_batch_vision_blocks(slots));

        // Multimodal session finished reading images: imgs non-empty, range returned to 0 with shifted identity offset.
        slots[1].imgs = {10, 20};
        slots[1].range = 0;
        slots[1].off = -12;
        CHECK(!pipe_batch_vision_blocks(slots));

        // Another slot actively reading picture rows holds range > 0 -> blocks 2-card pipeline.
        slots[2].imgs = {30};
        slots[2].range = 1;
        slots[2].off = 4096;
        CHECK(pipe_batch_vision_blocks(slots));

        // Once slot 2 finishes its prompt read and gives back its range, 2-card pipeline is eligible again.
        slots[2].range = 0;
        slots[2].off = -8;
        CHECK(!pipe_batch_vision_blocks(slots));
    }

    // 2. Lazy free-VRAM vision residency and headroom boundary checks (including underflow safety).
    {
        constexpr uint64_t kMiB = 1ull << 20;
        constexpr uint64_t kSpare = 128 * kMiB;
        constexpr uint64_t kNeed = 512 * kMiB;

        CHECK(vision_free_vram_fits(kSpare + kNeed, kSpare, kNeed));
        CHECK(!vision_free_vram_fits(kSpare + kNeed - 1, kSpare, kNeed));
        CHECK(!vision_free_vram_fits(kSpare - 1, kSpare, 0));
        CHECK(vision_free_vram_fits(kSpare, kSpare, 0));

        // After encode: keep lazily resident iff live free VRAM >= spare.
        CHECK(vision_lazy_keep_ok(kSpare, kSpare));
        CHECK(vision_lazy_keep_ok(kSpare + 64 * kMiB, kSpare));
        CHECK(!vision_lazy_keep_ok(kSpare - 1, kSpare));
        CHECK(!vision_lazy_keep_ok(0, kSpare));
    }

    // 3. Deferred cache-tail vision return policy.
    {
        CHECK(vision_defer_cache_return(/*prompt_first=*/64, /*lent_count=*/10, /*lent_chunk=*/0));
        CHECK(vision_defer_cache_return(/*prompt_first=*/0, /*lent_count=*/1, /*lent_chunk=*/0));
        // Prompt does not borrow from this cache (first < 0): must NOT defer.
        CHECK(!vision_defer_cache_return(/*prompt_first=*/-1, /*lent_count=*/10, /*lent_chunk=*/0));
        // Nothing lent: nothing to defer.
        CHECK(!vision_defer_cache_return(/*prompt_first=*/64, /*lent_count=*/0, /*lent_chunk=*/0));
        // Already a prompt loan: not a vision loan.
        CHECK(!vision_defer_cache_return(/*prompt_first=*/64, /*lent_count=*/10, /*lent_chunk=*/512));
    }

    // 4. Zero-refill Vision -> Prompt split_loan handoff (Prompt tail >= Vision tail).
    {
        // Cache has 100 slots; experts 0..99 sit in slots 0..99.
        std::vector<int32_t> host_res(100);
        for (int32_t i = 0; i < 100; ++i) host_res[(size_t) i] = i;

        // Vision borrows slots [80, 100).
        std::vector<LentEntry> lent;
        int64_t lent_chunk = 0;
        const int32_t vis_first = 80;
        for (int32_t i = 0; i < 100; ++i) {
            if (host_res[(size_t) i] >= vis_first) {
                lent.emplace_back(i, host_res[(size_t) i]);
                host_res[(size_t) i] = -1;
            }
        }
        CHECK(lent.size() == 20);
        // images_done() detaches encoder and defers refill (prompt_first = 50 >= 0).
        CHECK(vision_defer_cache_return(50, lent.size(), lent_chunk));
        CHECK(image_loan_owed(/*encoder_attached=*/false, lent.size(), lent_chunk));
        CHECK(!prompt_loan_out(lent.size(), lent_chunk));

        // Immediately following PromptRead::lend() needs slots [70, 100).
        const int32_t prompt_first = 70;
        LoanSplit split = split_loan(lent, prompt_first);
        CHECK(split.back.empty());
        CHECK(split.again.size() == 20);
        int refills = 0;
        CHECK(return_loan(split.back, host_res, [&] { ++refills; return true; }));
        CHECK(refills == 0);   // ZERO redundant refill!

        lent = std::move(split.again);
        for (int32_t i = 0; i < 100; ++i) {
            if (host_res[(size_t) i] >= prompt_first) {
                lent.emplace_back(i, host_res[(size_t) i]);
                host_res[(size_t) i] = -1;
            }
        }
        lent_chunk = 1024;
        CHECK(lent.size() == 30);
        CHECK(!image_loan_owed(false, lent.size(), lent_chunk));
        CHECK(prompt_loan_out(lent.size(), lent_chunk));
        for (int32_t i = 0; i < 70; ++i) CHECK(host_res[(size_t) i] == i);
        for (int32_t i = 70; i < 100; ++i) CHECK(host_res[(size_t) i] == -1);
    }

    // 5. Partial-refill Vision -> Prompt split_loan handoff (Prompt tail < Vision tail).
    {
        std::vector<int32_t> host_res(100);
        for (int32_t i = 0; i < 100; ++i) host_res[(size_t) i] = i;

        // Vision borrows slots [70, 100).
        std::vector<LentEntry> lent;
        int64_t lent_chunk = 0;
        for (int32_t i = 70; i < 100; ++i) {
            lent.emplace_back(i, i);
            host_res[(size_t) i] = -1;
        }
        CHECK(vision_defer_cache_return(50, lent.size(), lent_chunk));

        // PromptRead::lend() only needs slots [85, 100).
        const int32_t prompt_first = 85;
        LoanSplit split = split_loan(lent, prompt_first);
        CHECK(split.back.size() == 15);
        CHECK(split.again.size() == 15);
        size_t refilled_slots = 0;
        CHECK(return_loan(split.back, host_res, [&] { refilled_slots += split.back.size(); return true; }));
        CHECK(refilled_slots == 15);   // Only [70, 85) refilled; [85, 100) had zero refill!
        lent = std::move(split.again);
        lent_chunk = 512;
        for (int32_t i = 0; i < 85; ++i) CHECK(host_res[(size_t) i] == i);
        for (int32_t i = 85; i < 100; ++i) CHECK(host_res[(size_t) i] == -1);
    }

    // 6. Vision -> Decode/KV drain: deferred vision loan is returned cleanly before decode or KV shrink.
    {
        std::vector<int32_t> host_res = {0, 1, 2, -1, -1};
        std::vector<LentEntry> lent = {{3, 3}, {4, 4}};
        const int64_t lent_chunk = 0;
        CHECK(image_loan_owed(false, lent.size(), lent_chunk));
        int copies = 0;
        CHECK(return_loan(lent, host_res, [&] { ++copies; return true; }));
        CHECK(copies == 1 && lent.empty());
        CHECK(host_res == std::vector<int32_t>({0, 1, 2, 3, 4}));
        CHECK(!image_loan_owed(false, lent.size(), lent_chunk));
    }

    // 7. Vision -> Vision reuse with split_loan + failure safety on split.back refill.
    {
        std::vector<int32_t> host_res(20);
        for (int32_t i = 0; i < 20; ++i) host_res[(size_t) i] = i;
        std::vector<LentEntry> lent;
        for (int32_t i = 10; i < 20; ++i) {
            lent.emplace_back(i, i);
            host_res[(size_t) i] = -1;
        }
        // Second image needs smaller tail [15, 20), but refill of [10, 15) fails first.
        LoanSplit split = split_loan(lent, 15);
        CHECK(!return_loan(split.back, host_res, [] { return false; }));
        // Original lent stays intact on failure so vis_loan_return can recover all 10 entries later.
        CHECK(lent.size() == 10);
        for (int32_t i = 10; i < 20; ++i) CHECK(host_res[(size_t) i] == -1);

        // Retry succeeds: only [10, 15) refilled, [15, 20) kept lent without refill.
        CHECK(return_loan(split.back, host_res, [] { return true; }));
        lent = std::move(split.again);
        CHECK(lent.size() == 5);
        for (int32_t i = 0; i < 15; ++i) CHECK(host_res[(size_t) i] == i);
        for (int32_t i = 15; i < 20; ++i) CHECK(host_res[(size_t) i] == -1);
    }

    if (g_fail == 0) std::printf("qwen4exp_tail_lease_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
