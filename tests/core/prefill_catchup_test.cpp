// tests/core/prefill_catchup_test.cpp - deterministic CPU tests for post-prefill VRAM catch-up and cancellable
// tail page-cache background warming (Project Maya 1.2.16).
#include "basalt/core/prefill_catchup.hpp"
#include "basalt/platform/memory.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

using namespace basalt::core;

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_fold_heat_and_tick_advance() {
    std::vector<uint32_t> counts = {0, 5, 2000, 10};
    std::vector<uint16_t> looks(4, 3);
    std::vector<uint64_t> stamp = {10, 10, 10, 10};
    uint64_t tick = 100;

    fold_prefill_heat(2, 2, counts, looks, stamp, tick);

    check(looks[0] == 3 && stamp[0] == 10, "unrouted expert unchanged");
    check(looks[1] == 8 && stamp[1] == 105, "routed expert count folded into looks and stamp");
    check(looks[2] == 3 + kCatchupCountCap && stamp[2] == 100 + kCatchupCountCap, "large count capped at kCatchupCountCap");
    check(looks[3] == 13 && stamp[3] == 110, "second layer routed expert folded");
    check(tick == 100 + kCatchupCountCap + 1, "tick advances strictly past highest folded stamp");
    for (uint64_t s : stamp) check(s < tick, "no folded stamp equals tick");
}

void test_catchup_zero_op_when_all_in_vram() {
    std::vector<uint32_t> counts = {10, 20, 30, 40};
    int swaps = 0;
    const CatchupStats st = run_catchup_rounds(
        2, 2, counts, 120, 8,
        [](int, int) { return false; },   // all experts already in VRAM
        [](int, int) -> int64_t { return 0; },
        [&](int, int) { ++swaps; return true; },
        [] {},
        [] { return 0.0; },
        [] { return false; });
    check(st.swaps == 0 && swaps == 0 && !st.budget_hit && !st.cancelled,
          "zero-op when every expert already fits in VRAM");
}

void test_catchup_bounded_budget_abort() {
    // 2 layers x 4 experts; experts 0,1 in VRAM (count 1), experts 2,3 in RAM (count 10, 8).
    std::vector<uint32_t> counts = {
        1, 1, 10, 8,
        1, 1, 9, 7,
    };
    std::vector<uint8_t> in_vram = {1, 1, 0, 0, 1, 1, 0, 0};
    double fake_ms = 0.0;
    int flushes = 0;
    std::vector<std::pair<int, int>> swapped;

    const CatchupStats st = run_catchup_rounds(
        2, 4, counts, /*budget_ms=*/25, /*batch_size=*/1,
        [&](int l, int e) { return !in_vram[(size_t) l * 4 + (size_t) e]; },
        [&](int l, int) -> int64_t {
            // Coldest VRAM expert in layer l
            int64_t best = 1000000;
            for (int e = 0; e < 4; ++e)
                if (in_vram[(size_t) l * 4 + (size_t) e])
                    best = std::min<int64_t>(best, counts[(size_t) l * 4 + (size_t) e]);
            return best;
        },
        [&](int l, int e) {
            in_vram[(size_t) l * 4 + (size_t) e] = 1;
            swapped.push_back({l, e});
            fake_ms += 15.0;   // 2 swaps = 30ms >= 25ms budget
            return true;
        },
        [&] { ++flushes; },
        [&] { return fake_ms; },
        [] { return false; });

    check(st.budget_hit && !st.cancelled, "catchup aborts when budget_ms is reached");
    check(st.swaps == 2 && swapped.size() == 2, "catchup stops after exceeding budget");
    check(swapped[0].first == 0 && swapped[0].second == 2, "round 0 picks layer 0 hottest RAM expert first");
    check(swapped[1].first == 1 && swapped[1].second == 2, "round 0 picks layer 1 hottest RAM expert second");
    check(flushes >= 2, "batch flushed before budget exit");
}

void test_catchup_cancel_abort() {
    std::vector<uint32_t> counts = {1, 50, 40, 30};
    std::vector<uint8_t> in_vram = {1, 0, 0, 0};
    std::atomic<bool> cancel{false};
    int flushes = 0;

    const CatchupStats st = run_catchup_rounds(
        1, 4, counts, /*budget_ms=*/120, /*batch_size=*/1,
        [&](int, int e) { return !in_vram[(size_t) e]; },
        [&](int, int) -> int64_t { return 1; },
        [&](int, int e) {
            in_vram[(size_t) e] = 1;
            cancel.store(true, std::memory_order_release);
            return true;
        },
        [&] { ++flushes; },
        [] { return 0.0; },
        [&] { return cancel.load(std::memory_order_acquire); });

    check(st.cancelled && !st.budget_hit, "catchup reports cancelled");
    check(st.swaps == 1, "catchup stops immediately after cancel triggers");
    check(flushes >= 1, "pending swap flushed before cancel return");
}

void test_catchup_skips_when_victim_hotter() {
    // VRAM holds expert 0 (count 50); RAM holds expert 1 (count 10). No swap should occur.
    std::vector<uint32_t> counts = {50, 10};
    const CatchupStats st = run_catchup_rounds(
        1, 2, counts, 120, 8,
        [](int, int e) { return e == 1; },
        [](int, int) -> int64_t { return 50; },
        [](int, int) { return true; },
        [] {},
        [] { return 0.0; },
        [] { return false; });
    check(st.swaps == 0, "does not evict a hotter VRAM expert for a colder RAM expert");
}

void test_tail_warmer_eligibility_and_budget() {
    check(!tail_warm_eligible(0, false, false, false, true), "zero-op when all experts fit in VRAM/RAM (file_homes=0)");
    check(!tail_warm_eligible(10, true, false, false, true), "zero-op when frozen");
    check(!tail_warm_eligible(10, false, true, true, true), "zero-op when O_DIRECT (reads_unbuffered=true)");
    check(tail_warm_eligible(10, false, true, false, true), "eligible when buffered reads (!reads_unbuffered)");
    check(tail_warm_eligible(10, false, false, false, true), "eligible when mmap-backed (!reads_open)");
    check(!tail_warm_eligible(10, false, false, false, false), "zero-op without backing fd or mapping");

    check(tail_warm_budget_bytes(3ull << 30, 4ull << 30) == 0, "zero budget when avail <= margin");
    check(tail_warm_budget_bytes(24ull << 30, 4ull << 30) == (10ull << 30), "budget = (avail - margin) / 2");
    check(tail_warm_budget_bytes(200ull << 30, 4ull << 30) == kTailWarmMaxBytes, "budget capped at 32 GiB");
}

void test_tail_warmer_reverse_order_resident_skip_and_thread_cancel() {
    PrefillRouteAccumulator acc;
    // Record 35 tokens on 2 layers (k = 2); only final 32 tokens should survive, reversed (last token first).
    std::vector<int32_t> l0(35 * 2), l1(35 * 2);
    for (int t = 0; t < 35; ++t) {
        l0[(size_t) t * 2 + 0] = t % 64;
        l0[(size_t) t * 2 + 1] = (t + 1) % 64;
        l1[(size_t) t * 2 + 0] = (t + 20) % 64;
        l1[(size_t) t * 2 + 1] = (t + 21) % 64;
    }
    acc.record(0, 2, 64, l0.data(), 35, 2, false, true);
    acc.record(1, 2, 64, l1.data(), 35, 2, false, true);
    check(acc.tail_ids[0].size() == (size_t) kTailWarmTokens * 2, "tail window trims to kTailWarmTokens");

    // Mark even experts as VRAM/RAM resident (not file-only), odd experts as file-only.
    const auto plan = build_tail_warm_plan(
        acc,
        [](int, int e) { return (e & 1) != 0; },
        [](int l, int e) { return TailWarmItem{(uint64_t) (l * 1000 + e) * 4096ull, 4096ull, nullptr}; });

    check(!plan.empty(), "tail warm plan built for file-only experts");
    // Last token is t = 34: l0 has (34, 35) -> odd is 35; l1 has (54, 55) -> odd is 55.
    check(plan[0].off == 35ull * 4096ull, "first warmed item is layer 0 of last prompt token");
    check(plan[1].off == 1055ull * 4096ull, "second warmed item is layer 1 of last prompt token");

    // Test skipping already-resident pages and thread cancellation safety.
    std::atomic<bool> cancel{false};
    std::atomic<int> advised{0};
    std::atomic<int> started{0};
    TailWarmStats st{};
    std::thread worker([&] {
        st = execute_tail_warm(
            plan, /*budget_bytes=*/1024ull * 1024ull,
            [](const TailWarmItem& it) { return it.off == 35ull * 4096ull; },   // first item already resident
            [&](const TailWarmItem&) {
                advised.fetch_add(1, std::memory_order_relaxed);
                started.store(1, std::memory_order_release);
                while (!cancel.load(std::memory_order_acquire)) std::this_thread::yield();
            },
            [&]() { return cancel.load(std::memory_order_acquire); });
    });
    while (started.load(std::memory_order_acquire) == 0) std::this_thread::yield();
    cancel.store(true, std::memory_order_release);
    worker.join();

    check(st.skipped_resident == 1, "already-resident item skipped");
    check(st.advised_count == 1 && advised.load() == 1, "advised one item before cancellation");
    check(st.cancelled, "background warmer exited promptly on cancel");

    // Sanity check platform::available_memory() and platform::in_memory(nullptr, 0) are safe on CPU.
    check(!basalt::platform::in_memory(nullptr, 4096), "platform::in_memory handles null safely");
    check(basalt::platform::available_memory() > 0, "platform::available_memory returns nonzero on host");
}

}  // namespace

int main() {
    test_fold_heat_and_tick_advance();
    test_catchup_zero_op_when_all_in_vram();
    test_catchup_bounded_budget_abort();
    test_catchup_cancel_abort();
    test_catchup_skips_when_victim_hotter();
    test_tail_warmer_eligibility_and_budget();
    test_tail_warmer_reverse_order_resident_skip_and_thread_cancel();
    if (g_fail) {
        std::printf("prefill_catchup_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("prefill_catchup_test: ok\n");
    return 0;
}
