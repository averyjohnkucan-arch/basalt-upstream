// tests/core/radix_vmm_test.cpp - CPU unit tests for RadixVmmIndex and GPU parity/CoW/microbench tests for PooledKv VMM prefix sharing.
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/radix_vmm.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fails;
    }
}

uint8_t byte_pattern(uint64_t idx, uint8_t salt) {
    return (uint8_t) ((idx * 131u + 17u + salt) & 0xffu);
}

std::vector<int32_t> make_tokens(size_t n, int32_t base = 100) {
    std::vector<int32_t> t(n);
    for (size_t i = 0; i < n; ++i) t[i] = base + (int32_t) i;
    return t;
}

std::vector<basalt::core::VmmPageRef> make_fake_pages(size_t n, int start_id) {
    std::vector<basalt::core::VmmPageRef> pages;
    pages.reserve(n);
    for (size_t i = 0; i < n; ++i) pages.push_back(std::make_shared<int>(start_id + (int) i));
    return pages;
}

void run_cpu_tests() {
    using basalt::core::RadixVmmIndex;
    using basalt::core::RadixVmmMatch;
    using basalt::core::VmmPageRef;

    // 1. Edge cases: zero T_gran, zero capacity, null/empty/partial tokens
    {
        RadixVmmIndex zero_gran(0, 8);
        const auto toks = make_tokens(64);
        const auto pages = make_fake_pages(4, 1);
        check(zero_gran.hash_prefix(toks.data(), toks.size()).empty(), "CPU: T_gran=0 hash_prefix is empty");
        check(zero_gran.insert(toks.data(), toks.size(), pages) == 0, "CPU: T_gran=0 insert returns 0");
        check(zero_gran.lookup(toks.data(), toks.size()).matched_granules == 0, "CPU: T_gran=0 lookup returns 0");

        RadixVmmIndex zero_cap(16, 0);
        check(zero_cap.insert(toks.data(), toks.size(), pages) == 0 && zero_cap.empty(),
              "CPU: max_entries=0 insert is no-op");

        RadixVmmIndex idx(16, 8);
        check(idx.hash_prefix(nullptr, 32).empty(), "CPU: null tokens returns empty keys");
        check(idx.hash_prefix(toks.data(), 0).empty(), "CPU: 0 tokens returns empty keys");
        check(idx.hash_prefix(toks.data(), 15).empty(), "CPU: partial granule (< T_gran) returns empty keys");
        check(idx.insert(toks.data(), 15, pages) == 0 && idx.empty(), "CPU: partial granule insert stores nothing");
        check(idx.lookup(toks.data(), 15).matched_granules == 0, "CPU: partial granule lookup matches 0");
    }

    // 2. Insert, exact & longest-prefix lookup, partial tail ignored, refcount tracking
    {
        constexpr size_t kTGran = 16;
        RadixVmmIndex idx(kTGran, 16);
        const auto prompt = make_tokens(70, 1000);   // 4 complete granules (64 tok) + 6 partial tail tokens
        const auto pages = make_fake_pages(4, 10);
        const auto keys = idx.hash_prefix(prompt.data(), prompt.size());
        check(keys.size() == 4, "CPU: 70 tokens with T_gran=16 yields 4 granule keys");

        const size_t inserted = idx.insert(prompt.data(), prompt.size(), pages);
        check(inserted == 4 && idx.size() == 4, "CPU: insert stores 4 complete granules");
        for (size_t g = 0; g < 4; ++g) {
            // 1 ref in `pages[g]` + 1 ref in `idx` = 2
            check(idx.refcount(keys[g]) == 2, "CPU: cached granule refcount is 2");
        }

        // Exact lookup with extra tail tokens
        auto longer = prompt;
        longer.push_back(9999);
        const RadixVmmMatch m_full = idx.lookup(longer.data(), longer.size());
        check(m_full.matched_granules == 4 && m_full.matched_tokens == 64 && m_full.pages.size() == 4,
              "CPU: full prefix lookup matches all 4 granules (64 tokens)");
        for (size_t g = 0; g < 4; ++g) check(m_full.pages[g] == pages[g], "CPU: matched page identity matches");

        // 3. Branching / divergence mid-granule (token 35 is inside granule 2 -> granules 0,1 match; 2,3 miss)
        auto branch = prompt;
        branch[35] ^= 0x55aa;
        const RadixVmmMatch m_branch = idx.lookup(branch.data(), branch.size());
        check(m_branch.matched_granules == 2 && m_branch.matched_tokens == 32,
              "CPU: mid-granule divergence matches only complete shared ancestor granules (0..1)");
        check(m_branch.pages[0] == pages[0] && m_branch.pages[1] == pages[1],
              "CPU: branch lookup returns shared ancestor pages");

        // Insert branch's granules 0..3 with shared 0..1 and new 2..3
        auto branch_pages = make_fake_pages(4, 200);
        branch_pages[0] = pages[0];
        branch_pages[1] = pages[1];
        check(idx.insert(branch.data(), branch.size(), branch_pages) == 4 && idx.size() == 6,
              "CPU: branching insert adds 2 new granules (total 6)");
        check(idx.lookup(prompt.data(), prompt.size()).matched_granules == 4,
              "CPU: original prompt still matches 4 granules after branch insert");
        const RadixVmmMatch m_branch2 = idx.lookup(branch.data(), branch.size());
        check(m_branch2.matched_granules == 4 && m_branch2.pages[2] == branch_pages[2] &&
                  m_branch2.pages[3] == branch_pages[3],
              "CPU: branch lookup now matches all 4 granules with branch-specific suffix pages");
    }

    // 4. LRU eviction & prefix-root preservation + weak_ptr expiration check
    {
        constexpr size_t kTGran = 8;
        RadixVmmIndex idx(kTGran, 4);   // room for 4 granules total
        const auto p1 = make_tokens(24, 1);   // 3 granules: g0, g1, g2
        std::vector<std::weak_ptr<const void>> weak1;
        {
            const auto pages1 = make_fake_pages(3, 50);
            for (const auto& p : pages1) weak1.push_back(p);
            check(idx.insert(p1.data(), p1.size(), pages1) == 3 && idx.size() == 3, "CPU: LRU insert p1 (3 granules)");
        }
        // Now idx is the sole owner of pages1[0..2]
        for (size_t g = 0; g < 3; ++g) check(!weak1[g].expired(), "CPU: pages1 alive while cached");

        // Insert p2 (2 granules: h0, h1) -> capacity 4 -> 1 eviction -> deepest suffix p1[2] must evict before p1[0]
        const auto p2 = make_tokens(16, 5000);
        const auto pages2 = make_fake_pages(2, 90);
        check(idx.insert(p2.data(), p2.size(), pages2) == 2 && idx.size() == 4, "CPU: LRU insert p2 triggers 1 eviction");
        check(weak1[2].expired(), "CPU: deepest suffix p1[2] evicted first and physical ref dropped");
        check(!weak1[0].expired() && !weak1[1].expired(), "CPU: prefix root p1[0..1] retained over suffix p1[2]");
        check(idx.lookup(p1.data(), p1.size()).matched_granules == 2, "CPU: p1 still matches 2 prefix granules");
        check(idx.stats().evictions == 1, "CPU: eviction counter == 1");

        // Explicit evict_to and clear
        check(idx.evict_to(2) == 2 && idx.size() == 2, "CPU: evict_to(2) evicts 2 entries");
        idx.clear();
        check(idx.empty() && weak1[0].expired() && weak1[1].expired(), "CPU: clear drops all page references");
    }

    // 5. Oversized single insert retains prefix [0, max_entries) rather than an unmatchable suffix
    {
        constexpr size_t kTGran = 8;
        RadixVmmIndex idx(kTGran, 3);
        const auto big = make_tokens(48, 700);   // 6 granules > max_entries(3)
        const auto pages = make_fake_pages(6, 300);
        check(idx.insert(big.data(), big.size(), pages) == 3 && idx.size() == 3,
              "CPU: oversized insert caps at max_entries prefix granules");
        const RadixVmmMatch m = idx.lookup(big.data(), big.size());
        check(m.matched_granules == 3 && m.pages[0] == pages[0] && m.pages[2] == pages[2],
              "CPU: oversized insert preserves matchable prefix [0..max_entries)");
    }

    // 6. Null page stops prefix insert cleanly
    {
        RadixVmmIndex idx(8, 8);
        const auto toks = make_tokens(24, 900);
        std::vector<VmmPageRef> pages = {std::make_shared<int>(1), VmmPageRef{}, std::make_shared<int>(3)};
        check(idx.insert(toks.data(), toks.size(), pages) == 1 && idx.size() == 1,
              "CPU: null page stops contiguous prefix insert at granule 1");
    }

    // 7. Regression: max_entries=2 re-insert of shared root + new suffix must not evict the hit root (no UAF)
    {
        RadixVmmIndex idx(8, 2);
        uint64_t last_releases = 0;
        idx.set_on_last_release([&](uint64_t n) { last_releases += n; });

        auto p1 = make_tokens(16, 10);
        auto p2 = p1;
        p2[10] ^= 0x1234;   // same granule 0, distinct granule 1

        std::weak_ptr<const void> w_g0, w_g1, w_g2;
        {
            const auto pages1 = make_fake_pages(2, 1);
            w_g0 = pages1[0];
            w_g1 = pages1[1];
            check(idx.insert(p1.data(), p1.size(), pages1) == 2 && idx.size() == 2,
                  "CPU: max_entries=2 initial insert [g0, g1]");

            // Re-insert p2 = [g0, g2]: g0 hits, g2 evicts g1 (not g0!)
            auto pages2 = make_fake_pages(2, 100);
            pages2[0] = pages1[0];
            w_g2 = pages2[1];
            check(idx.insert(p2.data(), p2.size(), pages2) == 2 && idx.size() == 2,
                  "CPU: max_entries=2 re-insert [g0, g2] keeps g0 and evicts g1");
        }
        // pages1[1] was still held locally during insert so last_releases is 0 during eviction,
        // now test sole-owner eviction + overwrite + clear callbacks:
        check(w_g1.expired() && !w_g0.expired() && !w_g2.expired(),
              "CPU: max_entries=2 re-insert preserved g0 and g2, dropped g1");
        {
            const RadixVmmMatch m2 = idx.lookup(p2.data(), p2.size());
            check(m2.matched_granules == 2, "CPU: p2 matches both granules [g0, g2]");
        }

        // Insert completely distinct p3 (2 granules) while idx is sole owner of g0 and g2 -> 2 last-release callbacks
        const auto p3 = make_tokens(16, 9999);
        const auto pages3 = make_fake_pages(2, 500);
        check(idx.insert(p3.data(), p3.size(), pages3) == 2 && last_releases == 2,
              "CPU: on_last_release fires for sole-owner evictions");

        // Overwrite p3[0] with a different page while idx is sole owner of old page
        idx.clear();
        check(last_releases == 2, "CPU: clear does not fire on_last_release when caller still holds pages3");
        {
            const auto sole_pages = make_fake_pages(2, 600);
            check(idx.insert(p3.data(), p3.size(), sole_pages) == 2, "CPU: insert sole-owner pages");
        }
        idx.clear();
        check(last_releases == 4, "CPU: clear fires on_last_release for sole-owner entries");
    }
}

int run_gpu_tests(bool run_bench) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0 || !basalt::core::vmm::supported()) {
        (void) cudaGetLastError();
        std::puts("no CUDA device with virtual memory management: GPU tests skipped");
        return 77;
    }

    using basalt::core::PooledKv;
    using basalt::core::RadixVmmIndex;
    using basalt::core::SharedKvPool;
    using basalt::core::SharePrefixResult;

    const uint64_t gran = basalt::core::vmm::granularity();
    check(gran > 0, "GPU: VMM granularity > 0");

    // Simulate a 32-layer interleaved KV layout: 64 KiB/token (2 KiB/layer * 32 layers) -> 32 tokens per 2 MiB granule.
    constexpr size_t kLayers = 32;
    constexpr uint64_t kPerLayer = 2048;
    constexpr uint64_t kStride = kLayers * kPerLayer;
    const uint64_t tokens_per_gran = gran / kStride;
    check(tokens_per_gran >= 1, "GPU: at least 1 token fits per VMM granule");
    const int64_t max_tokens = (int64_t) std::max<uint64_t>(2048, tokens_per_gran * 40);
    const std::vector<uint64_t> per_layer(kLayers, kPerLayer);

    SharedKvPool shared;
    shared.pool.set_budget(std::max<uint64_t>(512ull << 20, gran * 128));

    PooledKv src, dst;
    std::vector<void*> src_at, dst_at;
    std::string err;
    const int64_t src_stride = src.add_cells(per_layer, max_tokens, src_at, err);
    const int64_t dst_stride = dst.add_cells(per_layer, max_tokens, dst_at, err);
    check(src_stride == (int64_t) kStride && dst_stride == src_stride,
          "GPU: PooledKv::add_cells packs 32 layers contiguously (64 KiB/tok)");
    check(src.array_shareable(0) && dst.array_shareable(0),
          "GPU: PooledKv::add_cells enables shareable VMM handles by default");
    check(src.granule() == gran && dst.granule() == gran, "GPU: PooledKv reports VMM granule size");

    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess,
          "GPU: create non-blocking session stream");

    const int64_t n_prefix = (int64_t) (tokens_per_gran * 3 + 4);   // 3 full granules + 4 partial tail tokens
    const uint64_t prefix_bytes = (uint64_t) n_prefix * (uint64_t) src_stride;

    bool refused = false;
    check(src.back(n_prefix, shared, stream, refused, err) && !refused, "GPU: back source prefix");
    const uint64_t pool_after_src = shared.pool.taken();
    check(pool_after_src == 4 * gran, "GPU: source backs 4 granules (3 full + 1 tail)");

    // Write deterministic pattern across all `n_prefix` tokens in `src`
    std::vector<uint8_t> h_src((size_t) prefix_bytes);
    for (uint64_t i = 0; i < prefix_bytes; ++i) h_src[(size_t) i] = byte_pattern(i, 1);
    check(cudaMemcpyAsync(src_at[0], h_src.data(), (size_t) prefix_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess,
          "GPU: upload source KV pattern");

    // 1. Share prefix from `src` into `dst` (zero-copy for 3 full granules + async copy for 4 partial tail tokens)
    const SharePrefixResult sr = dst.share_cells_prefix_from(src, n_prefix, shared, stream, err);
    check(sr.ok && err.empty(), "GPU: share_cells_prefix_from succeeds");
    check(sr.shared_granules == 3 && sr.shared_bytes == 3 * gran,
          "GPU: share_cells_prefix_from aliases all 3 complete granules");
    check(sr.copied_bytes == 4 * (uint64_t) src_stride,
          "GPU: share_cells_prefix_from copies only the 4 partial tail tokens");
    check(shared.pool.taken() == pool_after_src + gran,
          "GPU: pool accounting charges only the 1 private tail granule (0 VRAM for 3 shared granules)");
    check(dst.shared_bytes() == 3 * gran && src.shared_bytes() == 3 * gran,
          "GPU: both src and dst report 3 shared granules");
    check(dst.has_read_only() && src.has_read_only(), "GPU: both src and dst mark shared granules read-only");
    check(src_at[0] != dst_at[0], "GPU: src and dst retain distinct virtual addresses");

    // Verify 100% bit-exactness of all `n_prefix` tokens in `dst`
    check(cudaStreamSynchronize(stream) == cudaSuccess, "GPU: sync stream after share");
    std::vector<uint8_t> h_dst((size_t) prefix_bytes, 0);
    check(cudaMemcpy(h_dst.data(), dst_at[0], (size_t) prefix_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
          "GPU: read back shared dst prefix");
    check(h_dst == h_src, "GPU: dst prefix is 100% bit-exact with src across all layers and tail");

    // 2. CoW divergence in the middle of granule 1 (token `tokens_per_gran + 8`) on non-blocking stream
    const int64_t diverge_tok = (int64_t) (tokens_per_gran + 8);
    const uint64_t diverge_off = (uint64_t) diverge_tok * (uint64_t) src_stride;
    check(dst.privatize_bytes(diverge_tok) == 2 * gran,
          "GPU: privatize_bytes reports granules 1 and 2 (2 granules) to clone");
    check(dst.privatize_from(diverge_tok, shared, stream, err) && err.empty(),
          "GPU: stream-scoped privatize_from succeeds");
    check(dst.privatize_bytes(diverge_tok) == 0, "GPU: privatize_bytes is 0 after CoW");
    check(dst.shared_bytes() == gran && src.shared_bytes() == gran,
          "GPU: granule 0 stays shared after diverging at granule 1");
    check(shared.pool.taken() == pool_after_src + 3 * gran,
          "GPU: pool accounting adds exactly the 2 privatized granules");

    // Overwrite `dst[diverge_tok .. n_prefix)` with independent data
    const uint64_t div_bytes = prefix_bytes - diverge_off;
    std::vector<uint8_t> h_div((size_t) div_bytes);
    for (uint64_t i = 0; i < div_bytes; ++i) h_div[(size_t) i] = byte_pattern(i, 77);
    check(cudaMemcpyAsync(static_cast<uint8_t*>(dst_at[0]) + diverge_off, h_div.data(), (size_t) div_bytes,
                          cudaMemcpyHostToDevice, stream) == cudaSuccess,
          "GPU: write diverged tokens into dst");
    check(cudaStreamSynchronize(stream) == cudaSuccess, "GPU: sync stream after diverged write");

    // Verify zero corruption of `src` and bit-exact preservation of `dst[0..diverge_tok)` + new `dst[diverge_tok..n_prefix)`
    std::vector<uint8_t> h_src_after((size_t) prefix_bytes, 0);
    std::vector<uint8_t> h_dst_after((size_t) prefix_bytes, 0);
    check(cudaMemcpy(h_src_after.data(), src_at[0], (size_t) prefix_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(h_dst_after.data(), dst_at[0], (size_t) prefix_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
          "GPU: read back src and dst after CoW divergence");
    check(h_src_after == h_src, "GPU: src is 100% untouched after dst CoW write");
    check(std::memcmp(h_dst_after.data(), h_src.data(), (size_t) diverge_off) == 0,
          "GPU: dst preserves bit-exact prefix [0..diverge_tok) including boundary-straddling tokens");
    check(std::memcmp(h_dst_after.data() + diverge_off, h_div.data(), (size_t) div_bytes) == 0,
          "GPU: dst holds independent written bytes for [diverge_tok..n_prefix)");

    // 3. RadixVmmIndex + PooledKv::cell_page_refs() refcount integration
    {
        RadixVmmIndex index((size_t) tokens_per_gran, 64);
        const auto toks = make_tokens((size_t) n_prefix, 42);
        const auto refs = src.cell_page_refs(0);
        check(refs.size() >= 3, "GPU: cell_page_refs returns physical VMM page handles");
        const auto keys = index.hash_prefix(toks.data(), toks.size());
        check(keys.size() == 3 && index.insert(toks.data(), toks.size(), refs) == 3,
              "GPU: RadixVmmIndex indexes src physical VMM granules");
        // Granule 0 is held by src + dst + refs[0] + index => refcount >= 4
        check(index.refcount(keys[0]) >= 4, "GPU: RadixVmmIndex increments live VMM page refcount");
        index.clear();
        check(index.empty(), "GPU: RadixVmmIndex clear releases VMM page refs");
    }

    // 4. Trim both slots and verify exact pool accounting returns to 0
    dst.trim(0, shared);
    check(shared.pool.taken() == pool_after_src, "GPU: trimming dst frees only dst's private granules");
    src.trim(0, shared);
    check(shared.pool.taken() == 0, "GPU: trimming src returns pool.taken() to 0");

    // 5. Fork latency microbench: VMM share_cells_prefix_from vs full D2D cudaMemcpyAsync (1024 + 10 tokens @ 64 KiB/tok = ~64.6 MiB)
    if (run_bench) {
        const int64_t bench_toks = (int64_t) (tokens_per_gran * 32 + 10);   // 32 granules (64 MiB) + 10 tail tokens
        const uint64_t bench_bytes = (uint64_t) bench_toks * (uint64_t) src_stride;
        check(src.back(bench_toks, shared, stream, refused, err) && !refused, "BENCH: back 64+ MiB src");
        check(cudaMemsetAsync(src_at[0], 0x3c, (size_t) bench_bytes, stream) == cudaSuccess &&
                  cudaStreamSynchronize(stream) == cudaSuccess,
              "BENCH: touch src pages");

        constexpr int kIters = 11;
        std::vector<double> vmm_us, d2d_us;
        vmm_us.reserve(kIters);
        d2d_us.reserve(kIters);

        // Warmup + measure VMM prefix share (fresh dst each iter via trim(0))
        for (int it = 0; it < kIters; ++it) {
            dst.trim(0, shared);
            const auto t0 = std::chrono::steady_clock::now();
            const SharePrefixResult r = dst.share_cells_prefix_from(src, bench_toks, shared, stream, err);
            const cudaError_t se = cudaStreamSynchronize(stream);
            const auto t1 = std::chrono::steady_clock::now();
            check(r.ok && se == cudaSuccess, "BENCH: VMM share_cells_prefix_from iter");
            vmm_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }

        // Measure baseline full D2D copy into a pre-backed private PooledKv
        PooledKv copy_dst;
        std::vector<void*> copy_at;
        check(copy_dst.add_cells(per_layer, max_tokens, copy_at, err) == src_stride, "BENCH: open D2D dst");
        check(copy_dst.back(bench_toks, shared, stream, refused, err) && !refused, "BENCH: back D2D dst");
        check(cudaStreamSynchronize(stream) == cudaSuccess, "BENCH: sync before D2D bench");
        for (int it = 0; it < kIters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            const cudaError_t ce =
                cudaMemcpyAsync(copy_at[0], src_at[0], (size_t) bench_bytes, cudaMemcpyDeviceToDevice, stream);
            const cudaError_t se = cudaStreamSynchronize(stream);
            const auto t1 = std::chrono::steady_clock::now();
            check(ce == cudaSuccess && se == cudaSuccess, "BENCH: full D2D copy iter");
            d2d_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }

        std::sort(vmm_us.begin(), vmm_us.end());
        std::sort(d2d_us.begin(), d2d_us.end());
        const double vmm_med = vmm_us[kIters / 2];
        const double d2d_med = d2d_us[kIters / 2];
        std::printf("BENCH fork (%lld tok, %.2f MiB, 32 granules shared + 10 tok tail): "
                    "VMM_share=%.1f us  full_D2D=%.1f us  speedup=%.2fx\n",
                    (long long) bench_toks, (double) bench_bytes / (1024.0 * 1024.0),
                    vmm_med, d2d_med, vmm_med > 0.0 ? d2d_med / vmm_med : 0.0);

        copy_dst.trim(0, shared);
        dst.trim(0, shared);
        src.trim(0, shared);
        check(shared.pool.taken() == 0, "BENCH: pool clean after microbench");
    }

    (void) cudaStreamDestroy(stream);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    bool gpu_only = false;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
        else if (std::strcmp(argv[i], "--gpu") == 0) gpu_only = true;
        else if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }
    if (!gpu_only) run_cpu_tests();
    if (!cpu_only) {
        const int rc = run_gpu_tests(bench || gpu_only);
        if (rc == 77) return g_fails == 0 ? 77 : 1;
    }
    if (g_fails == 0) std::puts("PASS radix_vmm_test");
    return g_fails == 0 ? 0 : 1;
}
