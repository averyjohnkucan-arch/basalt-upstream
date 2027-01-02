// tests/platform/nt_copy_test.cpp - NT-stream copy bit-exactness, io_uring fixed-buffer reads, and CPU microbench.
#include "basalt/platform/clock.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/nt_copy.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

using basalt::platform::Completion;
using basalt::platform::DirectFile;
using basalt::platform::FileCache;
using basalt::platform::ReadRequest;
using basalt::platform::ReadScheduling;

static void test_nt_copy_exactness() {
    const char* backend = basalt::platform::nt_copy_backend();
    CHECK(backend != nullptr &&
          (std::strcmp(backend, "avx512") == 0 || std::strcmp(backend, "avx2") == 0 ||
           std::strcmp(backend, "scalar") == 0));
    std::printf("nt_copy_test: backend=%s\n", backend);

    const size_t sizes[] = {
        0, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
        4095, 4096, 4097, 65535, 65536, 65537, 131072, 262144 + 13
    };
    const size_t aligns[] = {0, 1, 3, 7, 15, 16, 31, 32, 33, 63, 64};

    constexpr size_t kGuard = 128;
    constexpr size_t kMaxSize = 262144 + 13;
    constexpr size_t kBufSize = kMaxSize + 2 * kGuard + 128;

    auto* src_raw = static_cast<uint8_t*>(basalt::platform::alloc_aligned(kBufSize, 64));
    auto* dst_raw = static_cast<uint8_t*>(basalt::platform::alloc_aligned(kBufSize, 64));
    CHECK(src_raw != nullptr && dst_raw != nullptr);
    if (!src_raw || !dst_raw) return;

    std::mt19937 rng(42);
    for (size_t i = 0; i < kBufSize; ++i) src_raw[i] = static_cast<uint8_t>(rng());

    for (size_t sz : sizes) {
        for (size_t da : aligns) {
            for (size_t sa : aligns) {
                // Only test full cross-product on smaller sizes and key alignments on the largest sizes to stay fast.
                if (sz > 65537 && da != 0 && da != 1 && da != 31 && da != 32 && da != 63 &&
                    sa != 0 && sa != 1 && sa != 63) {
                    continue;
                }
                const uint8_t* src = src_raw + kGuard + sa;
                uint8_t* dst = dst_raw + kGuard + da;
                const size_t check_lo = kGuard + da - 64;
                const size_t check_hi = kGuard + da + sz + 64;

                for (int mode = 0; mode < 2; ++mode) {
                    std::memset(dst_raw + check_lo, 0xA5, check_hi - check_lo);
                    if (mode == 0) basalt::platform::nt_memcpy(dst, src, sz, 0);
                    else basalt::platform::nt_memcpy(dst, src, sz);

                    if (sz > 0) CHECK(std::memcmp(dst, src, sz) == 0);
                    for (size_t g = check_lo; g < kGuard + da; ++g) CHECK(dst_raw[g] == 0xA5);
                    for (size_t g = kGuard + da + sz; g < check_hi; ++g) CHECK(dst_raw[g] == 0xA5);
                    if (g_fail > 10) break;
                }
                if (g_fail > 10) break;
            }
            if (g_fail > 10) break;
        }
        if (g_fail > 10) break;
    }

    basalt::platform::free_aligned(src_raw);
    basalt::platform::free_aligned(dst_raw);
}

static void test_direct_file_fixed_buffers() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/nt_copy_direct_fixed.bin";
    constexpr uint32_t kAlign = DirectFile::alignment();
    constexpr size_t kFileBytes = (8u << 20) + 1234;  // ends mid-page to exercise EOF short read
    std::vector<uint8_t> file_data(kFileBytes);
    std::mt19937 rng(1337);
    for (uint8_t& b : file_data) b = static_cast<uint8_t>(rng());
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f != nullptr && std::fwrite(file_data.data(), 1, file_data.size(), f) == file_data.size());
        if (f) std::fclose(f);
    }

    constexpr size_t kHugePage = 2u << 20;
    constexpr size_t kSlabBytes = 4u << 20;  // 2x 2 MiB huge pages
    auto* slab = static_cast<uint8_t*>(basalt::platform::alloc_aligned(kSlabBytes, kHugePage));
    auto* unreg = static_cast<uint8_t*>(basalt::platform::alloc_aligned(512u << 10, kAlign));
    CHECK(slab != nullptr && unreg != nullptr);
    if (!slab || !unreg) {
        std::remove(path.c_str());
        return;
    }
    basalt::platform::advise_hugepages(slab, kSlabBytes);

    for (const ReadScheduling sched : {ReadScheduling::Automatic, ReadScheduling::InlineOnPhysical}) {
        DirectFile df;
        std::string err;
        CHECK(df.open(path, err, 8, FileCache::BypassOnLinux, -1, sched));
        const bool reg_ok = df.register_buffers(slab, kSlabBytes);
        CHECK(df.has_registered_buffers() == reg_ok);
        std::printf("nt_copy_test: sched=%d unbuffered=%d fixed_buffers=%d\n",
                    (int) sched, (int) df.bypasses_cache(), (int) reg_ok);

        // Mix registered-slab reads (small 4 KiB, large 256 KiB triggering shards, and EOF-straddling)
        // with an unregistered buffer read in the same batch.
        const uint64_t eof_off = (kFileBytes / kAlign) * kAlign;
        const size_t eof_tail = kFileBytes - eof_off;
        std::memset(slab, 0xCC, kSlabBytes);
        std::memset(unreg, 0xCC, 512u << 10);

        ReadRequest reqs[] = {
            {0, slab, kAlign, 1},
            {4096, slab + (256u << 10), 256u << 10, 2},
            {2u << 20, slab + (512u << 10), 512u << 10, 3},
            {eof_off, slab + (1u << 20), kAlign, 4},                 // partial read at EOF
            {4u << 20, unreg, 256u << 10, 5},                        // outside registered slab -> fallback
            {(kFileBytes + kAlign - 1) / kAlign * kAlign, slab + (2u << 20), kAlign, 6},  // past EOF -> 0 bytes
        };
        const size_t nreq = sizeof(reqs) / sizeof(reqs[0]);
        CHECK(df.submit_batch(reqs, nreq, err) == nreq);

        int got = 0;
        bool seen[7]{};
        while (got < (int) nreq) {
            Completion cs[8];
            const int n = df.wait(cs, 8, 5000);
            CHECK(n > 0);
            if (n <= 0) break;
            for (int i = 0; i < n; ++i) {
                CHECK(cs[i].tag >= 1 && cs[i].tag <= 6 && !seen[cs[i].tag]);
                seen[cs[i].tag] = true;
                CHECK(cs[i].ok);
                if (cs[i].tag == 1) CHECK(cs[i].bytes == kAlign && std::memcmp(slab, file_data.data(), kAlign) == 0);
                if (cs[i].tag == 2) CHECK(cs[i].bytes == (256u << 10) && std::memcmp(slab + (256u << 10), file_data.data() + 4096, 256u << 10) == 0);
                if (cs[i].tag == 3) CHECK(cs[i].bytes == (512u << 10) && std::memcmp(slab + (512u << 10), file_data.data() + (2u << 20), 512u << 10) == 0);
                if (cs[i].tag == 4) CHECK(cs[i].bytes == eof_tail && std::memcmp(slab + (1u << 20), file_data.data() + eof_off, eof_tail) == 0);
                if (cs[i].tag == 5) CHECK(cs[i].bytes == (256u << 10) && std::memcmp(unreg, file_data.data() + (4u << 20), 256u << 10) == 0);
                if (cs[i].tag == 6) CHECK(cs[i].bytes == 0);
                ++got;
            }
        }
        df.close();
    }

    // Verify unregistering works cleanly on a fresh open (no shards yet) and fallback reads still succeed.
    {
        DirectFile df;
        std::string err;
        CHECK(df.open(path, err, 4, FileCache::BypassOnLinux, -1, ReadScheduling::InlineOnPhysical));
        (void) df.register_buffers(slab, kSlabBytes);
        (void) df.register_buffers(nullptr, 0);
        CHECK(!df.has_registered_buffers());
        std::memset(slab, 0, kAlign);
        CHECK(df.submit(4096, slab, kAlign, 7, err));
        Completion c{};
        CHECK(df.wait(&c, 1, 5000) == 1 && c.ok && c.tag == 7 && c.bytes == kAlign);
        CHECK(std::memcmp(slab, file_data.data() + 4096, kAlign) == 0);
        df.close();
    }

    basalt::platform::free_aligned(slab);
    basalt::platform::free_aligned(unreg);
    std::remove(path.c_str());
}

static void run_microbench() {
    // 1. Cold-blob copy throughput: std::memcpy vs nt_memcpy (64 MiB buffer, 256 KiB pieces like FileReads).
    constexpr size_t kTotal = 64u << 20;
    constexpr size_t kPiece = 256u << 10;
    constexpr size_t kHuge = 2u << 20;
    constexpr int kIters = 12;

    auto* src = static_cast<uint8_t*>(basalt::platform::alloc_aligned(kTotal, kHuge));
    auto* dst = static_cast<uint8_t*>(basalt::platform::alloc_aligned(kTotal, kHuge));
    if (!src || !dst) return;
    basalt::platform::advise_hugepages(src, kTotal);
    basalt::platform::advise_hugepages(dst, kTotal);
    std::memset(src, 0x3C, kTotal);
    std::memset(dst, 0x00, kTotal);

    // Warmup
    std::memcpy(dst, src, kTotal);
    basalt::platform::nt_memcpy(dst, src, kTotal);

    const double t0 = basalt::platform::now_us();
    for (int it = 0; it < kIters; ++it) {
        for (size_t off = 0; off < kTotal; off += kPiece)
            std::memcpy(dst + off, src + off, kPiece);
    }
    const double dt_std_us = basalt::platform::now_us() - t0;

    const double t1 = basalt::platform::now_us();
    for (int it = 0; it < kIters; ++it) {
        for (size_t off = 0; off < kTotal; off += kPiece)
            basalt::platform::nt_memcpy(dst + off, src + off, kPiece);
    }
    const double dt_nt_us = basalt::platform::now_us() - t1;

    const double total_gib = (double) kTotal * (double) kIters / (double) (1ull << 30);
    std::printf("nt_copy_bench (64 MiB x %d, 256 KiB chunks, backend=%s):\n"
                "  std::memcpy : %7.2f GiB/s (%.1f ms)\n"
                "  nt_memcpy   : %7.2f GiB/s (%.1f ms, %.2fx)\n",
                kIters, basalt::platform::nt_copy_backend(),
                total_gib / (dt_std_us * 1e-6), dt_std_us * 1e-3,
                total_gib / (dt_nt_us * 1e-6), dt_nt_us * 1e-3,
                dt_std_us / dt_nt_us);

    // 2. DirectFile fixed-buffer vs unregistered read throughput on a 64 MiB temp file.
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/nt_copy_bench.bin";
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f) {
            (void) std::fwrite(src, 1, kTotal, f);
            std::fclose(f);
        }
    }
    constexpr int kDepth = 64;
    constexpr size_t kSlab = kDepth * kPiece;
    auto* slab = static_cast<uint8_t*>(basalt::platform::alloc_aligned(kSlab, kHuge));
    if (slab) {
        basalt::platform::advise_hugepages(slab, kSlab);
        std::memset(slab, 0, kSlab);
        for (bool use_fixed : {false, true}) {
            DirectFile df;
            std::string err;
            if (!df.open(path, err, 8, FileCache::BypassOnLinux, -1, ReadScheduling::Automatic)) continue;
            if (use_fixed) (void) df.register_buffers(slab, kSlab);
            const double tr0 = basalt::platform::now_us();
            constexpr int kRounds = 4;
            for (int r = 0; r < kRounds; ++r) {
                size_t next = 0, inflight = 0;
                const size_t nchunks = kTotal / kPiece;
                std::vector<int> free_slots(kDepth);
                for (int i = 0; i < kDepth; ++i) free_slots[i] = i;
                while (next < nchunks || inflight > 0) {
                    ReadRequest batch[kDepth];
                    size_t cnt = 0;
                    while (!free_slots.empty() && next < nchunks) {
                        const int slot = free_slots.back();
                        free_slots.pop_back();
                        batch[cnt++] = {next * kPiece, slab + (size_t) slot * kPiece, (uint32_t) kPiece, (uint64_t) slot};
                        ++next;
                    }
                    if (cnt > 0) inflight += df.submit_batch(batch, cnt, err);
                    Completion cs[kDepth];
                    const int n = df.wait(cs, kDepth, 5000);
                    if (n <= 0) break;
                    for (int i = 0; i < n; ++i) {
                        free_slots.push_back((int) cs[i].tag);
                        --inflight;
                    }
                }
            }
            const double dt_r_us = basalt::platform::now_us() - tr0;
            const double r_gib = (double) kTotal * (double) kRounds / (double) (1ull << 30);
            std::printf("  direct_read (%s, unbuffered=%d, fixed=%d): %7.2f GiB/s (%.1f ms)\n",
                        use_fixed ? "READ_FIXED" : "READ      ", (int) df.bypasses_cache(),
                        (int) df.has_registered_buffers(), r_gib / (dt_r_us * 1e-6), dt_r_us * 1e-3);
            df.close();
        }
        basalt::platform::free_aligned(slab);
    }
    std::remove(path.c_str());
    basalt::platform::free_aligned(src);
    basalt::platform::free_aligned(dst);
}

int main(int argc, char** argv) {
    test_nt_copy_exactness();
    test_direct_file_fixed_buffers();
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) run_microbench();
    }
    if (g_fail) return 1;
    std::printf("nt_copy_test: ok\n");
    return 0;
}
