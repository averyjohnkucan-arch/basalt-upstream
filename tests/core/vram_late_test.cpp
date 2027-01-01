// tests/core/vram_late_test.cpp - self-calibrating post-plan VRAM reserve policy and atomic cache persistence (no GPU).
//
// Adapted from Project Maya 1.2.16 (MIT).
#include "basalt/core/vram_late.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/flag_rules.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::core;
using basalt::program::resolve_vram_reserve;
using basalt::program::vram_reserve_line;
using basalt::program::VramReserve;

namespace {

constexpr uint64_t mib(uint64_t n) { return n * kVramLateMiB; }
constexpr uint64_t gib(uint64_t n) { return n * 1024ULL * kVramLateMiB; }

}  // namespace

int main() {
    int failures = 0;
    auto check = [&](bool ok, const std::string& what) {
        std::printf("%-72s %s\n", what.c_str(), ok ? "ok" : "FAIL");
        failures += !ok;
    };

    // 1. 32 MiB upward quantization
    check(vram_late_quantize_mib(0) == 0, "quantize: 0 B -> 0 MiB");
    check(vram_late_quantize_mib(1) == 32, "quantize: 1 B -> 32 MiB");
    check(vram_late_quantize_mib(mib(32) - 1) == 32, "quantize: 32 MiB - 1 B -> 32 MiB");
    check(vram_late_quantize_mib(mib(32)) == 32, "quantize: 32 MiB -> 32 MiB");
    check(vram_late_quantize_mib(mib(32) + 1) == 64, "quantize: 32 MiB + 1 B -> 64 MiB");
    check(vram_late_quantize_mib(mib(312)) == 320, "quantize: 312 MiB -> 320 MiB");

    // 2. Strict min(1024 MiB, total_vram / 4) cap
    check(vram_late_cap_mib(gib(24)) == 1024, "cap: 24 GiB card -> 1024 MiB");
    check(vram_late_cap_mib(gib(8)) == 1024, "cap: 8 GiB card -> 1024 MiB");
    check(vram_late_cap_mib(gib(4)) == 1024, "cap: 4 GiB card -> 1024 MiB");
    check(vram_late_cap_mib(gib(3)) == 768, "cap: 3 GiB card -> 768 MiB (total/4)");
    check(vram_late_cap_mib(gib(2)) == 512, "cap: 2 GiB card -> 512 MiB (total/4)");
    check(vram_late_cap_mib(mib(1500)) == 375, "cap: 1500 MiB card -> 375 MiB (total/4)");
    check(vram_late_cap_mib(0) == 0, "cap: 0 B -> 0 MiB");

    {
        // Unrelated desktop app drains VRAM: shortfall 3000 MiB is capped at 1024 MiB on 24 GiB card
        const VramLateUpdate u = vram_late_evaluate(mib(3500), mib(500), gib(24), 0);
        check(u.short_bytes == mib(3000) && u.cap_mib == 1024 && u.candidate_mib == 1024 && u.extra_mib == 1024 && u.changed,
              "evaluate: huge shortfall capped strictly at 1024 MiB on 24 GiB card");
    }
    {
        // Small 2 GiB card: cap is 512 MiB (total/4), not 1024 MiB
        const VramLateUpdate u = vram_late_evaluate(mib(900), mib(100), gib(2), 0);
        check(u.cap_mib == 512 && u.candidate_mib == 512 && u.extra_mib == 512 && u.changed,
              "evaluate: shortfall capped strictly at total/4 (512 MiB) on 2 GiB card");
    }

    // 3. 128 MiB deadband prevents placement churn
    {
        // First run with small shortfall (96 MiB < 128 MiB deadband) -> stays 0
        const VramLateUpdate u = vram_late_evaluate(mib(700), mib(604), gib(24), 0);
        check(u.candidate_mib == 96 && u.extra_mib == 0 && !u.changed,
              "deadband: first-run 96 MiB shortfall stays 0");
    }
    {
        // First run at exact deadband boundary (128 MiB) -> updates to 128 MiB
        const VramLateUpdate u = vram_late_evaluate(mib(700), mib(572), gib(24), 0);
        check(u.candidate_mib == 128 && u.extra_mib == 128 && u.changed,
              "deadband: first-run 128 MiB shortfall updates to 128 MiB");
    }
    {
        // Upward jitter (+96 MiB from 320 -> 416) stays at 320
        const VramLateUpdate u = vram_late_evaluate(mib(1020), mib(604), gib(24), 320);
        check(u.candidate_mib == 416 && u.extra_mib == 320 && !u.changed,
              "deadband: +96 MiB upward jitter holds previous 320 MiB");
    }
    {
        // Downward jitter (-96 MiB from 320 -> 224) stays at 320
        const VramLateUpdate u = vram_late_evaluate(mib(1020), mib(796), gib(24), 320);
        check(u.candidate_mib == 224 && u.extra_mib == 320 && !u.changed,
              "deadband: -96 MiB downward jitter holds previous 320 MiB");
    }
    {
        // Upward change at exact deadband (+128 MiB from 320 -> 448) updates
        const VramLateUpdate u = vram_late_evaluate(mib(1020), mib(572), gib(24), 320);
        check(u.candidate_mib == 448 && u.extra_mib == 448 && u.changed,
              "deadband: +128 MiB upward change updates to 448 MiB");
    }
    {
        // Downward change at exact deadband (-128 MiB from 320 -> 192) updates
        const VramLateUpdate u = vram_late_evaluate(mib(1020), mib(828), gib(24), 320);
        check(u.candidate_mib == 192 && u.extra_mib == 192 && u.changed,
              "deadband: -128 MiB downward change updates to 192 MiB");
    }
    {
        // Zero shortfall (min_free >= target_reserve) shrinks from 320 -> 0
        const VramLateUpdate u = vram_late_evaluate(mib(700), mib(900), gib(24), 320);
        check(u.short_bytes == 0 && u.candidate_mib == 0 && u.extra_mib == 0 && u.changed,
              "evaluate: min_free >= target_reserve shrinks saved 320 MiB to 0");
    }

    // 4. Multi-sample VramLateObserver (load + warmup + first request)
    {
        VramLateObserver obs;
        obs.reset(true, mib(700), gib(24), 0);
        obs.sample(mib(650));  // after load
        obs.sample(mib(388));  // after warmup/first request (min: shortfall 312 MiB -> 320 MiB)
        obs.sample(mib(500));  // later sample higher than min
        const VramLateUpdate u = obs.finish();
        check(obs.has_sample() && obs.min_free_bytes() == mib(388) && u.extra_mib == 320 && u.changed,
              "observer: tracks min free VRAM across load and first request");
    }
    {
        // Disabled observer (explicit --vram-reserve-mib opt-out) ignores samples
        VramLateObserver obs;
        obs.reset(false, mib(700), gib(24), 0);
        obs.sample(mib(100));
        const VramLateUpdate u = obs.finish();
        check(!obs.has_sample() && !u.changed && u.extra_mib == 0,
              "observer: disabled opt-out ignores samples and reports unchanged");
    }

    // 5. Atomic save/load persistence in a temp directory
    const std::string test_dir =
        basalt::platform::temp_dir() + "/basalt_vram_late_test_" + std::to_string((long long) basalt::platform::process_id());
    const std::string cache_path = test_dir + "/vram_late.tsv";
    basalt::platform::remove_file(cache_path);

    const VramLateKey k1{"GPU-1111-aaaa", "pack-alpha-q4", 32768, "fp16"};
    const VramLateKey k2{"GPU-1111-aaaa", "pack-alpha-q4", 65536, "fp16"};
    const VramLateKey k3{"GPU-1111-aaaa", "pack-alpha-q4", 32768, "int8"};
    const VramLateKey k4{"GPU-2222-bbbb", "pack-alpha-q4", 32768, "fp16"};

    check(load_vram_late_mib(k1, gib(24), cache_path) == 0, "cache: missing file loads as 0");
    check(save_vram_late_mib(k1, 320, cache_path), "cache: atomic save k1 = 320 MiB");
    check(save_vram_late_mib(k2, 640, cache_path), "cache: atomic save k2 = 640 MiB");
    check(save_vram_late_mib(k3, 192, cache_path), "cache: atomic save k3 = 192 MiB");
    check(save_vram_late_mib(k4, 512, cache_path), "cache: atomic save k4 = 512 MiB");

    check(load_vram_late_mib(k1, gib(24), cache_path) == 320, "cache: load k1 == 320");
    check(load_vram_late_mib(k2, gib(24), cache_path) == 640, "cache: load k2 == 640 (distinct ctx)");
    check(load_vram_late_mib(k3, gib(24), cache_path) == 192, "cache: load k3 == 192 (distinct kv_fmt)");
    check(load_vram_late_mib(k4, gib(24), cache_path) == 512, "cache: load k4 == 512 (distinct gpu_uuid)");

    // Load clamps against smaller card's total_vram / 4
    check(load_vram_late_mib(k2, gib(2), cache_path) == 512, "cache: load clamps 640 MiB to 512 MiB on 2 GiB card");

    // Verify no leftover .tmp files in test_dir
    {
        std::vector<basalt::platform::DirFile> files;
        const bool listed = basalt::platform::list_files(test_dir, files);
        bool any_tmp = false;
        for (const auto& f : files)
            if (f.name.size() >= 4 && f.name.compare(f.name.size() - 4, 4, ".tmp") == 0) any_tmp = true;
        check(listed && !any_tmp && files.size() == 1 && files[0].name == "vram_late.tsv",
              "cache: atomic rename leaves only vram_late.tsv (no .tmp files)");
    }

    // Overwrite existing entry and clear with 0
    check(save_vram_late_mib(k1, 448, cache_path) && load_vram_late_mib(k1, gib(24), cache_path) == 448,
          "cache: overwrite k1 -> 448 MiB");
    check(save_vram_late_mib(k1, 0, cache_path) && load_vram_late_mib(k1, gib(24), cache_path) == 0,
          "cache: saving 0 removes k1 while preserving siblings");
    check(load_vram_late_mib(k2, gib(24), cache_path) == 640 && load_vram_late_mib(k3, gib(24), cache_path) == 192,
          "cache: sibling keys intact after clearing k1");

    // 6. Explicit --vram-reserve-mib opt-out in record_vram_late_observation & resolve_vram_reserve
    {
        VramLateUpdate u{};
        const bool ok = record_vram_late_observation(k1, /*reserve_given=*/true, mib(700), mib(200), gib(24), 0, &u, cache_path);
        check(!ok && !u.changed && load_vram_late_mib(k1, gib(24), cache_path) == 0,
              "opt-out: record_vram_late_observation skips cache write when reserve_given");
    }
    {
        VramLateUpdate u{};
        const bool ok = record_vram_late_observation(k1, /*reserve_given=*/false, mib(700), mib(388), gib(24), 0, &u, cache_path);
        check(ok && u.changed && u.extra_mib == 320 && load_vram_late_mib(k1, gib(24), cache_path) == 320,
              "record: unset reserve persists measured 320 MiB to cache");
    }
    {
        const int saved = load_vram_late_mib(k1, gib(24), cache_path);
        const VramReserve applied = resolve_vram_reserve(false, 0, 700, 128, saved);
        const VramReserve opted_out = resolve_vram_reserve(true, 500, 700, 128, saved);
        const VramReserve on_floor = resolve_vram_reserve(false, 0, 0, 512, saved);
        check(applied.mib == 1020 && applied.late_mib == 320 &&
                  vram_reserve_line(applied).find("measured post-plan allocations: +320 MiB") != std::string::npos,
              "resolve: unset reserve applies +320 MiB and logs measured post-plan allocations");
        check(opted_out.mib == 500 && opted_out.late_mib == 0 &&
                  vram_reserve_line(opted_out).find("measured post-plan allocations") == std::string::npos,
              "resolve: explicit --vram-reserve-mib opts out cleanly");
        check(on_floor.mib == 832 && on_floor.late_mib == 320,
              "resolve: saved late headroom adds on top of model floor");
    }

    // Default cache path sanity
    {
        const std::string def = default_vram_late_cache_path();
        check(!def.empty() && def.find("vram_late.tsv") != std::string::npos,
              "default_vram_late_cache_path: non-empty path ending in vram_late.tsv");
    }

    basalt::platform::remove_file(cache_path);
    return failures ? 1 : 0;
}
