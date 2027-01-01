// src/core/vram_late.cpp - self-calibrating post-plan VRAM reserve policy and atomic cache persistence.
//
// Adapted from Project Maya 1.2.16 (MIT).
#include "basalt/core/vram_late.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace basalt::core {

namespace {

constexpr const char* kHeader = "vram_late 1";
constexpr size_t kMaxEntries = 256;
std::atomic<uint64_t> g_tmp_seq{0};

struct Entry {
    VramLateKey key;
    int extra_mib = 0;
};

// Strips control characters that would break line/tab framing.
std::string sanitize_field(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '\t' || c == '\n' || c == '\r') out.push_back('_');
        else out.push_back((char) c);
    }
    return out;
}

VramLateKey sanitize_key(const VramLateKey& k) {
    return {sanitize_field(k.gpu_uuid), sanitize_field(k.pack_id), k.ctx, sanitize_field(k.kv_fmt)};
}

std::string parent_dir(const std::string& path) {
    const size_t cut = path.find_last_of("/\\");
    if (cut == std::string::npos || cut == 0) return {};
    return path.substr(0, cut);
}

std::string resolve_path(const std::string& cache_path) {
    return cache_path.empty() ? default_vram_late_cache_path() : cache_path;
}

bool parse_int64(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0') return false;
    out = (int64_t) v;
    return true;
}

bool read_entries(const std::string& path, std::vector<Entry>& out) {
    out.clear();
    std::FILE* f = basalt::platform::open_file_utf8(path, "rb");
    if (f == nullptr) return false;

    std::string text;
    char buf[4096];
    for (;;) {
        const size_t n = std::fread(buf, 1, sizeof buf, f);
        if (n > 0) text.append(buf, n);
        if (n < sizeof buf) break;
    }
    std::fclose(f);

    bool saw_header = false;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        if (!saw_header) {
            if (line != kHeader) return false;
            saw_header = true;
            continue;
        }
        // gpu_uuid \t pack_id \t ctx \t kv_fmt \t extra_mib
        size_t t1 = line.find('\t');
        if (t1 == std::string::npos) continue;
        size_t t2 = line.find('\t', t1 + 1);
        if (t2 == std::string::npos) continue;
        size_t t3 = line.find('\t', t2 + 1);
        if (t3 == std::string::npos) continue;
        size_t t4 = line.find('\t', t3 + 1);
        if (t4 == std::string::npos) continue;
        if (line.find('\t', t4 + 1) != std::string::npos) continue;

        int64_t ctx = 0;
        int64_t mib = 0;
        if (!parse_int64(line.substr(t2 + 1, t3 - t2 - 1), ctx)) continue;
        if (!parse_int64(line.substr(t4 + 1), mib)) continue;
        if (mib < 0 || mib > kVramLateCapMib) continue;

        Entry e;
        e.key.gpu_uuid = line.substr(0, t1);
        e.key.pack_id = line.substr(t1 + 1, t2 - t1 - 1);
        e.key.ctx = ctx;
        e.key.kv_fmt = line.substr(t3 + 1, t4 - t3 - 1);
        e.extra_mib = (int) mib;
        if (!e.key.empty()) out.push_back(std::move(e));
    }
    return saw_header;
}

bool write_entries_atomic(const std::string& path, const std::vector<Entry>& entries) {
    const std::string dir = parent_dir(path);
    if (!dir.empty() && !basalt::platform::make_dirs(dir)) return false;

    std::string body;
    body.reserve(64 + entries.size() * 96);
    body += kHeader;
    body += '\n';
    for (const Entry& e : entries) {
        if (e.key.empty() || e.extra_mib <= 0) continue;
        body += e.key.gpu_uuid;
        body += '\t';
        body += e.key.pack_id;
        body += '\t';
        body += std::to_string((long long) e.key.ctx);
        body += '\t';
        body += e.key.kv_fmt;
        body += '\t';
        body += std::to_string(e.extra_mib);
        body += '\n';
    }

    const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp =
        path + "." + std::to_string((long long) basalt::platform::process_id()) + "." + std::to_string(seq) + ".tmp";
    const int fd = basalt::platform::open_write_utf8(tmp);
    if (fd < 0) return false;

    bool ok = basalt::platform::pwrite_all(fd, body.data(), (uint64_t) body.size(), 0);
    if (ok) ok = basalt::platform::sync_fd(fd);
    basalt::platform::close_fd(fd);

    if (!ok) {
        basalt::platform::remove_file(tmp);
        return false;
    }
    if (!basalt::platform::rename_replace(tmp, path)) {
        basalt::platform::remove_file(tmp);
        return false;
    }
    return true;
}

}  // namespace

int vram_late_cap_mib(uint64_t total_vram_bytes) {
    const uint64_t total_mib = total_vram_bytes / kVramLateMiB;
    const uint64_t quarter_mib = total_mib / (uint64_t) kVramLateCapDivisor;
    return (int) std::min<uint64_t>((uint64_t) kVramLateCapMib, quarter_mib);
}

int vram_late_quantize_mib(uint64_t short_bytes) {
    if (short_bytes == 0) return 0;
    const uint64_t steps = (short_bytes - 1) / kVramLateStepBytes + 1;
    const uint64_t max_steps = (uint64_t) INT_MAX / (uint64_t) kVramLateStepMib;
    if (steps >= max_steps) return INT_MAX;
    return (int) (steps * (uint64_t) kVramLateStepMib);
}

VramLateUpdate vram_late_evaluate(uint64_t target_reserve_bytes, uint64_t min_free_bytes, uint64_t total_vram_bytes,
                                  int prev_extra_mib) {
    VramLateUpdate u;
    u.cap_mib = vram_late_cap_mib(total_vram_bytes);
    const int prev = std::clamp(prev_extra_mib, 0, u.cap_mib);
    u.short_bytes = target_reserve_bytes > min_free_bytes ? (target_reserve_bytes - min_free_bytes) : 0;
    u.candidate_mib = std::min(vram_late_quantize_mib(u.short_bytes), u.cap_mib);
    const int delta = u.candidate_mib >= prev ? (u.candidate_mib - prev) : (prev - u.candidate_mib);
    if (delta < kVramLateDeadbandMib) {
        u.extra_mib = prev;
        u.changed = false;
    } else {
        u.extra_mib = u.candidate_mib;
        u.changed = (u.extra_mib != prev);
    }
    return u;
}

void VramLateObserver::reset(bool enabled, uint64_t target_reserve_bytes, uint64_t total_vram_bytes,
                             int prev_extra_mib) {
    enabled_ = enabled;
    has_sample_ = false;
    target_reserve_bytes_ = target_reserve_bytes;
    total_vram_bytes_ = total_vram_bytes;
    min_free_bytes_ = 0;
    prev_extra_mib_ = prev_extra_mib;
}

void VramLateObserver::sample(uint64_t free_bytes) {
    if (!enabled_) return;
    if (!has_sample_ || free_bytes < min_free_bytes_) {
        min_free_bytes_ = free_bytes;
        has_sample_ = true;
    }
}

VramLateUpdate VramLateObserver::finish() const {
    if (!enabled_ || !has_sample_) {
        VramLateUpdate u;
        u.cap_mib = vram_late_cap_mib(total_vram_bytes_);
        u.extra_mib = std::clamp(prev_extra_mib_, 0, u.cap_mib);
        u.candidate_mib = u.extra_mib;
        u.changed = false;
        return u;
    }
    return vram_late_evaluate(target_reserve_bytes_, min_free_bytes_, total_vram_bytes_, prev_extra_mib_);
}

std::string default_vram_late_cache_path() {
    return basalt::platform::cache_dir() + "/vram_late.tsv";
}

int load_vram_late_mib(const VramLateKey& key, uint64_t total_vram_bytes, const std::string& cache_path) {
    const VramLateKey k = sanitize_key(key);
    if (k.empty()) return 0;
    std::vector<Entry> entries;
    if (!read_entries(resolve_path(cache_path), entries)) return 0;
    const int cap = total_vram_bytes > 0 ? vram_late_cap_mib(total_vram_bytes) : kVramLateCapMib;
    for (const Entry& e : entries) {
        if (e.key == k) return std::clamp(e.extra_mib, 0, cap);
    }
    return 0;
}

bool save_vram_late_mib(const VramLateKey& key, int extra_mib, const std::string& cache_path) {
    const VramLateKey k = sanitize_key(key);
    if (k.empty()) return false;
    const std::string path = resolve_path(cache_path);
    std::vector<Entry> entries;
    (void) read_entries(path, entries);

    const int clamped = std::clamp(extra_mib, 0, kVramLateCapMib);
    entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const Entry& e) { return e.key == k; }),
                  entries.end());
    if (clamped > 0) {
        if (entries.size() >= kMaxEntries) entries.erase(entries.begin());
        entries.push_back(Entry{k, clamped});
    }
    return write_entries_atomic(path, entries);
}

bool record_vram_late_observation(const VramLateKey& key, bool reserve_given, uint64_t target_reserve_bytes,
                                  uint64_t min_free_bytes, uint64_t total_vram_bytes, int prev_extra_mib,
                                  VramLateUpdate* out_update, const std::string& cache_path) {
    if (reserve_given || key.empty()) {
        if (out_update != nullptr) {
            out_update->cap_mib = vram_late_cap_mib(total_vram_bytes);
            out_update->extra_mib = std::clamp(prev_extra_mib, 0, out_update->cap_mib);
            out_update->candidate_mib = out_update->extra_mib;
            out_update->short_bytes = 0;
            out_update->changed = false;
        }
        return false;
    }
    const VramLateUpdate u = vram_late_evaluate(target_reserve_bytes, min_free_bytes, total_vram_bytes, prev_extra_mib);
    if (out_update != nullptr) *out_update = u;
    if (!u.changed) return true;
    return save_vram_late_mib(key, u.extra_mib, cache_path);
}

}  // namespace basalt::core
