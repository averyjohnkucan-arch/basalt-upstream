// src/models/deepseek41/multi_attn_plan.hpp - Multi-conversation single-launch SWA attention plan (MaPlan).
// Pure host header (no CUDA) so deterministic CPU unit tests can verify grouping, interleaving rejection,
// scratch KV layout, and causal window bounds directly.
//
// Design adapted from Project Maya 1.2.16 (MIT).
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::deepseek41 {

constexpr int kMaMaxBatchRows = 16;   ///< max batch rows handled by one single-launch SWA MaPlan
constexpr int kMaWin = 128;           ///< sliding window width (matches kWindow / kAttnWindow)
constexpr int kMaMaxScratchRows = kMaMaxBatchRows * (kMaWin + 1);   ///< 16 * 129 = 2064 rows

/// One contiguous run of batch rows belonging to a single conversation (`seq`).
/// Owns scratch KV rows `[e0, e0 + win + n)`:
///   - prior ring entries (`hist = min(win, p0)`) are gathered right-aligned into `[e0 + win - hist, e0 + win)`
///   - newly projected KV rows `i = 0..n-1` are written at `dst[r0 + i] = e0 + win + i`.
struct MaRun {
    int32_t seq = 0;   ///< conversation / segment id
    int32_t r0 = 0;    ///< first batch row in [0, n_rows)
    int32_t n = 0;     ///< consecutive rows in this run (>= 1)
    int64_t p0 = 0;    ///< starting absolute token position of row r0
    int32_t e0 = 0;    ///< starting scratch KV row index for this run
};

/// Number of prior ring entries to gather for `run`: `min(win, p0)`.
inline int32_t ma_run_hist(const MaRun& run, int win = kMaWin) {
    if (run.p0 <= 0 || win <= 0) return 0;
    return (int32_t) std::min<int64_t>(run.p0, win);
}

/// Scratch KV row index where prior ring entry `k` (0 <= k < hist, position `p0 - hist + k`) is placed.
inline int32_t ma_run_hist_dst(const MaRun& run, int32_t k, int win = kMaWin) {
    return run.e0 + (win - ma_run_hist(run, win)) + k;
}

/// Host-built plan for single-launch multi-conversation SWA attention across `n_rows <= kMaxBatchRows`.
struct MaPlan {
    static constexpr int kMaxBatchRows = kMaMaxBatchRows;
    static constexpr int kWin = kMaWin;
    static constexpr int kMaxScratchRows = kMaMaxScratchRows;

    int32_t n_rows = 0;
    int32_t n_runs = 0;
    int32_t win = kWin;
    int32_t scratch_rows = 0;          ///< total scratch KV rows assigned (<= kMaxScratchRows)
    MaRun runs[kMaxBatchRows] = {};
    int32_t dst[kMaxBatchRows] = {};   ///< scratch KV row for batch row t's newly projected KV
    int32_t win0[kMaxBatchRows] = {};  ///< first causal scratch KV row for batch row t
    int32_t nwin[kMaxBatchRows] = {};  ///< causal window length for batch row t (1..win)

    /// Groups consecutive batch rows by `seq_id` into `MaRun`s and computes scratch KV destinations and per-row
    /// causal window bounds. Returns false if:
    ///   - `seq_id` or `pos` is null, `n` is outside `[1, kMaxBatchRows]`, or `win_len` is outside `[1, kWin]`
    ///   - any `pos[t] < 0`
    ///   - rows within a run do not have consecutive positions (`pos[r0 + i] != p0 + i`)
    ///   - the same `seq_id` appears in non-contiguous (interleaved) runs, which would race ring reads vs writes.
    static bool build(const int32_t* seq_id, const int64_t* pos, int n, MaPlan& out, int win_len = kWin) {
        out = MaPlan{};
        if (!seq_id || !pos || n < 1 || n > kMaxBatchRows || win_len < 1 || win_len > kWin) return false;
        out.win = win_len;
        int r = 0;
        while (r < n) {
            const int32_t s = seq_id[r];
            for (int k = 0; k < out.n_runs; ++k) {
                if (out.runs[k].seq == s) return false;
            }
            const int64_t p0 = pos[r];
            if (p0 < 0) return false;
            int r2 = r + 1;
            while (r2 < n && seq_id[r2] == s) {
                if (pos[r2] != p0 + (int64_t) (r2 - r)) return false;
                ++r2;
            }
            const int32_t run_n = r2 - r;
            const int32_t e0 = out.scratch_rows;
            out.runs[out.n_runs++] = MaRun{s, r, run_n, p0, e0};
            for (int i = 0; i < run_n; ++i) {
                const int32_t t = r + i;
                const int64_t p = p0 + (int64_t) i;
                out.dst[t] = e0 + win_len + i;
                const int32_t nw = (int32_t) std::min<int64_t>(p + 1, win_len);
                out.nwin[t] = nw;
                out.win0[t] = out.dst[t] - (nw - 1);
            }
            out.scratch_rows = e0 + win_len + run_n;
            r = r2;
        }
        out.n_rows = n;
        return out.scratch_rows <= kMaxScratchRows;
    }
};

}  // namespace basalt::models::deepseek41
