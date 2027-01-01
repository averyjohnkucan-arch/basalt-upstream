// src/models/deepseek41/multi_attn_plan_test.cpp - Deterministic CPU unit tests for MaPlan.
// Tests grouping, scratch layout, causal window bounds, interleaving rejection, and edge lengths.
// Design adapted from Project Maya 1.2.16 (MIT).
#include "models/deepseek41/multi_attn_plan.hpp"

#include <cstdio>
#include <cstdint>
#include <vector>

using namespace basalt::models::deepseek41;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void test_single_row_pos0() {
    const int32_t seq[1] = {7};
    const int64_t pos[1] = {0};
    MaPlan p;
    check(MaPlan::build(seq, pos, 1, p), "single row pos=0 builds");
    check(p.n_rows == 1 && p.n_runs == 1, "single row counts");
    check(p.runs[0].seq == 7 && p.runs[0].r0 == 0 && p.runs[0].n == 1 && p.runs[0].p0 == 0 && p.runs[0].e0 == 0,
          "single row run fields");
    check(ma_run_hist(p.runs[0]) == 0, "pos=0 gathers 0 prior entries");
    check(p.dst[0] == MaPlan::kWin, "dst[0] == kWin");
    check(p.win0[0] == MaPlan::kWin && p.nwin[0] == 1, "pos=0 attends only itself");
    check(p.scratch_rows == MaPlan::kWin + 1, "scratch_rows == kWin + 1");
}

void test_multi_conv_grouping_and_bounds() {
    // 3 conversations:
    //   seq 10: 3 rows at pos 0, 1, 2 (p0 < kWin, hist = 0)
    //   seq 20: 4 rows at pos 126, 127, 128, 129 (crosses kWin boundary, hist = 126)
    //   seq 30: 2 rows at pos 500, 501 (p0 > kWin, hist = 128)
    const int32_t seq[] = {10, 10, 10, 20, 20, 20, 20, 30, 30};
    const int64_t pos[] = {0, 1, 2, 126, 127, 128, 129, 500, 501};
    MaPlan p;
    check(MaPlan::build(seq, pos, 9, p), "3-conv batch builds");
    check(p.n_rows == 9 && p.n_runs == 3, "3-conv counts");

    // Run 0: seq=10, r0=0, n=3, p0=0, e0=0 -> block [0, 131)
    check(p.runs[0].seq == 10 && p.runs[0].r0 == 0 && p.runs[0].n == 3 && p.runs[0].p0 == 0 && p.runs[0].e0 == 0,
          "run 0 fields");
    check(ma_run_hist(p.runs[0]) == 0, "run 0 hist == 0");
    check(p.dst[0] == 128 && p.win0[0] == 128 && p.nwin[0] == 1, "row 0 bounds");
    check(p.dst[1] == 129 && p.win0[1] == 128 && p.nwin[1] == 2, "row 1 bounds");
    check(p.dst[2] == 130 && p.win0[2] == 128 && p.nwin[2] == 3, "row 2 bounds");

    // Run 1: seq=20, r0=3, n=4, p0=126, e0=131 -> block [131, 263)
    const int32_t e1 = 128 + 3;
    check(p.runs[1].seq == 20 && p.runs[1].r0 == 3 && p.runs[1].n == 4 && p.runs[1].p0 == 126 && p.runs[1].e0 == e1,
          "run 1 fields");
    check(ma_run_hist(p.runs[1]) == 126, "run 1 hist == 126");
    check(ma_run_hist_dst(p.runs[1], 0) == e1 + 2, "run 1 first hist entry right-aligned");
    check(ma_run_hist_dst(p.runs[1], 125) == e1 + 127, "run 1 last hist entry at e1 + kWin - 1");
    // pos 126: nwin=127, win0 = (e1+128) - 126 = e1 + 2
    check(p.dst[3] == e1 + 128 && p.nwin[3] == 127 && p.win0[3] == e1 + 2, "row 3 (pos 126) bounds");
    // pos 127: nwin=128, win0 = (e1+129) - 127 = e1 + 2
    check(p.dst[4] == e1 + 129 && p.nwin[4] == 128 && p.win0[4] == e1 + 2, "row 4 (pos 127) bounds");
    // pos 128: nwin=128, win0 = (e1+130) - 127 = e1 + 3 (drops pos 0)
    check(p.dst[5] == e1 + 130 && p.nwin[5] == 128 && p.win0[5] == e1 + 3, "row 5 (pos 128) bounds");
    // pos 129: nwin=128, win0 = (e1+131) - 127 = e1 + 4 (drops pos 0,1)
    check(p.dst[6] == e1 + 131 && p.nwin[6] == 128 && p.win0[6] == e1 + 4, "row 6 (pos 129) bounds");

    // Run 2: seq=30, r0=7, n=2, p0=500, e0=e1+132 -> block [263, 393)
    const int32_t e2 = e1 + 128 + 4;
    check(p.runs[2].seq == 30 && p.runs[2].r0 == 7 && p.runs[2].n == 2 && p.runs[2].p0 == 500 && p.runs[2].e0 == e2,
          "run 2 fields");
    check(ma_run_hist(p.runs[2]) == 128, "run 2 hist capped at kWin");
    check(p.dst[7] == e2 + 128 && p.nwin[7] == 128 && p.win0[7] == e2 + 1, "row 7 (pos 500) bounds");
    check(p.dst[8] == e2 + 129 && p.nwin[8] == 128 && p.win0[8] == e2 + 2, "row 8 (pos 501) bounds");
    check(p.scratch_rows == e2 + 128 + 2, "total scratch_rows exact");
}

void test_interleaving_rejection() {
    // Same seq_id separated by another seq_id must be rejected.
    const int32_t seq1[] = {0, 1, 0};
    const int64_t pos1[] = {10, 20, 11};
    MaPlan p;
    check(!MaPlan::build(seq1, pos1, 3, p), "rejects [0, 1, 0] interleaving");

    const int32_t seq2[] = {2, 2, 5, 5, 2};
    const int64_t pos2[] = {0, 1, 3, 4, 2};
    check(!MaPlan::build(seq2, pos2, 5, p), "rejects [2, 2, 5, 5, 2] interleaving");
}

void test_non_consecutive_and_invalid_inputs() {
    MaPlan p;
    // Non-consecutive positions within same seq
    const int32_t seq_gap[] = {1, 1};
    const int64_t pos_gap[] = {10, 12};
    check(!MaPlan::build(seq_gap, pos_gap, 2, p), "rejects gap in positions within run");

    const int64_t pos_dup[] = {10, 10};
    check(!MaPlan::build(seq_gap, pos_dup, 2, p), "rejects duplicate positions within run");

    const int64_t pos_neg[] = {-1, 0};
    check(!MaPlan::build(seq_gap, pos_neg, 2, p), "rejects negative position");

    // Edge batch sizes: n = 0 and n = kMaxBatchRows + 1
    std::vector<int32_t> seq17(MaPlan::kMaxBatchRows + 1);
    std::vector<int64_t> pos17(MaPlan::kMaxBatchRows + 1);
    for (int i = 0; i <= MaPlan::kMaxBatchRows; ++i) {
        seq17[(size_t) i] = i;
        pos17[(size_t) i] = 100;
    }
    check(!MaPlan::build(seq17.data(), pos17.data(), 0, p), "rejects n=0");
    check(!MaPlan::build(seq17.data(), pos17.data(), -3, p), "rejects n<0");
    check(!MaPlan::build(seq17.data(), pos17.data(), MaPlan::kMaxBatchRows + 1, p), "rejects n > kMaxBatchRows");
    check(!MaPlan::build(nullptr, pos17.data(), 1, p), "rejects null seq_id");
    check(!MaPlan::build(seq17.data(), nullptr, 1, p), "rejects null pos");
    check(!MaPlan::build(seq17.data(), pos17.data(), 1, p, 0), "rejects win=0");
    check(!MaPlan::build(seq17.data(), pos17.data(), 1, p, MaPlan::kWin + 1), "rejects win > kWin");
}

void test_max_batch_worst_case_scratch() {
    // Worst case: 16 distinct 1-row conversations -> 16 * (128 + 1) == kMaxScratchRows == 2064
    int32_t seq[MaPlan::kMaxBatchRows];
    int64_t pos[MaPlan::kMaxBatchRows];
    for (int i = 0; i < MaPlan::kMaxBatchRows; ++i) {
        seq[i] = i;
        pos[i] = 1000 + i * 7;
    }
    MaPlan p;
    check(MaPlan::build(seq, pos, MaPlan::kMaxBatchRows, p), "16 single-row convs build");
    check(p.n_runs == MaPlan::kMaxBatchRows, "16 runs");
    check(p.scratch_rows == MaPlan::kMaxScratchRows, "worst-case scratch_rows == kMaxScratchRows");
    for (int i = 0; i < MaPlan::kMaxBatchRows; ++i) {
        const int32_t e0 = i * (MaPlan::kWin + 1);
        check(p.runs[i].e0 == e0 && p.dst[i] == e0 + MaPlan::kWin, "worst-case e0/dst");
        check(p.win0[i] == e0 + 1 && p.nwin[i] == MaPlan::kWin, "worst-case causal window");
    }

    // All 16 rows in 1 conversation -> 1 run, scratch_rows == 128 + 16 == 144
    for (int i = 0; i < MaPlan::kMaxBatchRows; ++i) {
        seq[i] = 42;
        pos[i] = 200 + i;
    }
    check(MaPlan::build(seq, pos, MaPlan::kMaxBatchRows, p), "16 rows single conv builds");
    check(p.n_runs == 1 && p.runs[0].n == MaPlan::kMaxBatchRows, "1 run of 16 rows");
    check(p.scratch_rows == MaPlan::kWin + MaPlan::kMaxBatchRows, "single-run scratch_rows == 144");
    for (int i = 0; i < MaPlan::kMaxBatchRows; ++i) {
        check(p.dst[i] == MaPlan::kWin + i, "single-run dst");
        check(p.win0[i] == 1 + i && p.nwin[i] == MaPlan::kWin, "single-run causal window");
        check(p.win0[i] + p.nwin[i] - 1 == p.dst[i], "window ends at dst[t]");
    }
}

}  // namespace

int main() {
    test_single_row_pos0();
    test_multi_conv_grouping_and_bounds();
    test_interleaving_rejection();
    test_non_consecutive_and_invalid_inputs();
    test_max_batch_worst_case_scratch();
    if (g_failures) {
        std::fprintf(stderr, "ds41_multi_attn_plan_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ds41_multi_attn_plan_test: PASSED\n");
    return 0;
}
