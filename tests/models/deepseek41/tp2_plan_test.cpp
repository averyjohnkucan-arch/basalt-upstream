// tests/models/deepseek41/tp2_plan_test.cpp - CPU unit tests for DeepSeek-V4.1 2-card TP sharding plan,
// striped 128-row output head bijection (129280), whole-expert partitioning, and quantized shard byte layouts.
// Adapted from Project Maya 1.2.16 (MIT).
#include "models/deepseek41/tp2_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace ds = basalt::models::deepseek41;
namespace bk = basalt::kernels;

namespace {

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_fails;
    }
}

ds::Geometry make_ds41_geo() {
    ds::Geometry g;
    g.n_layers = 40;
    g.n_embd = 5120;
    g.n_vocab = 129280;
    g.n_head = 64;
    g.head_dim = 512;
    g.rope_dim = 64;
    g.q_lora = 1280;
    g.window = 128;
    g.o_groups = 8;
    g.o_lora = 1024;
    g.n_expert = 384;
    g.n_used = 8;
    g.n_ff_exp = 2048;
    g.n_shared = 1;
    g.idx_heads = 32;
    g.idx_dim = 128;
    g.idx_top_k = 512;
    return g;
}

void test_striped_head_129280() {
    constexpr int64_t V = 129280;
    check(bk::tp_head_striped(V), "tp_head_striped(129280) must be true");
    std::vector<uint8_t> seen((size_t) V, 0);
    const int64_t half = V / 2;
    for (int r = 0; r < 2; ++r) {
        for (int64_t l = 0; l < half; ++l) {
            const int64_t id = bk::tp_head_stripe_id(r, l);
            check(id >= 0 && id < V, "stripe id in range");
            check(bk::tp_head_stripe_rank(id) == r, "stripe rank inverse");
            check(bk::tp_head_stripe_local(id) == l, "stripe local inverse");
            seen[(size_t) id] += 1;
        }
    }
    for (int64_t id = 0; id < V; ++id) {
        if (seen[(size_t) id] != 1) {
            std::printf("FAIL: vocab id %lld covered %u times\n", (long long) id, (unsigned) seen[(size_t) id]);
            ++g_fails;
            return;
        }
    }
}

void test_geometry_and_experts() {
    const ds::Geometry g = make_ds41_geo();
    std::string err;
    check(ds::tp2_geometry_ok(g, err), "default ds41 geometry passes tp2_geometry_ok");
    const ds::Geometry loc = ds::tp2_local_geometry(g);
    check(loc.n_head == 32, "local n_head == 32");
    check(loc.o_groups == 4, "local o_groups == 4");
    check(loc.idx_heads == 16, "local idx_heads == 16");
    check(loc.n_expert == 192, "local n_expert == 192");

    // Odd head count must be rejected.
    ds::Geometry bad = g;
    bad.n_head = 63;
    check(!ds::tp2_geometry_ok(bad, err), "odd n_head rejected");

    // Whole-expert partitioning covers all 384 experts disjointly.
    int count[2] = {0, 0};
    for (int e = 0; e < g.n_expert; ++e) {
        const int owner = ds::tp2_expert_owner(e, g.n_expert);
        const int local = ds::tp2_expert_local(e, g.n_expert);
        check(owner == 0 || owner == 1, "expert owner is 0 or 1");
        check(local >= 0 && local < loc.n_expert, "local expert in range");
        check(ds::tp2_expert_global(owner, local, g.n_expert) == e, "expert global inverse");
        ++count[owner];
    }
    check(count[0] == 192 && count[1] == 192, "192 experts per rank");
}

void test_tensor_classification_and_layouts() {
    const ds::Geometry g = make_ds41_geo();

    check(ds::tp2_classify_tensor("token_embd.weight", g) == ds::Tp2ShardKind::Skip, "token_embd skipped");
    check(ds::tp2_classify_tensor("per_layer_token_embd.weight", g) == ds::Tp2ShardKind::Skip, "engram skipped");
    check(ds::tp2_classify_tensor("output.weight", g) == ds::Tp2ShardKind::StripedHead, "output.weight striped");
    check(ds::tp2_classify_tensor("output_norm.weight", g) == ds::Tp2ShardKind::Replicated, "output_norm replicated");

    // Column-sharded (RowSplit)
    check(ds::tp2_classify_tensor("blk.0.attn_q_b.weight", g) == ds::Tp2ShardKind::RowSplit, "attn_q_b RowSplit");
    check(ds::tp2_classify_tensor("blk.0.attn_sinks.weight", g) == ds::Tp2ShardKind::RowSplit, "attn_sinks RowSplit");
    check(ds::tp2_classify_tensor("blk.0.attn_output_a.weight", g) == ds::Tp2ShardKind::RowSplit, "attn_output_a RowSplit");
    check(ds::tp2_classify_tensor("blk.0.indexer.attn_q_b.weight", g) == ds::Tp2ShardKind::RowSplit, "indexer.attn_q_b RowSplit");
    check(ds::tp2_classify_tensor("blk.0.indexer.proj.weight", g) == ds::Tp2ShardKind::RowSplit, "indexer.proj RowSplit");
    check(ds::tp2_classify_tensor("blk.0.ffn_gate_shexp.weight", g) == ds::Tp2ShardKind::RowSplit, "ffn_gate_shexp RowSplit");
    check(ds::tp2_classify_tensor("blk.0.ffn_up_shexp.weight", g) == ds::Tp2ShardKind::RowSplit, "ffn_up_shexp RowSplit");

    // Row-sharded (ColSplit + tp_allreduce)
    check(ds::tp2_classify_tensor("blk.0.attn_output_b.weight", g) == ds::Tp2ShardKind::ColSplit, "attn_output_b ColSplit");
    check(ds::tp2_classify_tensor("blk.0.ffn_down_shexp.weight", g) == ds::Tp2ShardKind::ColSplit, "ffn_down_shexp ColSplit");

    // Replicated
    check(ds::tp2_classify_tensor("blk.0.attn_kv.weight", g) == ds::Tp2ShardKind::Replicated, "attn_kv Replicated");
    check(ds::tp2_classify_tensor("blk.0.attn_q_a.weight", g) == ds::Tp2ShardKind::Replicated, "attn_q_a Replicated");
    check(ds::tp2_classify_tensor("blk.0.ffn_gate_inp.weight", g) == ds::Tp2ShardKind::Replicated, "router Replicated");

    // Check Q6_K striped head layout [5120, 129280]
    ds::TensorRef head_t;
    head_t.name = "output.weight";
    head_t.type = GGML_TYPE_Q6_K;
    head_t.shape = {5120, 129280};
    head_t.bytes = ds::tp2_row_bytes(GGML_TYPE_Q6_K, 5120) * 129280ull;
    const ds::Tp2TensorLayout hl = ds::tp2_tensor_layout(head_t.name, head_t, g);
    check(hl.valid && hl.kind == ds::Tp2ShardKind::StripedHead, "head layout valid");
    check(hl.shard_rows == 64640 && hl.shard_cols == 5120, "head shard dims 64640x5120");
    check(hl.shard_bytes * 2 == head_t.bytes, "head shard bytes exact half");

    // Check Q8_0 ColSplit layout for attn_output_b [8192, 5120]
    ds::TensorRef ob_t;
    ob_t.name = "blk.0.attn_output_b.weight";
    ob_t.type = GGML_TYPE_Q8_0;
    ob_t.shape = {8192, 5120};
    ob_t.bytes = ds::tp2_row_bytes(GGML_TYPE_Q8_0, 8192) * 5120ull;
    const ds::Tp2TensorLayout obl = ds::tp2_tensor_layout(ob_t.name, ob_t, g);
    check(obl.valid && obl.kind == ds::Tp2ShardKind::ColSplit, "attn_output_b layout valid");
    check(obl.shard_rows == 5120 && obl.shard_cols == 4096, "attn_output_b shard dims 5120x4096");
    check(obl.shard_bytes * 2 == ob_t.bytes, "attn_output_b shard bytes exact half");

    // Check Q6_K ColSplit layout for ffn_down_shexp [2048, 5120]
    ds::TensorRef sd_t;
    sd_t.name = "blk.0.ffn_down_shexp.weight";
    sd_t.type = GGML_TYPE_Q6_K;
    sd_t.shape = {2048, 5120};
    sd_t.bytes = ds::tp2_row_bytes(GGML_TYPE_Q6_K, 2048) * 5120ull;
    const ds::Tp2TensorLayout sdl = ds::tp2_tensor_layout(sd_t.name, sd_t, g);
    check(sdl.valid && sdl.kind == ds::Tp2ShardKind::ColSplit, "ffn_down_shexp layout valid");
    check(sdl.shard_rows == 5120 && sdl.shard_cols == 1024, "ffn_down_shexp shard dims 5120x1024");
    check(sdl.shard_bytes * 2 == sd_t.bytes, "ffn_down_shexp shard bytes exact half");

    // Check 1D F32 RowSplit layout for attn_sinks [64]
    ds::TensorRef sk_t;
    sk_t.name = "blk.0.attn_sinks.weight";
    sk_t.type = 0;  // F32
    sk_t.shape = {64};
    sk_t.bytes = 64 * 4;
    const ds::Tp2TensorLayout skl = ds::tp2_tensor_layout(sk_t.name, sk_t, g);
    check(skl.valid && skl.shard_cols == 32 && skl.shard_bytes == 128, "attn_sinks 1D split");
}

}  // namespace

int main() {
    test_striped_head_129280();
    test_geometry_and_experts();
    test_tensor_classification_and_layouts();
    if (g_fails != 0) {
        std::printf("ds41_tp2_plan_test: %d FAILED\n", g_fails);
        return 1;
    }
    std::printf("ds41_tp2_plan_test: ok\n");
    return 0;
}
