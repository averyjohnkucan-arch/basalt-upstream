// src/kernels/cpu/iq_planes.cpp - which experts can be kept in pre-unpacked form, how a copy is laid out, and ISA
// dispatch (iq_planes.hpp).  Baseline code: the tier asks before it knows what the CPU can run.
#include "basalt/kernels/cpu/iq_planes.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"

namespace basalt::kernels::cpu {
namespace {

constexpr int64_t kBlock = 256;          // values in an i-quant block
constexpr size_t kQ4xBlock = 128 + 8 + 2;  // 128 B packed nibbles + 8 B odd sub-block scales + 2 B fp16 d

bool avx512_planes_cpu() {
    // a CPU with VBMI has its own, faster i-quant rows
    static const bool ok = cpu_avx512_novbmi_ok() && cpu_bmi2_fast_ok() && !cpu_avx512_ok();
    return ok;
}

bool avx2_q4x_cpu() {
    static const bool ok = !cpu_avx512_novbmi_ok() && !cpu_avx512_ok() && cpu_avx2_ok();
    return ok;
}

size_t q4x_row_bytes(int64_t n) {
    return ((size_t) (n / kBlock) * kQ4xBlock + 31u) & ~(size_t) 31u;
}

}  // namespace

bool iq_planes_fits(const NativeFmt& f) {
    const bool shape_ok = f.up_type == f.gu_type && f.n_embd > 0 && f.n_embd % kBlock == 0 && f.n_ffk > 0 &&
                          f.n_ffk % kBlock == 0 && f.tail == 0 && f.gate_softcap <= 0.f && f.up_softcap <= 0.f && !f.gelu &&
                          f.relu2_cap <= 0.f && !f.down_sectors && !f.sparse_down;
    if (!shape_ok) return false;
    if (avx512_planes_cpu()) return iq_plane_block(f.gu_type) > 0 && iq_plane_block(f.d_type) > 0;
    if (avx2_q4x_cpu()) return f.gu_type == GGML_TYPE_IQ2_XXS && f.d_type == GGML_TYPE_IQ2_XXS;
    return false;
}

IqPlanesLayout iq_planes_layout(const NativeFmt& f) {
    IqPlanesLayout g;
    if (avx512_planes_cpu()) {
        g.gu_row = iq_plane_block(f.gu_type) * (size_t) (f.n_embd / kBlock);
        g.down_row = iq_plane_block(f.d_type) * (size_t) (f.n_ffk / kBlock);
    } else {
        g.gu_row = q4x_row_bytes(f.n_embd);
        g.down_row = q4x_row_bytes(f.n_ffk);
    }
    g.up_off = g.gu_row * (size_t) f.n_ff;
    g.down_off = 2 * g.up_off;
    g.bytes = (g.down_off + g.down_row * (size_t) f.n_embd + 4095) / 4096 * 4096;
    return g;
}

void iq_planes_gu_rows(const NativeFmt& f, const uint8_t* blob, uint8_t* planes, bool fill, const void* const* act, int nt,
                       float* const* ff, int r0, int r1) {
    if (avx512_planes_cpu()) {
        iq_planes_gu_rows_avx512(f, blob, planes, fill, act, nt, ff, r0, r1);
        return;
    }
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) iq_planes_gu_rows_avx2_vnni(f, blob, planes, fill, act, nt, ff, r0, r1);
    else iq_planes_gu_rows_avx2(f, blob, planes, fill, act, nt, ff, r0, r1);
}

void iq_planes_down_rows(const NativeFmt& f, const uint8_t* blob, uint8_t* planes, bool fill, const void* const* hq, int nt,
                         float* const* out, int r0, int r1) {
    if (avx512_planes_cpu()) {
        iq_planes_down_rows_avx512(f, blob, planes, fill, hq, nt, out, r0, r1);
        return;
    }
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) iq_planes_down_rows_avx2_vnni(f, blob, planes, fill, hq, nt, out, r0, r1);
    else iq_planes_down_rows_avx2(f, blob, planes, fill, hq, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu
