// src/dense/mtp_while.cu - 1-thread device kernels for dense MTP chain WhileGraph (GhostLoop).
#include "internal.hpp"
#include "basalt/kernels/logprobs.hpp"

namespace basalt::dense {
namespace {

__global__ void mtp_chain_prelude_kernel(const MtpChainParams* __restrict__ p,
                                         int32_t* __restrict__ bounds,
                                         int32_t* __restrict__ pos0,
                                         int32_t* __restrict__ pos3,
                                         int32_t* __restrict__ tok) {
    bounds[0] = 0;
    bounds[1] = 1;
    pos0[0] = p->c0;
    pos0[1] = 0;
    pos3[0] = p->tail_pos3[0];
    pos3[1] = p->tail_pos3[1];
    pos3[2] = p->tail_pos3[2];
    tok[0] = p->anchor;
}

__global__ void mtp_chain_step_kernel(const MtpChainParams* __restrict__ p,
                                      const core::WhileControl* __restrict__ ctrl,
                                      const float* __restrict__ lp_in,
                                      float* __restrict__ lp_out,
                                      int32_t* __restrict__ tok,
                                      int32_t* __restrict__ pos0,
                                      int32_t* __restrict__ pos3) {
    const int32_t k = ctrl->iter;
    float* dst = lp_out + static_cast<size_t>(k) * kernels::kLogprobStride;
#pragma unroll
    for (int i = 0; i < kernels::kLogprobStride; ++i) dst[i] = lp_in[i];
    tok[0] = __float_as_int(lp_in[2]);
    const int32_t next_c = p->c0 + k + 1;
    pos0[0] = next_c;
    const int32_t next_p = next_c + p->rope_delta;
    pos3[0] = next_p;
    pos3[1] = next_p;
    pos3[2] = next_p;
}

}  // namespace

void launch_mtp_chain_prelude(const MtpChainParams* params, int32_t* bounds, int32_t* pos0, int32_t* pos3, int32_t* tok,
                              cudaStream_t s) {
    mtp_chain_prelude_kernel<<<1, 1, 0, s>>>(params, bounds, pos0, pos3, tok);
}

void launch_mtp_chain_step(const MtpChainParams* params, const core::WhileControl* ctrl, const float* lp_in, float* lp_out,
                           int32_t* tok, int32_t* pos0, int32_t* pos3, cudaStream_t s) {
    mtp_chain_step_kernel<<<1, 1, 0, s>>>(params, ctrl, lp_in, lp_out, tok, pos0, pos3);
}

}  // namespace basalt::dense
