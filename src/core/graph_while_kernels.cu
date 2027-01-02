// src/core/graph_while_kernels.cu - 1-thread device control kernels for WhileGraph (cudaGraphCondTypeWhile).
#include "basalt/core/graph_while.hpp"

namespace basalt::core::detail {

#if BASALT_HAS_CUDA_GRAPH_WHILE
namespace {

__global__ void while_init_kernel(cudaGraphConditionalHandle handle, WhileControl* __restrict__ ctrl) {
    ctrl->iter = 0;
    const unsigned int keep = (ctrl->max_iters > 0 && ctrl->early_exit == 0) ? 1u : 0u;
    cudaGraphSetConditional(handle, keep);
}

__global__ void while_step_kernel(cudaGraphConditionalHandle handle, WhileControl* __restrict__ ctrl) {
    const int32_t next = ctrl->iter + 1;
    ctrl->iter = next;
    const unsigned int keep = (next < ctrl->max_iters && ctrl->early_exit == 0) ? 1u : 0u;
    cudaGraphSetConditional(handle, keep);
}

}  // namespace
#endif

void launch_while_init(unsigned long long handle_bits, WhileControl* ctrl, void* stream) {
#if BASALT_HAS_CUDA_GRAPH_WHILE
    while_init_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<cudaGraphConditionalHandle>(handle_bits), ctrl);
#else
    (void) handle_bits;
    (void) ctrl;
    (void) stream;
#endif
}

void launch_while_step(unsigned long long handle_bits, WhileControl* ctrl, void* stream) {
#if BASALT_HAS_CUDA_GRAPH_WHILE
    while_step_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<cudaGraphConditionalHandle>(handle_bits), ctrl);
#else
    (void) handle_bits;
    (void) ctrl;
    (void) stream;
#endif
}

}  // namespace basalt::core::detail
