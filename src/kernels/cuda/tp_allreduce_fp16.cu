// src/kernels/cuda/tp_allreduce_fp16.cu - Bit-exact 2-GPU FP16 All-Reduce with TpLink::Host CPU AVX2/F16C fallback.
//
// Both the GPU kernel and the TpLink::Host CPU fallback convert each rank's FP16 partial to exact FP32, sum strictly
// in rank order (rank 0 + rank 1), clamp to [-65504.0f, +65504.0f], and round-to-nearest-even back to FP16.
// Adapted from Project Maya 1.2.16 (MIT).
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/kernels/cpu/tp_allreduce_host.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_sync.cuh"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::kernels {
namespace {

using namespace tp_detail;

__device__ __forceinline__ uint16_t fp16_sum_clamp_rne(uint16_t r0_bits, uint16_t r1_bits) {
    const __half h0 = *reinterpret_cast<const __half*>(&r0_bits);
    const __half h1 = *reinterpret_cast<const __half*>(&r1_bits);
    const float sum = __half2float(h0) + __half2float(h1);
    const float clamped = fmaxf(-cpu::kFp16Max, fminf(cpu::kFp16Max, sum));
    const __half ho = __float2half_rn(clamped);
    return *reinterpret_cast<const uint16_t*>(&ho);
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_fp16_1blk_kernel(const uint16_t* in_local, uint16_t* out,
                              uint16_t* __restrict__ my_recv_base, uint16_t* __restrict__ peer_recv_base,
                              int n_elems, int stride_f16, int rank,
                              uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                              const uint32_t* abort_flag, uint32_t* timeout_flag) {
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    pdl_wait();
    if (tid == 0) {
        const uint64_t ep = *my_epoch + 1;
        *my_epoch = ep;
        s_ep = ep;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));

    uint16_t* peer_p = peer_recv_base + (size_t) slot * (size_t) stride_f16;
    const uint16_t* my_p = my_recv_base + (size_t) slot * (size_t) stride_f16;

    for (int i = tid; i < n_elems; i += kThreads) {
        __stwt(peer_p + i, in_local[i]);
    }

    __syncthreads();
    pdl_launch_dependents();
    bool ok = true;
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u64(peer_sig, ep);
        ok = spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
    }
    if (__syncthreads_or(!ok)) return;

    for (int i = tid; i < n_elems; i += kThreads) {
        const uint16_t a = in_local[i];
        const uint16_t b = __ldcg(my_p + i);
        out[i] = rank == 0 ? fp16_sum_clamp_rne(a, b) : fp16_sum_clamp_rne(b, a);
    }
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_fp16_multi_kernel(const uint16_t* in_local, uint16_t* out,
                               uint16_t* __restrict__ my_recv_base, uint16_t* __restrict__ peer_recv_base,
                               int n_elems, int stride_f16, int rank,
                               uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                               uint32_t* arrive_cnt, uint64_t* local_ready,
                               const uint32_t* abort_flag, uint32_t* timeout_flag) {
    pdl_wait();
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * kThreads + tid;
    const int gstride = gridDim.x * kThreads;
    if (tid == 0) {
        s_ep = *reinterpret_cast<const volatile uint64_t*>(my_epoch) + 1;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));

    uint16_t* peer_p = peer_recv_base + (size_t) slot * (size_t) stride_f16;
    const uint16_t* my_p = my_recv_base + (size_t) slot * (size_t) stride_f16;

    for (int i = gtid; i < n_elems; i += gstride) {
        __stwt(peer_p + i, in_local[i]);
    }

    __syncthreads();
    bool ok = true;
    if (tid == 0) {
        if (last_arrival(arrive_cnt, gridDim.x)) {
            *my_epoch = ep;
            st_release_sys_u64(peer_sig, ep);
            ok = spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
            if (ok) st_release_gpu_u64(local_ready, ep);
        } else {
            ok = spin_wait_gpu_sig(local_ready, ep, abort_flag, timeout_flag);
            if (ok) (void) ld_acquire_sys_u64(my_sig);
        }
    }
    const bool failed = __syncthreads_or(!ok);
    pdl_launch_dependents();
    if (failed) return;

    for (int i = gtid; i < n_elems; i += gstride) {
        const uint16_t a = in_local[i];
        const uint16_t b = __ldcg(my_p + i);
        out[i] = rank == 0 ? fp16_sum_clamp_rne(a, b) : fp16_sum_clamp_rne(b, a);
    }
}

void tp_allreduce_fp16_host_path(const uint16_t* in_local, uint16_t* out, int n_elems,
                                 const TpSync& sync, cudaStream_t cs) {
    const int cap = sync.max_f32_elems * 2;
    uint16_t* const h_r0 = sync.h_recv_f16[0];
    uint16_t* const h_r1 = sync.h_recv_f16[1];
    uint16_t* const h_mine = sync.h_recv_f16[sync.rank];
    for (int off = 0; off < n_elems; off += cap) {
        const int chunk = std::min(cap, n_elems - off);
        const size_t bytes = (size_t) chunk * sizeof(uint16_t);
        const uint64_t ep = ++sync.sl_epoch;
        cudaMemcpyAsync(h_mine, in_local + off, bytes, cudaMemcpyDeviceToHost, cs);
        cudaStreamSynchronize(cs);
        if (!detail::tp_dma_rendezvous(sync, 0, ep)) return;
        if (sync.rank == 0) {
            cpu::tp_allreduce_fp16_host(h_r0, h_r1, h_r0, (size_t) chunk);
        }
        if (!detail::tp_dma_rendezvous(sync, 2, ep)) return;
        cudaMemcpyAsync(out + off, h_r0, bytes, cudaMemcpyHostToDevice, cs);
        cudaStreamSynchronize(cs);
        if (!detail::tp_dma_rendezvous(sync, 1, ep)) return;
    }
}

}  // namespace

void tp_allreduce_fp16(const uint16_t* in_local, uint16_t* out, int n_elems, const TpSync& sync, void* stream) {
    if (n_elems <= 0) return;
    if (sync.max_f32_elems <= 0 || sync.my_recv_f32 == nullptr) {
        basalt::log::error("basalt tp", "tp_allreduce_fp16: invalid n_elems=%d (max %d)", n_elems,
                           sync.max_f32_elems * 2);
        std::exit(1);
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (sync.link == TpLink::Host && sync.dma_bar != nullptr &&
        sync.h_recv_f16[0] != nullptr && sync.h_recv_f16[1] != nullptr) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cs, &cap_status) == cudaSuccess && cap_status == cudaStreamCaptureStatusNone) {
            tp_allreduce_fp16_host_path(in_local, out, n_elems, sync, cs);
            return;
        }
    }
    const int cap_f16 = sync.max_f32_elems * 2;
    if (n_elems > cap_f16) {
        for (int off = 0; off < n_elems; off += cap_f16) {
            tp_allreduce_fp16(in_local + off, out + off, std::min(cap_f16, n_elems - off), sync, stream);
        }
        return;
    }
    auto* const my_f16 = reinterpret_cast<uint16_t*>(sync.my_recv_f32);
    auto* const peer_f16 = reinterpret_cast<uint16_t*>(sync.peer_recv_f32);
    if (n_elems <= 32768) {
        launch_pdl(tp_allreduce_fp16_1blk_kernel<512>, dim3(1), dim3(512), 0, cs,
                   in_local, out, my_f16, peer_f16,
                   n_elems, cap_f16, sync.rank,
                   sync.my_epoch, sync.my_sig, sync.peer_sig, sync.d_abort, sync.d_timeout);
    } else {
        const int blocks = n_elems >= 524288 ? 16 : 8;
        launch_pdl(tp_allreduce_fp16_multi_kernel<256>, dim3(blocks), dim3(256), 0, cs,
                   in_local, out, my_f16, peer_f16,
                   n_elems, cap_f16, sync.rank,
                   sync.my_epoch, sync.my_sig, sync.peer_sig,
                   sync.arrive_cnt, sync.local_ready, sync.d_abort, sync.d_timeout);
    }
}

}  // namespace basalt::kernels
