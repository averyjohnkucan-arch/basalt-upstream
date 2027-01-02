// src/kernels/cuda/warp32_tans.cu - Register-shadow warp-32 tANS encoder (CPU) and decoder (GPU).
#include "basalt/kernels/warp32_tans.hpp"

#include "basalt/platform/clock.hpp"
#include "basalt/throw.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace basalt::kernels {
namespace {

constexpr uint32_t kWarpsPerBlock = 4u;
constexpr uint32_t kThreadsPerBlock = kWarpsPerBlock * kWarp32TansWarpLanes;
constexpr uint32_t kTableSpreadStep = (kWarp32TansTableSize >> 1) + (kWarp32TansTableSize >> 3) + 3u;  // 643

inline uint32_t floor_log2_u32(uint32_t v) {
    uint32_t r = 0u;
    while (v >>= 1u) ++r;
    return r;
}

inline uint32_t pack_decode_entry(uint8_t sym, uint8_t nb_bits, uint16_t base) {
    return static_cast<uint32_t>(sym) | (static_cast<uint32_t>(nb_bits) << 8u) |
           (static_cast<uint32_t>(base) << 16u);
}

struct HostEncodeTables {
    uint16_t sym_start[kWarp32TansAlphabetSize];
    uint16_t encode_slot[kWarp32TansTableSize];
};

void build_tans_tables(const uint16_t norm_freq[kWarp32TansAlphabetSize],
                       uint32_t decode_table[kWarp32TansTableSize],
                       HostEncodeTables& enc) {
    uint8_t table_sym[kWarp32TansTableSize];
    uint32_t pos = 0u;
    const uint32_t mask = kWarp32TansTableSize - 1u;
    uint16_t offset = 0u;
    for (uint32_t s = 0u; s < kWarp32TansAlphabetSize; ++s) {
        enc.sym_start[s] = offset;
        offset = static_cast<uint16_t>(offset + norm_freq[s]);
        for (uint32_t i = 0u; i < norm_freq[s]; ++i) {
            table_sym[pos] = static_cast<uint8_t>(s);
            pos = (pos + kTableSpreadStep) & mask;
        }
    }

    uint16_t next_occ[kWarp32TansAlphabetSize];
    for (uint32_t s = 0u; s < kWarp32TansAlphabetSize; ++s) {
        next_occ[s] = norm_freq[s];
    }

    for (uint32_t slot = 0u; slot < kWarp32TansTableSize; ++slot) {
        const uint8_t sym = table_sym[slot];
        const uint32_t x_prev = next_occ[sym]++;
        const uint32_t nb = kWarp32TansTableLog - floor_log2_u32(x_prev);
        const uint32_t base = (x_prev << nb) - kWarp32TansTableSize;
        decode_table[slot] = pack_decode_entry(sym, static_cast<uint8_t>(nb), static_cast<uint16_t>(base));
        const uint32_t occ_idx = x_prev - static_cast<uint32_t>(norm_freq[sym]);
        enc.encode_slot[enc.sym_start[sym] + occ_idx] = static_cast<uint16_t>(slot);
    }
}

void normalize_frequencies(const uint64_t raw_count[kWarp32TansAlphabetSize], size_t n_bytes,
                           uint16_t norm_freq[kWarp32TansAlphabetSize]) {
    uint32_t active_syms = 0u;
    uint32_t last_active = 0u;
    for (uint32_t s = 0u; s < kWarp32TansAlphabetSize; ++s) {
        norm_freq[s] = 0u;
        if (raw_count[s] > 0u) {
            ++active_syms;
            last_active = s;
        }
    }
    if (active_syms == 0u) return;
    if (active_syms == 1u) {
        norm_freq[last_active] = static_cast<uint16_t>(kWarp32TansTableSize);
        return;
    }

    uint32_t sum = 0u;
    for (uint32_t s = 0u; s < kWarp32TansAlphabetSize; ++s) {
        if (raw_count[s] == 0u) continue;
        const double exact = static_cast<double>(raw_count[s]) * static_cast<double>(kWarp32TansTableSize) /
                             static_cast<double>(n_bytes);
        uint32_t f = static_cast<uint32_t>(std::llround(exact));
        if (f == 0u) f = 1u;
        if (f > kWarp32TansTableSize) f = kWarp32TansTableSize;
        norm_freq[s] = static_cast<uint16_t>(f);
        sum += f;
    }

    while (sum < kWarp32TansTableSize) {
        uint32_t best_s = 0u;
        double best_gain = -1.0;
        for (uint32_t s = 0u; s < kWarp32TansAlphabetSize; ++s) {
            if (raw_count[s] == 0u) continue;
            const double f = static_cast<double>(norm_freq[s]);
            const double gain = static_cast<double>(raw_count[s]) * std::log2((f + 1.0) / f);
            if (gain > best_gain) {
                best_gain = gain;
                best_s = s;
            }
        }
        norm_freq[best_s] = static_cast<uint16_t>(norm_freq[best_s] + 1u);
        ++sum;
    }

    while (sum > kWarp32TansTableSize) {
        uint32_t best_s = 0u;
        double best_loss = 1e300;
        for (uint32_t s = 0u; s < kWarp32TansAlphabetSize; ++s) {
            if (norm_freq[s] <= 1u) continue;
            const double f = static_cast<double>(norm_freq[s]);
            const double loss = static_cast<double>(raw_count[s]) * std::log2(f / (f - 1.0));
            if (loss < best_loss) {
                best_loss = loss;
                best_s = s;
            }
        }
        norm_freq[best_s] = static_cast<uint16_t>(norm_freq[best_s] - 1u);
        --sum;
    }
}

__global__ __launch_bounds__(kThreadsPerBlock, 4) void warp32_tans_decode_kernel(
    const uint32_t* __restrict__ decode_table,
    const Warp32TansChunkDesc* __restrict__ chunks,
    const uint32_t* __restrict__ words,
    uint32_t num_chunks,
    uint8_t* __restrict__ out) {
    __shared__ uint32_t smem_table[kWarp32TansTableSize];

#pragma unroll
    for (uint32_t i = threadIdx.x; i < kWarp32TansTableSize; i += kThreadsPerBlock) {
        smem_table[i] = decode_table[i];
    }
    __syncthreads();

    const uint32_t warp_in_block = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    const uint32_t warp_id = blockIdx.x * kWarpsPerBlock + warp_in_block;
    const uint32_t total_warps = gridDim.x * kWarpsPerBlock;

    for (uint32_t chunk_idx = warp_id; chunk_idx < num_chunks; chunk_idx += total_warps) {
        const Warp32TansChunkDesc& desc = chunks[chunk_idx];
        const uint32_t out_len = desc.out_len;
        const uint32_t out_offset = desc.out_offset;
        const uint32_t* __restrict__ cwords = words + desc.word_offset;
        uint8_t* __restrict__ cout = out + out_offset;

        uint32_t state = static_cast<uint32_t>(desc.init_state[lane]) & (kWarp32TansTableSize - 1u);
        uint64_t bitbuf = 0ull;
        uint32_t bitcnt = 0u;
        uint32_t cursor = 0u;

        const uint32_t full_steps = out_len >> 5u;
        for (uint32_t step = 0u; step < full_steps; ++step) {
            const uint32_t entry = smem_table[state];
            const uint32_t nb = (entry >> 8u) & 0xFFu;
            const bool need = (bitcnt < nb);
            const uint32_t need_mask = __ballot_sync(0xFFFFFFFFu, need);
            if (need_mask != 0u) {
                if (need) {
                    const uint32_t rank = static_cast<uint32_t>(__popc(need_mask & lane_mask_lt));
                    const uint32_t w = __ldg(cwords + cursor + rank);
                    bitbuf |= static_cast<uint64_t>(w) << bitcnt;
                    bitcnt += 32u;
                }
                cursor += static_cast<uint32_t>(__popc(need_mask));
            }
            const uint32_t bits = static_cast<uint32_t>(bitbuf) & ((1u << nb) - 1u);
            bitbuf >>= nb;
            bitcnt -= nb;
            state = ((entry >> 16u) + bits) & (kWarp32TansTableSize - 1u);
            cout[(step << 5u) + lane] = static_cast<uint8_t>(entry & 0xFFu);
        }

        const uint32_t tail = out_len & 31u;
        if (tail != 0u) {
            const bool active = (lane < tail);
            uint32_t entry = 0u;
            uint32_t nb = 0u;
            if (active) {
                entry = smem_table[state];
                nb = (entry >> 8u) & 0xFFu;
            }
            const bool need = active && (bitcnt < nb);
            const uint32_t need_mask = __ballot_sync(0xFFFFFFFFu, need);
            if (need_mask != 0u) {
                if (need) {
                    const uint32_t rank = static_cast<uint32_t>(__popc(need_mask & lane_mask_lt));
                    const uint32_t w = __ldg(cwords + cursor + rank);
                    bitbuf |= static_cast<uint64_t>(w) << bitcnt;
                    bitcnt += 32u;
                }
                cursor += static_cast<uint32_t>(__popc(need_mask));
            }
            if (active) {
                const uint32_t bits = static_cast<uint32_t>(bitbuf) & ((1u << nb) - 1u);
                bitbuf >>= nb;
                bitcnt -= nb;
                state = ((entry >> 16u) + bits) & (kWarp32TansTableSize - 1u);
                cout[(full_steps << 5u) + lane] = static_cast<uint8_t>(entry & 0xFFu);
            }
        }
    }
}

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        basalt::throw_runtime("warp32_tans: %s failed: %s", what, cudaGetErrorString(err));
    }
}

struct CudaEventGuard {
    cudaEvent_t ev = nullptr;
    CudaEventGuard() = default;
    CudaEventGuard(const CudaEventGuard&) = delete;
    CudaEventGuard& operator=(const CudaEventGuard&) = delete;
    ~CudaEventGuard() {
        if (ev != nullptr) cudaEventDestroy(ev);
    }
};

}  // namespace

Warp32TansStream warp32_tans_encode(const uint8_t* data, size_t n_bytes, uint32_t chunk_bytes) {
    if (chunk_bytes == 0u || (chunk_bytes & 31u) != 0u) {
        basalt::throw_invalid("warp32_tans_encode: chunk_bytes (%u) must be a positive multiple of 32", chunk_bytes);
    }
    if (n_bytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        basalt::throw_invalid("warp32_tans_encode: n_bytes (%zu) exceeds uint32_t limit", n_bytes);
    }
    if (n_bytes > 0 && data == nullptr) {
        basalt::throw_invalid("warp32_tans_encode: null data with n_bytes=%zu", n_bytes);
    }

    Warp32TansStream out;
    out.total_bytes = static_cast<uint32_t>(n_bytes);
    out.chunk_bytes = chunk_bytes;
    if (n_bytes == 0) return out;

    uint64_t raw_count[kWarp32TansAlphabetSize] = {};
    for (size_t i = 0; i < n_bytes; ++i) {
        ++raw_count[data[i]];
    }
    normalize_frequencies(raw_count, n_bytes, out.norm_freq);

    HostEncodeTables enc = {};
    build_tans_tables(out.norm_freq, out.decode_table, enc);

    const uint32_t num_chunks =
        static_cast<uint32_t>((n_bytes + static_cast<size_t>(chunk_bytes) - 1u) / static_cast<size_t>(chunk_bytes));
    out.chunks.resize(num_chunks);

    std::array<std::vector<uint32_t>, kWarp32TansWarpLanes> lane_words;
    std::array<std::vector<uint8_t>, kWarp32TansWarpLanes> lane_nbs;
    std::vector<uint16_t> rev_bits;
    std::vector<uint8_t> rev_nbs;

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t out_offset = c * chunk_bytes;
        const uint32_t out_len = static_cast<uint32_t>(std::min<size_t>(chunk_bytes, n_bytes - out_offset));
        const uint32_t n_steps = (out_len + 31u) >> 5u;

        Warp32TansChunkDesc desc = {};
        desc.out_offset = out_offset;
        desc.out_len = out_len;
        desc.word_offset = static_cast<uint32_t>(out.words.size());

        for (uint32_t lane = 0u; lane < kWarp32TansWarpLanes; ++lane) {
            lane_words[lane].clear();
            lane_nbs[lane].clear();
            const uint32_t lane_len = (out_len > lane) ? (((out_len - 1u - lane) >> 5u) + 1u) : 0u;
            if (lane_len == 0u) {
                desc.init_state[lane] = 0u;
                continue;
            }

            rev_bits.clear();
            rev_nbs.clear();
            rev_bits.reserve(lane_len);
            rev_nbs.reserve(lane_len);

            uint32_t state_after = 0u;
            for (uint32_t t = lane_len; t-- > 0u;) {
                const uint8_t sym = data[out_offset + (t << 5u) + lane];
                const uint32_t f = out.norm_freq[sym];
                const uint32_t x_after = state_after + kWarp32TansTableSize;

                uint32_t nb = 0u;
                uint32_t x_prev = x_after;
                while (x_prev >= 2u * f) {
                    x_prev >>= 1u;
                    ++nb;
                }
                const uint32_t bits = x_after & ((1u << nb) - 1u);
                const uint32_t slot = enc.encode_slot[enc.sym_start[sym] + (x_prev - f)];
                rev_bits.push_back(static_cast<uint16_t>(bits));
                rev_nbs.push_back(static_cast<uint8_t>(nb));
                state_after = slot;
            }
            desc.init_state[lane] = static_cast<uint16_t>(state_after);

            // Pack forward bit sequence into LSB-first 32-bit words.
            lane_nbs[lane].resize(lane_len);
            uint64_t acc = 0ull;
            uint32_t acc_bits = 0u;
            for (uint32_t step = 0u; step < lane_len; ++step) {
                const uint32_t rev_idx = lane_len - 1u - step;
                const uint32_t nb = rev_nbs[rev_idx];
                const uint32_t bits = rev_bits[rev_idx];
                lane_nbs[lane][step] = static_cast<uint8_t>(nb);
                acc |= static_cast<uint64_t>(bits) << acc_bits;
                acc_bits += nb;
                if (acc_bits >= 32u) {
                    lane_words[lane].push_back(static_cast<uint32_t>(acc & 0xFFFFFFFFull));
                    acc >>= 32u;
                    acc_bits -= 32u;
                }
            }
            if (acc_bits > 0u) {
                lane_words[lane].push_back(static_cast<uint32_t>(acc & 0xFFFFFFFFull));
            }
        }

        // Warp-lockstep ballot-order interleaving: matches GPU refill order identically.
        uint32_t bitcnt[kWarp32TansWarpLanes] = {};
        size_t word_pos[kWarp32TansWarpLanes] = {};
        for (uint32_t step = 0u; step < n_steps; ++step) {
            for (uint32_t lane = 0u; lane < kWarp32TansWarpLanes; ++lane) {
                if (step >= lane_nbs[lane].size()) continue;
                const uint32_t nb = lane_nbs[lane][step];
                if (bitcnt[lane] < nb) {
                    out.words.push_back(lane_words[lane][word_pos[lane]++]);
                    bitcnt[lane] += 32u;
                }
                bitcnt[lane] -= nb;
            }
        }

        desc.word_count = static_cast<uint32_t>(out.words.size()) - desc.word_offset;
        out.chunks[c] = desc;
    }

    return out;
}

void warp32_tans_validate_stream(const Warp32TansStream& stream) {
    if (stream.total_bytes == 0u) return;
    if (stream.chunks.empty()) {
        basalt::throw_invalid("warp32_tans_validate_stream: total_bytes=%u with empty chunks", stream.total_bytes);
    }

    for (uint32_t slot = 0u; slot < kWarp32TansTableSize; ++slot) {
        const uint32_t entry = stream.decode_table[slot];
        const uint32_t nb = (entry >> 8u) & 0xFFu;
        const uint32_t base = entry >> 16u;
        if (nb > kWarp32TansTableLog) {
            basalt::throw_invalid("warp32_tans_validate_stream: decode_table[%u] nb=%u exceeds %u",
                                  slot, nb, kWarp32TansTableLog);
        }
        const uint32_t max_state = base + ((1u << nb) - 1u);
        if (max_state >= kWarp32TansTableSize) {
            basalt::throw_invalid("warp32_tans_validate_stream: decode_table[%u] max_state=%u >= %u",
                                  slot, max_state, kWarp32TansTableSize);
        }
    }

    const uint64_t total_out = stream.total_bytes;
    const uint64_t total_words = stream.words.size();
    for (size_t c = 0; c < stream.chunks.size(); ++c) {
        const Warp32TansChunkDesc& desc = stream.chunks[c];
        const uint64_t out_end = static_cast<uint64_t>(desc.out_offset) + static_cast<uint64_t>(desc.out_len);
        if (out_end > total_out) {
            basalt::throw_invalid("warp32_tans_validate_stream: chunk %zu out range [%u, %llu) exceeds %u",
                                  c, desc.out_offset, static_cast<unsigned long long>(out_end), stream.total_bytes);
        }
        const uint64_t word_end = static_cast<uint64_t>(desc.word_offset) + static_cast<uint64_t>(desc.word_count);
        if (word_end > total_words) {
            basalt::throw_invalid("warp32_tans_validate_stream: chunk %zu word range [%u, %llu) exceeds %zu",
                                  c, desc.word_offset, static_cast<unsigned long long>(word_end), stream.words.size());
        }
        for (uint32_t lane = 0u; lane < kWarp32TansWarpLanes; ++lane) {
            if (desc.init_state[lane] >= kWarp32TansTableSize) {
                basalt::throw_invalid("warp32_tans_validate_stream: chunk %zu lane %u init_state=%u >= %u",
                                      c, lane, static_cast<uint32_t>(desc.init_state[lane]), kWarp32TansTableSize);
            }
        }
    }
}

void warp32_tans_decode_cpu(const Warp32TansStream& stream, uint8_t* out, size_t out_bytes) {
    if (out_bytes < stream.total_bytes) {
        basalt::throw_invalid("warp32_tans_decode_cpu: out_bytes (%zu) < total_bytes (%u)",
                              out_bytes, stream.total_bytes);
    }
    if (stream.total_bytes == 0u) return;
    if (out == nullptr) {
        basalt::throw_invalid("warp32_tans_decode_cpu: null output buffer");
    }
    warp32_tans_validate_stream(stream);

    for (size_t c = 0; c < stream.chunks.size(); ++c) {
        const Warp32TansChunkDesc& desc = stream.chunks[c];
        const uint32_t* cwords = stream.words.data() + desc.word_offset;
        uint8_t* cout = out + desc.out_offset;
        uint32_t state[kWarp32TansWarpLanes];
        uint64_t bitbuf[kWarp32TansWarpLanes] = {};
        uint32_t bitcnt[kWarp32TansWarpLanes] = {};
        for (uint32_t lane = 0u; lane < kWarp32TansWarpLanes; ++lane) {
            state[lane] = desc.init_state[lane];
        }
        uint32_t cursor = 0u;
        const uint64_t n_steps = (static_cast<uint64_t>(desc.out_len) + 31ull) >> 5u;

        for (uint64_t step = 0u; step < n_steps; ++step) {
            const uint64_t base_idx = step << 5u;
            uint32_t entry[kWarp32TansWarpLanes] = {};
            uint32_t nb[kWarp32TansWarpLanes] = {};
            for (uint32_t lane = 0u; lane < kWarp32TansWarpLanes; ++lane) {
                if (base_idx + lane >= desc.out_len) continue;
                entry[lane] = stream.decode_table[state[lane]];
                nb[lane] = (entry[lane] >> 8u) & 0xFFu;
            }
            for (uint32_t lane = 0u; lane < kWarp32TansWarpLanes; ++lane) {
                if (base_idx + lane >= desc.out_len) continue;
                if (bitcnt[lane] < nb[lane]) {
                    if (cursor >= desc.word_count) {
                        basalt::throw_invalid("warp32_tans_decode_cpu: chunk %zu truncated bitstream at word %u",
                                              c, cursor);
                    }
                    bitbuf[lane] |= static_cast<uint64_t>(cwords[cursor++]) << bitcnt[lane];
                    bitcnt[lane] += 32u;
                }
                const uint32_t bits = static_cast<uint32_t>(bitbuf[lane]) & ((1u << nb[lane]) - 1u);
                bitbuf[lane] >>= nb[lane];
                bitcnt[lane] -= nb[lane];
                state[lane] = (entry[lane] >> 16u) + bits;
                cout[base_idx + lane] = static_cast<uint8_t>(entry[lane] & 0xFFu);
            }
        }
    }
}

Warp32TansStats warp32_tans_compute_stats(const uint8_t* raw_exponents, size_t n_bytes,
                                          const Warp32TansStream& encoded, size_t raw_mantissa_bytes) {
    if (n_bytes > 0 && raw_exponents == nullptr) {
        basalt::throw_invalid("warp32_tans_compute_stats: null raw_exponents with n_bytes=%zu", n_bytes);
    }
    Warp32TansStats st;
    st.raw_exponent_bytes = n_bytes;
    st.payload_only_bytes = encoded.payload_bytes();
    st.compressed_exponent_bytes = encoded.compressed_bytes();
    st.raw_mantissa_bytes = raw_mantissa_bytes;

    if (n_bytes == 0) return st;

    uint64_t counts[kWarp32TansAlphabetSize] = {};
    for (size_t i = 0; i < n_bytes; ++i) {
        ++counts[raw_exponents[i]];
    }
    double entropy = 0.0;
    const double inv_n = 1.0 / static_cast<double>(n_bytes);
    for (uint32_t s = 0u; s < kWarp32TansAlphabetSize; ++s) {
        if (counts[s] == 0u) continue;
        const double p = static_cast<double>(counts[s]) * inv_n;
        entropy -= p * std::log2(p);
    }
    st.shannon_entropy_bits = entropy;

    if (st.compressed_exponent_bytes > 0) {
        st.exponent_ratio = static_cast<double>(n_bytes) / static_cast<double>(st.compressed_exponent_bytes);
        st.exponent_bits_per_symbol =
            (static_cast<double>(st.compressed_exponent_bytes) * 8.0) / static_cast<double>(n_bytes);
    }

    const size_t total_raw = n_bytes + raw_mantissa_bytes;
    const size_t total_comp = st.compressed_exponent_bytes + raw_mantissa_bytes;
    if (total_raw > 0) {
        st.total_weight_reduction_pct =
            100.0 * (1.0 - static_cast<double>(total_comp) / static_cast<double>(total_raw));
    }
    return st;
}

void warp32_tans_split_blocks(ExponentFormat fmt, const uint8_t* blocks, size_t n_blocks,
                              std::vector<uint8_t>& exponents_out, std::vector<uint8_t>& mantissas_out) {
    if (n_blocks > 0 && blocks == nullptr) {
        basalt::throw_invalid("warp32_tans_split_blocks: null blocks pointer");
    }
    exponents_out.clear();
    mantissas_out.clear();
    if (n_blocks == 0) return;

    switch (fmt) {
        case ExponentFormat::kRawBytes:
            exponents_out.assign(blocks, blocks + n_blocks);
            return;
        case ExponentFormat::kMxfp8:
            exponents_out.resize(n_blocks * 4u);
            mantissas_out.resize(n_blocks * 128u);
            for (size_t b = 0; b < n_blocks; ++b) {
                const uint8_t* src = blocks + b * 132u;
                std::memcpy(exponents_out.data() + b * 4u, src, 4u);
                std::memcpy(mantissas_out.data() + b * 128u, src + 4u, 128u);
            }
            return;
        case ExponentFormat::kQ8_0:
            exponents_out.resize(n_blocks);
            mantissas_out.resize(n_blocks * 33u);
            for (size_t b = 0; b < n_blocks; ++b) {
                const uint8_t* src = blocks + b * 34u;
                // Little-endian FP16 d: src[0] is low 8 mantissa bits, src[1] holds sign + 5 exponent + 2 mantissa bits.
                exponents_out[b] = src[1];
                uint8_t* mdst = mantissas_out.data() + b * 33u;
                mdst[0] = src[0];
                std::memcpy(mdst + 1u, src + 2u, 32u);
            }
            return;
        case ExponentFormat::kQ6_K:
            exponents_out.resize(n_blocks * 17u);
            mantissas_out.resize(n_blocks * 193u);
            for (size_t b = 0; b < n_blocks; ++b) {
                const uint8_t* src = blocks + b * 210u;
                uint8_t* mdst = mantissas_out.data() + b * 193u;
                std::memcpy(mdst, src, 192u);
                mdst[192u] = src[208u];  // FP16 d low mantissa byte
                uint8_t* edst = exponents_out.data() + b * 17u;
                std::memcpy(edst, src + 192u, 16u);  // 16 sub-block scales
                edst[16u] = src[209u];               // FP16 d high exponent byte
            }
            return;
        case ExponentFormat::kBf16:
            exponents_out.resize(n_blocks);
            mantissas_out.resize(n_blocks);
            for (size_t b = 0; b < n_blocks; ++b) {
                uint16_t bits = 0u;
                std::memcpy(&bits, blocks + b * 2u, 2u);
                exponents_out[b] = static_cast<uint8_t>((bits >> 7u) & 0xFFu);
                mantissas_out[b] = static_cast<uint8_t>(((bits >> 8u) & 0x80u) | (bits & 0x7Fu));
            }
            return;
    }
    basalt::throw_invalid("warp32_tans_split_blocks: unknown ExponentFormat %u", static_cast<uint32_t>(fmt));
}

void warp32_tans_merge_blocks(ExponentFormat fmt, const uint8_t* exponents, const uint8_t* mantissas,
                              size_t n_blocks, uint8_t* blocks_out) {
    if (n_blocks == 0) return;
    if (blocks_out == nullptr || exponents == nullptr) {
        basalt::throw_invalid("warp32_tans_merge_blocks: null pointer");
    }
    if (fmt != ExponentFormat::kRawBytes && mantissas == nullptr) {
        basalt::throw_invalid("warp32_tans_merge_blocks: null mantissas pointer");
    }

    switch (fmt) {
        case ExponentFormat::kRawBytes:
            std::memcpy(blocks_out, exponents, n_blocks);
            return;
        case ExponentFormat::kMxfp8:
            for (size_t b = 0; b < n_blocks; ++b) {
                uint8_t* dst = blocks_out + b * 132u;
                std::memcpy(dst, exponents + b * 4u, 4u);
                std::memcpy(dst + 4u, mantissas + b * 128u, 128u);
            }
            return;
        case ExponentFormat::kQ8_0:
            for (size_t b = 0; b < n_blocks; ++b) {
                uint8_t* dst = blocks_out + b * 34u;
                const uint8_t* msrc = mantissas + b * 33u;
                dst[0] = msrc[0];
                dst[1] = exponents[b];
                std::memcpy(dst + 2u, msrc + 1u, 32u);
            }
            return;
        case ExponentFormat::kQ6_K:
            for (size_t b = 0; b < n_blocks; ++b) {
                uint8_t* dst = blocks_out + b * 210u;
                const uint8_t* msrc = mantissas + b * 193u;
                const uint8_t* esrc = exponents + b * 17u;
                std::memcpy(dst, msrc, 192u);
                std::memcpy(dst + 192u, esrc, 16u);
                dst[208u] = msrc[192u];
                dst[209u] = esrc[16u];
            }
            return;
        case ExponentFormat::kBf16:
            for (size_t b = 0; b < n_blocks; ++b) {
                const uint16_t exp_b = exponents[b];
                const uint16_t sm_b = mantissas[b];
                const uint16_t bits =
                    static_cast<uint16_t>(((sm_b & 0x80u) << 8u) | (exp_b << 7u) | (sm_b & 0x7Fu));
                std::memcpy(blocks_out + b * 2u, &bits, 2u);
            }
            return;
    }
    basalt::throw_invalid("warp32_tans_merge_blocks: unknown ExponentFormat %u", static_cast<uint32_t>(fmt));
}

void warp32_tans_decode_exponents(const Warp32TansDeviceView& view, uint8_t* d_out, void* stream) {
    if (view.total_bytes == 0u) return;
    if (view.num_chunks == 0u) {
        basalt::throw_invalid("warp32_tans_decode_exponents: total_bytes=%u with num_chunks=0", view.total_bytes);
    }
    if (view.decode_table == nullptr || view.chunks == nullptr || d_out == nullptr) {
        basalt::throw_invalid("warp32_tans_decode_exponents: null device pointer");
    }
    if (view.total_words > 0u && view.words == nullptr) {
        basalt::throw_invalid("warp32_tans_decode_exponents: null words pointer with total_words=%u",
                              view.total_words);
    }

    const uint32_t grid = (view.num_chunks + kWarpsPerBlock - 1u) / kWarpsPerBlock;
    auto cu_stream = static_cast<cudaStream_t>(stream);
    warp32_tans_decode_kernel<<<grid, kThreadsPerBlock, 0, cu_stream>>>(
        view.decode_table, view.chunks, view.words, view.num_chunks, d_out);
    check_cuda(cudaGetLastError(), "warp32_tans_decode_kernel launch");
}

Warp32TansBenchResult warp32_tans_decode_stream_bench(const Warp32TansDeviceView& view, uint8_t* d_out,
                                                      uint32_t warmup_iters, uint32_t bench_iters, void* stream) {
    Warp32TansBenchResult res;
    res.iters = bench_iters;
    res.total_bytes = view.total_bytes;
    if (bench_iters == 0u || view.total_bytes == 0u) return res;
    if (view.num_chunks == 0u) {
        basalt::throw_invalid("warp32_tans_decode_stream_bench: total_bytes=%u with num_chunks=0", view.total_bytes);
    }

    auto cu_stream = static_cast<cudaStream_t>(stream);
    for (uint32_t i = 0u; i < warmup_iters; ++i) {
        warp32_tans_decode_exponents(view, d_out, stream);
    }
    check_cuda(cudaStreamSynchronize(cu_stream), "warmup sync");

    CudaEventGuard ev_start;
    CudaEventGuard ev_stop;
    check_cuda(cudaEventCreate(&ev_start.ev), "cudaEventCreate(start)");
    check_cuda(cudaEventCreate(&ev_stop.ev), "cudaEventCreate(stop)");

    const auto wall_t0 = std::chrono::steady_clock::now();
    check_cuda(cudaEventRecord(ev_start.ev, cu_stream), "cudaEventRecord(start)");
    for (uint32_t i = 0u; i < bench_iters; ++i) {
        warp32_tans_decode_exponents(view, d_out, stream);
    }
    check_cuda(cudaEventRecord(ev_stop.ev, cu_stream), "cudaEventRecord(stop)");
    check_cuda(cudaEventSynchronize(ev_stop.ev), "cudaEventSynchronize(stop)");
    const auto wall_t1 = std::chrono::steady_clock::now();

    float gpu_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&gpu_ms, ev_start.ev, ev_stop.ev), "cudaEventElapsedTime");

    res.elapsed_ms = static_cast<double>(gpu_ms) / static_cast<double>(bench_iters);
    res.host_wall_ms =
        std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count() / static_cast<double>(bench_iters);

    if (res.elapsed_ms > 0.0) {
        const double sec = res.elapsed_ms * 1e-3;
        const double out_bytes = static_cast<double>(view.total_bytes);
        const double in_bytes = static_cast<double>(view.total_words) * sizeof(uint32_t) +
                                static_cast<double>(view.num_chunks) * sizeof(Warp32TansChunkDesc);
        res.throughput_gb_s = (out_bytes / 1e9) / sec;
        res.effective_bw_gb_s = ((in_bytes + out_bytes) / 1e9) / sec;
    }
    return res;
}

}  // namespace basalt::kernels
