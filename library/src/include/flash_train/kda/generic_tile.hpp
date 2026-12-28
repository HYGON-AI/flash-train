// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_KDA_GENERIC_TILE_HPP_
#define FTRAIN_KDA_GENERIC_TILE_HPP_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/common.h"
#include "flash_train/kda/problem.hpp"

namespace ftrain {
namespace kda {
namespace generic {

// One element of a Tensor in FP32, FP16 or BF16 read as FP32, and an FP32 value written back in that dtype:
// the generic implementations' kernels, which compute in FP32 whatever their operands' dtypes.
__device__ float loadElement(const void* memory, std::uint64_t index, FTrainDataType type) noexcept {
    switch (type) {
        case FTRAIN_DATA_TYPE_FP32: return static_cast<const float*>(memory)[index];
        case FTRAIN_DATA_TYPE_FP16: return static_cast<const __half*>(memory)[index];
        case FTRAIN_DATA_TYPE_BF16: return static_cast<const __hip_bfloat16*>(memory)[index];
        default: return 0.0f;
    }
}

__device__ void storeElement(void* memory, std::uint64_t index, FTrainDataType type, float value) noexcept {
    switch (type) {
        case FTRAIN_DATA_TYPE_FP32: static_cast<float*>(memory)[index] = value; return;
        case FTRAIN_DATA_TYPE_FP16: static_cast<__half*>(memory)[index] = __float2half(value); return;
        case FTRAIN_DATA_TYPE_BF16: static_cast<__hip_bfloat16*>(memory)[index] = __float2bfloat16(value); return;
        default: return;
    }
}

// Whether the generic kernels read and write the dtype.
inline bool isLoadable(FTrainDataType type) noexcept {
    return type == FTRAIN_DATA_TYPE_FP32 || type == FTRAIN_DATA_TYPE_FP16 || type == FTRAIN_DATA_TYPE_BF16;
}

// Whether every port of the call is in a dtype the generic kernels read and write, cu_seqlens in int32; an
// absent port has no dtype to check.
template<typename Problem>
bool portsLoadable(const Problem& problem, std::size_t cu_seqlens) noexcept {
    for (std::size_t index = 0; index < problem.size(); ++index) {
        if (!problem.hasMemory(index)) { continue; }
        const FTrainDataType type = problem.getDataType(index);
        if (index == cu_seqlens ? type != FTRAIN_DATA_TYPE_INT32 : !isLoadable(type)) { return false; }
    }
    return true;
}

// Whether each of the ports, when it has memory, is in FP32: the gate parameters, the l2 factors and the
// recurrent states, which the kernels read as floats.
template<typename Problem>
bool fp32Ports(const Problem& problem, std::initializer_list<std::size_t> indices) noexcept {
    for (const std::size_t index : indices) {
        if (problem.hasMemory(index) && problem.getDataType(index) != FTRAIN_DATA_TYPE_FP32) { return false; }
    }
    return true;
}

// The threads of a generic block over a column tile of the state: each owns rows threadIdx.x + kThreads * r.
constexpr unsigned kThreads = 256;
// The columns of the state one block owns at a time: the few a thread keeps next to its rows.
constexpr unsigned kColumns = 4;
// The most rows per thread the kernels are instantiated for: K up to kThreads * kMaxRows.
constexpr unsigned kMaxRows = 64;
// The chunk length of the packed layout, every sequence starting on a chunk of its own.
constexpr unsigned kChunk = 64;

// The rows per thread the kernels need for K: the power of two that covers K / kThreads, 1 at least.
inline std::uint32_t rowsPerThread(std::uint64_t key) noexcept {
    std::uint32_t rows = 1;
    while (rows < kMaxRows && static_cast<std::uint64_t>(rows) * kThreads < key) { rows *= 2; }
    return rows;
}

// The sums of a block's per-column partials: every thread's partial over its rows, summed over the block in
// a fixed tree, within its wave by shuffles, then the waves' in shared memory, so the order of the additions
// does not depend on the wave scheduling. Every thread of the block calls, and gets every column's sum.
struct ColumnSums final {
    float waves[kColumns][kThreads / 32];
    float total[kColumns];
};

template<unsigned Columns>
__device__ void columnSums(float (&value)[Columns], ColumnSums& sums) noexcept {
    const unsigned lanes = warpSize, lane = threadIdx.x % lanes, wave = threadIdx.x / lanes;
    for (unsigned c = 0; c < Columns; ++c) {
        float sum = value[c];
        for (unsigned offset = lanes / 2; offset > 0; offset >>= 1) { sum += __shfl_xor(sum, offset); }
        if (lane == 0) { sums.waves[c][wave] = sum; }
    }
    __syncthreads();
    if (threadIdx.x < Columns) {
        float sum = 0.0f;
        for (unsigned w = 0; w < kThreads / lanes; ++w) { sum += sums.waves[threadIdx.x][w]; }
        sums.total[threadIdx.x] = sum;
    }
    __syncthreads();
    for (unsigned c = 0; c < Columns; ++c) { value[c] = sums.total[c]; }
}

// The rows of one head: q, k and g are [T, H, K], v and the like [T, H, V], beta [T, H], and the states
// [N, H, K, V]. A row of q, k or g at token t and row i is q_base + t * q_step + i, a column of v at
// token t and column j is v_base + t * v_step + j, and a state element is state_base + n * state_step +
// i * value + j.
struct HeadOffsets final {
    std::uint64_t q_base, q_step;  // q, k, g, qn, kn and their gradients
    std::uint64_t v_base, v_step;  // v, o, d_o and dv
    std::uint64_t beta_base, beta_step;
    std::uint64_t state_base, state_step;
};

__device__ HeadOffsets headOffsets(std::uint64_t head, std::uint64_t heads, std::uint64_t key,
                                   std::uint64_t value) noexcept {
    HeadOffsets offsets{};
    offsets.q_base     = head * key;
    offsets.q_step     = heads * key;
    offsets.v_base     = head * value;
    offsets.v_step     = heads * value;
    offsets.beta_base  = head;
    offsets.beta_step  = heads;
    offsets.state_base = head * key * value;
    offsets.state_step = heads * key * value;
    return offsets;
}

// The token range of chunk c of the packed stream, every sequence starting on a chunk of its own: the first
// token and the count, the chunk length at the most and what is left of the tokens at the least. False for a
// slack chunk past the used ones: the dense layout counts one when T is not a multiple of the chunk length.
__device__ bool chunkRange(const int* cu_seqlens, int seqs, std::int64_t tokens, std::uint64_t c, std::int64_t& first,
                           std::int64_t& count) noexcept {
    if (cu_seqlens == nullptr) {
        first = c * kChunk;
        count = tokens - first;
        if (count <= 0) { return false; }
        if (count > static_cast<std::int64_t>(kChunk)) { count = kChunk; }
        return true;
    }
    std::int64_t base = 0;
    for (int s = 0; s < seqs; ++s) {
        const std::int64_t begin = cu_seqlens[s], end = cu_seqlens[s + 1];
        const std::int64_t chunks = (end - begin + static_cast<std::int64_t>(kChunk) - 1) / kChunk;
        if (static_cast<std::int64_t>(c) < base + chunks) {
            first = begin + (c - base) * kChunk;
            count = end - first < static_cast<std::int64_t>(kChunk) ? end - first : kChunk;
            return true;
        }
        base += chunks;
    }
    return false;
}

// The first chunk of sequence s.
__device__ std::int64_t firstChunk(const int* cu_seqlens, int s) noexcept {
    if (cu_seqlens == nullptr) { return 0; }
    std::int64_t base = 0;
    for (int u = 0; u < s; ++u) {
        const std::int64_t length  = cu_seqlens[u + 1] - cu_seqlens[u];
        base                      += (length + static_cast<std::int64_t>(kChunk) - 1) / kChunk;
    }
    return base;
}

// The chunk length of the states a backward keeps: every stride-th state is in the workspace and the others
// are replayed from the kept one before them. The stride is the smallest power of two whose kept states of
// the whole call stay within budget bytes, 64 at the most.
inline std::uint64_t stateStride(std::uint64_t every_state_bytes) noexcept {
    constexpr std::uint64_t budget = std::uint64_t{128} << 20;
    std::uint64_t stride           = 1;
    while (stride < 64 && every_state_bytes / stride > budget) { stride *= 2; }
    return stride;
}

// The factors' product; FTRAIN_STATUS_OVERFLOW when it does not fit a uint64_t.
inline std::uint64_t product(std::initializer_list<std::uint64_t> factors) {
    std::uint64_t result = 1;
    for (const std::uint64_t factor : factors) {
        if (result > std::numeric_limits<std::uint64_t>::max() / factor) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW,
                         "the generic implementation's workspace does not fit in uint64_t bytes");
        }
        result *= factor;
    }
    return result;
}

// The l2 normalization's factor of a row: 1 / sqrt(sum of squares + eps), eps 1e-6.
__device__ float l2Factor(float squares) noexcept { return 1.0f / sqrtf(squares + 1e-6f); }

// The activated log decay of the gate in kernel: lower_bound * sigmoid(exp(a_log) * (g + dt_bias)).
__device__ float activateGate(float g, float a_log, float dt_bias, float lower_bound) noexcept {
    const float z = expf(a_log) * (g + dt_bias);
    return lower_bound / (1.0f + expf(-z));
}

// The activated gate's derivative against its argument g: lower_bound * sigmoid'(z) * exp(a_log).
__device__ float gateDerivative(float g, float a_log, float dt_bias, float lower_bound) noexcept {
    const float e       = expf(a_log);
    const float sigmoid = 1.0f / (1.0f + expf(-e * (g + dt_bias)));
    return lower_bound * sigmoid * (1.0f - sigmoid) * e;
}

}  // namespace generic
}  // namespace kda
}  // namespace ftrain

#endif
