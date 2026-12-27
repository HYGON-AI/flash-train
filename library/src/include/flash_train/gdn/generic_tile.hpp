// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_GDN_GENERIC_TILE_HPP_
#define FTRAIN_GDN_GENERIC_TILE_HPP_

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/common.h"
#include "flash_train/gdn/problem.hpp"

namespace ftrain {
namespace gdn {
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

// Whether every port of the call is in a dtype the generic kernels read and write; the states are FP32 by
// the Problem, and an absent one has no dtype to check.
template<Kind K>
bool portsLoadable(const GdnProblem<K>& problem) noexcept {
    for (std::size_t index = 0; index < kPorts<K>; ++index) {
        if (!isStatePort<K>(index) && !isLoadable(problem.getDataType(index))) { return false; }
    }
    return true;
}

// The threads of a generic block over a column tile of the state: each owns rows threadIdx.x + kThreads * r.
constexpr unsigned kThreads = 256;
// The columns of the state one block owns at a time: the few a thread keeps next to its rows.
constexpr unsigned kColumns = 4;
// The most rows per thread the kernels are instantiated for: K up to kThreads * kMaxRows.
constexpr unsigned kMaxRows = 64;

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

// The offsets of one (b, hv) pair's operands: q and k rows, the v-like columns, the gates and the state.
struct OperandOffsets final {
    std::uint64_t q_base, q_step;  // q, k, dq and dk: q_base + t * q_step + row
    std::uint64_t v_base, v_step;  // v, out and the like: v_base + t * v_step + column
    std::uint64_t g_base, g_step;  // per token: g_base + t * g_step
    std::uint64_t c_base, c_step;  // per channel: c_base + t * c_step + row
    std::uint64_t state;           // h0 and the like: state + row * value + column
};

__device__ OperandOffsets operandOffsets(std::uint64_t bh, std::uint64_t sequence, std::uint64_t heads,
                                         std::uint64_t value_heads, std::uint64_t key, std::uint64_t value) noexcept {
    const std::uint64_t hv = bh % value_heads, b = bh / value_heads, h = hv / (value_heads / heads);
    OperandOffsets offsets{};
    offsets.q_base = (b * sequence * heads + h) * key;
    offsets.q_step = heads * key;
    offsets.v_base = (b * sequence * value_heads + hv) * value;
    offsets.v_step = value_heads * value;
    offsets.g_base = b * sequence * value_heads + hv;
    offsets.g_step = value_heads;
    offsets.c_base = (b * sequence * value_heads + hv) * key;
    offsets.c_step = value_heads * key;
    offsets.state  = bh * key * value;
    return offsets;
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

}  // namespace generic
}  // namespace gdn
}  // namespace ftrain

#endif
