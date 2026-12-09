// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_PRIMITIVE_HYGON_THD_COMPRESSOR_COMPACT_FWD_ROW_COPY_HPP_
#define FTRAIN_PRIMITIVE_HYGON_THD_COMPRESSOR_COMPACT_FWD_ROW_COPY_HPP_

#include <cstdint>
#include <type_traits>

#include <hip/hip_runtime.h>

#include "flash_train/error.hpp"

namespace ftrain::thd_compressor {

constexpr int kCopyThreads = 128;

struct LocalRows {
    int start;
    int end;
    int ratio;
    int compressor_halo;
};

struct VisibleGroups {
    int first;
    int count;
};

__device__ __forceinline__ int divide_up(int value, int divisor) { return value / divisor + (value % divisor != 0); }

// Return the first segment ending after row, including n_seqs for a tail row.
__device__ __forceinline__ int segment_for_row(const int32_t* cu, int n_seqs, int row) {
    int first = 0;
    int last  = n_seqs;
    while (first < last) {
        const int middle = first + (last - first) / 2;
        if (cu[middle + 1] <= row) {
            first = middle + 1;
        } else {
            last = middle;
        }
    }
    return first;
}

__device__ __forceinline__ int first_visible_group(int seq_start, LocalRows rows) {
    const int offset = rows.start - seq_start;
    return offset > rows.compressor_halo ? divide_up(offset - rows.compressor_halo, rows.ratio) : 0;
}

__device__ __forceinline__ VisibleGroups visible_groups(int seq_start, int seq_end, LocalRows rows) {
    const int stop = min(rows.end, seq_end);
    if (stop <= max(rows.start, seq_start)) { return {0, 0}; }
    const int first = first_visible_group(seq_start, rows);
    return {first, max(0, (stop - seq_start) / rows.ratio - first)};
}

// A byte-aligned C storage view still uses the narrower copy word.
template<typename Element, typename Word>
using CopyStorage = std::conditional_t<(alignof(Element) <= alignof(Word)), Element, Word>;

template<typename Word, bool StreamCopy>
__device__ __forceinline__ void copy_or_zero_row(Word* output, const Word* source, int64_t words_per_row) {
    if constexpr (StreamCopy) {
        using Packet = unsigned int __attribute__((ext_vector_type(4)));
        // A 128-thread block copies exactly four aligned packets per lane.
        // Issue the independent loads before writing each output packet once.
        constexpr int PacketsPerLane   = 4;
        Packet packets[PacketsPerLane] = {};
        if (source != nullptr) {
            auto* input = reinterpret_cast<const Packet*>(source) + threadIdx.x;
#pragma unroll
            for (int i = 0; i < PacketsPerLane; ++i) packets[i] = input[i * kCopyThreads];
        }
        auto* dst = reinterpret_cast<Packet*>(output) + threadIdx.x;
#pragma unroll
        for (int i = 0; i < PacketsPerLane; ++i) __builtin_nontemporal_store(packets[i], dst + i * kCopyThreads);
    } else {
        for (int64_t word = threadIdx.x; word < words_per_row; word += blockDim.x)
            output[word] = source == nullptr ? Word{} : source[word];
    }
}

template<typename Launch>
void dispatch_copy_word(const void* first, const void* second, const void* third, int64_t row_bytes, Launch launch) {
    // Tensor views can start at an offset even when their strides are contiguous.
    const uintptr_t alignment = reinterpret_cast<uintptr_t>(first) | reinterpret_cast<uintptr_t>(second) |
                                reinterpret_cast<uintptr_t>(third) | static_cast<uintptr_t>(row_bytes);
    if (alignment % sizeof(uint4) == 0) {
        launch(uint4{});
    } else if (alignment % sizeof(uint64_t) == 0) {
        launch(uint64_t{});
    } else if (alignment % sizeof(uint32_t) == 0) {
        launch(uint32_t{});
    } else if (alignment % sizeof(uint16_t) == 0) {
        launch(uint16_t{});
    } else {
        launch(uint8_t{});
    }
}

inline void checkLaunch(hipError_t status) {
    if (status != hipSuccess) {
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "THD compressor launch failed: %s", hipGetErrorString(status));
    }
}

}  // namespace ftrain::thd_compressor

#endif
