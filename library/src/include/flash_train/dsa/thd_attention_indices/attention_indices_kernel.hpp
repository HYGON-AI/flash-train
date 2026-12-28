// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_THD_ATTENTION_INDICES_KERNEL_HPP_
#define FTRAIN_DSA_THD_ATTENTION_INDICES_KERNEL_HPP_

#include <cstddef>

#include <hip/hip_runtime.h>

#include "flash_train/error.hpp"
#include "flash_train/dsa/thd_attention_indices/int32_thd_attention_indices.hpp"

namespace ftrain {
namespace dsa {
namespace {

constexpr int kThreads = 64;

enum class IndexMode { Selected, AllVisible, IndexerLoss };

struct RowLayout {
    int64_t compressed_start;
    int64_t compressed_count;
    int64_t visible_count;
    int32_t window_start;
    int window_count;
    bool valid;
};

template<typename Prefix>
__device__ int find_sequence(const Prefix* cu, int count, int64_t global_row) {
    if (count == 0 || global_row < cu[0] || global_row >= cu[count]) { return -1; }
    int lo = 0;
    int hi = count;
    // Upper bound selects the non-empty segment after duplicate boundaries.
    while (hi - lo > 1) {
        const int mid = lo + (hi - lo) / 2;
        if (cu[mid] <= global_row) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return cu[lo] >= 0 ? lo : -1;
}

template<typename Prefix>
__device__ RowLayout get_row_layout(const AttentionIndicesArgs& args, int row, bool write_padding = true) {
    const auto* cu           = static_cast<const Prefix*>(args.cu);
    const int64_t global_row = args.global_start + row;
    const int seq            = find_sequence(cu, args.num_sequences, global_row);
    const int64_t position   = seq >= 0 ? global_row - cu[seq] : 0;

    bool padding = seq < 0;
    if (!padding && args.cu_unpadded != nullptr) {
        const auto* cu_unpadded = static_cast<const Prefix*>(args.cu_unpadded);
        const int64_t start     = cu_unpadded[seq];
        const int64_t end       = cu_unpadded[seq + 1];
        padding                 = start < 0 || end < start || position >= end - start;
    }
    if (write_padding && args.q_padding_mask != nullptr) { args.q_padding_mask[row] = padding; }

    RowLayout layout{};
    layout.valid = seq >= 0 && (!args.mask_padding_rows || !padding);
    if (!layout.valid) { return layout; }

    layout.window_count = static_cast<int>(min(position + 1, int64_t{args.window_size}));
    layout.window_start = static_cast<int32_t>(int64_t{args.d_window} + row - layout.window_count + 1);
    if (args.compressed_width > 0 && args.ratio > 0 && (args.ratio > 1 || args.compressed_topk_is_physical)) {
        const auto* compressed       = static_cast<const Prefix*>(args.cu_compressed);
        layout.compressed_start      = compressed[seq];
        const int64_t compressed_end = compressed[seq + 1];
        if (layout.compressed_start >= 0 && compressed_end >= layout.compressed_start) {
            layout.compressed_count = compressed_end - layout.compressed_start;
            layout.visible_count    = (position + 1) / args.ratio;
            if (args.compressed_topk_is_physical) {
                layout.compressed_count = max(int64_t{0},
                                              min(min(layout.compressed_count, layout.visible_count),
                                                  args.compressed_rows - layout.compressed_start));
            }
        }
    }
    return layout;
}

__device__ int32_t physical_key(const AttentionIndicesArgs& args, const RowLayout& layout, int64_t sequence_id) {
    if (sequence_id < layout.compressed_start || sequence_id - layout.compressed_start >= layout.compressed_count ||
        sequence_id >= args.seq_major_rows) {
        return -1;
    }
    const int32_t physical_id =
        args.compressed_is_sequence_major ? static_cast<int32_t>(sequence_id) : args.seq_to_rank_row[sequence_id];
    return physical_id >= 0 && physical_id < args.compressed_rows ? physical_id : -1;
}

__device__ int32_t selected_key(const AttentionIndicesArgs& args, const RowLayout& layout, int32_t selected) {
    if (selected < 0 || layout.compressed_count == 0 ||
        (!args.compressed_topk_is_physical && selected >= layout.compressed_count)) {
        return -1;
    }
    const int64_t sequence_id = args.compressed_topk_is_physical ? selected : layout.compressed_start + selected;
    return physical_key(args, layout, sequence_id);
}

template<typename Prefix, IndexMode Mode, bool Physical = false, int Rows = 1>
__global__ void build_attention_indices_kernel(AttentionIndicesArgs args, int rows) {
    const int lane = threadIdx.x % kThreads;
    const int row  = blockIdx.x * Rows + __builtin_amdgcn_readfirstlane(threadIdx.x / kThreads);
    if (row >= rows) return;
    RowLayout layout;
    if constexpr (Rows == 1) {
        __shared__ RowLayout shared_layout;
        if (lane == 0) shared_layout = get_row_layout<Prefix>(args, row);
        __syncthreads();
        layout = shared_layout;
    } else {
        // Each wave owns a row, with uniform prefix and position arithmetic.
        layout = get_row_layout<Prefix>(args, row, lane == 0);
    }

    if (args.window_indices_out != nullptr) {
        const auto offset = static_cast<std::size_t>(row) * args.window_size;
        for (std::size_t col = lane; col < static_cast<std::size_t>(args.window_size); col += kThreads) {
            args.window_indices_out[offset + col] =
                col < layout.window_count ? layout.window_start + static_cast<int32_t>(col) : -1;
        }
    }

    const auto offset            = static_cast<std::size_t>(row) * args.total_width;
    const auto compressed_offset = static_cast<std::size_t>(row) * args.compressed_width;
    if (!layout.valid) {
        const bool dummy = Mode != IndexMode::IndexerLoss && !args.mask_padding_rows && args.total_width > 0;
        for (std::size_t col = lane; col < static_cast<std::size_t>(args.total_width); col += kThreads) {
            args.indices[offset + col] = dummy && col == 0 ? 0 : -1;
        }
        if constexpr (Mode == IndexMode::IndexerLoss) {
            for (std::size_t col = lane; col < static_cast<std::size_t>(args.compressed_width); col += kThreads) {
                args.indexer_physical_rows[compressed_offset + col] = -1;
            }
        } else if (lane == 0) {
            args.topk_length[row] = dummy ? 1 : 0;
        }
        return;
    }

    if constexpr (Mode == IndexMode::Selected) {
        // One wave compacts each row in input order. A missing or rejected key
        // does not consume an output slot, and every lane knows the final length.
        if (lane >= warpSize) { return; }
        for (std::size_t col = lane; col < static_cast<std::size_t>(layout.window_count); col += warpSize) {
            args.indices[offset + col] = layout.window_start + static_cast<int32_t>(col);
        }
        int write_col = layout.window_count;
        // The row proof has already clipped physical IDs to the visible
        // compressed prefix. Also honor explicit sequence-major capacity.
        const uint32_t first = Physical ? static_cast<uint32_t>(layout.compressed_start) : 0;
        const uint32_t count =
            Physical && layout.compressed_count > 0
                ? static_cast<uint32_t>(
                      max(int64_t{0}, min(layout.compressed_count, args.seq_major_rows - layout.compressed_start)))
                : 0;
        for (std::size_t begin = 0; begin < static_cast<std::size_t>(args.compressed_width); begin += warpSize) {
            const auto col         = begin + lane;
            const int32_t selected = col < args.compressed_width ? args.compressed_topk[compressed_offset + col] : -1;
            int32_t physical_id;
            if constexpr (Physical) {
                physical_id = static_cast<uint32_t>(selected) - first < count ? selected : -1;
            } else {
                physical_id = selected_key(args, layout, selected);
            }
            const uint64_t valid = __ballot(physical_id >= 0);
            if (physical_id >= 0) {
                const unsigned position = __builtin_amdgcn_mbcnt_hi(
                    static_cast<unsigned>(valid >> 32), __builtin_amdgcn_mbcnt_lo(static_cast<unsigned>(valid), 0));
                args.indices[offset + write_col + position] = args.compressed_base + physical_id;
            }
            write_col += __popcll(valid);
        }
        for (auto col  = static_cast<std::size_t>(write_col) + lane; col < static_cast<std::size_t>(args.total_width);
             col      += warpSize) {
            args.indices[offset + col] = -1;
        }
        if (lane == 0) { args.topk_length[row] = write_col; }
    } else if constexpr (Mode == IndexMode::IndexerLoss) {
        for (std::size_t col = lane; col < static_cast<std::size_t>(args.total_width); col += kThreads) {
            int32_t index = -1;
            if (col < args.compressed_width) {
                const int32_t id = selected_key(args, layout, args.compressed_topk[compressed_offset + col]);
                args.indexer_physical_rows[compressed_offset + col] = id;
                if (id >= 0) { index = args.compressed_base + id; }
            } else if (col - args.compressed_width < layout.window_count) {
                index = layout.window_start + static_cast<int32_t>(col - args.compressed_width);
            }
            args.indices[offset + col] = index;
        }
    } else {
        const int compressed_count =
            static_cast<int>(min(int64_t{args.compressed_width}, min(layout.visible_count, layout.compressed_count)));
        const int length = layout.window_count + compressed_count;
        for (std::size_t col = lane; col < static_cast<std::size_t>(args.total_width); col += kThreads) {
            int32_t index = -1;
            if (col < layout.window_count) {
                index = layout.window_start + static_cast<int32_t>(col);
            } else if (col < length) {
                const int64_t sequence_id = layout.compressed_start + static_cast<int64_t>(col) - layout.window_count;
                const int32_t id          = physical_key(args, layout, sequence_id);
                if (id >= 0) { index = args.compressed_base + id; }
            }
            args.indices[offset + col] = index;
        }
        // In all-visible mode slots correspond to the causal prefix, including
        // any holes in the caller's sequence-major to physical mapping.
        if (lane == 0) { args.topk_length[row] = length; }
    }
}

template<typename Prefix>
void launch_indices(hipStream_t stream, int rows, const AttentionIndicesArgs& args, bool for_indexer_loss) {
    if (for_indexer_loss) {
        hipLaunchKernelGGL((build_attention_indices_kernel<Prefix, IndexMode::IndexerLoss>),
                           dim3(rows),
                           dim3(kThreads),
                           0,
                           stream,
                           args,
                           rows);
    } else if (args.compressed_topk != nullptr) {
        if (args.compressed_topk_is_physical && rows >= 1024) {
            constexpr int Rows = 4;
            hipLaunchKernelGGL((build_attention_indices_kernel<Prefix, IndexMode::Selected, true, Rows>),
                               dim3(rows / Rows + (rows % Rows != 0)),
                               dim3(Rows * kThreads),
                               0,
                               stream,
                               args,
                               rows);
        } else if (args.compressed_topk_is_physical) {
            hipLaunchKernelGGL((build_attention_indices_kernel<Prefix, IndexMode::Selected, true>),
                               dim3(rows),
                               dim3(kThreads),
                               0,
                               stream,
                               args,
                               rows);
        } else {
            hipLaunchKernelGGL((build_attention_indices_kernel<Prefix, IndexMode::Selected>),
                               dim3(rows),
                               dim3(kThreads),
                               0,
                               stream,
                               args,
                               rows);
        }
    } else {
        hipLaunchKernelGGL((build_attention_indices_kernel<Prefix, IndexMode::AllVisible>),
                           dim3(rows),
                           dim3(kThreads),
                           0,
                           stream,
                           args,
                           rows);
    }
}

template<typename Prefix>
void launchThdAttentionIndices(const ThdAttentionIndicesLaunchArgs& args, hipStream_t stream) {
    const auto rows = args.local_rows;
    if (rows == 0) return;
    launch_indices<Prefix>(stream, rows, args.indices, args.for_indexer_loss);
    const auto status = hipGetLastError();
    if (status != hipSuccess) {
        FTRAIN_THROW(
            FTRAIN_STATUS_INTERNAL_ERROR, "THD attention indices launch failed: %s", hipGetErrorString(status));
    }
}

}  // namespace
}  // namespace dsa
}  // namespace ftrain

#endif
