// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/common.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/thd_attention_indices.hpp"
#include "flash_train/dsa/thd_attention_indices/generic_thd_attention_indices.hpp"

namespace ftrain {
namespace dsa {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* cu;
    const void* cu_unpadded;
    const void* cu_compressed;
    const int32_t* compressed_topk;
    const int32_t* seq_to_rank_row;
    int32_t* indices;
    int32_t* topk_length;
    int32_t* physical_rows;
    bool* padding_mask;
    int num_sequences;
    int64_t global_start;
    int window_halo;
    int window_size;
    int ratio;
    int compressed_width;
    int seq_major_rows;
    int compressed_rows;
    int compressed_base;
    int total_width;
    int local_rows;
    bool compressed_is_sequence_major;
    bool for_indexer_loss;
};

// One row's window and compressed region: what the call's prefixes and scalars give a valid row.
struct GenericLayout final {
    int64_t compressed_start;
    int64_t compressed_count;
    int64_t visible_count;
    int32_t window_start;
    int window_count;
    bool valid;
};

// The sequence holding global_row, the last whose start lies at or before it, so that the nonempty segment after
// duplicate boundaries is the one; -1 for a row outside every sequence.
template<typename Prefix>
__device__ __forceinline__ int genericFindSequence(const Prefix* cu, int count, int64_t global_row) {
    if (count == 0 || global_row < cu[0] || global_row >= cu[count]) { return -1; }
    int low = 0, high = count;
    while (high - low > 1) {
        const int middle = low + (high - low) / 2;
        if (cu[middle] <= global_row) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return cu[low] >= 0 ? low : -1;
}

// The physical row of a row's sequence's compressed key sequence_id: the sequence-major id, or what the rank map
// holds for it; -1 for a key the row does not hold.
__device__ __forceinline__ int32_t genericPhysicalKey(const GenericCall& call, const GenericLayout& layout,
                                                      int64_t sequence_id, const int32_t* seq_to_rank_row) {
    if (sequence_id < layout.compressed_start || sequence_id - layout.compressed_start >= layout.compressed_count ||
        sequence_id >= call.seq_major_rows) {
        return -1;
    }
    const int32_t physical_id =
        call.compressed_is_sequence_major ? static_cast<int32_t>(sequence_id) : seq_to_rank_row[sequence_id];
    return physical_id >= 0 && physical_id < call.compressed_rows ? physical_id : -1;
}

// The physical row of a row's selected-th compressed key: the selection numbers the keys from the sequence's
// compressed start, and one past the sequence's compressed count holds none.
__device__ __forceinline__ int32_t genericSelectedKey(const GenericCall& call, const GenericLayout& layout,
                                                      int32_t selected, const int32_t* seq_to_rank_row) {
    if (selected < 0 || layout.compressed_count == 0 || selected >= layout.compressed_count) { return -1; }
    return genericPhysicalKey(call, layout, layout.compressed_start + selected, seq_to_rank_row);
}

// One row's layout, its padding flag written to the mask when the call has one.
template<typename Prefix>
__device__ __forceinline__ GenericLayout genericRowLayout(const GenericCall& call, int row, const Prefix* cu,
                                                          const Prefix* cu_unpadded, const Prefix* cu_compressed) {
    const int64_t global_row = call.global_start + row;
    const int seq            = genericFindSequence(cu, call.num_sequences, global_row);
    const int64_t position   = seq >= 0 ? global_row - cu[seq] : 0;
    bool padding             = seq < 0;
    if (!padding && cu_unpadded != nullptr) {
        const int64_t start = cu_unpadded[seq], end = cu_unpadded[seq + 1];
        padding = start < 0 || end < start || position >= end - start;
    }
    if (call.padding_mask != nullptr) { call.padding_mask[row] = padding; }
    // A padding row keeps its list: the C API masks no padding row, the mask alone says which rows are padding.
    GenericLayout layout{};
    layout.valid = seq >= 0;
    if (!layout.valid) { return layout; }
    // The causal window: the last window_size tokens of the row's sequence up to the row, their indices counting
    // from the window_halo rows before the rank's own.
    const int64_t visible = position + 1 < call.window_size ? position + 1 : call.window_size;
    layout.window_count   = static_cast<int>(visible);
    layout.window_start   = static_cast<int32_t>(int64_t{call.window_halo} + row - layout.window_count + 1);
    if (call.compressed_width > 0 && call.ratio > 1) {
        layout.compressed_start      = cu_compressed[seq];
        const int64_t compressed_end = cu_compressed[seq + 1];
        if (layout.compressed_start >= 0 && compressed_end >= layout.compressed_start) {
            layout.compressed_count = compressed_end - layout.compressed_start;
            layout.visible_count    = (position + 1) / call.ratio;
        }
    }
    return layout;
}

// One thread takes rows in strides of the grid. A row outside every sequence holds index 0 alone in the ordinary
// modes and -1 everywhere in indexer-loss mode; any other row lists its window, then the compressed keys it holds of
// its selection, or without a selection every compressed key of its sequence up to the row, -1 past them, and its
// length in topk_length; in indexer-loss mode the compressed keys come first, each with its physical row, and the
// window follows them.
template<typename Prefix>
__global__ __launch_bounds__(kGenericThreads) void genericAttentionIndicesKernel(GenericCall call) {
    const auto* cu            = static_cast<const Prefix*>(call.cu);
    const auto* cu_unpadded   = static_cast<const Prefix*>(call.cu_unpadded);
    const auto* cu_compressed = static_cast<const Prefix*>(call.cu_compressed);
    const int32_t* rank_map   = call.seq_to_rank_row;
    for (uint64_t row  = blockIdx.x * kGenericThreads + threadIdx.x; row < static_cast<uint64_t>(call.local_rows);
         row          += uint64_t(gridDim.x) * kGenericThreads) {
        const GenericLayout layout = genericRowLayout(call, static_cast<int>(row), cu, cu_unpadded, cu_compressed);
        int32_t* indices           = call.indices + row * static_cast<uint64_t>(call.total_width);
        const int64_t compressed   = row * static_cast<uint64_t>(call.compressed_width);
        int32_t* physical_rows     = call.physical_rows == nullptr ? nullptr : call.physical_rows + compressed;
        const int32_t* selected    = call.compressed_topk == nullptr ? nullptr : call.compressed_topk + compressed;
        if (!layout.valid) {
            const bool dummy = !call.for_indexer_loss && call.total_width > 0;
            for (int col = 0; col < call.total_width; ++col) { indices[col] = dummy && col == 0 ? 0 : -1; }
            if (call.for_indexer_loss) {
                for (int col = 0; col < call.compressed_width; ++col) { physical_rows[col] = -1; }
            } else {
                call.topk_length[row] = dummy ? 1 : 0;
            }
            continue;
        }
        if (call.for_indexer_loss) {
            for (int col = 0; col < call.total_width; ++col) {
                int32_t index = -1;
                if (col < call.compressed_width) {
                    const int32_t id   = genericSelectedKey(call, layout, selected[col], rank_map);
                    physical_rows[col] = id;
                    if (id >= 0) { index = call.compressed_base + id; }
                } else if (col - call.compressed_width < layout.window_count) {
                    index = layout.window_start + (col - call.compressed_width);
                }
                indices[col] = index;
            }
            continue;
        }
        if (selected != nullptr) {
            // The selected keys in the selection's order, each where it falls.
            int write = 0;
            for (int col = 0; col < layout.window_count; ++col) { indices[write++] = layout.window_start + col; }
            for (int col = 0; col < call.compressed_width; ++col) {
                const int32_t id = genericSelectedKey(call, layout, selected[col], rank_map);
                if (id >= 0) { indices[write++] = call.compressed_base + id; }
            }
            for (int col = write; col < call.total_width; ++col) { indices[col] = -1; }
            call.topk_length[row] = write;
            continue;
        }
        int64_t held = layout.visible_count < layout.compressed_count ? layout.visible_count : layout.compressed_count;
        if (held > call.compressed_width) { held = call.compressed_width; }
        const int length = layout.window_count + static_cast<int>(held);
        for (int col = 0; col < call.total_width; ++col) {
            int32_t index = -1;
            if (col < layout.window_count) {
                index = layout.window_start + col;
            } else if (col < length) {
                const int32_t id =
                    genericPhysicalKey(call, layout, layout.compressed_start + (col - layout.window_count), rank_map);
                if (id >= 0) { index = call.compressed_base + id; }
            }
            indices[col] = index;
        }
        call.topk_length[row] = length;
    }
}

template<typename Prefix>
void launch(const GenericCall& call, hipStream_t stream) {
    const uint64_t blocks = (static_cast<uint64_t>(call.local_rows) + kGenericThreads - 1) / kGenericThreads;
    genericAttentionIndicesKernel<Prefix>
        <<<dim3(static_cast<unsigned>(std::min(blocks, kGenericMaxBlocks))), dim3(kGenericThreads), 0, stream>>>(call);
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericThdAttentionIndices::isApplicable([[maybe_unused]] const ThdAttentionIndicesProblem& problem) {
    return true;
}

GenericThdAttentionIndices::GenericThdAttentionIndices(const ThdAttentionIndicesProblem& problem)
    : cu_(problem.getCuSeqlens()), cu_unpadded_(problem.getCuUnpadded()), cu_compressed_(problem.getCuCompressed()),
      compressed_topk_(problem.getCompressedTopk()), seq_to_rank_row_(problem.getSeqToRankRow()),
      indices_(problem.getIndices()), topk_length_(problem.getTopkLength()), physical_rows_(problem.getPhysicalRows()),
      padding_mask_(problem.getPaddingMask()), num_sequences_(problem.getNumSequences()),
      global_start_(problem.getGlobalStart()), window_halo_(problem.getWindowHalo()),
      window_size_(problem.getWindowSize()), ratio_(problem.getRatio()),
      compressed_width_(problem.getCompressedWidth()), seq_major_rows_(problem.getSequenceMajorRows()),
      compressed_rows_(problem.getCompressedRows()), compressed_base_(problem.getCompressedBase()),
      total_width_(problem.getTotalWidth()), local_rows_(problem.getLocalRows()),
      compressed_is_sequence_major_(problem.getCompressedIsSequenceMajor()),
      for_indexer_loss_(problem.getForIndexerLoss()), int64_prefix_(problem.getInt64Prefix()) {}

void GenericThdAttentionIndices::execute(void*, uint64_t, hipStream_t stream) const {
    // A launch of no blocks fails.
    if (local_rows_ == 0) { return; }
    const GenericCall call{cu_,
                           cu_unpadded_,
                           cu_compressed_,
                           compressed_topk_,
                           seq_to_rank_row_,
                           indices_,
                           topk_length_,
                           physical_rows_,
                           padding_mask_,
                           num_sequences_,
                           global_start_,
                           window_halo_,
                           window_size_,
                           ratio_,
                           compressed_width_,
                           seq_major_rows_,
                           compressed_rows_,
                           compressed_base_,
                           total_width_,
                           local_rows_,
                           compressed_is_sequence_major_,
                           for_indexer_loss_};
    int64_prefix_ ? launch<int64_t>(call, stream) : launch<int32_t>(call, stream);
}

}  // namespace dsa
}  // namespace ftrain
