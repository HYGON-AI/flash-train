// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include "flash_train/common.h"
#include "flash_train/error.hpp"
#include "flash_train/family/thd_attention_indices/problem.hpp"
#include "flash_train/primitive/hygon/thd_attention_indices/int32_thd_attention_indices.hpp"
#include "flash_train/storage_view.hpp"
#include "flash_train/tensor.hpp"

namespace ftrain {
namespace {

constexpr std::int64_t kAbsentDims[1]{0};

struct ProblemPorts {
    std::int64_t prefix_data[2]{};
    std::int32_t indices_data[12]{};
    std::int32_t lengths_data[3]{};
    std::int64_t prefix_dims[1]{2};
    std::int64_t indices_dims[2]{3, 4};
    std::int64_t row_dims[1]{3};
    std::int64_t unpadded_data[2]{};
    std::int64_t compressed_data[2]{};
    std::int32_t topk_data[6]{};
    std::int32_t rank_row_data[3]{};
    std::int32_t physical_rows_data[6]{};
    std::uint8_t padding_mask_data[3]{};
    std::int32_t window_indices_data[6]{};
    std::int64_t compressed_dims[2]{3, 2};

    void* cu_seqlens                     = prefix_data;
    FTrainNumericType cu_seqlens_type    = FTRAIN_NUMERIC_TYPE_INT32;
    void* indices                        = indices_data;
    void* topk_length                    = lengths_data;
    FTrainIndexType cu_seqlens_index     = FTRAIN_INDEX_TYPE_CONTINUOUS;
    bool cu_seqlens_is_host              = false;
    FTrainIndexType indices_index        = FTRAIN_INDEX_TYPE_CONTINUOUS;
    bool indices_is_host                 = false;
    FTrainIndexType topk_length_index    = FTRAIN_INDEX_TYPE_CONTINUOUS;
    bool topk_length_is_host             = false;
    std::uint8_t indices_rank            = 2;
    FTrainNumericType topk_length_type   = FTRAIN_NUMERIC_TYPE_INT32;
    const std::int64_t* topk_length_dims = row_dims;

    void* cu_unpadded                        = nullptr;
    const std::int64_t* cu_unpadded_dims     = kAbsentDims;
    FTrainNumericType cu_unpadded_type       = FTRAIN_NUMERIC_TYPE_INT32;
    void* cu_compressed                      = nullptr;
    const std::int64_t* cu_compressed_dims   = kAbsentDims;
    FTrainNumericType cu_compressed_type     = FTRAIN_NUMERIC_TYPE_INT32;
    void* compressed_topk                    = nullptr;
    const std::int64_t* compressed_topk_dims = kAbsentDims;
    std::uint8_t compressed_topk_rank        = 1;
    void* seq_to_rank_row                    = nullptr;
    const std::int64_t* seq_to_rank_row_dims = kAbsentDims;
    void* physical_rows                      = nullptr;
    const std::int64_t* physical_rows_dims   = kAbsentDims;
    std::uint8_t physical_rows_rank          = 1;
    void* padding_mask                       = nullptr;
    const std::int64_t* padding_mask_dims    = kAbsentDims;
    void* window_indices                     = nullptr;
    const std::int64_t* window_indices_dims  = kAbsentDims;
    std::uint8_t window_indices_rank         = 1;

    FTrainNumericType window_size_type = FTRAIN_NUMERIC_TYPE_INT64;
    bool window_size_is_host           = true;

    std::int64_t global_start                 = 0;
    std::int64_t window_halo                  = 0;
    std::int64_t window_size                  = 2;
    std::int64_t ratio                        = 0;
    std::int64_t compressed_width             = 0;
    std::int64_t sequence_major_rows          = 0;
    std::int64_t compressed_rows              = 0;
    std::int64_t compressed_base              = 0;
    std::uint8_t for_indexer_loss             = 0;
    std::uint8_t compressed_is_sequence_major = 1;
    std::uint8_t compressed_topk_is_physical  = 0;
    std::uint8_t mask_padding_rows            = 0;
};

Tensor makeDeviceTensor(void* memory, const std::int64_t* dims, std::uint8_t rank, FTrainNumericType numeric_type,
                        FTrainIndexType index_type = FTRAIN_INDEX_TYPE_CONTINUOUS, bool is_host_memory = false) {
    FTrainStorageView view{};
    view.memory         = memory;
    view.dims           = dims;
    view.strides        = nullptr;
    view.num_dims       = rank;
    view.numeric_type   = numeric_type;
    view.index_type     = index_type;
    view.is_host_memory = is_host_memory;
    return Tensor{StorageView{view}};
}

Tensor makeHostScalar(const void* memory, FTrainNumericType numeric_type = FTRAIN_NUMERIC_TYPE_INT64,
                      const std::int64_t* dims = nullptr, std::uint8_t rank = 0, bool is_host_memory = true) {
    FTrainStorageView view{};
    view.memory         = const_cast<void*>(memory);
    view.dims           = dims;
    view.strides        = nullptr;
    view.num_dims       = rank;
    view.numeric_type   = numeric_type;
    view.index_type     = FTRAIN_INDEX_TYPE_CONTINUOUS;
    view.is_host_memory = is_host_memory;
    return Tensor{StorageView{view}};
}

ThdAttentionIndicesProblem makeProblem(const ProblemPorts& ports) {
    return ThdAttentionIndicesProblem{
        makeDeviceTensor(ports.cu_seqlens, ports.prefix_dims, 1, ports.cu_seqlens_type, ports.cu_seqlens_index,
                         ports.cu_seqlens_is_host),
        makeDeviceTensor(ports.cu_unpadded, ports.cu_unpadded_dims, 1, ports.cu_unpadded_type),
        makeDeviceTensor(ports.cu_compressed, ports.cu_compressed_dims, 1, ports.cu_compressed_type),
        makeDeviceTensor(ports.compressed_topk, ports.compressed_topk_dims, ports.compressed_topk_rank,
                         FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensor(ports.seq_to_rank_row, ports.seq_to_rank_row_dims, 1, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensor(ports.indices, ports.indices_dims, ports.indices_rank, FTRAIN_NUMERIC_TYPE_INT32,
                         ports.indices_index, ports.indices_is_host),
        makeDeviceTensor(ports.topk_length, ports.topk_length_dims, 1, ports.topk_length_type, ports.topk_length_index,
                         ports.topk_length_is_host),
        makeDeviceTensor(ports.physical_rows, ports.physical_rows_dims, ports.physical_rows_rank,
                         FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensor(ports.padding_mask, ports.padding_mask_dims, 1, FTRAIN_NUMERIC_TYPE_UINT8),
        makeDeviceTensor(ports.window_indices, ports.window_indices_dims, ports.window_indices_rank,
                         FTRAIN_NUMERIC_TYPE_INT32),
        makeHostScalar(&ports.global_start),
        makeHostScalar(&ports.window_halo),
        makeHostScalar(&ports.window_size, ports.window_size_type, nullptr, 0, ports.window_size_is_host),
        makeHostScalar(&ports.ratio),
        makeHostScalar(&ports.compressed_width),
        makeHostScalar(&ports.sequence_major_rows),
        makeHostScalar(&ports.compressed_rows),
        makeHostScalar(&ports.compressed_base),
        makeHostScalar(&ports.for_indexer_loss, FTRAIN_NUMERIC_TYPE_UINT8),
        makeHostScalar(&ports.compressed_is_sequence_major, FTRAIN_NUMERIC_TYPE_UINT8),
        makeHostScalar(&ports.compressed_topk_is_physical, FTRAIN_NUMERIC_TYPE_UINT8),
        makeHostScalar(&ports.mask_padding_rows, FTRAIN_NUMERIC_TYPE_UINT8),
        ThdAttentionIndicesAttributes{}};
}

const Constraints kConstraints{0};

}  // namespace

TEST(Int32ThdAttentionIndicesTest, AcceptsContinuousAlignedOperands) {
    Int32ThdAttentionIndices primitive;
    const ProblemPorts ports;
    const ThdAttentionIndicesProblem problem = makeProblem(ports);
    EXPECT_FALSE(problem.getInt64Prefix());
    EXPECT_TRUE(primitive.isApplicable(problem, kConstraints).isSuccess());
    EXPECT_STREQ(primitive.getName(), "Int32ThdAttentionIndices");
    EXPECT_EQ(primitive.getRequiredWorkspaceBytes(), 0U);
}

TEST(Int32ThdAttentionIndicesTest, RejectsOtherPrefixPrecision) {
    Int32ThdAttentionIndices primitive;
    ProblemPorts int64_prefix;
    int64_prefix.cu_seqlens_type             = FTRAIN_NUMERIC_TYPE_INT64;
    const ThdAttentionIndicesProblem problem = makeProblem(int64_prefix);
    EXPECT_TRUE(problem.getInt64Prefix());
    EXPECT_FALSE(primitive.isApplicable(problem, kConstraints).isSuccess());
}

TEST(ThdAttentionIndicesProblemTest, KeyChangesWithPrefixDtypeAndIgnoresNewBindingsAndMode) {
    const ProblemPorts original;
    const ThdAttentionIndicesProblem int32_problem = makeProblem(original);
    EXPECT_EQ(int32_problem.getCuCompressed(), int32_problem.getCuSeqlens());

    ProblemPorts rebound;
    rebound.global_start                        = 4;
    rebound.ratio                               = 2;
    rebound.compressed_width                    = 2;
    rebound.sequence_major_rows                 = 3;
    rebound.compressed_rows                     = 3;
    rebound.compressed_topk                     = rebound.topk_data;
    rebound.compressed_topk_dims                = rebound.compressed_dims;
    rebound.compressed_topk_rank                = 2;
    rebound.cu_compressed                       = rebound.compressed_data;
    rebound.cu_compressed_dims                  = rebound.prefix_dims;
    rebound.cu_unpadded                         = rebound.unpadded_data;
    rebound.cu_unpadded_dims                    = rebound.prefix_dims;
    rebound.padding_mask                        = rebound.padding_mask_data;
    rebound.padding_mask_dims                   = rebound.row_dims;
    rebound.window_indices                      = rebound.window_indices_data;
    rebound.window_indices_dims                 = rebound.compressed_dims;
    rebound.window_indices_rank                 = 2;
    rebound.for_indexer_loss                    = 1;
    rebound.mask_padding_rows                   = 1;
    rebound.compressed_topk_is_physical         = 1;
    rebound.topk_length                         = nullptr;
    rebound.topk_length_dims                    = kAbsentDims;
    rebound.physical_rows                       = rebound.physical_rows_data;
    rebound.physical_rows_dims                  = rebound.compressed_dims;
    rebound.physical_rows_rank                  = 2;
    const ThdAttentionIndicesProblem other_mode = makeProblem(rebound);
    EXPECT_NE(other_mode.getIndices(), int32_problem.getIndices());
    EXPECT_EQ(other_mode.getPhysicalRows(), rebound.physical_rows_data);
    EXPECT_EQ(other_mode.getPaddingMask(), reinterpret_cast<bool*>(rebound.padding_mask_data));
    EXPECT_EQ(other_mode.getWindowIndices(), rebound.window_indices_data);
    EXPECT_EQ(int32_problem.getProblemKey(), other_mode.getProblemKey());

    rebound.cu_seqlens_type    = FTRAIN_NUMERIC_TYPE_INT64;
    rebound.cu_unpadded_type   = FTRAIN_NUMERIC_TYPE_INT64;
    rebound.cu_compressed_type = FTRAIN_NUMERIC_TYPE_INT64;
    EXPECT_NE(int32_problem.getProblemKey(), makeProblem(rebound).getProblemKey());
}

TEST(ThdAttentionIndicesProblemTest, ChecksHostScalarAndIndexGeometry) {
    ProblemPorts device_window;
    device_window.window_size_is_host = false;
    EXPECT_THROW(makeProblem(device_window), Exception);

    ProblemPorts wrong_window_type;
    wrong_window_type.window_size_type = FTRAIN_NUMERIC_TYPE_INT32;
    EXPECT_THROW(makeProblem(wrong_window_type), Exception);

    ProblemPorts overflowing_start;
    overflowing_start.global_start = std::numeric_limits<std::int64_t>::max();
    EXPECT_THROW(makeProblem(overflowing_start), Exception);

    ProblemPorts oversized_window;
    oversized_window.window_size = 5;
    EXPECT_THROW(makeProblem(oversized_window), Exception);

    ProblemPorts oversized_compressed_width;
    oversized_compressed_width.compressed_width = 3;
    EXPECT_THROW(makeProblem(oversized_compressed_width), Exception);

    ProblemPorts missing_sequence_major_rows;
    missing_sequence_major_rows.sequence_major_rows = 1;
    EXPECT_THROW(makeProblem(missing_sequence_major_rows), Exception);

    ProblemPorts overflowing_compressed_rows;
    overflowing_compressed_rows.compressed_base = std::numeric_limits<int>::max();
    overflowing_compressed_rows.compressed_rows = std::numeric_limits<int>::max();
    EXPECT_THROW(makeProblem(overflowing_compressed_rows), Exception);
}

TEST(ThdAttentionIndicesProblemTest, ChecksPrefixAndRequiredOutputViews) {
    ProblemPorts wrong_prefix_type;
    wrong_prefix_type.cu_seqlens_type = FTRAIN_NUMERIC_TYPE_FP32;
    EXPECT_THROW(makeProblem(wrong_prefix_type), Exception);

    ProblemPorts empty_prefix;
    empty_prefix.prefix_dims[0] = 0;
    EXPECT_THROW(makeProblem(empty_prefix), Exception);

    ProblemPorts rank_one_indices;
    rank_one_indices.indices_rank = 1;
    EXPECT_THROW(makeProblem(rank_one_indices), Exception);

    ProblemPorts wrong_length_type;
    wrong_length_type.topk_length_type = FTRAIN_NUMERIC_TYPE_INT64;
    EXPECT_THROW(makeProblem(wrong_length_type), Exception);

    ProblemPorts noncontiguous_cu_seqlens;
    noncontiguous_cu_seqlens.cu_seqlens_index = FTRAIN_INDEX_TYPE_GROUPED_CONTINUOUS;
    EXPECT_THROW(makeProblem(noncontiguous_cu_seqlens), Exception);

    ProblemPorts noncontiguous_indices;
    noncontiguous_indices.indices_index = FTRAIN_INDEX_TYPE_GROUPED_CONTINUOUS;
    EXPECT_THROW(makeProblem(noncontiguous_indices), Exception);

    ProblemPorts noncontiguous_topk_length;
    noncontiguous_topk_length.topk_length_index = FTRAIN_INDEX_TYPE_GROUPED_CONTINUOUS;
    EXPECT_THROW(makeProblem(noncontiguous_topk_length), Exception);

    ProblemPorts host_cu_seqlens;
    host_cu_seqlens.cu_seqlens_is_host = true;
    EXPECT_THROW(makeProblem(host_cu_seqlens), Exception);

    ProblemPorts host_indices;
    host_indices.indices_is_host = true;
    EXPECT_THROW(makeProblem(host_indices), Exception);

    ProblemPorts host_topk_length;
    host_topk_length.topk_length_is_host = true;
    EXPECT_THROW(makeProblem(host_topk_length), Exception);

    ProblemPorts null_cu_seqlens;
    null_cu_seqlens.cu_seqlens = nullptr;
    EXPECT_THROW(makeProblem(null_cu_seqlens), Exception);

    ProblemPorts null_indices;
    null_indices.indices = nullptr;
    EXPECT_THROW(makeProblem(null_indices), Exception);

    ProblemPorts null_topk_length;
    null_topk_length.topk_length = nullptr;
    EXPECT_THROW(makeProblem(null_topk_length), Exception);

    ProblemPorts misaligned_prefix;
    misaligned_prefix.cu_seqlens = reinterpret_cast<char*>(misaligned_prefix.prefix_data) + 1;
    EXPECT_THROW(makeProblem(misaligned_prefix), Exception);

    ProblemPorts overlapping_outputs;
    overlapping_outputs.topk_length = overlapping_outputs.indices;
    EXPECT_THROW(makeProblem(overlapping_outputs), Exception);

    ProblemPorts overlapping_input_and_output;
    overlapping_input_and_output.indices = overlapping_input_and_output.cu_seqlens;
    EXPECT_THROW(makeProblem(overlapping_input_and_output), Exception);
}

TEST(ThdAttentionIndicesProblemTest, ChecksModeDependentInputsAndOutputs) {
    ProblemPorts indexer_loss;
    indexer_loss.for_indexer_loss = 1;
    EXPECT_THROW(makeProblem(indexer_loss), Exception);

    indexer_loss.ratio                = 2;
    indexer_loss.compressed_width     = 2;
    indexer_loss.sequence_major_rows  = 3;
    indexer_loss.compressed_rows      = 3;
    indexer_loss.compressed_topk      = indexer_loss.topk_data;
    indexer_loss.compressed_topk_dims = indexer_loss.compressed_dims;
    indexer_loss.compressed_topk_rank = 2;
    indexer_loss.cu_compressed        = indexer_loss.compressed_data;
    indexer_loss.cu_compressed_dims   = indexer_loss.prefix_dims;
    EXPECT_THROW(makeProblem(indexer_loss), Exception);

    indexer_loss.topk_length      = nullptr;
    indexer_loss.topk_length_dims = kAbsentDims;
    EXPECT_THROW(makeProblem(indexer_loss), Exception);

    indexer_loss.physical_rows      = indexer_loss.physical_rows_data;
    indexer_loss.physical_rows_dims = indexer_loss.compressed_dims;
    indexer_loss.physical_rows_rank = 2;
    EXPECT_EQ(makeProblem(indexer_loss).getPhysicalRows(), indexer_loss.physical_rows_data);

    indexer_loss.for_indexer_loss = 0;
    indexer_loss.topk_length      = indexer_loss.lengths_data;
    indexer_loss.topk_length_dims = indexer_loss.row_dims;
    EXPECT_THROW(makeProblem(indexer_loss), Exception);

    indexer_loss.physical_rows               = nullptr;
    indexer_loss.physical_rows_dims          = kAbsentDims;
    indexer_loss.physical_rows_rank          = 1;
    indexer_loss.compressed_topk_is_physical = 1;
    indexer_loss.cu_compressed               = nullptr;
    indexer_loss.cu_compressed_dims          = kAbsentDims;
    EXPECT_THROW(makeProblem(indexer_loss), Exception);

    indexer_loss.cu_compressed                = indexer_loss.compressed_data;
    indexer_loss.cu_compressed_dims           = indexer_loss.prefix_dims;
    indexer_loss.compressed_is_sequence_major = 0;
    indexer_loss.seq_to_rank_row              = indexer_loss.rank_row_data;
    indexer_loss.seq_to_rank_row_dims         = indexer_loss.row_dims;
    EXPECT_THROW(makeProblem(indexer_loss), Exception);

    indexer_loss.compressed_topk_is_physical = 0;
    EXPECT_EQ(makeProblem(indexer_loss).getSeqToRankRow(), indexer_loss.rank_row_data);
    indexer_loss.seq_to_rank_row      = nullptr;
    indexer_loss.seq_to_rank_row_dims = kAbsentDims;
    EXPECT_THROW(makeProblem(indexer_loss), Exception);
}

TEST(ThdAttentionIndicesProblemTest, ChecksPaddingAndWindowPorts) {
    ProblemPorts masked;
    masked.mask_padding_rows = 1;
    EXPECT_THROW(makeProblem(masked), Exception);

    masked.cu_unpadded       = masked.unpadded_data;
    masked.cu_unpadded_dims  = masked.prefix_dims;
    masked.padding_mask      = masked.padding_mask_data;
    masked.padding_mask_dims = masked.row_dims;
    masked.cu_unpadded_type  = FTRAIN_NUMERIC_TYPE_INT64;
    EXPECT_THROW(makeProblem(masked), Exception);

    masked.cu_unpadded_type  = FTRAIN_NUMERIC_TYPE_INT32;
    masked.padding_mask      = nullptr;
    masked.padding_mask_dims = kAbsentDims;
    EXPECT_THROW(makeProblem(masked), Exception);

    masked.padding_mask        = masked.padding_mask_data;
    masked.padding_mask_dims   = masked.row_dims;
    masked.window_indices      = masked.window_indices_data;
    masked.window_indices_dims = masked.compressed_dims;
    masked.window_indices_rank = 2;
    EXPECT_EQ(makeProblem(masked).getWindowIndices(), masked.window_indices_data);
    masked.window_indices_rank = 1;
    EXPECT_THROW(makeProblem(masked), Exception);

    masked.window_indices      = nullptr;
    masked.window_indices_dims = kAbsentDims;
    masked.window_indices_rank = 1;
    masked.mask_padding_rows   = 0;
    masked.cu_unpadded         = nullptr;
    masked.cu_unpadded_dims    = kAbsentDims;
    EXPECT_THROW(makeProblem(masked), Exception);
}

}  // namespace ftrain
