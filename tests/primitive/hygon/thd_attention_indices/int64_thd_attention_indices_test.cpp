// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include <gtest/gtest.h>

#include "flash_train/common.h"
#include "flash_train/family/thd_attention_indices/problem.hpp"
#include "flash_train/primitive/hygon/thd_attention_indices/int64_thd_attention_indices.hpp"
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

    void* cu_seqlens                  = prefix_data;
    FTrainNumericType cu_seqlens_type = FTRAIN_NUMERIC_TYPE_INT64;
    void* indices                     = indices_data;
    void* topk_length                 = lengths_data;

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

Tensor makeDeviceTensor(void* memory, const std::int64_t* dims, std::uint8_t rank, FTrainNumericType numeric_type) {
    FTrainStorageView view{};
    view.memory         = memory;
    view.dims           = dims;
    view.strides        = nullptr;
    view.num_dims       = rank;
    view.numeric_type   = numeric_type;
    view.index_type     = FTRAIN_INDEX_TYPE_CONTINUOUS;
    view.is_host_memory = false;
    return Tensor{StorageView{view}};
}

Tensor makeHostScalar(const void* memory, FTrainNumericType numeric_type = FTRAIN_NUMERIC_TYPE_INT64) {
    FTrainStorageView view{};
    view.memory         = const_cast<void*>(memory);
    view.dims           = nullptr;
    view.strides        = nullptr;
    view.num_dims       = 0;
    view.numeric_type   = numeric_type;
    view.index_type     = FTRAIN_INDEX_TYPE_CONTINUOUS;
    view.is_host_memory = true;
    return Tensor{StorageView{view}};
}

ThdAttentionIndicesProblem makeProblem(const ProblemPorts& ports) {
    return ThdAttentionIndicesProblem{makeDeviceTensor(ports.cu_seqlens, ports.prefix_dims, 1, ports.cu_seqlens_type),
                                      makeDeviceTensor(nullptr, kAbsentDims, 1, FTRAIN_NUMERIC_TYPE_UINT8),
                                      makeDeviceTensor(nullptr, kAbsentDims, 1, FTRAIN_NUMERIC_TYPE_UINT8),
                                      makeDeviceTensor(nullptr, kAbsentDims, 1, FTRAIN_NUMERIC_TYPE_UINT8),
                                      makeDeviceTensor(nullptr, kAbsentDims, 1, FTRAIN_NUMERIC_TYPE_UINT8),
                                      makeDeviceTensor(ports.indices, ports.indices_dims, 2, FTRAIN_NUMERIC_TYPE_INT32),
                                      makeDeviceTensor(ports.topk_length, ports.row_dims, 1, FTRAIN_NUMERIC_TYPE_INT32),
                                      makeDeviceTensor(nullptr, kAbsentDims, 1, FTRAIN_NUMERIC_TYPE_UINT8),
                                      makeDeviceTensor(nullptr, kAbsentDims, 1, FTRAIN_NUMERIC_TYPE_UINT8),
                                      makeDeviceTensor(nullptr, kAbsentDims, 1, FTRAIN_NUMERIC_TYPE_UINT8),
                                      makeHostScalar(&ports.global_start),
                                      makeHostScalar(&ports.window_halo),
                                      makeHostScalar(&ports.window_size),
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

TEST(Int64ThdAttentionIndicesTest, AcceptsContinuousAlignedOperands) {
    Int64ThdAttentionIndices primitive;
    const ProblemPorts ports;
    const ThdAttentionIndicesProblem problem = makeProblem(ports);
    EXPECT_TRUE(problem.getInt64Prefix());
    EXPECT_TRUE(primitive.isApplicable(problem, kConstraints).isSuccess());
    EXPECT_STREQ(primitive.getName(), "Int64ThdAttentionIndices");
    EXPECT_EQ(primitive.getRequiredWorkspaceBytes(), 0U);
}

TEST(Int64ThdAttentionIndicesTest, RejectsOtherPrefixPrecision) {
    Int64ThdAttentionIndices primitive;
    ProblemPorts int32_prefix;
    int32_prefix.cu_seqlens_type             = FTRAIN_NUMERIC_TYPE_INT32;
    const ThdAttentionIndicesProblem problem = makeProblem(int32_prefix);
    EXPECT_FALSE(problem.getInt64Prefix());
    EXPECT_FALSE(primitive.isApplicable(problem, kConstraints).isSuccess());
}

}  // namespace ftrain
