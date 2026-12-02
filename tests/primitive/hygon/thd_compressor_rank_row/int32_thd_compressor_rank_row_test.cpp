// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include "flash_train/common.h"
#include "flash_train/error.hpp"
#include "flash_train/family/thd_compressor_rank_row/problem.hpp"
#include "flash_train/primitive/hygon/thd_compressor_rank_row/int32_thd_compressor_rank_row.hpp"
#include "flash_train/storage_view.hpp"
#include "flash_train/tensor.hpp"

namespace ftrain {
namespace {

struct ProblemPorts {
    std::int32_t prefix_data[3]{};
    std::int32_t compressed_data[3]{};
    std::int32_t map_data[8]{};

    std::int64_t prefix_dims[1]{2};
    std::int64_t compressed_dims[1]{2};
    std::int64_t map_dims[1]{4};

    void* cu_seqlens                       = prefix_data;
    FTrainNumericType cu_seqlens_type      = FTRAIN_NUMERIC_TYPE_INT32;
    FTrainIndexType cu_seqlens_index       = FTRAIN_INDEX_TYPE_CONTINUOUS;
    bool cu_seqlens_is_host                = false;
    void* cu_seqlens_comp                  = compressed_data;
    FTrainNumericType cu_seqlens_comp_type = FTRAIN_NUMERIC_TYPE_INT32;
    FTrainIndexType cu_seqlens_comp_index  = FTRAIN_INDEX_TYPE_CONTINUOUS;
    bool cu_seqlens_comp_is_host           = false;
    void* rank_rows                        = map_data;
    const std::int64_t* rank_rows_dims     = map_dims;
    std::uint8_t rank_rows_rank            = 1;
    FTrainNumericType rank_rows_type       = FTRAIN_NUMERIC_TYPE_INT32;
    FTrainIndexType rank_rows_index        = FTRAIN_INDEX_TYPE_CONTINUOUS;
    bool rank_rows_is_host                 = false;

    std::int64_t local_rows          = 3;
    std::int64_t cp_size             = 2;
    std::int64_t ratio               = 2;
    std::int64_t compressor_halo     = 1;
    std::int64_t capacity            = 2;
    const std::int64_t* cp_size_dims = nullptr;
    std::uint8_t cp_size_rank        = 0;
    FTrainNumericType cp_size_type   = FTRAIN_NUMERIC_TYPE_INT64;
    bool cp_size_is_host             = true;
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

ThdCompressorRankRowProblem makeProblem(const ProblemPorts& ports) {
    return ThdCompressorRankRowProblem{
        makeDeviceTensor(ports.cu_seqlens, ports.prefix_dims, 1, ports.cu_seqlens_type, ports.cu_seqlens_index,
                         ports.cu_seqlens_is_host),
        makeDeviceTensor(ports.cu_seqlens_comp, ports.compressed_dims, 1, ports.cu_seqlens_comp_type,
                         ports.cu_seqlens_comp_index, ports.cu_seqlens_comp_is_host),
        makeDeviceTensor(ports.rank_rows, ports.rank_rows_dims, ports.rank_rows_rank, ports.rank_rows_type,
                         ports.rank_rows_index, ports.rank_rows_is_host),
        makeHostScalar(&ports.local_rows),
        makeHostScalar(&ports.cp_size, ports.cp_size_type, ports.cp_size_dims, ports.cp_size_rank,
                       ports.cp_size_is_host),
        makeHostScalar(&ports.ratio),
        makeHostScalar(&ports.compressor_halo),
        makeHostScalar(&ports.capacity),
        ThdCompressorRankRowAttributes{}};
}

const Constraints kConstraints{0};

}  // namespace

TEST(Int32ThdCompressorRankRowTest, AcceptsContinuousAlignedOperands) {
    Int32ThdCompressorRankRow primitive;
    EXPECT_TRUE(primitive.isApplicable(makeProblem(ProblemPorts{}), kConstraints).isSuccess());
    EXPECT_STREQ(primitive.getName(), "Int32ThdCompressorRankRow");
    EXPECT_EQ(primitive.getRequiredWorkspaceBytes(), 0U);
}

TEST(ThdCompressorRankRowProblemTest, SharesEmptyKeyAcrossGeometryAndBuffers) {
    const ProblemPorts original;
    ProblemPorts rebound;
    rebound.local_rows         = 8;
    rebound.cp_size            = 3;
    rebound.capacity           = 3;
    rebound.prefix_dims[0]     = 3;
    rebound.compressed_dims[0] = 3;
    rebound.map_dims[0]        = 8;

    const ThdCompressorRankRowProblem first  = makeProblem(original);
    const ThdCompressorRankRowProblem second = makeProblem(rebound);
    EXPECT_EQ(first.getNumSequences(), 1);
    EXPECT_EQ(second.getNumSequences(), 2);
    EXPECT_EQ(second.getMappedRows(), 8);
    EXPECT_EQ(second.getLocalRows(), 8);
    EXPECT_NE(first.getRankRows(), second.getRankRows());
    EXPECT_TRUE(first.getProblemKey().empty());
    EXPECT_EQ(first.getProblemKey(), second.getProblemKey());
}

TEST(ThdCompressorRankRowProblemTest, ChecksGeometryAndOverflow) {
    ProblemPorts zero_cp_size;
    zero_cp_size.cp_size = 0;
    EXPECT_THROW(makeProblem(zero_cp_size), Exception);

    ProblemPorts overflowing_cp_size;
    overflowing_cp_size.cp_size = std::numeric_limits<int>::max();
    EXPECT_THROW(makeProblem(overflowing_cp_size), Exception);

    ProblemPorts zero_local_rows;
    zero_local_rows.local_rows = 0;
    EXPECT_THROW(makeProblem(zero_local_rows), Exception);

    ProblemPorts overflowing_local_rows;
    overflowing_local_rows.local_rows = std::numeric_limits<int>::max();
    EXPECT_THROW(makeProblem(overflowing_local_rows), Exception);

    ProblemPorts zero_capacity;
    zero_capacity.capacity = 0;
    EXPECT_THROW(makeProblem(zero_capacity), Exception);

    ProblemPorts zero_ratio;
    zero_ratio.ratio = 0;
    EXPECT_THROW(makeProblem(zero_ratio), Exception);

    ProblemPorts negative_halo;
    negative_halo.compressor_halo = -1;
    EXPECT_THROW(makeProblem(negative_halo), Exception);

    ProblemPorts empty;
    empty.map_dims[0] = 0;
    empty.rank_rows   = nullptr;
    empty.local_rows  = 0;
    EXPECT_EQ(makeProblem(empty).getMappedRows(), 0);
}

TEST(ThdCompressorRankRowProblemTest, ChecksHostScalarShapeAndDtype) {
    ProblemPorts device_cp_size;
    device_cp_size.cp_size_is_host = false;
    EXPECT_THROW(makeProblem(device_cp_size), Exception);

    ProblemPorts wrong_cp_size_type;
    wrong_cp_size_type.cp_size_type = FTRAIN_NUMERIC_TYPE_INT32;
    EXPECT_THROW(makeProblem(wrong_cp_size_type), Exception);

    const std::int64_t scalar_dims[]{1};
    ProblemPorts rank_one_cp_size;
    rank_one_cp_size.cp_size_dims = scalar_dims;
    rank_one_cp_size.cp_size_rank = 1;
    EXPECT_THROW(makeProblem(rank_one_cp_size), Exception);
}

TEST(ThdCompressorRankRowProblemTest, ChecksDtypePlacementAndLayoutOfEveryPort) {
    ProblemPorts wrong_cu_seqlens_type;
    wrong_cu_seqlens_type.cu_seqlens_type = FTRAIN_NUMERIC_TYPE_FP32;
    EXPECT_THROW(makeProblem(wrong_cu_seqlens_type), Exception);

    ProblemPorts wrong_cu_seqlens_comp_type;
    wrong_cu_seqlens_comp_type.cu_seqlens_comp_type = FTRAIN_NUMERIC_TYPE_FP32;
    EXPECT_THROW(makeProblem(wrong_cu_seqlens_comp_type), Exception);

    ProblemPorts wrong_rank_rows_type;
    wrong_rank_rows_type.rank_rows_type = FTRAIN_NUMERIC_TYPE_FP32;
    EXPECT_THROW(makeProblem(wrong_rank_rows_type), Exception);

    ProblemPorts host_cu_seqlens;
    host_cu_seqlens.cu_seqlens_is_host = true;
    EXPECT_THROW(makeProblem(host_cu_seqlens), Exception);

    ProblemPorts host_cu_seqlens_comp;
    host_cu_seqlens_comp.cu_seqlens_comp_is_host = true;
    EXPECT_THROW(makeProblem(host_cu_seqlens_comp), Exception);

    ProblemPorts host_rank_rows;
    host_rank_rows.rank_rows_is_host = true;
    EXPECT_THROW(makeProblem(host_rank_rows), Exception);

    ProblemPorts noncontiguous_cu_seqlens;
    noncontiguous_cu_seqlens.cu_seqlens_index = FTRAIN_INDEX_TYPE_GROUPED_CONTINUOUS;
    EXPECT_THROW(makeProblem(noncontiguous_cu_seqlens), Exception);

    ProblemPorts noncontiguous_cu_seqlens_comp;
    noncontiguous_cu_seqlens_comp.cu_seqlens_comp_index = FTRAIN_INDEX_TYPE_GROUPED_CONTINUOUS;
    EXPECT_THROW(makeProblem(noncontiguous_cu_seqlens_comp), Exception);

    ProblemPorts noncontiguous_rank_rows;
    noncontiguous_rank_rows.rank_rows_index = FTRAIN_INDEX_TYPE_GROUPED_CONTINUOUS;
    EXPECT_THROW(makeProblem(noncontiguous_rank_rows), Exception);

    ProblemPorts null_cu_seqlens;
    null_cu_seqlens.cu_seqlens = nullptr;
    EXPECT_THROW(makeProblem(null_cu_seqlens), Exception);

    ProblemPorts null_cu_seqlens_comp;
    null_cu_seqlens_comp.cu_seqlens_comp = nullptr;
    EXPECT_THROW(makeProblem(null_cu_seqlens_comp), Exception);

    ProblemPorts null_rank_rows;
    null_rank_rows.rank_rows = nullptr;
    EXPECT_THROW(makeProblem(null_rank_rows), Exception);
}

TEST(ThdCompressorRankRowProblemTest, ChecksPrefixShapeAlignmentAndOutputOverlap) {
    ProblemPorts empty_prefix;
    empty_prefix.prefix_dims[0] = 0;
    EXPECT_THROW(makeProblem(empty_prefix), Exception);

    ProblemPorts mismatched_prefix;
    mismatched_prefix.compressed_dims[0] = 3;
    EXPECT_THROW(makeProblem(mismatched_prefix), Exception);

    const std::int64_t rank_two[]{2, 2};
    ProblemPorts rank_two_map;
    rank_two_map.rank_rows_rank = 2;
    rank_two_map.rank_rows_dims = rank_two;
    EXPECT_THROW(makeProblem(rank_two_map), Exception);

    ProblemPorts misaligned_prefix;
    misaligned_prefix.cu_seqlens_comp = reinterpret_cast<char*>(misaligned_prefix.compressed_data) + 1;
    EXPECT_THROW(makeProblem(misaligned_prefix), Exception);

    ProblemPorts overlapping_map;
    overlapping_map.rank_rows = overlapping_map.prefix_data + 1;
    EXPECT_THROW(makeProblem(overlapping_map), Exception);
}

}  // namespace ftrain
