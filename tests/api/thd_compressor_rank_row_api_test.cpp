// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <flash_train/flash_train.h>

#include "thd_compressor_rank_row_staged_fixture.hpp"

namespace {

using ftrain_test::ThdCompressorRankRowStagedTest;

TEST_F(ThdCompressorRankRowStagedTest, StagedAndConvenienceCallsValidatePorts) {
    const std::int64_t prefix_dims[] = {2};
    const std::int64_t output_dims[] = {4};
    constexpr std::array<int, 2> prefix{0, 6}, compressed_prefix{0, 3};
    auto* cu_seqlens      = allocate<int>(prefix.size());
    auto* cu_seqlens_comp = allocate<int>(compressed_prefix.size());
    ASSERT_NE(cu_seqlens, nullptr);
    ASSERT_NE(cu_seqlens_comp, nullptr);
    ASSERT_EQ(hipMemcpy(cu_seqlens, prefix.data(), sizeof(prefix), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(cu_seqlens_comp, compressed_prefix.data(), sizeof(compressed_prefix), hipMemcpyHostToDevice),
              hipSuccess);
    auto* rows = allocate<int>(4);
    ASSERT_NE(rows, nullptr);
    const std::int64_t local_rows = 3, cp_size = 2, ratio = 2, halo_rows = 1, capacity = 2, zero = 0;
    const FTrainStorageView cu_seqlens_view      = makeView(cu_seqlens, prefix_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView cu_seqlens_comp_view = makeView(cu_seqlens_comp, prefix_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView rank_rows_view       = makeView(rows, output_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView local_rows_view      = hostScalar(local_rows);
    const FTrainStorageView cp_size_view         = hostScalar(cp_size);
    const FTrainStorageView ratio_view           = hostScalar(ratio);
    const FTrainStorageView compressor_halo_view = hostScalar(halo_rows);
    const FTrainStorageView capacity_view        = hostScalar(capacity);
    FTrainArgs args                              = createArgs();
    ASSERT_NE(args, nullptr);
    ASSERT_TRUE(setArgs(args, cu_seqlens_view, cu_seqlens_comp_view, rank_rows_view, local_rows_view, cp_size_view,
                        ratio_view, compressor_halo_view, capacity_view));
    FTrainPlan plan = nullptr;
    ASSERT_EQ(ftrainPlanCreate(&plan, args), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    ASSERT_NE(plan, nullptr);
    trackPlan(plan);
    ASSERT_EQ(ftrainArgsDestroy(args), FTRAIN_STATUS_SUCCESS);
    forgetArgs(args);
    std::uint64_t count = 0, workspace = 1;
    const char* selected = nullptr;
    ASSERT_EQ(ftrainPlanGetNumPrimitives(plan, &count), FTRAIN_STATUS_SUCCESS);
    ASSERT_EQ(count, 1u);
    ASSERT_EQ(ftrainPlanGetPrimitiveName(plan, 0, &selected), FTRAIN_STATUS_SUCCESS);
    EXPECT_STREQ(selected, "Int32ThdCompressorRankRow");
    ASSERT_EQ(ftrainPlanGetPrimitiveRequiredWorkspaceBytes(plan, 0, &workspace), FTRAIN_STATUS_SUCCESS);
    EXPECT_EQ(workspace, 0u);
    const std::array<int, 4> expected{0, 2, 3, -1};
    std::array<int, 4> actual{};
    ASSERT_EQ(ftrainPlanExecutePrimitive(plan, 0, nullptr, 0, stream_), FTRAIN_STATUS_SUCCESS);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    ASSERT_EQ(hipMemcpy(actual.data(), rows, sizeof(actual), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(actual, expected);
    ASSERT_EQ(hipMemsetAsync(rows, 0x7f, sizeof(actual), stream_), hipSuccess);
    ASSERT_EQ(ftrainThdCompressorRankRow(cu_seqlens_view, cu_seqlens_comp_view, rank_rows_view, local_rows_view,
                                         cp_size_view, ratio_view, compressor_halo_view, capacity_view, stream_),
              FTRAIN_STATUS_SUCCESS)
        << ftrainGetLastMessage();
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    ASSERT_EQ(hipMemcpy(actual.data(), rows, sizeof(actual), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(ftrainThdCompressorRankRow(cu_seqlens_view, cu_seqlens_comp_view, rank_rows_view, hostScalar(zero),
                                         cp_size_view, ratio_view, compressor_halo_view, capacity_view, stream_),
              FTRAIN_STATUS_INVALID_ARGUMENT);
    auto unsupported_prefix         = cu_seqlens_view;
    unsupported_prefix.numeric_type = FTRAIN_NUMERIC_TYPE_UINT64;
    EXPECT_EQ(ftrainThdCompressorRankRow(unsupported_prefix, cu_seqlens_comp_view, rank_rows_view, local_rows_view,
                                         cp_size_view, ratio_view, compressor_halo_view, capacity_view, stream_),
              FTRAIN_STATUS_UNSUPPORTED);
    const std::int64_t overflow_dims[] = {std::numeric_limits<std::int64_t>::max() / 4 + 1};
    auto oversized_prefix              = cu_seqlens_view;
    oversized_prefix.dims              = overflow_dims;
    EXPECT_EQ(ftrainThdCompressorRankRow(oversized_prefix, cu_seqlens_comp_view, rank_rows_view, local_rows_view,
                                         cp_size_view, ratio_view, compressor_halo_view, capacity_view, stream_),
              FTRAIN_STATUS_OVERFLOW);
}

TEST_F(ThdCompressorRankRowStagedTest, RebindsGeometryAndBuffersWithTheSameSelectionKey) {
    const std::int64_t first_prefix_dims[]{2}, second_prefix_dims[]{3};
    const std::int64_t first_map_dims[]{9}, second_map_dims[]{4};
    std::int64_t first_rows        = 8;
    const std::int64_t second_rows = 3, cp = 2, ratio = 2, halo = 1;
    const std::int64_t first_capacity = 5, second_capacity = 2, zero = 0;
    auto* first_output  = allocate<int>(9);
    auto* second_output = allocate<int>(4);
    constexpr std::array<int, 2> first_prefix{0, 16}, first_compressed_prefix{0, 8};
    constexpr std::array<int, 3> second_prefix{0, 0, 6}, second_compressed_prefix{0, 0, 3};
    auto* first_cu       = allocate<int>(first_prefix.size());
    auto* first_cu_comp  = allocate<int>(first_compressed_prefix.size());
    auto* second_cu      = allocate<int>(second_prefix.size());
    auto* second_cu_comp = allocate<int>(second_compressed_prefix.size());
    ASSERT_NE(first_output, nullptr);
    ASSERT_NE(second_output, nullptr);
    ASSERT_NE(first_cu, nullptr);
    ASSERT_NE(first_cu_comp, nullptr);
    ASSERT_NE(second_cu, nullptr);
    ASSERT_NE(second_cu_comp, nullptr);
    ASSERT_EQ(hipMemcpy(first_cu, first_prefix.data(), sizeof(first_prefix), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(first_cu_comp, first_compressed_prefix.data(), sizeof(first_compressed_prefix),
                        hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(second_cu, second_prefix.data(), sizeof(second_prefix), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(second_cu_comp, second_compressed_prefix.data(), sizeof(second_compressed_prefix),
                        hipMemcpyHostToDevice),
              hipSuccess);

    const FTrainStorageView first_cu_view = makeView(first_cu, first_prefix_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView first_cu_comp_view =
        makeView(first_cu_comp, first_prefix_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView first_map_view = makeView(first_output, first_map_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView second_cu_view = makeView(second_cu, second_prefix_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView second_cu_comp_view =
        makeView(second_cu_comp, second_prefix_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView second_map_view = makeView(second_output, second_map_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    FTrainArgs args                         = createArgs();
    ASSERT_NE(args, nullptr);
    ASSERT_TRUE(setArgs(args, first_cu_view, first_cu_comp_view, first_map_view, hostScalar(first_rows), hostScalar(cp),
                        hostScalar(ratio), hostScalar(halo), hostScalar(first_capacity)));
    FTrainPlan first = nullptr;
    ASSERT_EQ(ftrainPlanCreate(&first, args), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    ASSERT_NE(first, nullptr);
    trackPlan(first);
    first_rows = 4;

    ASSERT_TRUE(setArgs(args, second_cu_view, second_cu_comp_view, second_map_view, hostScalar(second_rows),
                        hostScalar(zero), hostScalar(ratio), hostScalar(halo), hostScalar(second_capacity)));
    expectPlanStatus(args, FTRAIN_STATUS_INVALID_ARGUMENT);
    ASSERT_EQ(ftrainArgsSetTensor(args, cp_size_id_, hostScalar(cp)), FTRAIN_STATUS_SUCCESS);
    FTrainPlan second = nullptr;
    ASSERT_EQ(ftrainPlanCreate(&second, args), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    ASSERT_NE(second, nullptr);
    trackPlan(second);

    // The first plan uses the power-of-two kernel, the second uses division
    // and a different prefix. The first plan also retains the original host scalar.
    ASSERT_EQ(ftrainPlanExecutePrimitive(second, 0, nullptr, 0, stream_), FTRAIN_STATUS_SUCCESS);
    ASSERT_EQ(ftrainPlanExecutePrimitive(first, 0, nullptr, 0, stream_), FTRAIN_STATUS_SUCCESS);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    std::array<int, 9> first_values{};
    std::array<int, 4> second_values{};
    ASSERT_EQ(hipMemcpy(first_values.data(), first_output, sizeof(first_values), hipMemcpyDeviceToHost), hipSuccess);
    ASSERT_EQ(hipMemcpy(second_values.data(), second_output, sizeof(second_values), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(first_values, (std::array<int, 9>{0, 1, 2, 3, 5, 6, 7, 8, -1}));
    EXPECT_EQ(second_values, (std::array<int, 4>{0, 2, 3, -1}));
}

}  // namespace
