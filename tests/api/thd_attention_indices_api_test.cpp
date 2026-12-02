// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <flash_train/flash_train.h>

#include "thd_attention_indices_staged_fixture.hpp"

namespace {

using ftrain_test::ThdAttentionIndicesStagedTest;

TEST_F(ThdAttentionIndicesStagedTest, StagedAndConvenienceCallsValidatePorts) {
    const std::int64_t prefix_dims[] = {2};
    const std::int64_t index_dims[]  = {3, 2};
    const std::int64_t length_dims[] = {3};
    const std::int64_t empty         = 0;
    constexpr std::array<std::int64_t, 2> prefix{0, 3};
    auto* cu_seqlens = allocate<std::int64_t>(prefix.size());
    ASSERT_NE(cu_seqlens, nullptr);
    ASSERT_EQ(hipMemcpy(cu_seqlens, prefix.data(), sizeof(prefix), hipMemcpyHostToDevice), hipSuccess);
    auto* indices = allocate<int>(6);
    ASSERT_NE(indices, nullptr);
    auto* lengths = allocate<int>(3);
    ASSERT_NE(lengths, nullptr);
    const FTrainStorageView absent = makeView(nullptr, &empty, 1, FTRAIN_NUMERIC_TYPE_UINT8);
    const std::int64_t zero = 0, window = 2;
    const std::uint8_t enabled = 1, disabled = 0;
    const FTrainStorageView cu_seqlens_view          = makeView(cu_seqlens, prefix_dims, 1, FTRAIN_NUMERIC_TYPE_INT64);
    const FTrainStorageView indices_view             = makeView(indices, index_dims, 2, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView topk_length_view         = makeView(lengths, length_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView global_start_view        = hostScalar(zero);
    const FTrainStorageView window_halo_view         = hostScalar(zero);
    const FTrainStorageView window_size_view         = hostScalar(window);
    const FTrainStorageView ratio_view               = hostScalar(zero);
    const FTrainStorageView compressed_width_view    = hostScalar(zero);
    const FTrainStorageView sequence_major_rows_view = hostScalar(zero);
    const FTrainStorageView compressed_rows_view     = hostScalar(zero);
    const FTrainStorageView compressed_base_view     = hostScalar(zero);
    const FTrainStorageView for_indexer_loss_view    = hostScalar(disabled);
    const FTrainStorageView compressed_is_sequence_major_view = hostScalar(enabled);
    const FTrainStorageView compressed_topk_is_physical_view  = hostScalar(disabled);
    const FTrainStorageView mask_padding_rows_view            = hostScalar(disabled);
    FTrainArgs args                                           = createArgs();
    ASSERT_NE(args, nullptr);
    ASSERT_TRUE(setArgs(args, cu_seqlens_view, absent, absent, absent, absent, indices_view, topk_length_view, absent,
                        absent, absent, global_start_view, window_halo_view, window_size_view, ratio_view,
                        compressed_width_view, sequence_major_rows_view, compressed_rows_view, compressed_base_view,
                        for_indexer_loss_view, compressed_is_sequence_major_view, compressed_topk_is_physical_view,
                        mask_padding_rows_view));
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
    EXPECT_STREQ(selected, "Int64ThdAttentionIndices");
    ASSERT_EQ(ftrainPlanGetPrimitiveRequiredWorkspaceBytes(plan, 0, &workspace), FTRAIN_STATUS_SUCCESS);
    EXPECT_EQ(workspace, 0u);
    const std::array<int, 6> expected{0, -1, 0, 1, 1, 2};
    std::array<int, 6> actual{};
    ASSERT_EQ(ftrainPlanExecutePrimitive(plan, 0, nullptr, 0, stream_), FTRAIN_STATUS_SUCCESS);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    ASSERT_EQ(hipMemcpy(actual.data(), indices, sizeof(actual), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(actual, expected);
    ASSERT_EQ(hipMemsetAsync(indices, 0x7f, sizeof(actual), stream_), hipSuccess);
    ASSERT_EQ(ftrainThdAttentionIndices(
                  cu_seqlens_view, absent, absent, absent, absent, indices_view, topk_length_view, absent, absent,
                  absent, global_start_view, window_halo_view, window_size_view, ratio_view, compressed_width_view,
                  sequence_major_rows_view, compressed_rows_view, compressed_base_view, for_indexer_loss_view,
                  compressed_is_sequence_major_view, compressed_topk_is_physical_view, mask_padding_rows_view, stream_),
              FTRAIN_STATUS_SUCCESS)
        << ftrainGetLastMessage();
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    ASSERT_EQ(hipMemcpy(actual.data(), indices, sizeof(actual), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(ftrainThdAttentionIndices(
                  cu_seqlens_view, absent, absent, absent, absent, indices_view, topk_length_view, absent, absent,
                  absent, global_start_view, window_halo_view, window_size_view, ratio_view, compressed_width_view,
                  sequence_major_rows_view, compressed_rows_view, compressed_base_view, for_indexer_loss_view,
                  compressed_is_sequence_major_view, compressed_topk_is_physical_view, hostScalar(enabled), stream_),
              FTRAIN_STATUS_INVALID_ARGUMENT);
    auto unsupported_prefix         = cu_seqlens_view;
    unsupported_prefix.numeric_type = FTRAIN_NUMERIC_TYPE_FP64;
    EXPECT_EQ(ftrainThdAttentionIndices(
                  unsupported_prefix, absent, absent, absent, absent, indices_view, topk_length_view, absent, absent,
                  absent, global_start_view, window_halo_view, window_size_view, ratio_view, compressed_width_view,
                  sequence_major_rows_view, compressed_rows_view, compressed_base_view, for_indexer_loss_view,
                  compressed_is_sequence_major_view, compressed_topk_is_physical_view, mask_padding_rows_view, stream_),
              FTRAIN_STATUS_UNSUPPORTED);
    const std::int64_t overflow_dims[] = {std::numeric_limits<std::int64_t>::max() / 8 + 1};
    auto oversized_prefix              = cu_seqlens_view;
    oversized_prefix.dims              = overflow_dims;
    EXPECT_EQ(ftrainThdAttentionIndices(
                  oversized_prefix, absent, absent, absent, absent, indices_view, topk_length_view, absent, absent,
                  absent, global_start_view, window_halo_view, window_size_view, ratio_view, compressed_width_view,
                  sequence_major_rows_view, compressed_rows_view, compressed_base_view, for_indexer_loss_view,
                  compressed_is_sequence_major_view, compressed_topk_is_physical_view, mask_padding_rows_view, stream_),
              FTRAIN_STATUS_OVERFLOW);
}

}  // namespace
