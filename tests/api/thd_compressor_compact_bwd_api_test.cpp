// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <flash_train/flash_train.h>

#include "thd_compressor_compact_bwd_staged_fixture.hpp"

namespace {

using ftrain_test::ThdCompressorCompactBwdStagedTest;

TEST_F(ThdCompressorCompactBwdStagedTest, StagedAndConvenienceCallsValidatePorts) {
    const std::int64_t compact_dims[] = {6, 1};
    const std::int64_t hidden_dims[]  = {3, 1};
    const std::int64_t halo_dims[]    = {1, 1};
    const std::int64_t prefix_dims[]  = {2};
    constexpr std::array<float, 6> compact_data{1, 2, 3, 4, 5, 6};
    auto* compact = allocate<float>(compact_data.size());
    constexpr std::array<int, 2> prefix_data{0, 7};
    auto* prefix = allocate<int>(prefix_data.size());
    auto* hidden = allocate<float>(3);
    auto* halo   = allocate<float>(1);
    ASSERT_NE(compact, nullptr);
    ASSERT_NE(prefix, nullptr);
    ASSERT_NE(hidden, nullptr);
    ASSERT_NE(halo, nullptr);
    ASSERT_EQ(hipMemcpy(compact, compact_data.data(), sizeof(compact_data), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(prefix, prefix_data.data(), sizeof(prefix_data), hipMemcpyHostToDevice), hipSuccess);
    const std::int64_t start = 3, ratio = 2, halo_rows = 1, zero = 0;
    const FTrainStorageView grad_compact_view    = makeView(compact, compact_dims, 2);
    const FTrainStorageView cu_seqlens_view      = makeView(prefix, prefix_dims, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView grad_hidden_view     = makeView(hidden, hidden_dims, 2);
    const FTrainStorageView grad_halo_view       = makeView(halo, halo_dims, 2);
    const FTrainStorageView global_start_view    = hostScalar(start);
    const FTrainStorageView ratio_view           = hostScalar(ratio);
    const FTrainStorageView compressor_halo_view = hostScalar(halo_rows);
    FTrainArgs args                              = createArgs();
    ASSERT_NE(args, nullptr);
    ASSERT_TRUE(setArgs(args, grad_compact_view, cu_seqlens_view, grad_hidden_view, grad_halo_view, global_start_view,
                        ratio_view, compressor_halo_view));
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
    EXPECT_STREQ(selected, "Fp32ThdCompressorCompactBwd");
    ASSERT_EQ(ftrainPlanGetPrimitiveRequiredWorkspaceBytes(plan, 0, &workspace), FTRAIN_STATUS_SUCCESS);
    EXPECT_EQ(workspace, 0u);
    const std::array<float, 3> expected{2.f, 3.f, 4.f};
    std::array<float, 3> actual{};
    ASSERT_EQ(ftrainPlanExecutePrimitive(plan, 0, nullptr, 0, stream_), FTRAIN_STATUS_SUCCESS);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    ASSERT_EQ(hipMemcpy(actual.data(), hidden, sizeof(actual), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(actual, expected);
    ASSERT_EQ(hipMemsetAsync(hidden, 0x7f, sizeof(actual), stream_), hipSuccess);
    ASSERT_EQ(ftrainThdCompressorCompactBwd(grad_compact_view, cu_seqlens_view, grad_hidden_view, grad_halo_view,
                                            global_start_view, ratio_view, compressor_halo_view, stream_),
              FTRAIN_STATUS_SUCCESS)
        << ftrainGetLastMessage();
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    ASSERT_EQ(hipMemcpy(actual.data(), hidden, sizeof(actual), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(ftrainThdCompressorCompactBwd(grad_compact_view, cu_seqlens_view, grad_hidden_view, grad_halo_view,
                                            global_start_view, hostScalar(zero), compressor_halo_view, stream_),
              FTRAIN_STATUS_INVALID_ARGUMENT);
    auto* device_ratio_value = allocate<std::int64_t>(1);
    ASSERT_NE(device_ratio_value, nullptr);
    ASSERT_EQ(hipMemcpy(device_ratio_value, &ratio, sizeof(ratio), hipMemcpyHostToDevice), hipSuccess);
    const FTrainStorageView device_ratio = makeView(device_ratio_value, nullptr, 0, FTRAIN_NUMERIC_TYPE_INT64);
    EXPECT_EQ(ftrainThdCompressorCompactBwd(grad_compact_view, cu_seqlens_view, grad_hidden_view, grad_halo_view,
                                            global_start_view, device_ratio, compressor_halo_view, stream_),
              FTRAIN_STATUS_INVALID_ARGUMENT);
    auto unsupported_prefix         = cu_seqlens_view;
    unsupported_prefix.numeric_type = FTRAIN_NUMERIC_TYPE_UINT64;
    EXPECT_EQ(ftrainThdCompressorCompactBwd(grad_compact_view, unsupported_prefix, grad_hidden_view, grad_halo_view,
                                            global_start_view, ratio_view, compressor_halo_view, stream_),
              FTRAIN_STATUS_UNSUPPORTED);
    const std::int64_t overflow_dims[] = {std::numeric_limits<std::int64_t>::max() / 4 + 1};
    auto oversized_prefix              = cu_seqlens_view;
    oversized_prefix.dims              = overflow_dims;
    EXPECT_EQ(ftrainThdCompressorCompactBwd(grad_compact_view, oversized_prefix, grad_hidden_view, grad_halo_view,
                                            global_start_view, ratio_view, compressor_halo_view, stream_),
              FTRAIN_STATUS_OVERFLOW);
}

}  // namespace
