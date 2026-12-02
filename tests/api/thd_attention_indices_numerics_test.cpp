// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <flash_train/flash_train.h>

#include "../support/numerics.hpp"
#include "thd_attention_indices_staged_fixture.hpp"

namespace {

using ftrain_test::DeviceBuffer;
using ftrain_test::ThdAttentionIndicesStagedTest;

struct Shape {
    std::int64_t start, rows, halo, window, width;
    bool int64_prefix;
};

class ThdAttentionIndicesNumericsTest : public ThdAttentionIndicesStagedTest,
                                        public testing::WithParamInterface<Shape> {};

TEST_P(ThdAttentionIndicesNumericsTest, MatchesHostCausalWindows) {
    const auto [start, rows, halo, window, width, int64_prefix] = GetParam();
    const std::vector<int> prefix{0, 2, 9, 15};
    const std::vector<std::int64_t> prefix64(prefix.begin(), prefix.end());
    const std::int64_t prefix_shape[]{4}, output_shape[]{rows, width}, row_shape[]{rows};
    const std::int64_t zero    = 0;
    const std::uint8_t enabled = 1, disabled = 0;
    const FTrainStorageView absent = makeView(nullptr, &zero, 1, FTRAIN_NUMERIC_TYPE_UINT8);
    DeviceBuffer<int> cu(prefix.size()), indices(rows * width), lengths(rows);
    DeviceBuffer<std::int64_t> cu64(prefix.size());
    ASSERT_NE(cu.get(), nullptr);
    ASSERT_NE(cu64.get(), nullptr);
    ASSERT_NE(indices.get(), nullptr);
    ASSERT_NE(lengths.get(), nullptr);
    cu.upload(prefix, stream_);
    cu64.upload(prefix64, stream_);
    const FTrainStorageView prefix_view = int64_prefix
                                              ? makeView(cu64.get(), prefix_shape, 1, FTRAIN_NUMERIC_TYPE_INT64)
                                              : makeView(cu.get(), prefix_shape, 1, FTRAIN_NUMERIC_TYPE_INT32);
    std::vector<int> expected_indices(rows * width, -1), expected_lengths(rows, 0);
    for (std::int64_t row = 0; row < rows; ++row) {
        const auto query = start + row;
        if (query >= prefix.back()) {
            // Rows past the final sequence keep one dummy index when padding masking is disabled.
            expected_indices[row * width] = 0;
            expected_lengths[row]         = 1;
            continue;
        }
        const auto seq        = std::upper_bound(prefix.begin(), prefix.end(), query) - prefix.begin() - 1;
        const auto first      = std::max({static_cast<std::int64_t>(prefix[seq]), start - halo, query - window + 1});
        expected_lengths[row] = query - first + 1;
        std::iota(expected_indices.begin() + row * width,
                  expected_indices.begin() + row * width + expected_lengths[row], first - (start - halo));
    }

    const FTrainStorageView indices_view        = makeView(indices.get(), output_shape, 2, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView topk_length_view    = makeView(lengths.get(), row_shape, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView global_start_view   = hostScalar(start);
    const FTrainStorageView window_halo_view    = hostScalar(halo);
    const FTrainStorageView window_view         = hostScalar(window);
    const FTrainStorageView zero_view           = hostScalar(zero);
    const FTrainStorageView disabled_view       = hostScalar(disabled);
    const FTrainStorageView sequence_major_view = hostScalar(enabled);

    FTrainArgs args = createArgs();
    ASSERT_NE(args, nullptr);
    ASSERT_TRUE(setArgs(args, prefix_view, absent, absent, absent, absent, indices_view, topk_length_view, absent,
                        absent, absent, global_start_view, window_halo_view, window_view, zero_view, zero_view,
                        zero_view, zero_view, zero_view, disabled_view, sequence_major_view, disabled_view,
                        disabled_view));
    FTrainPlan plan = nullptr;
    ASSERT_EQ(ftrainPlanCreate(&plan, args), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    ASSERT_NE(plan, nullptr);
    trackPlan(plan);
    ASSERT_EQ(ftrainPlanExecutePrimitive(plan, 0, nullptr, 0, stream_), FTRAIN_STATUS_SUCCESS);
    const auto actual_indices = indices.download(stream_);
    const auto actual_lengths = lengths.download(stream_);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    // Causal index lists, counts and sentinel values use exact integer comparisons.
    EXPECT_EQ(actual_indices, expected_indices);
    EXPECT_EQ(actual_lengths, expected_lengths);

    // Reset the written buffers before exercising the convenience API on the same inputs.
    ASSERT_EQ(hipMemsetAsync(indices.get(), 0x7f, indices.count() * sizeof(int), stream_), hipSuccess);
    ASSERT_EQ(hipMemsetAsync(lengths.get(), 0x7f, lengths.count() * sizeof(int), stream_), hipSuccess);
    ASSERT_EQ(ftrainThdAttentionIndices(prefix_view, absent, absent, absent, absent, indices_view, topk_length_view,
                                        absent, absent, absent, global_start_view, window_halo_view, window_view,
                                        zero_view, zero_view, zero_view, zero_view, zero_view, disabled_view,
                                        sequence_major_view, disabled_view, disabled_view, stream_),
              FTRAIN_STATUS_SUCCESS)
        << ftrainGetLastMessage();
    const std::vector<int> convenience_indices = indices.download(stream_);
    const std::vector<int> convenience_lengths = lengths.download(stream_);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    EXPECT_EQ(convenience_indices, expected_indices);
    EXPECT_EQ(convenience_lengths, expected_lengths);
}

INSTANTIATE_TEST_SUITE_P(ShapeGrid, ThdAttentionIndicesNumericsTest,
                         testing::Values(Shape{0, 3, 0, 2, 3, false}, Shape{5, 7, 2, 3, 5, true},
                                         Shape{12, 5, 3, 4, 7, false}));

}  // namespace
