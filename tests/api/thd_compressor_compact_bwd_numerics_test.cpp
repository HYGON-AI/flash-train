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
#include "thd_compressor_compact_bwd_staged_fixture.hpp"

namespace {

using ftrain_test::DeviceBuffer;
using ftrain_test::expectNear;
using ftrain_test::ThdCompressorCompactBwdStagedTest;

struct Shape {
    std::int64_t rows, width, ratio, start, halo;
};

class ThdCompressorCompactBwdNumericsTest : public ThdCompressorCompactBwdStagedTest,
                                            public testing::WithParamInterface<Shape> {};

TEST_P(ThdCompressorCompactBwdNumericsTest, MatchesHostScatterIntoHiddenAndHalo) {
    const auto [rows, width, ratio, start, halo] = GetParam();
    const std::int64_t compact_rows              = ((rows + halo) / ratio + 2) * ratio;
    const std::int64_t h_shape[]{rows, width}, b_shape[]{halo, width}, c_shape[]{compact_rows, width};
    const std::int64_t prefix_shape[]{2};
    const std::vector<int> prefix{0, static_cast<int>(start + rows)};
    std::vector<float> source(compact_rows * width);
    std::iota(source.begin(), source.end(), 1.0f);
    DeviceBuffer<float> compact(source.size()), hidden(rows * width), boundary(halo * width);
    DeviceBuffer<int> cu(2);
    ASSERT_NE(compact.get(), nullptr);
    ASSERT_NE(hidden.get(), nullptr);
    ASSERT_NE(boundary.get(), nullptr);
    ASSERT_NE(cu.get(), nullptr);
    compact.upload(source, stream_);
    cu.upload(prefix, stream_);
    std::vector<float> expected((rows + halo) * width, 0.0f);
    int group = 0;
    for (std::int64_t first = 0; first + ratio <= prefix.back(); first += ratio) {
        if (first < start - halo) continue;
        const auto offset = (first - start + halo) * width;
        std::copy_n(source.begin() + group * ratio * width, ratio * width, expected.begin() + offset);
        ++group;
    }

    const FTrainStorageView grad_compact_view    = makeView(compact.get(), c_shape, 2);
    const FTrainStorageView cu_seqlens_view      = makeView(cu.get(), prefix_shape, 1, FTRAIN_NUMERIC_TYPE_INT32);
    const FTrainStorageView grad_hidden_view     = makeView(hidden.get(), h_shape, 2);
    const FTrainStorageView grad_halo_view       = makeView(boundary.get(), b_shape, 2);
    const FTrainStorageView global_start_view    = hostScalar(start);
    const FTrainStorageView ratio_view           = hostScalar(ratio);
    const FTrainStorageView compressor_halo_view = hostScalar(halo);

    FTrainArgs args = createArgs();
    ASSERT_NE(args, nullptr);
    ASSERT_TRUE(setArgs(args, grad_compact_view, cu_seqlens_view, grad_hidden_view, grad_halo_view, global_start_view,
                        ratio_view, compressor_halo_view));
    FTrainPlan plan = nullptr;
    ASSERT_EQ(ftrainPlanCreate(&plan, args), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    ASSERT_NE(plan, nullptr);
    trackPlan(plan);
    ASSERT_EQ(ftrainPlanExecutePrimitive(plan, 0, nullptr, 0, stream_), FTRAIN_STATUS_SUCCESS);
    const auto actual_hidden   = hidden.download(stream_);
    const auto actual_boundary = boundary.download(stream_);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    // Every written derivative is a source row or zero, so compare exactly.
    const auto split = expected.begin() + halo * width;
    expectNear(actual_boundary, std::vector<float>(expected.begin(), split), 0.0, 0.0, "halo gradient");
    expectNear(actual_hidden, std::vector<float>(split, expected.end()), 0.0, 0.0, "hidden gradient");

    // Reset the written buffers before exercising the convenience API on the same inputs.
    ASSERT_EQ(hipMemsetAsync(hidden.get(), 0x7f, hidden.count() * sizeof(float), stream_), hipSuccess);
    ASSERT_EQ(hipMemsetAsync(boundary.get(), 0x7f, boundary.count() * sizeof(float), stream_), hipSuccess);
    ASSERT_EQ(ftrainThdCompressorCompactBwd(grad_compact_view, cu_seqlens_view, grad_hidden_view, grad_halo_view,
                                            global_start_view, ratio_view, compressor_halo_view, stream_),
              FTRAIN_STATUS_SUCCESS)
        << ftrainGetLastMessage();
    const std::vector<float> convenience_hidden   = hidden.download(stream_);
    const std::vector<float> convenience_boundary = boundary.download(stream_);
    ASSERT_EQ(hipStreamSynchronize(stream_), hipSuccess);
    EXPECT_EQ(convenience_hidden, actual_hidden);
    EXPECT_EQ(convenience_boundary, actual_boundary);
}

INSTANTIATE_TEST_SUITE_P(ShapeGrid, ThdCompressorCompactBwdNumericsTest,
                         testing::Values(Shape{3, 5, 2, 3, 1}, Shape{7, 9, 4, 9, 2}, Shape{8, 16, 1, 0, 1}));

}  // namespace
