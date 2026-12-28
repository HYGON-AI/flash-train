// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The THD compressor compact backward against a host scatter over a grid of shapes, every Primitive of the Plan.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/dsa.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(DSAThdCompressorCompactBwd);

struct Shape final {
    std::int64_t rows;
    std::int64_t width;
    std::int64_t ratio;
    std::int64_t start;
    std::int64_t halo;
};

class ThdCompressorCompactBwdTest : public testing::TestWithParam<Shape> {};

TEST_P(ThdCompressorCompactBwdTest, MatchesHostScatterIntoHiddenAndHalo) {
    const auto params               = GetParam();
    const auto rows                 = params.rows;
    const auto width                = params.width;
    const auto ratio                = params.ratio;
    const auto start                = params.start;
    const auto halo                 = params.halo;
    const std::int64_t compact_rows = ((rows + halo) / ratio + 2) * ratio;
    const std::vector<std::int32_t> prefix{0, static_cast<std::int32_t>(start + rows)};

    // Every compact row holds its position in the buffer as its value.
    std::vector<float> source(static_cast<std::size_t>(compact_rows * width));
    std::iota(source.begin(), source.end(), 1.0F);

    std::vector<float> expected(static_cast<std::size_t>((rows + halo) * width), 0.0F);
    int group = 0;
    for (std::int64_t first = 0; first + ratio <= prefix.back(); first += ratio) {
        if (first < start - halo) { continue; }
        const std::size_t offset = static_cast<std::size_t>((first - start + halo) * width);
        std::copy_n(source.begin() + static_cast<std::ptrdiff_t>(group * ratio * width),
                    static_cast<std::size_t>(ratio * width),
                    expected.begin() + static_cast<std::ptrdiff_t>(offset));
        ++group;
    }
    const auto split = expected.begin() + static_cast<std::ptrdiff_t>(halo * width);
    const std::vector<float> expected_halo(expected.begin(), split);
    const std::vector<float> expected_hidden(split, expected.end());

    DeviceTensor grad_compact_device({static_cast<std::uint32_t>(compact_rows), static_cast<std::uint32_t>(width)},
                                     FTRAIN_DATA_TYPE_FP32);
    DeviceTensor cu_device({static_cast<std::uint32_t>(prefix.size())}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor grad_hidden_device({static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(width)},
                                    FTRAIN_DATA_TYPE_FP32);
    DeviceTensor grad_halo_device({static_cast<std::uint32_t>(halo), static_cast<std::uint32_t>(width)},
                                  FTRAIN_DATA_TYPE_FP32);
    grad_compact_device.setHost(source);
    cu_device.setHost(prefix);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&grad_compact_device, &cu_device};
    c.outputs = {&grad_hidden_device, &grad_halo_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.grad_compact    = grad_compact_device.view();
        args.cu_seqlens      = cu_device.view();
        args.grad_hidden     = grad_hidden_device.view();
        args.grad_halo       = grad_halo_device.view();
        args.global_start    = start;
        args.ratio           = ratio;
        args.compressor_halo = halo;
        return args;
    };
    // Every written derivative is a source row or zero, so the copies match exactly.
    c.expected.push_back(
        {&grad_hidden_device, encode(expected_hidden, FTRAIN_DATA_TYPE_FP32), "grad_hidden", Tolerance{}, {}});
    c.expected.push_back(
        {&grad_halo_device, encode(expected_halo, FTRAIN_DATA_TYPE_FP32), "grad_halo", Tolerance{}, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(ShapeGrid, ThdCompressorCompactBwdTest,
                         testing::Values(Shape{3, 5, 2, 3, 1}, Shape{7, 9, 4, 9, 2}, Shape{8, 16, 1, 0, 1}));

}  // namespace
