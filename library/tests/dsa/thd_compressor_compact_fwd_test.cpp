// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The THD compressor compact forward against a host gather over a grid of shapes, every Primitive of the Plan.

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

FTRAIN_TEST_PLAN_API(DSAThdCompressorCompactFwd);

struct Shape final {
    std::int64_t rows;
    std::int64_t width;
    std::int64_t ratio;
    std::int64_t start;
    std::int64_t halo;
};

class ThdCompressorCompactFwdTest : public testing::TestWithParam<Shape> {};

TEST_P(ThdCompressorCompactFwdTest, MatchesHostGatherAndPrefixes) {
    const auto params           = GetParam();
    const auto rows             = params.rows;
    const auto width            = params.width;
    const auto ratio            = params.ratio;
    const auto start            = params.start;
    const auto halo             = params.halo;
    const std::int64_t capacity = (rows + halo) / ratio + 2;
    const std::vector<std::int32_t> prefix{0, static_cast<std::int32_t>(start + rows)};

    // Hidden and halo rows share one source buffer; a row's value is its position in it.
    std::vector<float> source(static_cast<std::size_t>((rows + halo) * width));
    std::iota(source.begin(), source.end(), -19.0F);

    std::vector<float> expected_compact(static_cast<std::size_t>(capacity * ratio * width), 0.0F);
    std::vector<std::int32_t> expected_groups(static_cast<std::size_t>(capacity), -1);
    std::vector<std::int32_t> expected_positions(static_cast<std::size_t>(capacity), 0);
    int count = 0;
    for (std::int64_t first = 0; first + ratio <= prefix.back(); first += ratio) {
        if (first < start - halo) { continue; }
        const std::size_t offset = static_cast<std::size_t>((first - start + halo) * width);
        std::copy_n(source.begin() + static_cast<std::ptrdiff_t>(offset),
                    static_cast<std::size_t>(ratio * width),
                    expected_compact.begin() + static_cast<std::ptrdiff_t>(count * ratio * width));
        expected_groups[static_cast<std::size_t>(count)]    = static_cast<std::int32_t>(first / ratio);
        expected_positions[static_cast<std::size_t>(count)] = static_cast<std::int32_t>(first);
        ++count;
    }

    DeviceTensor hidden_device({static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(width)},
                               FTRAIN_DATA_TYPE_FP32);
    DeviceTensor halo_device({static_cast<std::uint32_t>(halo), static_cast<std::uint32_t>(width)},
                             FTRAIN_DATA_TYPE_FP32);
    DeviceTensor cu_device({static_cast<std::uint32_t>(prefix.size())}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor compact_device({static_cast<std::uint32_t>(capacity * ratio), static_cast<std::uint32_t>(width)},
                                FTRAIN_DATA_TYPE_FP32);
    DeviceTensor group_ids_device({static_cast<std::uint32_t>(capacity)}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor positions_device({static_cast<std::uint32_t>(capacity)}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor local_cu_device({static_cast<std::uint32_t>(prefix.size())}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor local_cu_comp_device({static_cast<std::uint32_t>(prefix.size())}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor global_cu_comp_device({static_cast<std::uint32_t>(prefix.size())}, FTRAIN_DATA_TYPE_INT32);
    hidden_device.setHost(std::vector<float>(source.begin() + static_cast<std::ptrdiff_t>(halo * width), source.end()));
    halo_device.setHost(std::vector<float>(source.begin(), source.begin() + static_cast<std::ptrdiff_t>(halo * width)));
    cu_device.setHost(prefix);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&hidden_device, &halo_device, &cu_device};
    c.outputs = {&compact_device,
                 &group_ids_device,
                 &positions_device,
                 &local_cu_device,
                 &local_cu_comp_device,
                 &global_cu_comp_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.hidden          = hidden_device.view();
        args.halo            = halo_device.view();
        args.cu_seqlens      = cu_device.view();
        args.compact         = compact_device.view();
        args.group_ids       = group_ids_device.view();
        args.positions       = positions_device.view();
        args.local_cu        = local_cu_device.view();
        args.local_cu_comp   = local_cu_comp_device.view();
        args.global_cu_comp  = global_cu_comp_device.view();
        args.global_start    = start;
        args.ratio           = ratio;
        args.compressor_halo = halo;
        return args;
    };
    // Row gathers and zero fills copy values exactly, and the prefixes are integer arithmetic.
    c.expected.push_back(
        {&compact_device, encode(expected_compact, FTRAIN_DATA_TYPE_FP32), "compact rows", Tolerance{}, {}});
    c.expected.push_back({&group_ids_device, toBytes(expected_groups), "group_ids", Tolerance{}, {}});
    c.expected.push_back({&positions_device, toBytes(expected_positions), "positions", Tolerance{}, {}});
    c.expected.push_back({&local_cu_device,
                          toBytes(std::vector<std::int32_t>{0, static_cast<std::int32_t>(count * ratio)}),
                          "local_cu",
                          Tolerance{},
                          {}});
    c.expected.push_back({&local_cu_comp_device,
                          toBytes(std::vector<std::int32_t>{0, static_cast<std::int32_t>(count)}),
                          "local_cu_comp",
                          Tolerance{},
                          {}});
    c.expected.push_back({&global_cu_comp_device,
                          toBytes(std::vector<std::int32_t>{
                              0, static_cast<std::int32_t>(prefix.back() / static_cast<std::int32_t>(ratio))}),
                          "global_cu_comp",
                          Tolerance{},
                          {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(ShapeGrid, ThdCompressorCompactFwdTest,
                         testing::Values(Shape{3, 5, 2, 3, 1}, Shape{7, 9, 4, 9, 2}, Shape{8, 16, 1, 0, 1}));

}  // namespace
