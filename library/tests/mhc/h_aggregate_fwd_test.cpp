// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The H-aggregate forward against a host reference over a grid of shapes, every Primitive of the Plan.

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/mhc.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(MHCHAggregateFwd);

// The budgets: the relative error covers FP32 reductions, the absolute one the near-zero outputs; the
// 16-bit storages add their rounding.
constexpr Tolerance kFp32{2e-4, 2e-5};
constexpr Tolerance kFp16{2e-2, 2e-3};
constexpr Tolerance kBf16{5e-2, 5e-3};

struct ShapeParam final {
    std::int64_t tokens;
    std::int64_t streams;
    std::int64_t width;
};

void hostHAggregateFwd(const ShapeParam& shape, const std::vector<float>& x, const std::vector<float>& h_pre,
                       std::vector<float>& aggregated) {
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        for (std::int64_t d = 0; d < shape.width; ++d) {
            float sum = 0.0F;
            for (std::int64_t i = 0; i < shape.streams; ++i) {
                sum += x[(row * shape.streams + i) * shape.width + d] * h_pre[row * shape.streams + i];
            }
            aggregated[row * shape.width + d] = sum;
        }
    }
}

class HAggregateFwdTest : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType>> {};

TEST_P(HAggregateFwdTest, MatchesHostReference) {
    const auto params      = GetParam();
    const auto shape       = std::get<0>(params);
    const auto dtype       = std::get<1>(params);
    const Tolerance budget = dtype == FTRAIN_DATA_TYPE_FP32 ? kFp32 : dtype == FTRAIN_DATA_TYPE_FP16 ? kFp16 : kBf16;
    // Deterministic bounded inputs, the device call's and the host reference's alike.
    std::vector<float> x(static_cast<std::size_t>(shape.tokens * shape.streams * shape.width));
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = elementValue(i + 7919); }
    std::vector<float> h_pre(static_cast<std::size_t>(shape.tokens * shape.streams));
    for (std::size_t i = 0; i < h_pre.size(); ++i) { h_pre[i] = elementValue(i + 15838); }
    roundToStorage(x, dtype);
    std::vector<float> expected(static_cast<std::size_t>(shape.tokens * shape.width));
    hostHAggregateFwd(shape, x, h_pre, expected);
    roundToStorage(expected, dtype);

    DeviceTensor x_device({static_cast<std::uint32_t>(shape.tokens),
                           1,
                           static_cast<std::uint32_t>(shape.streams),
                           static_cast<std::uint32_t>(shape.width)},
                          dtype);
    DeviceTensor h_pre_device({static_cast<std::uint32_t>(shape.tokens), 1, static_cast<std::uint32_t>(shape.streams)},
                              FTRAIN_DATA_TYPE_FP32);
    DeviceTensor aggregated_device(
        {static_cast<std::uint32_t>(shape.tokens), 1, static_cast<std::uint32_t>(shape.width)}, dtype);
    x_device.setHost(x);
    h_pre_device.setHost(h_pre);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&x_device, &h_pre_device};
    c.outputs = {&aggregated_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.x          = x_device.view();
        args.h_pre      = h_pre_device.view();
        args.aggregated = aggregated_device.view();
        return args;
    };
    c.expected.push_back({&aggregated_device, encode(expected, dtype), "aggregated", budget, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, HAggregateFwdTest,
    testing::Combine(testing::Values(ShapeParam{8, 2, 32}, ShapeParam{33, 4, 64}, ShapeParam{128, 4, 128}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16)),
    [](const testing::TestParamInfo<HAggregateFwdTest::ParamType>& info) {
        const auto& params = info.param;
        const auto& shape  = std::get<0>(params);
        const auto& dtype  = std::get<1>(params);
        return std::to_string(shape.tokens) + "x" + std::to_string(shape.streams) + "x" + std::to_string(shape.width) +
               "_type" + std::to_string(dtype);
    });

}  // namespace
