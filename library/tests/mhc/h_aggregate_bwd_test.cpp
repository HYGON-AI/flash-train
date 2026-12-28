// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The H-aggregate backward against a host reference over a grid of shapes, every Primitive of the Plan.

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/mhc.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(MHCHAggregateBwd);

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

void hostHAggregateBwd(const ShapeParam& shape, const std::vector<float>& grad_aggregated, const std::vector<float>& x,
                       const std::vector<float>& h_pre, std::vector<float>& grad_x, std::vector<float>& grad_h_pre) {
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        for (std::int64_t i = 0; i < shape.streams; ++i) {
            float sum = 0.0F;
            for (std::int64_t d = 0; d < shape.width; ++d) {
                grad_x[(row * shape.streams + i) * shape.width + d] =
                    grad_aggregated[row * shape.width + d] * h_pre[row * shape.streams + i];
                sum += grad_aggregated[row * shape.width + d] * x[(row * shape.streams + i) * shape.width + d];
            }
            grad_h_pre[row * shape.streams + i] = sum;
        }
    }
}

class HAggregateBwdTest : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType>> {};

TEST_P(HAggregateBwdTest, MatchesHostReference) {
    const auto params      = GetParam();
    const auto shape       = std::get<0>(params);
    const auto dtype       = std::get<1>(params);
    const Tolerance budget = dtype == FTRAIN_DATA_TYPE_FP32 ? kFp32 : dtype == FTRAIN_DATA_TYPE_FP16 ? kFp16 : kBf16;
    // Deterministic bounded inputs, the device call's and the host reference's alike.
    std::vector<float> grad_aggregated(static_cast<std::size_t>(shape.tokens * shape.width));
    for (std::size_t i = 0; i < grad_aggregated.size(); ++i) { grad_aggregated[i] = elementValue(i + 7919); }
    std::vector<float> x(static_cast<std::size_t>(shape.tokens * shape.streams * shape.width));
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = elementValue(i + 15838); }
    std::vector<float> h_pre(static_cast<std::size_t>(shape.tokens * shape.streams));
    for (std::size_t i = 0; i < h_pre.size(); ++i) { h_pre[i] = elementValue(i + 23757); }
    roundToStorage(grad_aggregated, dtype);
    roundToStorage(x, dtype);
    std::vector<float> expected_grad_x(static_cast<std::size_t>(shape.tokens * shape.streams * shape.width));
    std::vector<float> expected_grad_h_pre(static_cast<std::size_t>(shape.tokens * shape.streams));
    hostHAggregateBwd(shape, grad_aggregated, x, h_pre, expected_grad_x, expected_grad_h_pre);
    roundToStorage(expected_grad_x, dtype);

    DeviceTensor grad_aggregated_device(
        {static_cast<std::uint32_t>(shape.tokens), 1, static_cast<std::uint32_t>(shape.width)}, dtype);
    DeviceTensor x_device({static_cast<std::uint32_t>(shape.tokens),
                           1,
                           static_cast<std::uint32_t>(shape.streams),
                           static_cast<std::uint32_t>(shape.width)},
                          dtype);
    DeviceTensor h_pre_device({static_cast<std::uint32_t>(shape.tokens), 1, static_cast<std::uint32_t>(shape.streams)},
                              FTRAIN_DATA_TYPE_FP32);
    DeviceTensor grad_x_device({static_cast<std::uint32_t>(shape.tokens),
                                1,
                                static_cast<std::uint32_t>(shape.streams),
                                static_cast<std::uint32_t>(shape.width)},
                               dtype);
    DeviceTensor grad_h_pre_device(
        {static_cast<std::uint32_t>(shape.tokens), 1, static_cast<std::uint32_t>(shape.streams)},
        FTRAIN_DATA_TYPE_FP32);
    grad_aggregated_device.setHost(grad_aggregated);
    x_device.setHost(x);
    h_pre_device.setHost(h_pre);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&grad_aggregated_device, &x_device, &h_pre_device};
    c.outputs = {&grad_x_device, &grad_h_pre_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.grad_aggregated = grad_aggregated_device.view();
        args.x               = x_device.view();
        args.h_pre           = h_pre_device.view();
        args.grad_x          = grad_x_device.view();
        args.grad_h_pre      = grad_h_pre_device.view();
        return args;
    };
    c.expected.push_back({&grad_x_device, encode(expected_grad_x, dtype), "grad_x", budget, {}});
    c.expected.push_back(
        {&grad_h_pre_device, encode(expected_grad_h_pre, FTRAIN_DATA_TYPE_FP32), "grad_h_pre", budget, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, HAggregateBwdTest,
    testing::Combine(testing::Values(ShapeParam{8, 2, 32}, ShapeParam{33, 4, 64}, ShapeParam{128, 4, 128}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16)),
    [](const testing::TestParamInfo<HAggregateBwdTest::ParamType>& info) {
        const auto& params = info.param;
        const auto& shape  = std::get<0>(params);
        const auto& dtype  = std::get<1>(params);
        return std::to_string(shape.tokens) + "x" + std::to_string(shape.streams) + "x" + std::to_string(shape.width) +
               "_type" + std::to_string(dtype);
    });

}  // namespace
