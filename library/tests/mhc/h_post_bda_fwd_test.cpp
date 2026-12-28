// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The H-post BDA forward against a host reference over a grid of shapes, every Primitive of the Plan.

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/mhc.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(MHCHPostBdaFwd);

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

void hostHPostBdaFwd(const ShapeParam& shape, const std::vector<float>& h_res, const std::vector<float>& residual,
                     const std::vector<float>& h_post, const std::vector<float>& x, const std::vector<float>& bias,
                     std::vector<float>& output) {
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        for (std::int64_t j = 0; j < shape.streams; ++j) {
            for (std::int64_t d = 0; d < shape.width; ++d) {
                float sum = h_post[row * shape.streams + j] * (x[row * shape.width + d] + bias[d]);
                for (std::int64_t i = 0; i < shape.streams; ++i) {
                    sum += h_res[(row * shape.streams + i) * shape.streams + j] *
                           residual[(row * shape.streams + i) * shape.width + d];
                }
                output[(row * shape.streams + j) * shape.width + d] = sum;
            }
        }
    }
}

class HPostBdaFwdTest : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType, bool>> {};

TEST_P(HPostBdaFwdTest, MatchesHostReference) {
    const auto params                  = GetParam();
    const auto shape                   = std::get<0>(params);
    const auto dtype                   = std::get<1>(params);
    const auto fp32mapping             = std::get<2>(params);
    const FTrainDataType mapping_dtype = fp32mapping ? FTRAIN_DATA_TYPE_FP32 : dtype;
    const Tolerance budget = dtype == FTRAIN_DATA_TYPE_FP32 ? kFp32 : dtype == FTRAIN_DATA_TYPE_FP16 ? kFp16 : kBf16;
    // Deterministic bounded inputs, the device call's and the host reference's alike.
    std::vector<float> h_res(static_cast<std::size_t>(shape.tokens * shape.streams * shape.streams));
    for (std::size_t i = 0; i < h_res.size(); ++i) { h_res[i] = elementValue(i + 7919); }
    std::vector<float> residual(static_cast<std::size_t>(shape.tokens * shape.streams * shape.width));
    for (std::size_t i = 0; i < residual.size(); ++i) { residual[i] = elementValue(i + 15838); }
    std::vector<float> h_post(static_cast<std::size_t>(shape.tokens * shape.streams));
    for (std::size_t i = 0; i < h_post.size(); ++i) { h_post[i] = elementValue(i + 23757); }
    std::vector<float> x(static_cast<std::size_t>(shape.tokens * shape.width));
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = elementValue(i + 31676); }
    std::vector<float> bias(static_cast<std::size_t>(shape.width));
    for (std::size_t i = 0; i < bias.size(); ++i) { bias[i] = elementValue(i + 39595); }
    roundToStorage(residual, dtype);
    roundToStorage(x, dtype);
    roundToStorage(h_res, mapping_dtype);
    roundToStorage(h_post, mapping_dtype);
    std::vector<float> expected_output(static_cast<std::size_t>(shape.tokens * shape.streams * shape.width));
    hostHPostBdaFwd(shape, h_res, residual, h_post, x, bias, expected_output);
    roundToStorage(expected_output, dtype);

    DeviceTensor h_res_device({static_cast<std::uint32_t>(shape.tokens),
                               1,
                               static_cast<std::uint32_t>(shape.streams),
                               static_cast<std::uint32_t>(shape.streams)},
                              mapping_dtype);
    DeviceTensor residual_device({static_cast<std::uint32_t>(shape.tokens),
                                  1,
                                  static_cast<std::uint32_t>(shape.streams),
                                  static_cast<std::uint32_t>(shape.width)},
                                 dtype);
    DeviceTensor h_post_device({static_cast<std::uint32_t>(shape.tokens), 1, static_cast<std::uint32_t>(shape.streams)},
                               mapping_dtype);
    DeviceTensor x_device({static_cast<std::uint32_t>(shape.tokens), 1, static_cast<std::uint32_t>(shape.width)},
                          dtype);
    DeviceTensor bias_device({static_cast<std::uint32_t>(shape.width)}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor output_device({static_cast<std::uint32_t>(shape.tokens),
                                1,
                                static_cast<std::uint32_t>(shape.streams),
                                static_cast<std::uint32_t>(shape.width)},
                               dtype);
    h_res_device.setHost(h_res);
    residual_device.setHost(residual);
    h_post_device.setHost(h_post);
    x_device.setHost(x);
    bias_device.setHost(bias);
    // The Args carries the bias by pointer, which PlanCreate reads once.
    const FTrainTensor bias_view = bias_device.view();

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&h_res_device, &residual_device, &h_post_device, &x_device, &bias_device};
    c.outputs = {&output_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.h_res    = h_res_device.view();
        args.residual = residual_device.view();
        args.h_post   = h_post_device.view();
        args.x        = x_device.view();
        args.bias     = &bias_view;
        args.output   = output_device.view();
        return args;
    };
    c.expected.push_back({&output_device, encode(expected_output, dtype), "output", budget, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(ShapeGrid, HPostBdaFwdTest,
                         testing::Combine(testing::Values(ShapeParam{3, 3, 17}, ShapeParam{8, 2, 32},
                                                          ShapeParam{33, 4, 64}, ShapeParam{128, 4, 128}),
                                          testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16,
                                                          FTRAIN_DATA_TYPE_BF16),
                                          testing::Bool()),
                         [](const testing::TestParamInfo<HPostBdaFwdTest::ParamType>& info) {
                             const auto& params      = info.param;
                             const auto& shape       = std::get<0>(params);
                             const auto& dtype       = std::get<1>(params);
                             const auto& fp32mapping = std::get<2>(params);
                             return std::to_string(shape.tokens) + "x" + std::to_string(shape.streams) + "x" +
                                    std::to_string(shape.width) + "_type" + std::to_string(dtype) + "_fp32mapping" +
                                    std::to_string(fp32mapping);
                         });

}  // namespace
