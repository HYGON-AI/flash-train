// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The H-post BDA backward against a host reference over a grid of shapes, every Primitive of the Plan.

#include <algorithm>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/mhc.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(MHCHPostBdaBwd);

// The budgets: the relative error covers FP32 reductions, the absolute one the near-zero gradients.
constexpr Tolerance kFp32{2e-4, 2e-5};
constexpr Tolerance kFp16{2e-2, 2e-3};
constexpr Tolerance kBf16{5e-2, 5e-3};

struct ShapeParam final {
    std::int64_t tokens;
    std::int64_t streams;
    std::int64_t width;
};

void hostHPostBdaBwd(const ShapeParam& shape, const std::vector<float>& grad_output, const std::vector<float>& residual,
                     const std::vector<float>& x, const std::vector<float>& bias, const std::vector<float>& h_res,
                     const std::vector<float>& h_post, std::vector<float>& grad_residual, std::vector<float>& grad_x,
                     std::vector<float>& grad_h_res, std::vector<float>& grad_h_post, std::vector<float>& grad_bias) {
    std::fill(grad_x.begin(), grad_x.end(), 0.0F);
    std::fill(grad_bias.begin(), grad_bias.end(), 0.0F);
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        for (std::int64_t i = 0; i < shape.streams; ++i) {
            for (std::int64_t d = 0; d < shape.width; ++d) {
                float sum = 0.0F;
                for (std::int64_t j = 0; j < shape.streams; ++j) {
                    sum += h_res[(row * shape.streams + i) * shape.streams + j] *
                           grad_output[(row * shape.streams + j) * shape.width + d];
                }
                grad_residual[(row * shape.streams + i) * shape.width + d] = sum;
            }
        }
        for (std::int64_t i = 0; i < shape.streams; ++i) {
            for (std::int64_t j = 0; j < shape.streams; ++j) {
                float sum = 0.0F;
                for (std::int64_t d = 0; d < shape.width; ++d) {
                    sum += residual[(row * shape.streams + i) * shape.width + d] *
                           grad_output[(row * shape.streams + j) * shape.width + d];
                }
                grad_h_res[(row * shape.streams + i) * shape.streams + j] = sum;
            }
        }
        for (std::int64_t j = 0; j < shape.streams; ++j) {
            float sum = 0.0F;
            for (std::int64_t d = 0; d < shape.width; ++d) {
                const float g                  = grad_output[(row * shape.streams + j) * shape.width + d];
                sum                           += g * (x[row * shape.width + d] + bias[d]);
                grad_x[row * shape.width + d] += g * h_post[row * shape.streams + j];
                grad_bias[d]                  += g * h_post[row * shape.streams + j];
            }
            grad_h_post[row * shape.streams + j] = sum;
        }
    }
}

class HPostBdaBwdTest : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType, bool>> {};

TEST_P(HPostBdaBwdTest, MatchesHostReference) {
    const auto params                  = GetParam();
    const auto shape                   = std::get<0>(params);
    const auto dtype                   = std::get<1>(params);
    const auto fp32mapping             = std::get<2>(params);
    const FTrainDataType mapping_dtype = fp32mapping ? FTRAIN_DATA_TYPE_FP32 : dtype;
    const Tolerance budget = dtype == FTRAIN_DATA_TYPE_FP32 ? kFp32 : dtype == FTRAIN_DATA_TYPE_FP16 ? kFp16 : kBf16;
    // Deterministic bounded inputs, the device call's and the host reference's alike.
    std::vector<float> grad_output(static_cast<std::size_t>(shape.tokens * shape.streams * shape.width));
    for (std::size_t i = 0; i < grad_output.size(); ++i) { grad_output[i] = elementValue(i + 7919); }
    std::vector<float> residual(static_cast<std::size_t>(shape.tokens * shape.streams * shape.width));
    for (std::size_t i = 0; i < residual.size(); ++i) { residual[i] = elementValue(i + 15838); }
    std::vector<float> x(static_cast<std::size_t>(shape.tokens * shape.width));
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = elementValue(i + 23757); }
    std::vector<float> bias(static_cast<std::size_t>(shape.width));
    for (std::size_t i = 0; i < bias.size(); ++i) { bias[i] = elementValue(i + 31676); }
    std::vector<float> h_res(static_cast<std::size_t>(shape.tokens * shape.streams * shape.streams));
    for (std::size_t i = 0; i < h_res.size(); ++i) { h_res[i] = elementValue(i + 39595); }
    std::vector<float> h_post(static_cast<std::size_t>(shape.tokens * shape.streams));
    for (std::size_t i = 0; i < h_post.size(); ++i) { h_post[i] = elementValue(i + 47514); }
    roundToStorage(grad_output, dtype);
    roundToStorage(residual, dtype);
    roundToStorage(x, dtype);
    roundToStorage(h_res, mapping_dtype);
    roundToStorage(h_post, mapping_dtype);
    std::vector<float> expected_grad_residual(static_cast<std::size_t>(shape.tokens * shape.streams * shape.width));
    std::vector<float> expected_grad_x(static_cast<std::size_t>(shape.tokens * shape.width));
    std::vector<float> expected_grad_h_res(static_cast<std::size_t>(shape.tokens * shape.streams * shape.streams));
    std::vector<float> expected_grad_h_post(static_cast<std::size_t>(shape.tokens * shape.streams));
    std::vector<float> expected_grad_bias(static_cast<std::size_t>(shape.width));
    hostHPostBdaBwd(shape,
                    grad_output,
                    residual,
                    x,
                    bias,
                    h_res,
                    h_post,
                    expected_grad_residual,
                    expected_grad_x,
                    expected_grad_h_res,
                    expected_grad_h_post,
                    expected_grad_bias);
    roundToStorage(expected_grad_residual, dtype);
    roundToStorage(expected_grad_x, dtype);
    roundToStorage(expected_grad_h_res, mapping_dtype);
    roundToStorage(expected_grad_h_post, mapping_dtype);

    DeviceTensor grad_output_device({static_cast<std::uint32_t>(shape.tokens),
                                     1,
                                     static_cast<std::uint32_t>(shape.streams),
                                     static_cast<std::uint32_t>(shape.width)},
                                    dtype);
    DeviceTensor residual_device({static_cast<std::uint32_t>(shape.tokens),
                                  1,
                                  static_cast<std::uint32_t>(shape.streams),
                                  static_cast<std::uint32_t>(shape.width)},
                                 dtype);
    DeviceTensor x_device({static_cast<std::uint32_t>(shape.tokens), 1, static_cast<std::uint32_t>(shape.width)},
                          dtype);
    DeviceTensor bias_device({static_cast<std::uint32_t>(shape.width)}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor h_res_device({static_cast<std::uint32_t>(shape.tokens),
                               1,
                               static_cast<std::uint32_t>(shape.streams),
                               static_cast<std::uint32_t>(shape.streams)},
                              mapping_dtype);
    DeviceTensor h_post_device({static_cast<std::uint32_t>(shape.tokens), 1, static_cast<std::uint32_t>(shape.streams)},
                               mapping_dtype);
    DeviceTensor grad_residual_device({static_cast<std::uint32_t>(shape.tokens),
                                       1,
                                       static_cast<std::uint32_t>(shape.streams),
                                       static_cast<std::uint32_t>(shape.width)},
                                      dtype);
    DeviceTensor grad_x_device({static_cast<std::uint32_t>(shape.tokens), 1, static_cast<std::uint32_t>(shape.width)},
                               dtype);
    DeviceTensor grad_h_res_device({static_cast<std::uint32_t>(shape.tokens),
                                    1,
                                    static_cast<std::uint32_t>(shape.streams),
                                    static_cast<std::uint32_t>(shape.streams)},
                                   mapping_dtype);
    DeviceTensor grad_h_post_device(
        {static_cast<std::uint32_t>(shape.tokens), 1, static_cast<std::uint32_t>(shape.streams)}, mapping_dtype);
    DeviceTensor grad_bias_device({static_cast<std::uint32_t>(shape.width)}, FTRAIN_DATA_TYPE_FP32);
    grad_output_device.setHost(grad_output);
    residual_device.setHost(residual);
    x_device.setHost(x);
    bias_device.setHost(bias);
    h_res_device.setHost(h_res);
    h_post_device.setHost(h_post);
    // The Args carries these by pointer, which PlanCreate reads once.
    const FTrainTensor bias_view      = bias_device.view();
    const FTrainTensor grad_bias_view = grad_bias_device.view();

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&grad_output_device, &residual_device, &x_device, &bias_device, &h_res_device, &h_post_device};
    c.outputs = {&grad_residual_device, &grad_x_device, &grad_h_res_device, &grad_h_post_device, &grad_bias_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.grad_output   = grad_output_device.view();
        args.residual      = residual_device.view();
        args.x             = x_device.view();
        args.bias          = &bias_view;
        args.h_res         = h_res_device.view();
        args.h_post        = h_post_device.view();
        args.grad_residual = grad_residual_device.view();
        args.grad_x        = grad_x_device.view();
        args.grad_h_res    = grad_h_res_device.view();
        args.grad_h_post   = grad_h_post_device.view();
        args.grad_bias     = &grad_bias_view;
        return args;
    };
    c.expected.push_back({&grad_residual_device, encode(expected_grad_residual, dtype), "grad_residual", budget, {}});
    c.expected.push_back({&grad_x_device, encode(expected_grad_x, dtype), "grad_x", budget, {}});
    c.expected.push_back({&grad_h_res_device, encode(expected_grad_h_res, mapping_dtype), "grad_h_res", budget, {}});
    c.expected.push_back({&grad_h_post_device, encode(expected_grad_h_post, mapping_dtype), "grad_h_post", budget, {}});
    c.expected.push_back(
        {&grad_bias_device, encode(expected_grad_bias, FTRAIN_DATA_TYPE_FP32), "grad_bias", budget, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, HPostBdaBwdTest,
    testing::Combine(testing::Values(ShapeParam{3, 3, 17}, ShapeParam{8, 2, 32}, ShapeParam{33, 4, 64},
                                     ShapeParam{128, 4, 128}, ShapeParam{7, 4, 512}, ShapeParam{3, 8, 512}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16),
                     testing::Bool()),
    [](const testing::TestParamInfo<HPostBdaBwdTest::ParamType>& info) {
        const auto& params      = info.param;
        const auto& shape       = std::get<0>(params);
        const auto& dtype       = std::get<1>(params);
        const auto& fp32mapping = std::get<2>(params);
        return std::to_string(shape.tokens) + "x" + std::to_string(shape.streams) + "x" + std::to_string(shape.width) +
               "_type" + std::to_string(dtype) + "_fp32mapping" + std::to_string(fp32mapping);
    });

}  // namespace
