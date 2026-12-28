// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The Sinkhorn forward against a host reference over a grid of shapes, every Primitive of the Plan.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/mhc.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(MHCSinkhornFwd);

// The budgets: the relative error covers FP32 reductions, the absolute one the near-zero outputs; the
// 16-bit storages add their rounding.
constexpr Tolerance kFp32{2e-4, 2e-5};
constexpr Tolerance kFp16{2e-2, 2e-3};
constexpr Tolerance kBf16{5e-2, 5e-3};

struct ShapeParam final {
    std::int64_t batch;
    std::int64_t matrix_size;
    std::int64_t iterations;
    float eps = 1e-6F;
};

void hostSinkhornFwd(const ShapeParam& shape, const std::vector<float>& logits, std::vector<float>& output,
                     std::vector<float>& m_init, float eps) {
    for (std::int64_t batch = 0; batch < shape.batch; ++batch) {
        const std::int64_t base = batch * shape.matrix_size * shape.matrix_size;
        for (std::int64_t row = 0; row < shape.matrix_size; ++row) {
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
                maximum = std::max(maximum, logits[base + row * shape.matrix_size + col]);
            }
            float total = 0.0F;
            for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
                total += std::exp(logits[base + row * shape.matrix_size + col] - maximum);
            }
            for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
                const std::int64_t i = base + row * shape.matrix_size + col;
                output[i] = m_init[i] = std::exp(logits[i] - maximum) / total + eps;
            }
        }
        for (std::int64_t iter = 0; iter < shape.iterations; ++iter) {
            if (iter > 0) {
                for (std::int64_t row = 0; row < shape.matrix_size; ++row) {
                    float total = eps;
                    for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
                        total += output[base + row * shape.matrix_size + col];
                    }
                    for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
                        output[base + row * shape.matrix_size + col] /= total;
                    }
                }
            }
            for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
                float total = eps;
                for (std::int64_t row = 0; row < shape.matrix_size; ++row) {
                    total += output[base + row * shape.matrix_size + col];
                }
                for (std::int64_t row = 0; row < shape.matrix_size; ++row) {
                    output[base + row * shape.matrix_size + col] /= total;
                }
            }
        }
    }
}

class SinkhornFwdTest : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType>> {};

TEST_P(SinkhornFwdTest, MatchesHostReference) {
    const auto params      = GetParam();
    const auto shape       = std::get<0>(params);
    const auto dtype       = std::get<1>(params);
    const Tolerance budget = dtype == FTRAIN_DATA_TYPE_FP32 ? kFp32 : dtype == FTRAIN_DATA_TYPE_FP16 ? kFp16 : kBf16;
    const std::int64_t elements = shape.batch * shape.matrix_size * shape.matrix_size;
    // Deterministic bounded inputs, the device call's and the host reference's alike.
    std::vector<float> logits(static_cast<std::size_t>(elements));
    for (std::size_t i = 0; i < logits.size(); ++i) { logits[i] = elementValue(i + 7919); }
    roundToStorage(logits, dtype);
    std::vector<float> expected_output(static_cast<std::size_t>(elements));
    std::vector<float> expected_m_init(static_cast<std::size_t>(elements));
    hostSinkhornFwd(shape, logits, expected_output, expected_m_init, shape.eps);
    roundToStorage(expected_output, dtype);

    DeviceTensor logits_device({static_cast<std::uint32_t>(shape.batch),
                                static_cast<std::uint32_t>(shape.matrix_size),
                                static_cast<std::uint32_t>(shape.matrix_size)},
                               dtype);
    DeviceTensor output_device({static_cast<std::uint32_t>(shape.batch),
                                static_cast<std::uint32_t>(shape.matrix_size),
                                static_cast<std::uint32_t>(shape.matrix_size)},
                               dtype);
    DeviceTensor m_init_device({static_cast<std::uint32_t>(shape.batch),
                                static_cast<std::uint32_t>(shape.matrix_size),
                                static_cast<std::uint32_t>(shape.matrix_size)},
                               FTRAIN_DATA_TYPE_FP32);
    logits_device.setHost(logits);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&logits_device};
    c.outputs = {&output_device, &m_init_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.logits         = logits_device.view();
        args.output         = output_device.view();
        args.m_init         = m_init_device.view();
        args.num_iterations = shape.iterations;
        args.eps            = shape.eps;
        return args;
    };
    c.expected.push_back({&output_device, encode(expected_output, dtype), "output", budget, {}});
    c.expected.push_back({&m_init_device, encode(expected_m_init, FTRAIN_DATA_TYPE_FP32), "m_init", budget, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, SinkhornFwdTest,
    testing::Combine(testing::Values(ShapeParam{8, 2, 3}, ShapeParam{33, 4, 5}, ShapeParam{128, 8, 5},
                                     ShapeParam{33, 4, 1, 0.5F}, ShapeParam{33, 8, 3, 0.5F}, ShapeParam{7, 2, 1, 0.5F}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16)),
    [](const testing::TestParamInfo<SinkhornFwdTest::ParamType>& info) {
        const auto& params = info.param;
        const auto& shape  = std::get<0>(params);
        const auto& dtype  = std::get<1>(params);
        return std::to_string(shape.batch) + "x" + std::to_string(shape.matrix_size) + "x" +
               std::to_string(shape.iterations) + "_type" + std::to_string(dtype);
    });

}  // namespace
