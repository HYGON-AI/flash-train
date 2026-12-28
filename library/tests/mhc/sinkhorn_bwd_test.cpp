// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The Sinkhorn backward against a host reference over a grid of shapes, every Primitive of the Plan.

#include <cmath>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/mhc.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(MHCSinkhornBwd);

// The budgets: the relative error covers FP32 reductions, the absolute one the near-zero gradients.
constexpr Tolerance kFp32{2e-4, 2e-5};
constexpr Tolerance kFp16{2e-2, 2e-3};
constexpr Tolerance kBf16{5e-2, 5e-3};

struct ShapeParam final {
    std::int64_t batch;
    std::int64_t matrix_size;
    std::int64_t iterations;
    float eps = 1e-6F;
};

void hostSinkhornBwd(const ShapeParam& shape, const std::vector<float>& grad_output, const std::vector<float>& m_init,
                     std::vector<float>& grad_logits, float eps) {
    for (std::int64_t batch = 0; batch < shape.batch; ++batch) {
        const std::int64_t base  = batch * shape.matrix_size * shape.matrix_size;
        const std::int64_t cells = shape.matrix_size * shape.matrix_size;
        std::vector<float> state(m_init.begin() + base, m_init.begin() + base + cells);
        std::vector<std::vector<float>> before_rows;
        std::vector<std::vector<float>> after_rows;
        std::vector<std::vector<float>> after_cols;
        for (std::int64_t iter = 0; iter < shape.iterations; ++iter) {
            before_rows.push_back(state);
            if (iter > 0) {
                for (std::int64_t row = 0; row < shape.matrix_size; ++row) {
                    float sum = eps;
                    for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
                        sum += state[row * shape.matrix_size + col];
                    }
                    for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
                        state[row * shape.matrix_size + col] /= sum;
                    }
                }
            }
            after_rows.push_back(state);
            for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
                float sum = eps;
                for (std::int64_t row = 0; row < shape.matrix_size; ++row) {
                    sum += state[row * shape.matrix_size + col];
                }
                for (std::int64_t row = 0; row < shape.matrix_size; ++row) {
                    state[row * shape.matrix_size + col] /= sum;
                }
            }
            after_cols.push_back(state);
        }
        std::vector<float> gradient(grad_output.begin() + base, grad_output.begin() + base + cells);
        for (std::int64_t iter = shape.iterations; iter-- > 0;) {
            for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
                float sum = eps;
                float dot = 0.0F;
                for (std::int64_t row = 0; row < shape.matrix_size; ++row) {
                    sum += after_rows[iter][row * shape.matrix_size + col];
                    dot += gradient[row * shape.matrix_size + col] * after_cols[iter][row * shape.matrix_size + col];
                }
                for (std::int64_t row = 0; row < shape.matrix_size; ++row) {
                    gradient[row * shape.matrix_size + col] = (gradient[row * shape.matrix_size + col] - dot) / sum;
                }
            }
            if (iter > 0) {
                for (std::int64_t row = 0; row < shape.matrix_size; ++row) {
                    float sum = eps;
                    float dot = 0.0F;
                    for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
                        sum += before_rows[iter][row * shape.matrix_size + col];
                        dot +=
                            gradient[row * shape.matrix_size + col] * after_rows[iter][row * shape.matrix_size + col];
                    }
                    for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
                        gradient[row * shape.matrix_size + col] = (gradient[row * shape.matrix_size + col] - dot) / sum;
                    }
                }
            }
        }
        for (std::int64_t row = 0; row < shape.matrix_size; ++row) {
            float dot = 0.0F;
            for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
                dot += gradient[row * shape.matrix_size + col] * (m_init[base + row * shape.matrix_size + col] - eps);
            }
            for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
                grad_logits[base + row * shape.matrix_size + col] =
                    (m_init[base + row * shape.matrix_size + col] - eps) *
                    (gradient[row * shape.matrix_size + col] - dot);
            }
        }
    }
}

class SinkhornBwdTest : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType>> {};

TEST_P(SinkhornBwdTest, MatchesHostReference) {
    const auto params      = GetParam();
    const auto shape       = std::get<0>(params);
    const auto dtype       = std::get<1>(params);
    const Tolerance budget = dtype == FTRAIN_DATA_TYPE_FP32 ? kFp32 : dtype == FTRAIN_DATA_TYPE_FP16 ? kFp16 : kBf16;
    const std::int64_t elements = shape.batch * shape.matrix_size * shape.matrix_size;
    // Deterministic bounded inputs, the device call's and the host reference's alike; the 16-bit storages
    // amplify their gradients so a zero result cannot pass the absolute budget.
    std::vector<float> grad_output(static_cast<std::size_t>(elements));
    for (std::size_t i = 0; i < grad_output.size(); ++i) {
        grad_output[i] = elementValue(i + 7919) * (dtype == FTRAIN_DATA_TYPE_FP32 ? 1.0F : 64.0F);
    }
    roundToStorage(grad_output, dtype);
    std::vector<float> m_init(static_cast<std::size_t>(elements));
    for (std::size_t i = 0; i < m_init.size(); ++i) { m_init[i] = elementValue(i + 15838); }
    // The backward consumes the forward's m_init: a row-softmax of the values above.
    for (std::int64_t row = 0; row < shape.batch * shape.matrix_size; ++row) {
        float total = 0.0F;
        for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
            total += std::exp(m_init[row * shape.matrix_size + col]);
        }
        for (std::int64_t col = 0; col < shape.matrix_size; ++col) {
            m_init[row * shape.matrix_size + col] = std::exp(m_init[row * shape.matrix_size + col]) / total + shape.eps;
        }
    }
    std::vector<float> expected_grad_logits(static_cast<std::size_t>(elements));
    hostSinkhornBwd(shape, grad_output, m_init, expected_grad_logits, shape.eps);
    roundToStorage(expected_grad_logits, dtype);

    DeviceTensor grad_output_device({static_cast<std::uint32_t>(shape.batch),
                                     static_cast<std::uint32_t>(shape.matrix_size),
                                     static_cast<std::uint32_t>(shape.matrix_size)},
                                    dtype);
    DeviceTensor m_init_device({static_cast<std::uint32_t>(shape.batch),
                                static_cast<std::uint32_t>(shape.matrix_size),
                                static_cast<std::uint32_t>(shape.matrix_size)},
                               FTRAIN_DATA_TYPE_FP32);
    DeviceTensor grad_logits_device({static_cast<std::uint32_t>(shape.batch),
                                     static_cast<std::uint32_t>(shape.matrix_size),
                                     static_cast<std::uint32_t>(shape.matrix_size)},
                                    dtype);
    grad_output_device.setHost(grad_output);
    m_init_device.setHost(m_init);

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&grad_output_device, &m_init_device};
    c.outputs = {&grad_logits_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.grad_output    = grad_output_device.view();
        args.m_init         = m_init_device.view();
        args.grad_logits    = grad_logits_device.view();
        args.num_iterations = shape.iterations;
        args.eps            = shape.eps;
        return args;
    };
    c.expected.push_back({&grad_logits_device, encode(expected_grad_logits, dtype), "grad_logits", budget, {}});
    checkPlan<PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, SinkhornBwdTest,
    testing::Combine(testing::Values(ShapeParam{8, 2, 3}, ShapeParam{33, 4, 5}, ShapeParam{128, 8, 5},
                                     ShapeParam{33, 4, 1, 0.5F}, ShapeParam{33, 8, 3, 0.5F}, ShapeParam{7, 2, 1, 0.5F}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16)),
    [](const testing::TestParamInfo<SinkhornBwdTest::ParamType>& info) {
        const auto& params = info.param;
        const auto& shape  = std::get<0>(params);
        const auto& dtype  = std::get<1>(params);
        return std::to_string(shape.batch) + "x" + std::to_string(shape.matrix_size) + "x" +
               std::to_string(shape.iterations) + "_type" + std::to_string(dtype);
    });

}  // namespace
