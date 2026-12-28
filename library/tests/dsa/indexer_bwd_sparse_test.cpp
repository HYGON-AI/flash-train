// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The sparse indexer backward against a host reference over a grid of shapes, every Primitive of the Plan.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include <flash_train/plan/dsa.h>

#include "../support/plan_check.hpp"

namespace {

using namespace ftrain_test;

FTRAIN_TEST_PLAN_API(DSAIndexerBwdSparse);

// The budgets: the relative error covers FP32 reductions, the absolute one the near-zero gradients; the
// 16-bit storages add their rounding.
constexpr Tolerance kFp32{2e-4, 2e-5};
constexpr Tolerance kFp16{2e-2, 2e-3};
constexpr Tolerance kBf16{5e-2, 5e-3};

Tolerance budget(FTrainDataType type) {
    if (type == FTRAIN_DATA_TYPE_FP16) { return kFp16; }
    return type == FTRAIN_DATA_TYPE_BF16 ? kBf16 : kFp32;
}

// The key-side storage's rounding; FP32 keys keep the query storage's budget.
Tolerance keyBudget(FTrainDataType type, FTrainDataType secondary) {
    return secondary == FTRAIN_DATA_TYPE_FP32 ? budget(type) : budget(secondary);
}

struct ShapeParam final {
    std::int64_t tokens;
    std::int64_t heads;
    std::int64_t head_dim;
    std::int64_t topk       = 0;
    std::int64_t valid_keys = 0;
    std::int64_t selectionWidth() const { return topk ? topk : std::min<std::int64_t>(tokens, 32); }
    std::int64_t validKeys() const { return valid_keys ? valid_keys : selectionWidth(); }
};

void hostIndexerBwdSparse(const ShapeParam& shape, const std::vector<float>& index_q, const std::vector<float>& weights,
                          const std::vector<float>& index_k, const std::vector<float>& attn_score,
                          const std::vector<float>& index_score, const std::vector<std::int32_t>& topk_indices,
                          std::vector<float>& grad_attn_score, std::vector<float>& dq, std::vector<float>& dw,
                          std::vector<float>& dk, float sm_scale, float loss_coeff, float grad_loss) {
    const std::int64_t topk = shape.selectionWidth();
    std::fill(dq.begin(), dq.end(), 0);
    std::fill(dw.begin(), dw.end(), 0);
    std::fill(dk.begin(), dk.end(), 0);
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        float direct_sum = 0;
        for (std::int64_t j = 0; j < topk; ++j) { direct_sum -= attn_score[row * topk + j] / shape.tokens; }
        for (std::int64_t j = 0; j < topk; ++j) {
            const float ds = (-attn_score[row * topk + j] / shape.tokens - index_score[row * topk + j] * direct_sum) *
                             loss_coeff * grad_loss;
            grad_attn_score[row * topk + j] = ds;
            if (ds == 0) { continue; }
            const std::int64_t col = topk_indices[row * topk + j];
            for (std::int64_t h = 0; h < shape.heads; ++h) {
                float dot = 0;
                for (std::int64_t d = 0; d < shape.head_dim; ++d) {
                    dot += index_q[(row * shape.heads + h) * shape.head_dim + d] * index_k[col * shape.head_dim + d];
                }
                dot                       *= sm_scale;
                dw[row * shape.heads + h] += std::max(dot, 0.0F) * ds;
                const float dg             = dot > 0 ? ds * weights[row * shape.heads + h] * sm_scale : 0.0F;
                for (std::int64_t d = 0; d < shape.head_dim; ++d) {
                    dq[(row * shape.heads + h) * shape.head_dim + d] += dg * index_k[col * shape.head_dim + d];
                    dk[col * shape.head_dim + d] += dg * index_q[(row * shape.heads + h) * shape.head_dim + d];
                }
            }
        }
    }
}

class IndexerBwdSparseTest : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType, FTrainDataType>> {};

TEST_P(IndexerBwdSparseTest, MatchesHostReference) {
    const auto params           = GetParam();
    const auto shape            = std::get<0>(params);
    const auto dtype            = std::get<1>(params);
    const auto secondary        = std::get<2>(params);
    const Tolerance main_budget = budget(dtype);
    const Tolerance dk_budget   = keyBudget(dtype, secondary);
    const std::int64_t topk     = shape.selectionWidth();

    // Deterministic bounded inputs in [-0.1, 0.1), with a nonzero incoming gradient.
    std::vector<float> index_q(static_cast<std::size_t>(shape.tokens * shape.heads * shape.head_dim));
    for (std::size_t i = 0; i < index_q.size(); ++i) { index_q[i] = elementValue(i + 7919); }
    std::vector<float> weights(static_cast<std::size_t>(shape.tokens * shape.heads));
    for (std::size_t i = 0; i < weights.size(); ++i) { weights[i] = elementValue(i + 15838); }
    std::vector<float> index_k(static_cast<std::size_t>(shape.tokens * shape.head_dim));
    for (std::size_t i = 0; i < index_k.size(); ++i) { index_k[i] = elementValue(i + 23757); }
    std::vector<float> attn_score(static_cast<std::size_t>(shape.tokens * topk));
    for (std::size_t i = 0; i < attn_score.size(); ++i) { attn_score[i] = elementValue(i + 31676); }
    std::vector<float> index_score(static_cast<std::size_t>(shape.tokens * topk));
    for (std::size_t i = 0; i < index_score.size(); ++i) { index_score[i] = elementValue(i + 39595); }
    // Valid slots pick keys of the row's own batch entry; the padded tail carries -1.
    std::vector<std::int32_t> topk_indices(static_cast<std::size_t>(shape.tokens * topk));
    for (std::size_t i = 0; i < topk_indices.size(); ++i) {
        const std::int64_t row = static_cast<std::int64_t>(i / static_cast<std::size_t>(topk));
        const std::int64_t j   = static_cast<std::int64_t>(i % static_cast<std::size_t>(topk));
        topk_indices[i] =
            j < shape.validKeys() ? static_cast<std::int32_t>(((shape.valid_keys ? row : 0) + j) % shape.tokens) : -1;
    }
    const float sm_scale   = 0.25F;
    const float loss_coeff = 0.5F;
    // An amplified upstream gradient keeps every output above the absolute budget.
    const float grad_loss = 64.0F * static_cast<float>(shape.tokens);

    // The host reference consumes the same rounded values as the storages.
    for (auto* values : {&index_q, &weights}) { roundToStorage(*values, dtype); }
    for (auto* values : {&index_k}) { roundToStorage(*values, secondary); }

    // The softmax of the ReLU'd scores over each row's valid candidates, padded slots excluded.
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        float maximum = -std::numeric_limits<float>::infinity();
        for (std::int64_t j = 0; j < topk; ++j) {
            const std::int64_t col = topk_indices[row * topk + j];
            if (col < 0) {
                index_score[row * topk + j] = -std::numeric_limits<float>::infinity();
                continue;
            }
            float value = 0;
            for (std::int64_t h = 0; h < shape.heads; ++h) {
                float dot = 0;
                for (std::int64_t d = 0; d < shape.head_dim; ++d) {
                    dot += index_q[(row * shape.heads + h) * shape.head_dim + d] * index_k[col * shape.head_dim + d];
                }
                value += std::max(dot * sm_scale, 0.0F) * weights[row * shape.heads + h];
            }
            index_score[row * topk + j] = value;
            maximum                     = std::max(maximum, value);
        }
        float total = 0;
        for (std::int64_t j = 0; j < topk; ++j) { total += std::exp(index_score[row * topk + j] - maximum); }
        for (std::int64_t j = 0; j < topk; ++j) {
            index_score[row * topk + j] = std::exp(index_score[row * topk + j] - maximum) / total;
        }
    }

    // Absolute scores on valid candidates, L1-normalized per row.
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        float sum = 0;
        for (std::int64_t j = 0; j < topk; ++j) {
            auto& value  = attn_score[row * topk + j];
            value        = topk_indices[row * topk + j] >= 0 ? std::abs(value) + 0.01F : 0.0F;
            sum         += value;
        }
        for (std::int64_t j = 0; j < topk; ++j) { attn_score[row * topk + j] /= sum; }
    }

    std::vector<float> grad_attn_score(static_cast<std::size_t>(shape.tokens * topk));
    std::vector<float> dq(static_cast<std::size_t>(shape.tokens * shape.heads * shape.head_dim));
    std::vector<float> dw(static_cast<std::size_t>(shape.tokens * shape.heads));
    std::vector<float> dk(static_cast<std::size_t>(shape.tokens * shape.head_dim));
    hostIndexerBwdSparse(shape,
                         index_q,
                         weights,
                         index_k,
                         attn_score,
                         index_score,
                         topk_indices,
                         grad_attn_score,
                         dq,
                         dw,
                         dk,
                         sm_scale,
                         loss_coeff,
                         grad_loss);
    roundToStorage(dq, dtype);
    roundToStorage(dw, dtype);
    roundToStorage(dk, secondary);

    DeviceTensor index_q_device({1,
                                 static_cast<std::uint32_t>(shape.tokens),
                                 static_cast<std::uint32_t>(shape.heads),
                                 static_cast<std::uint32_t>(shape.head_dim)},
                                dtype);
    DeviceTensor weights_device({1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.heads)},
                                dtype);
    DeviceTensor index_k_device(
        {1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.head_dim)}, secondary);
    DeviceTensor attn_score_device({1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(topk)},
                                   FTRAIN_DATA_TYPE_FP32);
    DeviceTensor index_score_device({1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(topk)},
                                    FTRAIN_DATA_TYPE_FP32);
    DeviceTensor topk_indices_device({1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(topk)},
                                     FTRAIN_DATA_TYPE_INT32);
    DeviceTensor dq_device({1,
                            static_cast<std::uint32_t>(shape.tokens),
                            static_cast<std::uint32_t>(shape.heads),
                            static_cast<std::uint32_t>(shape.head_dim)},
                           dtype);
    DeviceTensor dw_device({1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.heads)},
                           dtype);
    DeviceTensor dk_device({1, static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.head_dim)},
                           secondary);
    DeviceTensor grad_loss_device({}, FTRAIN_DATA_TYPE_FP32);
    index_q_device.setHost(index_q);
    weights_device.setHost(weights);
    index_k_device.setHost(index_k);
    attn_score_device.setHost(attn_score);
    index_score_device.setHost(index_score);
    topk_indices_device.setHost(topk_indices);
    grad_loss_device.setHost(std::vector<float>{grad_loss});

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&index_q_device,
                 &weights_device,
                 &index_k_device,
                 &attn_score_device,
                 &index_score_device,
                 &topk_indices_device,
                 &grad_loss_device};
    c.outputs = {&attn_score_device, &dq_device, &dw_device, &dk_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.index_q             = index_q_device.view();
        args.weights             = weights_device.view();
        args.index_k             = index_k_device.view();
        args.attn_score          = attn_score_device.view();
        args.index_score         = index_score_device.view();
        args.topk_indices        = topk_indices_device.view();
        args.grad_attn_score     = attn_score_device.view();
        args.dq                  = dq_device.view();
        args.dw                  = dw_device.view();
        args.dk                  = dk_device.view();
        args.sm_scale            = sm_scale;
        args.loss_coeff          = loss_coeff;
        args.grad_loss           = grad_loss_device.view();
        args.topk_indices_global = false;
        return args;
    };
    c.expected.push_back(
        {&attn_score_device, encode(grad_attn_score, FTRAIN_DATA_TYPE_FP32), "grad_attn_score", main_budget, {}});
    c.expected.push_back({&dq_device, encode(dq, dtype), "dq", main_budget, {}});
    c.expected.push_back({&dw_device, encode(dw, dtype), "dw", main_budget, {}});
    c.expected.push_back({&dk_device, encode(dk, secondary), "dk", dk_budget, {}});
    checkPlan<PlanApi>(c);
}

std::string shapeName(const ShapeParam& shape, FTrainDataType dtype, FTrainDataType secondary) {
    return std::to_string(shape.tokens) + "x" + std::to_string(shape.heads) + "x" + std::to_string(shape.head_dim) +
           "_k" + std::to_string(shape.selectionWidth()) + "_type" + std::to_string(static_cast<int>(dtype)) +
           "_secondary" + std::to_string(static_cast<int>(secondary));
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, IndexerBwdSparseTest,
    testing::Combine(testing::Values(ShapeParam{8, 2, 32}, ShapeParam{33, 2, 64}, ShapeParam{128, 4, 128},
                                     ShapeParam{17, 64, 128}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16)),
    [](const testing::TestParamInfo<IndexerBwdSparseTest::ParamType>& info) {
        return shapeName(std::get<0>(info.param), std::get<1>(info.param), std::get<2>(info.param));
    });

// Shapes needed by specialized BF16 support domains.
INSTANTIATE_TEST_SUITE_P(OptimizedShapeGrid, IndexerBwdSparseTest,
                         testing::Values(std::make_tuple(ShapeParam{4096, 32, 128, 2048, 4},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{4096, 64, 128, 2048, 4},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16))),
                         [](const testing::TestParamInfo<IndexerBwdSparseTest::ParamType>& info) {
                             return shapeName(
                                 std::get<0>(info.param), std::get<1>(info.param), std::get<2>(info.param));
                         });

}  // namespace
