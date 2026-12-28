// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The THD dense indexer backward against a host reference over a grid of shapes, every Primitive of the Plan.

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

FTRAIN_TEST_PLAN_API(DSAIndexerBwdDenseThd);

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
    std::int64_t ratio      = 1;
    float sm_scale          = 0.25F;
    std::int64_t key_tokens = 0;
    std::int64_t keyTokens() const { return key_tokens ? key_tokens : tokens; }
};

void hostIndexerBwdDenseThd(const ShapeParam& shape, const std::vector<float>& index_q,
                            const std::vector<float>& weights, const std::vector<float>& index_k,
                            const std::vector<float>& attn_score, const std::vector<float>& attn_l1norm,
                            const std::vector<float>& index_score, const std::vector<float>& index_lse,
                            std::vector<float>& grad_index_score, std::vector<float>& dq, std::vector<float>& dw,
                            std::vector<float>& dk, float sm_scale, float loss_coeff, float grad_loss,
                            std::int64_t ratio) {
    std::fill(dq.begin(), dq.end(), 0);
    std::fill(dw.begin(), dw.end(), 0);
    std::fill(dk.begin(), dk.end(), 0);
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        float direct_sum = 0;
        for (std::int64_t col = 0; col < std::min(shape.keyTokens(), (row + 1) / ratio); ++col) {
            direct_sum -= attn_score[row * shape.keyTokens() + col] / (attn_l1norm[row] + 1e-10F) / shape.tokens;
        }
        for (std::int64_t col = 0; col < shape.keyTokens(); ++col) {
            const float target = attn_score[row * shape.keyTokens() + col] / (attn_l1norm[row] + 1e-10F);
            const float ds =
                col < std::min(shape.keyTokens(), (row + 1) / ratio)
                    ? (-target / shape.tokens -
                       std::exp(index_score[row * shape.keyTokens() + col] - index_lse[row]) * direct_sum) *
                          loss_coeff * grad_loss
                    : 0.0F;
            grad_index_score[row * shape.keyTokens() + col] = ds;
            if (ds == 0) { continue; }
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

class IndexerBwdDenseThdTest : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType, FTrainDataType>> {};

TEST_P(IndexerBwdDenseThdTest, MatchesHostReference) {
    const auto params           = GetParam();
    const auto shape            = std::get<0>(params);
    const auto dtype            = std::get<1>(params);
    const auto secondary        = std::get<2>(params);
    const Tolerance main_budget = budget(dtype);
    const Tolerance dk_budget   = keyBudget(dtype, secondary);

    // One packed sequence covering every row, with causal offsets at the local positions.
    const std::vector<std::int32_t> cu_q{0, static_cast<std::int32_t>(shape.tokens)};
    const std::vector<std::int32_t> cu_k{0, static_cast<std::int32_t>(shape.keyTokens())};
    const std::vector<std::int32_t> causal_offsets{0};

    // Deterministic bounded inputs in [-0.1, 0.1), with a nonzero incoming gradient.
    std::vector<float> index_q(static_cast<std::size_t>(shape.tokens * shape.heads * shape.head_dim));
    for (std::size_t i = 0; i < index_q.size(); ++i) { index_q[i] = elementValue(i + 7919); }
    std::vector<float> weights(static_cast<std::size_t>(shape.tokens * shape.heads));
    for (std::size_t i = 0; i < weights.size(); ++i) { weights[i] = elementValue(i + 15838); }
    std::vector<float> index_k(static_cast<std::size_t>(shape.keyTokens() * shape.head_dim));
    for (std::size_t i = 0; i < index_k.size(); ++i) { index_k[i] = elementValue(i + 23757); }
    std::vector<float> attn_score(static_cast<std::size_t>(shape.tokens * shape.keyTokens()));
    for (std::size_t i = 0; i < attn_score.size(); ++i) { attn_score[i] = elementValue(i + 31676); }
    std::vector<float> attn_l1norm(static_cast<std::size_t>(shape.tokens));
    for (std::size_t i = 0; i < attn_l1norm.size(); ++i) { attn_l1norm[i] = elementValue(i + 39595); }
    std::vector<float> index_score(static_cast<std::size_t>(shape.tokens * shape.keyTokens()));
    for (std::size_t i = 0; i < index_score.size(); ++i) { index_score[i] = elementValue(i + 47514); }
    std::vector<float> index_lse(static_cast<std::size_t>(shape.tokens));
    for (std::size_t i = 0; i < index_lse.size(); ++i) { index_lse[i] = elementValue(i + 55433); }
    const float loss_coeff = 0.5F;
    // An amplified upstream gradient keeps every output above the absolute budget.
    const float grad_loss = 64.0F * static_cast<float>(shape.tokens);

    // The host reference consumes the same rounded values as the storages.
    for (auto* values : {&index_q, &weights}) { roundToStorage(*values, dtype); }
    for (auto* values : {&index_k}) { roundToStorage(*values, secondary); }

    // The masked indexer scores and their log-sum-exp, from the rounded inputs.
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        float maximum = -std::numeric_limits<float>::infinity();
        for (std::int64_t col = 0; col < shape.keyTokens(); ++col) {
            float score = 0;
            for (std::int64_t h = 0; h < shape.heads; ++h) {
                float dot = 0;
                for (std::int64_t d = 0; d < shape.head_dim; ++d) {
                    dot += index_q[(row * shape.heads + h) * shape.head_dim + d] * index_k[col * shape.head_dim + d];
                }
                score += std::max(dot * shape.sm_scale, 0.0F) * weights[row * shape.heads + h];
            }
            index_score[row * shape.keyTokens() + col] = col < std::min(shape.keyTokens(), (row + 1) / shape.ratio)
                                                             ? score
                                                             : -std::numeric_limits<float>::infinity();
            maximum                                    = std::max(maximum, index_score[row * shape.keyTokens() + col]);
        }
        float sum = 0;
        for (std::int64_t col = 0; col < std::min(shape.keyTokens(), (row + 1) / shape.ratio); ++col) {
            sum += std::exp(index_score[row * shape.keyTokens() + col] - maximum);
        }
        index_lse[row] = maximum + std::log(sum);
    }

    // Absolute scores inside the causal window, zero outside, and their row L1 norm.
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        attn_l1norm[row] = 0;
        for (std::int64_t col = 0; col < shape.keyTokens(); ++col) {
            auto& value = attn_score[row * shape.keyTokens() + col];
            value       = col < std::min(shape.keyTokens(), (row + 1) / shape.ratio) ? std::abs(value) + 0.01F : 0.0F;
            attn_l1norm[row] += value;
        }
    }

    std::vector<float> grad_index_score(static_cast<std::size_t>(shape.tokens * shape.keyTokens()));
    std::vector<float> dq(static_cast<std::size_t>(shape.tokens * shape.heads * shape.head_dim));
    std::vector<float> dw(static_cast<std::size_t>(shape.tokens * shape.heads));
    std::vector<float> dk(static_cast<std::size_t>(shape.keyTokens() * shape.head_dim));
    hostIndexerBwdDenseThd(shape,
                           index_q,
                           weights,
                           index_k,
                           attn_score,
                           attn_l1norm,
                           index_score,
                           index_lse,
                           grad_index_score,
                           dq,
                           dw,
                           dk,
                           shape.sm_scale,
                           loss_coeff,
                           grad_loss,
                           shape.ratio);
    roundToStorage(dq, dtype);
    roundToStorage(dw, dtype);
    roundToStorage(dk, secondary);

    DeviceTensor index_q_device({static_cast<std::uint32_t>(shape.tokens),
                                 static_cast<std::uint32_t>(shape.heads),
                                 static_cast<std::uint32_t>(shape.head_dim)},
                                dtype);
    DeviceTensor weights_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.heads)},
                                dtype);
    DeviceTensor index_k_device(
        {static_cast<std::uint32_t>(shape.keyTokens()), static_cast<std::uint32_t>(shape.head_dim)}, secondary);
    DeviceTensor attn_score_device(
        {static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.keyTokens())},
        FTRAIN_DATA_TYPE_FP32);
    DeviceTensor attn_l1norm_device({static_cast<std::uint32_t>(shape.tokens)}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor index_score_device(
        {static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.keyTokens())},
        FTRAIN_DATA_TYPE_FP32);
    DeviceTensor index_lse_device({static_cast<std::uint32_t>(shape.tokens)}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor cu_q_device({static_cast<std::uint32_t>(cu_q.size())}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor cu_k_device({static_cast<std::uint32_t>(cu_k.size())}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor causal_offsets_device({static_cast<std::uint32_t>(causal_offsets.size())}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor dq_device({static_cast<std::uint32_t>(shape.tokens),
                            static_cast<std::uint32_t>(shape.heads),
                            static_cast<std::uint32_t>(shape.head_dim)},
                           dtype);
    DeviceTensor dw_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.heads)}, dtype);
    DeviceTensor dk_device({static_cast<std::uint32_t>(shape.keyTokens()), static_cast<std::uint32_t>(shape.head_dim)},
                           secondary);
    DeviceTensor grad_loss_device({}, FTRAIN_DATA_TYPE_FP32);
    index_q_device.setHost(index_q);
    weights_device.setHost(weights);
    index_k_device.setHost(index_k);
    attn_score_device.setHost(attn_score);
    attn_l1norm_device.setHost(attn_l1norm);
    index_score_device.setHost(index_score);
    index_lse_device.setHost(index_lse);
    cu_q_device.setHost(cu_q);
    cu_k_device.setHost(cu_k);
    causal_offsets_device.setHost(causal_offsets);
    grad_loss_device.setHost(std::vector<float>{grad_loss});
    // A pointer member of the Args must outlive checkPlan's use of the returned Args.
    const FTrainTensor causal_offsets_view = causal_offsets_device.view();

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&index_q_device,
                 &weights_device,
                 &index_k_device,
                 &attn_score_device,
                 &attn_l1norm_device,
                 &index_score_device,
                 &index_lse_device,
                 &cu_q_device,
                 &cu_k_device,
                 &causal_offsets_device,
                 &grad_loss_device};
    c.outputs = {&index_score_device, &dq_device, &dw_device, &dk_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.index_q          = index_q_device.view();
        args.weights          = weights_device.view();
        args.index_k          = index_k_device.view();
        args.attn_score       = attn_score_device.view();
        args.attn_l1norm      = attn_l1norm_device.view();
        args.index_score      = index_score_device.view();
        args.index_lse        = index_lse_device.view();
        args.cu_seqlens_q     = cu_q_device.view();
        args.cu_seqlens_k     = cu_k_device.view();
        args.q_causal_offsets = &causal_offsets_view;
        args.grad_index_score = index_score_device.view();
        args.dq               = dq_device.view();
        args.dw               = dw_device.view();
        args.dk               = dk_device.view();
        args.sm_scale         = shape.sm_scale;
        args.loss_coeff       = loss_coeff;
        args.grad_loss        = grad_loss_device.view();
        args.ratio            = shape.ratio;
        return args;
    };
    c.expected.push_back(
        {&index_score_device, encode(grad_index_score, FTRAIN_DATA_TYPE_FP32), "grad_index_score", main_budget, {}});
    c.expected.push_back({&dq_device, encode(dq, dtype), "dq", main_budget, {}});
    c.expected.push_back({&dw_device, encode(dw, dtype), "dw", main_budget, {}});
    c.expected.push_back({&dk_device, encode(dk, secondary), "dk", dk_budget, {}});
    checkPlan<PlanApi>(c);
}

std::string shapeName(const ShapeParam& shape, FTrainDataType dtype, FTrainDataType secondary) {
    return std::to_string(shape.tokens) + "x" + std::to_string(shape.heads) + "x" + std::to_string(shape.head_dim) +
           "_ratio" + std::to_string(shape.ratio) + "_keys" + std::to_string(shape.keyTokens()) + "_unit" +
           std::to_string(shape.sm_scale == 1.0F) + "_type" + std::to_string(static_cast<int>(dtype)) + "_secondary" +
           std::to_string(static_cast<int>(secondary));
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, IndexerBwdDenseThdTest,
    testing::Combine(testing::Values(ShapeParam{8, 2, 32}, ShapeParam{33, 2, 64}, ShapeParam{128, 4, 128},
                                     ShapeParam{17, 64, 128}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16)),
    [](const testing::TestParamInfo<IndexerBwdDenseThdTest::ParamType>& info) {
        return shapeName(std::get<0>(info.param), std::get<1>(info.param), std::get<2>(info.param));
    });

// Shapes needed by specialized BF16 support domains.
INSTANTIATE_TEST_SUITE_P(OptimizedShapeGrid, IndexerBwdDenseThdTest,
                         testing::Values(std::make_tuple(ShapeParam{33, 64, 128, 4, 0.25F, 16},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16))),
                         [](const testing::TestParamInfo<IndexerBwdDenseThdTest::ParamType>& info) {
                             return shapeName(
                                 std::get<0>(info.param), std::get<1>(info.param), std::get<2>(info.param));
                         });

}  // namespace
