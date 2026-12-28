// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The sparse attention forward with indexer outputs against a host reference over a grid of shapes, every
// Primitive of the Plan.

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

FTRAIN_TEST_PLAN_API(DSASparseAttnFwdIndexer);

// The budgets: the relative error covers FP32 reductions, the absolute one the near-zero outputs; the
// 16-bit storages add their rounding.
constexpr Tolerance kFp32{2e-4, 2e-5};
constexpr Tolerance kFp16{2e-2, 2e-3};
constexpr Tolerance kBf16{5e-2, 5e-3};

Tolerance budget(FTrainDataType type) {
    if (type == FTRAIN_DATA_TYPE_FP16) { return kFp16; }
    return type == FTRAIN_DATA_TYPE_BF16 ? kBf16 : kFp32;
}

struct ShapeParam final {
    std::int64_t tokens;
    std::int64_t heads;
    std::int64_t head_dim;
    std::int64_t topk         = 128;
    std::int64_t kv_tokens    = 0;
    std::int64_t value_dim    = 512;
    bool lengths              = true;
    std::int64_t valid_keys   = 0;
    std::int64_t indexer_topk = 32;

    std::int64_t kvTokens() const { return kv_tokens ? kv_tokens : tokens; }
    std::int64_t validKeys() const { return valid_keys ? valid_keys : topk; }
};

void hostSparseAttnFwdIndexer(const ShapeParam& shape, const std::vector<float>& q, const std::vector<float>& kv,
                              const std::vector<float>& attn_sink, const std::vector<std::int32_t>& topk_indices,
                              std::vector<float>& out, std::vector<float>& max_logits, std::vector<float>& lse,
                              std::vector<float>& lse_indexer, float softmax_scale, std::int64_t indexer_topk) {
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        for (std::int64_t h = 0; h < shape.heads; ++h) {
            std::vector<float> logits(shape.validKeys()), probabilities(shape.validKeys());
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::int64_t j = 0; j < shape.validKeys(); ++j) {
                float dot              = 0;
                const std::int64_t col = topk_indices[row * shape.topk + j];
                for (std::int64_t d = 0; d < shape.head_dim; ++d) {
                    dot += q[(row * shape.heads + h) * shape.head_dim + d] * kv[col * shape.head_dim + d];
                }
                logits[j] = dot * softmax_scale;
                maximum   = std::max(maximum, logits[j]);
            }
            float sum = 0;
            for (const float logit : logits) { sum += std::exp(logit - maximum); }
            const float with_sink = sum + std::exp(attn_sink[h] - maximum);
            for (std::int64_t j = 0; j < shape.validKeys(); ++j) {
                probabilities[j] = std::exp(logits[j] - maximum) / with_sink;
            }
            std::vector<float> value(static_cast<std::size_t>(shape.value_dim), 0);
            for (std::int64_t j = 0; j < shape.validKeys(); ++j) {
                for (std::int64_t d = 0; d < shape.value_dim; ++d) {
                    value[d] += probabilities[j] * kv[topk_indices[row * shape.topk + j] * shape.head_dim + d];
                }
            }
            lse[row * shape.heads + h]        = maximum + std::log(sum);
            max_logits[row * shape.heads + h] = maximum;
            // The indexer region's log-sum-exp: the sink plus the first indexer_topk logits.
            float indexer_sum = std::exp(attn_sink[h] - maximum);
            for (std::int64_t j = 0; j < std::min(indexer_topk, shape.validKeys()); ++j) {
                indexer_sum += std::exp(logits[j] - maximum);
            }
            lse_indexer[row * shape.heads + h] = maximum + std::log(indexer_sum);
            for (std::int64_t d = 0; d < shape.value_dim; ++d) {
                out[(row * shape.heads + h) * shape.value_dim + d] = value[d];
            }
        }
    }
}

class SparseAttnFwdIndexerTest : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType, FTrainDataType>> {
};

TEST_P(SparseAttnFwdIndexerTest, MatchesHostReference) {
    const auto params           = GetParam();
    const auto shape            = std::get<0>(params);
    const auto dtype            = std::get<1>(params);
    const auto secondary        = std::get<2>(params);
    const Tolerance main_budget = budget(dtype);

    // Deterministic bounded inputs in [-0.1, 0.1).
    std::vector<float> q(static_cast<std::size_t>(shape.tokens * shape.heads * shape.head_dim));
    for (std::size_t i = 0; i < q.size(); ++i) { q[i] = elementValue(i + 7919); }
    std::vector<float> kv(static_cast<std::size_t>(shape.kvTokens() * shape.head_dim));
    for (std::size_t i = 0; i < kv.size(); ++i) { kv[i] = elementValue(i + 15838); }
    std::vector<float> attn_sink(static_cast<std::size_t>(shape.heads));
    for (std::size_t i = 0; i < attn_sink.size(); ++i) { attn_sink[i] = elementValue(i + 23757); }
    // Valid slots pick keys of the row's own batch entry; the padded tail carries -1.
    std::vector<std::int32_t> topk_indices(static_cast<std::size_t>(shape.tokens * shape.topk));
    for (std::size_t i = 0; i < topk_indices.size(); ++i) {
        const std::int64_t row = static_cast<std::int64_t>(i / static_cast<std::size_t>(shape.topk));
        const std::int64_t j   = static_cast<std::int64_t>(i % static_cast<std::size_t>(shape.topk));
        topk_indices[i]        = j < shape.validKeys()
                                     ? static_cast<std::int32_t>(((shape.valid_keys ? row : 0) + j) % shape.kvTokens())
                                     : -1;
    }
    std::vector<std::int32_t> topk_length(static_cast<std::size_t>(shape.tokens),
                                          static_cast<std::int32_t>(shape.validKeys()));
    const float softmax_scale       = 0.125F;
    const std::int64_t indexer_topk = shape.indexer_topk;

    // The host reference consumes the same rounded values as the storages.
    for (auto* values : {&q}) { roundToStorage(*values, dtype); }
    for (auto* values : {&kv}) { roundToStorage(*values, secondary); }

    std::vector<float> out(static_cast<std::size_t>(shape.tokens * shape.heads * shape.value_dim));
    std::vector<float> max_logits(static_cast<std::size_t>(shape.tokens * shape.heads));
    std::vector<float> lse(static_cast<std::size_t>(shape.tokens * shape.heads));
    std::vector<float> lse_indexer(static_cast<std::size_t>(shape.tokens * shape.heads));
    hostSparseAttnFwdIndexer(
        shape, q, kv, attn_sink, topk_indices, out, max_logits, lse, lse_indexer, softmax_scale, indexer_topk);
    roundToStorage(out, dtype);

    DeviceTensor q_device({static_cast<std::uint32_t>(shape.tokens),
                           static_cast<std::uint32_t>(shape.heads),
                           static_cast<std::uint32_t>(shape.head_dim)},
                          dtype);
    DeviceTensor kv_device({static_cast<std::uint32_t>(shape.kvTokens()), static_cast<std::uint32_t>(shape.head_dim)},
                           secondary);
    DeviceTensor attn_sink_device({static_cast<std::uint32_t>(shape.heads)}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor topk_indices_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.topk)},
                                     FTRAIN_DATA_TYPE_INT32);
    DeviceTensor topk_length_device({static_cast<std::uint32_t>(shape.tokens)}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor out_device({static_cast<std::uint32_t>(shape.tokens),
                             static_cast<std::uint32_t>(shape.heads),
                             static_cast<std::uint32_t>(shape.value_dim)},
                            dtype);
    DeviceTensor max_logits_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.heads)},
                                   FTRAIN_DATA_TYPE_FP32);
    DeviceTensor lse_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.heads)},
                            FTRAIN_DATA_TYPE_FP32);
    DeviceTensor lse_indexer_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.heads)},
                                    FTRAIN_DATA_TYPE_FP32);
    q_device.setHost(q);
    kv_device.setHost(kv);
    attn_sink_device.setHost(attn_sink);
    topk_indices_device.setHost(topk_indices);
    topk_length_device.setHost(topk_length);
    // A pointer member of the Args must outlive checkPlan's use of the returned Args.
    const FTrainTensor topk_length_view = topk_length_device.view();

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&q_device, &kv_device, &attn_sink_device, &topk_indices_device, &topk_length_device};
    c.outputs = {&out_device, &max_logits_device, &lse_device, &lse_indexer_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.q             = q_device.view();
        args.kv            = kv_device.view();
        args.attn_sink     = attn_sink_device.view();
        args.topk_indices  = topk_indices_device.view();
        args.topk_length   = shape.lengths ? &topk_length_view : nullptr;
        args.out           = out_device.view();
        args.max_logits    = max_logits_device.view();
        args.lse           = lse_device.view();
        args.lse_indexer   = lse_indexer_device.view();
        args.softmax_scale = softmax_scale;
        args.indexer_topk  = indexer_topk;
        return args;
    };
    c.expected.push_back({&out_device, encode(out, dtype), "out", main_budget, {}});
    c.expected.push_back(
        {&max_logits_device, encode(max_logits, FTRAIN_DATA_TYPE_FP32), "max_logits", main_budget, {}});
    c.expected.push_back({&lse_device, encode(lse, FTRAIN_DATA_TYPE_FP32), "lse", main_budget, {}});
    c.expected.push_back(
        {&lse_indexer_device, encode(lse_indexer, FTRAIN_DATA_TYPE_FP32), "lse_indexer", main_budget, {}});
    checkPlan<PlanApi>(c);
}

std::string shapeName(const ShapeParam& shape, FTrainDataType dtype, FTrainDataType secondary) {
    return std::to_string(shape.tokens) + "x" + std::to_string(shape.heads) + "x" + std::to_string(shape.head_dim) +
           "_k" + std::to_string(shape.topk) + "_s" + std::to_string(shape.kvTokens()) + "_len" +
           std::to_string(shape.lengths) + "_type" + std::to_string(static_cast<int>(dtype)) + "_secondary" +
           std::to_string(static_cast<int>(secondary));
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, SparseAttnFwdIndexerTest,
    testing::Combine(testing::Values(ShapeParam{8, 8, 512}, ShapeParam{33, 8, 512}, ShapeParam{128, 16, 512}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16)),
    [](const testing::TestParamInfo<SparseAttnFwdIndexerTest::ParamType>& info) {
        return shapeName(std::get<0>(info.param), std::get<1>(info.param), std::get<2>(info.param));
    });

// BF16-only schedules. A short valid prefix bounds host-reference cost even for large classifier domains.
INSTANTIATE_TEST_SUITE_P(OptimizedShapeGrid, SparseAttnFwdIndexerTest,
                         testing::Values(std::make_tuple(ShapeParam{3, 64, 512, 128, 8, 512, true, 4, 64},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{3, 64, 512, 1024, 8, 512, true, 4, 512},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{3, 64, 512, 160, 8, 512, true, 4, 64},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{3, 64, 512, 256, 8, 512, false, 4, 64},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{3, 8, 576, 2048, 8, 512, true, 4, 512},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{3, 64, 512, 640, 8, 512, true, 4, 512},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16))),
                         [](const testing::TestParamInfo<SparseAttnFwdIndexerTest::ParamType>& info) {
                             return shapeName(
                                 std::get<0>(info.param), std::get<1>(info.param), std::get<2>(info.param));
                         });

}  // namespace
