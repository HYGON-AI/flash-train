// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The sparse attention backward against a host reference over a grid of shapes, every Primitive of the Plan.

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

FTRAIN_TEST_PLAN_API(DSASparseAttnBwd);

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
    std::int64_t topk         = 128;
    std::int64_t kv_tokens    = 0;
    std::int64_t value_dim    = 0;
    bool lengths              = true;
    std::int64_t valid_keys   = 0;
    std::int64_t indexer_topk = 32;

    std::int64_t valueDim() const { return value_dim ? value_dim : head_dim; }
    std::int64_t kvTokens() const { return kv_tokens ? kv_tokens : tokens; }
    std::int64_t validKeys() const { return valid_keys ? valid_keys : topk; }
};

// The stored log-sum-exp plays no part: the probabilities come from q and kv alone.
void hostSparseAttnBwd(const ShapeParam& shape, const std::vector<float>& q, const std::vector<float>& kv,
                       const std::vector<float>& out, const std::vector<float>& dout,
                       const std::vector<float>& attn_sink, const std::vector<std::int32_t>& topk_indices,
                       std::vector<float>& dq, std::vector<float>& dkv, std::vector<float>& dsink,
                       float softmax_scale) {
    std::fill(dq.begin(), dq.end(), 0);
    std::fill(dkv.begin(), dkv.end(), 0);
    std::fill(dsink.begin(), dsink.end(), 0);
    for (std::int64_t row = 0; row < shape.tokens; ++row) {
        for (std::int64_t h = 0; h < shape.heads; ++h) {
            std::vector<float> probabilities(shape.validKeys());
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::int64_t j = 0; j < shape.validKeys(); ++j) {
                float dot              = 0;
                const std::int64_t col = topk_indices[row * shape.topk + j];
                for (std::int64_t d = 0; d < shape.head_dim; ++d) {
                    dot += q[(row * shape.heads + h) * shape.head_dim + d] * kv[col * shape.head_dim + d];
                }
                const float logit = dot * softmax_scale;
                maximum           = std::max(maximum, logit);
                probabilities[j]  = logit;
            }
            float sum = 0;
            for (const float logit : probabilities) { sum += std::exp(logit - maximum); }
            const float with_sink = sum + std::exp(attn_sink[h] - maximum);
            for (std::int64_t j = 0; j < shape.validKeys(); ++j) {
                probabilities[j] = std::exp(probabilities[j] - maximum) / with_sink;
            }
            float output_dot = 0;
            for (std::int64_t d = 0; d < shape.valueDim(); ++d) {
                output_dot += out[(row * shape.heads + h) * shape.valueDim() + d] *
                              dout[(row * shape.heads + h) * shape.valueDim() + d];
            }
            dsink[h] -= std::exp(attn_sink[h] - maximum) / with_sink * output_dot;
            for (std::int64_t j = 0; j < shape.validKeys(); ++j) {
                const std::int64_t col = topk_indices[row * shape.topk + j];
                float dot              = 0;
                for (std::int64_t d = 0; d < shape.valueDim(); ++d) {
                    dot += dout[(row * shape.heads + h) * shape.valueDim() + d] * kv[col * shape.head_dim + d];
                }
                const float ds = probabilities[j] * (dot - output_dot);
                for (std::int64_t d = 0; d < shape.head_dim; ++d) {
                    dq[(row * shape.heads + h) * shape.head_dim + d] +=
                        ds * kv[col * shape.head_dim + d] * softmax_scale;
                    dkv[col * shape.head_dim + d] +=
                        (d < shape.valueDim() ? probabilities[j] * dout[(row * shape.heads + h) * shape.valueDim() + d]
                                              : 0.0F) +
                        ds * q[(row * shape.heads + h) * shape.head_dim + d] * softmax_scale;
                }
            }
        }
    }
}

class SparseAttnBwdTest : public testing::TestWithParam<std::tuple<ShapeParam, FTrainDataType, FTrainDataType>> {};

TEST_P(SparseAttnBwdTest, MatchesHostReference) {
    const auto params           = GetParam();
    const auto shape            = std::get<0>(params);
    const auto dtype            = std::get<1>(params);
    const auto secondary        = std::get<2>(params);
    const Tolerance main_budget = budget(dtype);
    // dQ is smaller than dKV for these bounded inputs; a tighter BF16 absolute budget stays meaningful.
    const Tolerance dq_budget{main_budget.rel, dtype == FTRAIN_DATA_TYPE_BF16 ? 1e-3 : main_budget.abs};
    const Tolerance dkv_budget = keyBudget(dtype, secondary);

    // Wider query and key magnitudes keep dQ above the storage error budget; positive incoming values avoid
    // cancellation of the probability products.
    std::vector<float> q(static_cast<std::size_t>(shape.tokens * shape.heads * shape.head_dim));
    for (std::size_t i = 0; i < q.size(); ++i) {
        q[i] = elementValue(i + 7919) * (dtype == FTRAIN_DATA_TYPE_FP32 ? 1.0F : 2.0F);
    }
    std::vector<float> kv(static_cast<std::size_t>(shape.kvTokens() * shape.head_dim));
    for (std::size_t i = 0; i < kv.size(); ++i) {
        kv[i] = elementValue(i + 15838) * (secondary == FTRAIN_DATA_TYPE_FP32 ? 1.0F : 2.0F);
    }
    std::vector<float> out(static_cast<std::size_t>(shape.tokens * shape.heads * shape.valueDim()));
    for (std::size_t i = 0; i < out.size(); ++i) { out[i] = elementValue(i + 23757); }
    std::vector<float> dout(static_cast<std::size_t>(shape.tokens * shape.heads * shape.valueDim()));
    for (std::size_t i = 0; i < dout.size(); ++i) {
        dout[i] = elementValue(i + 31676) + (dtype == FTRAIN_DATA_TYPE_FP32 ? 0.0F : 1.0F);
    }
    std::vector<float> lse(static_cast<std::size_t>(shape.tokens * shape.heads));
    for (std::size_t i = 0; i < lse.size(); ++i) { lse[i] = elementValue(i + 39595); }
    std::vector<float> attn_sink(static_cast<std::size_t>(shape.heads));
    for (std::size_t i = 0; i < attn_sink.size(); ++i) { attn_sink[i] = elementValue(i + 47514); }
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
    const float softmax_scale = 0.125F;

    // The host reference consumes the same rounded values as the storages.
    for (auto* values : {&q, &out, &dout}) { roundToStorage(*values, dtype); }
    for (auto* values : {&kv}) { roundToStorage(*values, secondary); }

    // The forward pass the backward comes from: its outputs and log-sum-exp, from the rounded inputs.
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
            std::vector<float> value(static_cast<std::size_t>(shape.valueDim()), 0);
            for (std::int64_t j = 0; j < shape.validKeys(); ++j) {
                for (std::int64_t d = 0; d < shape.valueDim(); ++d) {
                    value[d] += probabilities[j] * kv[topk_indices[row * shape.topk + j] * shape.head_dim + d];
                }
            }
            lse[row * shape.heads + h] = maximum + std::log(sum);
            for (std::int64_t d = 0; d < shape.valueDim(); ++d) {
                out[(row * shape.heads + h) * shape.valueDim() + d] = value[d];
            }
        }
    }

    for (auto* values : {&q, &out, &dout}) { roundToStorage(*values, dtype); }
    for (auto* values : {&kv}) { roundToStorage(*values, secondary); }

    std::vector<float> dq(static_cast<std::size_t>(shape.tokens * shape.heads * shape.head_dim));
    std::vector<float> dkv(static_cast<std::size_t>(shape.kvTokens() * shape.head_dim));
    std::vector<float> dsink(static_cast<std::size_t>(shape.heads));
    hostSparseAttnBwd(shape, q, kv, out, dout, attn_sink, topk_indices, dq, dkv, dsink, softmax_scale);
    roundToStorage(dq, dtype);
    roundToStorage(dkv, secondary);

    DeviceTensor q_device({static_cast<std::uint32_t>(shape.tokens),
                           static_cast<std::uint32_t>(shape.heads),
                           static_cast<std::uint32_t>(shape.head_dim)},
                          dtype);
    DeviceTensor kv_device({static_cast<std::uint32_t>(shape.kvTokens()), static_cast<std::uint32_t>(shape.head_dim)},
                           secondary);
    DeviceTensor out_device({static_cast<std::uint32_t>(shape.tokens),
                             static_cast<std::uint32_t>(shape.heads),
                             static_cast<std::uint32_t>(shape.valueDim())},
                            dtype);
    DeviceTensor dout_device({static_cast<std::uint32_t>(shape.tokens),
                              static_cast<std::uint32_t>(shape.heads),
                              static_cast<std::uint32_t>(shape.valueDim())},
                             dtype);
    DeviceTensor lse_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.heads)},
                            FTRAIN_DATA_TYPE_FP32);
    DeviceTensor attn_sink_device({static_cast<std::uint32_t>(shape.heads)}, FTRAIN_DATA_TYPE_FP32);
    DeviceTensor topk_indices_device({static_cast<std::uint32_t>(shape.tokens), static_cast<std::uint32_t>(shape.topk)},
                                     FTRAIN_DATA_TYPE_INT32);
    DeviceTensor topk_length_device({static_cast<std::uint32_t>(shape.tokens)}, FTRAIN_DATA_TYPE_INT32);
    DeviceTensor dq_device({static_cast<std::uint32_t>(shape.tokens),
                            static_cast<std::uint32_t>(shape.heads),
                            static_cast<std::uint32_t>(shape.head_dim)},
                           dtype);
    DeviceTensor dkv_device({static_cast<std::uint32_t>(shape.kvTokens()), static_cast<std::uint32_t>(shape.head_dim)},
                            secondary);
    DeviceTensor dsink_device({static_cast<std::uint32_t>(shape.heads)}, FTRAIN_DATA_TYPE_FP32);
    q_device.setHost(q);
    kv_device.setHost(kv);
    out_device.setHost(out);
    dout_device.setHost(dout);
    lse_device.setHost(lse);
    attn_sink_device.setHost(attn_sink);
    topk_indices_device.setHost(topk_indices);
    topk_length_device.setHost(topk_length);
    // A pointer member of the Args must outlive checkPlan's use of the returned Args.
    const FTrainTensor topk_length_view = topk_length_device.view();

    PlanCase<PlanApi::Args> c;
    c.title   = "the shape grid";
    c.inputs  = {&q_device,
                 &kv_device,
                 &out_device,
                 &dout_device,
                 &lse_device,
                 &attn_sink_device,
                 &topk_indices_device,
                 &topk_length_device};
    c.outputs = {&dq_device, &dkv_device, &dsink_device};
    c.args    = [&] {
        PlanApi::Args args{};
        args.q             = q_device.view();
        args.kv            = kv_device.view();
        args.out           = out_device.view();
        args.dout          = dout_device.view();
        args.lse           = lse_device.view();
        args.attn_sink     = attn_sink_device.view();
        args.topk_indices  = topk_indices_device.view();
        args.topk_length   = shape.lengths ? &topk_length_view : nullptr;
        args.dq            = dq_device.view();
        args.dkv           = dkv_device.view();
        args.dsink         = dsink_device.view();
        args.softmax_scale = softmax_scale;
        return args;
    };
    c.expected.push_back({&dq_device, encode(dq, dtype), "dq", dq_budget, {}});
    c.expected.push_back({&dkv_device, encode(dkv, secondary), "dkv", dkv_budget, {}});
    c.expected.push_back({&dsink_device, encode(dsink, FTRAIN_DATA_TYPE_FP32), "dsink", main_budget, {}});
    checkPlan<PlanApi>(c);
}

std::string shapeName(const ShapeParam& shape, FTrainDataType dtype, FTrainDataType secondary) {
    return std::to_string(shape.tokens) + "x" + std::to_string(shape.heads) + "x" + std::to_string(shape.head_dim) +
           "_k" + std::to_string(shape.topk) + "_s" + std::to_string(shape.kvTokens()) + "_len" +
           std::to_string(shape.lengths) + "_type" + std::to_string(static_cast<int>(dtype)) + "_secondary" +
           std::to_string(static_cast<int>(secondary));
}

INSTANTIATE_TEST_SUITE_P(
    ShapeGrid, SparseAttnBwdTest,
    testing::Combine(testing::Values(ShapeParam{8, 8, 512}, ShapeParam{33, 8, 512}, ShapeParam{128, 16, 512}),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16),
                     testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16, FTRAIN_DATA_TYPE_BF16)),
    [](const testing::TestParamInfo<SparseAttnBwdTest::ParamType>& info) {
        return shapeName(std::get<0>(info.param), std::get<1>(info.param), std::get<2>(info.param));
    });

// BF16-only schedules. A short valid prefix bounds host-reference cost even for large classifier domains.
INSTANTIATE_TEST_SUITE_P(OptimizedShapeGrid, SparseAttnBwdTest,
                         testing::Values(std::make_tuple(ShapeParam{3, 64, 512, 256, 8, 512, true, 4},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{3, 128, 512, 256, 8, 512, true, 4},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{3, 32, 576, 128, 8, 512, true, 4},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{256, 64, 512, 128, 8, 512, true, 4},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{2048, 64, 512, 128, 129, 512, true, 4},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{2048, 64, 512, 128, 128, 512, true, 4},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{4096, 64, 512, 1152, 5120, 512, true, 4},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{4096, 32, 576, 2048, 4096, 512, true, 4},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16)),
                                         std::make_tuple(ShapeParam{4096, 64, 576, 2048, 4096, 512, true, 4},
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16),
                                                         static_cast<FTrainDataType>(FTRAIN_DATA_TYPE_BF16))),
                         [](const testing::TestParamInfo<SparseAttnBwdTest::ParamType>& info) {
                             return shapeName(
                                 std::get<0>(info.param), std::get<1>(info.param), std::get<2>(info.param));
                         });

}  // namespace
