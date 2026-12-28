// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// The sparse attention over the selections a row does not consume whole: topk_length cuts a row short
// while every slot holds a valid index, and -1 holes lie scattered through a row that has no lengths. The
// Python wrapper masks the slots past topk_length with -1 itself; the kernels honor the length and the -1
// alike, the generic Primitive against the host reference and every other one against the generic.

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

namespace fwd {
FTRAIN_TEST_PLAN_API(DSASparseAttnFwd);
}
namespace fwd_indexer {
FTRAIN_TEST_PLAN_API(DSASparseAttnFwdIndexer);
}
namespace bwd {
FTRAIN_TEST_PLAN_API(DSASparseAttnBwd);
}

// The budgets: the relative error covers FP32 reductions, the absolute one the near-zero outputs; the
// 16-bit storages add their rounding.
constexpr Tolerance kFp32{2e-4, 2e-5};
constexpr Tolerance kFp16{2e-2, 2e-3};
constexpr Tolerance kBf16{5e-2, 5e-3};

Tolerance budget(FTrainDataType type) {
    if (type == FTRAIN_DATA_TYPE_FP16) { return kFp16; }
    return type == FTRAIN_DATA_TYPE_BF16 ? kBf16 : kFp32;
}

// How a row's candidates drop out: by its length, or by -1 where a slot is unused.
enum class Selection { kLengths, kHoles };

constexpr std::int64_t kTokens      = 33;
constexpr std::int64_t kHeads       = 4;
constexpr std::int64_t kDim         = 128;
constexpr std::int64_t kKv          = 200;
constexpr std::int64_t kTopk        = 64;
constexpr std::int64_t kIndexerTopk = 16;

constexpr std::size_t kRows   = static_cast<std::size_t>(kTokens);
constexpr std::size_t kHeadsN = static_cast<std::size_t>(kHeads);
constexpr std::size_t kDimN   = static_cast<std::size_t>(kDim);

// The softmax over one row's entries for one head, the sink included.
struct Attention final {
    std::vector<float> exponentials;   // exp(logit - maximum) per entry
    std::vector<float> probabilities;  // over the entries, the sink's share left out
    float sink_share = 0;              // the sink's probability
    float maximum    = 0;              // the greatest logit
    float log_sum    = 0;              // the log of the entries' sum, the sink left out
};

// One call's host side: the inputs as the storages hold them, the entries each row consumes, and the
// outputs.
struct Problem final {
    std::vector<float> q, kv, attn_sink, dout;
    std::vector<std::vector<std::int32_t>> entries;
    std::vector<std::vector<std::int64_t>> slots;  // each entry's slot in its row
    std::vector<float> out, lse, max_logits, lse_indexer, dq, dkv, dsink;
    float scale = 0.125F;

    std::size_t queryAt(std::size_t row, std::size_t head, std::size_t d) const {
        return (row * kHeadsN + head) * kDimN + d;
    }
    std::size_t logitsAt(std::size_t row, std::size_t head) const { return row * kHeadsN + head; }
};

// The logits of one row over its entries, scaled.
std::vector<float> logitsOf(const Problem& p, std::size_t row, std::size_t head) {
    std::vector<float> logits(p.entries[row].size(), 0);
    for (std::size_t j = 0; j < logits.size(); ++j) {
        const std::size_t col = static_cast<std::size_t>(p.entries[row][j]);
        for (std::size_t d = 0; d < kDimN; ++d) { logits[j] += p.q[p.queryAt(row, head, d)] * p.kv[col * kDimN + d]; }
        logits[j] *= p.scale;
    }
    return logits;
}

Attention attend(const Problem& p, std::size_t row, std::size_t head) {
    Attention a;
    const std::vector<float> logits = logitsOf(p, row, head);
    a.maximum                       = -std::numeric_limits<float>::infinity();
    for (const float logit : logits) { a.maximum = std::max(a.maximum, logit); }
    const float sink    = std::exp(p.attn_sink[head] - a.maximum);
    float entries_total = 0;
    for (const float logit : logits) {
        a.exponentials.push_back(std::exp(logit - a.maximum));
        entries_total += a.exponentials.back();
    }
    for (const float exponential : a.exponentials) { a.probabilities.push_back(exponential / (sink + entries_total)); }
    a.sink_share = sink / (sink + entries_total);
    a.log_sum    = a.maximum + std::log(entries_total);
    return a;
}

void hostForward(Problem& p) {
    p.out.assign(kRows * kHeadsN * kDimN, 0);
    p.lse.assign(kRows * kHeadsN, 0);
    p.max_logits.assign(kRows * kHeadsN, 0);
    p.lse_indexer.assign(kRows * kHeadsN, 0);
    for (std::size_t row = 0; row < kRows; ++row) {
        for (std::size_t head = 0; head < kHeadsN; ++head) {
            const Attention a = attend(p, row, head);
            for (std::size_t j = 0; j < a.probabilities.size(); ++j) {
                const std::size_t col = static_cast<std::size_t>(p.entries[row][j]);
                for (std::size_t d = 0; d < kDimN; ++d) {
                    p.out[p.queryAt(row, head, d)] += a.probabilities[j] * p.kv[col * kDimN + d];
                }
            }
            p.lse[p.logitsAt(row, head)]        = a.log_sum;
            p.max_logits[p.logitsAt(row, head)] = a.maximum;
            // The indexer region's log-sum-exp: the sink plus the entries of the row's first kIndexerTopk
            // slots, holes included in the count.
            float indexer = std::exp(p.attn_sink[head] - a.maximum);
            for (std::size_t j = 0; j < a.exponentials.size() && p.slots[row][j] < kIndexerTopk; ++j) {
                indexer += a.exponentials[j];
            }
            p.lse_indexer[p.logitsAt(row, head)] = a.maximum + std::log(indexer);
        }
    }
}

// The backward of hostForward, its output read back as the storage holds it.
void hostBackward(Problem& p) {
    p.dq.assign(p.out.size(), 0);
    p.dkv.assign(static_cast<std::size_t>(kKv) * kDimN, 0);
    p.dsink.assign(kHeadsN, 0);
    for (std::size_t row = 0; row < kRows; ++row) {
        for (std::size_t head = 0; head < kHeadsN; ++head) {
            const Attention a = attend(p, row, head);
            float output_dot  = 0;
            for (std::size_t d = 0; d < kDimN; ++d) {
                output_dot += p.out[p.queryAt(row, head, d)] * p.dout[p.queryAt(row, head, d)];
            }
            p.dsink[head] -= a.sink_share * output_dot;
            for (std::size_t j = 0; j < a.probabilities.size(); ++j) {
                const std::size_t col = static_cast<std::size_t>(p.entries[row][j]);
                float dot             = 0;
                for (std::size_t d = 0; d < kDimN; ++d) {
                    dot += p.dout[p.queryAt(row, head, d)] * p.kv[col * kDimN + d];
                }
                const float ds = a.probabilities[j] * (dot - output_dot);
                for (std::size_t d = 0; d < kDimN; ++d) {
                    p.dq[p.queryAt(row, head, d)] += ds * p.kv[col * kDimN + d] * p.scale;
                    p.dkv[col * kDimN + d]        += a.probabilities[j] * p.dout[p.queryAt(row, head, d)] +
                                              ds * p.q[p.queryAt(row, head, d)] * p.scale;
                }
            }
        }
    }
}

// Everything one selection in one dtype reads and writes, with the references.
struct Call final {
    Problem host;
    std::vector<std::int32_t> topk_indices, topk_length;
    bool with_lengths = false;
    FTrainDataType type{};
    DeviceTensor q_device, kv_device, attn_sink_device, topk_indices_device, topk_length_device, dout_device;
    DeviceTensor out_device, lse_device, max_logits_device, lse_indexer_device;
    DeviceTensor dq_device, dkv_device, dsink_device;
    const FTrainTensor lengths_view;

    Call(Selection kind, FTrainDataType dtype)
        : with_lengths(kind == Selection::kLengths), type(dtype), q_device({static_cast<std::uint32_t>(kTokens),
                                                                            static_cast<std::uint32_t>(kHeads),
                                                                            static_cast<std::uint32_t>(kDim)},
                                                                           type),
          kv_device({static_cast<std::uint32_t>(kKv), static_cast<std::uint32_t>(kDim)}, type),
          attn_sink_device({static_cast<std::uint32_t>(kHeads)}, FTRAIN_DATA_TYPE_FP32),
          topk_indices_device({static_cast<std::uint32_t>(kTokens), static_cast<std::uint32_t>(kTopk)},
                              FTRAIN_DATA_TYPE_INT32),
          topk_length_device({static_cast<std::uint32_t>(kTokens)}, FTRAIN_DATA_TYPE_INT32),
          dout_device({static_cast<std::uint32_t>(kTokens),
                       static_cast<std::uint32_t>(kHeads),
                       static_cast<std::uint32_t>(kDim)},
                      type),
          out_device({static_cast<std::uint32_t>(kTokens),
                      static_cast<std::uint32_t>(kHeads),
                      static_cast<std::uint32_t>(kDim)},
                     type),
          lse_device({static_cast<std::uint32_t>(kTokens), static_cast<std::uint32_t>(kHeads)}, FTRAIN_DATA_TYPE_FP32),
          max_logits_device({static_cast<std::uint32_t>(kTokens), static_cast<std::uint32_t>(kHeads)},
                            FTRAIN_DATA_TYPE_FP32),
          lse_indexer_device({static_cast<std::uint32_t>(kTokens), static_cast<std::uint32_t>(kHeads)},
                             FTRAIN_DATA_TYPE_FP32),
          dq_device({static_cast<std::uint32_t>(kTokens),
                     static_cast<std::uint32_t>(kHeads),
                     static_cast<std::uint32_t>(kDim)},
                    type),
          dkv_device({static_cast<std::uint32_t>(kKv), static_cast<std::uint32_t>(kDim)}, type),
          dsink_device({static_cast<std::uint32_t>(kHeads)}, FTRAIN_DATA_TYPE_FP32),
          lengths_view(topk_length_device.view()) {
        // Deterministic bounded inputs in [-0.1, 0.1), the incoming gradient positive.
        Problem& p = host;
        p.q.assign(kRows * kHeadsN * kDimN, 0);
        for (std::size_t i = 0; i < p.q.size(); ++i) { p.q[i] = elementValue(i + 7919); }
        p.kv.assign(static_cast<std::size_t>(kKv) * kDimN, 0);
        for (std::size_t i = 0; i < p.kv.size(); ++i) { p.kv[i] = elementValue(i + 15838); }
        p.attn_sink.assign(kHeadsN, 0);
        for (std::size_t i = 0; i < p.attn_sink.size(); ++i) { p.attn_sink[i] = elementValue(i + 23757); }
        p.dout.assign(p.q.size(), 0);
        for (std::size_t i = 0; i < p.dout.size(); ++i) { p.dout[i] = elementValue(i + 31676) + 0.5F; }
        roundToStorage(p.q, type);
        roundToStorage(p.kv, type);
        roundToStorage(p.dout, type);

        // The selection. With lengths, every slot holds a valid index and the row consumes its first
        // topk_length ones: the kernel must go by the length alone. With holes, there are no lengths and
        // every fifth slot or so is -1.
        topk_indices.assign(kRows * static_cast<std::size_t>(kTopk), -1);
        topk_length.assign(kRows, static_cast<std::int32_t>(kTopk));
        p.entries.assign(kRows, {});
        p.slots.assign(kRows, {});
        for (std::int64_t row = 0; row < kTokens; ++row) {
            const std::int64_t length = 1 + (row * 13) % kTopk;
            for (std::int64_t j = 0; j < kTopk; ++j) {
                const bool hole  = kind == Selection::kHoles && (row + j) % 5 == 2;
                const auto index = static_cast<std::int32_t>((row * 7 + j * 3) % kKv);
                const std::size_t at =
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(kTopk) + static_cast<std::size_t>(j);
                if (hole) { continue; }
                topk_indices[at] = index;
                if (kind == Selection::kHoles || j < length) {
                    p.entries[static_cast<std::size_t>(row)].push_back(index);
                    p.slots[static_cast<std::size_t>(row)].push_back(j);
                }
            }
            topk_length[static_cast<std::size_t>(row)] = static_cast<std::int32_t>(length);
        }

        // The host reference consumes the same rounded values as the storages; the backward reads the
        // forward's output as the storage holds it.
        hostForward(p);
        roundToStorage(p.out, type);
        hostBackward(p);
        roundToStorage(p.dq, type);
        roundToStorage(p.dkv, type);

        q_device.setHost(p.q);
        kv_device.setHost(p.kv);
        attn_sink_device.setHost(p.attn_sink);
        topk_indices_device.setHost(topk_indices);
        topk_length_device.setHost(topk_length);
        out_device.setHost(p.out);
        lse_device.setHost(p.lse);
        dout_device.setHost(p.dout);
    }

    // The inputs the selection and the dtype share: q, kv, the sink and the indices, the lengths when
    // there are any.
    std::vector<DeviceTensor*> selectionInputs() {
        std::vector<DeviceTensor*> inputs{&q_device, &kv_device, &attn_sink_device, &topk_indices_device};
        if (with_lengths) { inputs.push_back(&topk_length_device); }
        return inputs;
    }
};

class TopkLengthTest : public testing::TestWithParam<std::tuple<Selection, FTrainDataType>> {};

std::string caseName(const testing::TestParamInfo<TopkLengthTest::ParamType>& info) {
    const std::string selection = std::get<0>(info.param) == Selection::kLengths ? "Lengths" : "Holes";
    return selection + std::to_string(static_cast<int>(std::get<1>(info.param)));
}

TEST_P(TopkLengthTest, ForwardMatchesHost) {
    Call call(std::get<0>(GetParam()), std::get<1>(GetParam()));
    PlanCase<fwd::PlanApi::Args> c;
    c.title   = "the selection";
    c.inputs  = call.selectionInputs();
    c.outputs = {&call.out_device, &call.lse_device};
    c.args    = [&] {
        fwd::PlanApi::Args args{};
        args.q             = call.q_device.view();
        args.kv            = call.kv_device.view();
        args.attn_sink     = call.attn_sink_device.view();
        args.topk_indices  = call.topk_indices_device.view();
        args.topk_length   = call.with_lengths ? &call.lengths_view : nullptr;
        args.out           = call.out_device.view();
        args.lse           = call.lse_device.view();
        args.softmax_scale = call.host.scale;
        return args;
    };
    c.expected.push_back({&call.out_device, encode(call.host.out, call.type), "out", budget(call.type), {}});
    c.expected.push_back(
        {&call.lse_device, encode(call.host.lse, FTRAIN_DATA_TYPE_FP32), "lse", budget(call.type), {}});
    checkPlan<fwd::PlanApi>(c);
}

TEST_P(TopkLengthTest, ForwardWithTheIndexerMatchesHost) {
    Call call(std::get<0>(GetParam()), std::get<1>(GetParam()));
    PlanCase<fwd_indexer::PlanApi::Args> c;
    c.title   = "the selection";
    c.inputs  = call.selectionInputs();
    c.outputs = {&call.out_device, &call.max_logits_device, &call.lse_device, &call.lse_indexer_device};
    c.args    = [&] {
        fwd_indexer::PlanApi::Args args{};
        args.q             = call.q_device.view();
        args.kv            = call.kv_device.view();
        args.attn_sink     = call.attn_sink_device.view();
        args.topk_indices  = call.topk_indices_device.view();
        args.topk_length   = call.with_lengths ? &call.lengths_view : nullptr;
        args.out           = call.out_device.view();
        args.max_logits    = call.max_logits_device.view();
        args.lse           = call.lse_device.view();
        args.lse_indexer   = call.lse_indexer_device.view();
        args.softmax_scale = call.host.scale;
        args.indexer_topk  = kIndexerTopk;
        return args;
    };
    const Tolerance main = budget(call.type);
    c.expected.push_back({&call.out_device, encode(call.host.out, call.type), "out", main, {}});
    c.expected.push_back(
        {&call.max_logits_device, encode(call.host.max_logits, FTRAIN_DATA_TYPE_FP32), "max_logits", main, {}});
    c.expected.push_back({&call.lse_device, encode(call.host.lse, FTRAIN_DATA_TYPE_FP32), "lse", main, {}});
    c.expected.push_back(
        {&call.lse_indexer_device, encode(call.host.lse_indexer, FTRAIN_DATA_TYPE_FP32), "lse_indexer", main, {}});
    checkPlan<fwd_indexer::PlanApi>(c);
}

TEST_P(TopkLengthTest, BackwardMatchesHost) {
    Call call(std::get<0>(GetParam()), std::get<1>(GetParam()));
    PlanCase<bwd::PlanApi::Args> c;
    c.title  = "the selection";
    c.inputs = call.selectionInputs();
    c.inputs.push_back(&call.out_device);
    c.inputs.push_back(&call.dout_device);
    c.inputs.push_back(&call.lse_device);
    c.outputs = {&call.dq_device, &call.dkv_device, &call.dsink_device};
    c.args    = [&] {
        bwd::PlanApi::Args args{};
        args.q             = call.q_device.view();
        args.kv            = call.kv_device.view();
        args.out           = call.out_device.view();
        args.dout          = call.dout_device.view();
        args.lse           = call.lse_device.view();
        args.attn_sink     = call.attn_sink_device.view();
        args.topk_indices  = call.topk_indices_device.view();
        args.topk_length   = call.with_lengths ? &call.lengths_view : nullptr;
        args.dq            = call.dq_device.view();
        args.dkv           = call.dkv_device.view();
        args.dsink         = call.dsink_device.view();
        args.softmax_scale = call.host.scale;
        return args;
    };
    const Tolerance main = budget(call.type);
    c.expected.push_back({&call.dq_device, encode(call.host.dq, call.type), "dq", main, {}});
    c.expected.push_back({&call.dkv_device, encode(call.host.dkv, call.type), "dkv", main, {}});
    c.expected.push_back({&call.dsink_device, encode(call.host.dsink, FTRAIN_DATA_TYPE_FP32), "dsink", main, {}});
    checkPlan<bwd::PlanApi>(c);
}

INSTANTIATE_TEST_SUITE_P(Selections, TopkLengthTest,
                         testing::Combine(testing::Values(Selection::kLengths, Selection::kHoles),
                                          testing::Values(FTRAIN_DATA_TYPE_FP32, FTRAIN_DATA_TYPE_FP16,
                                                          FTRAIN_DATA_TYPE_BF16)),
                         caseName);

}  // namespace
