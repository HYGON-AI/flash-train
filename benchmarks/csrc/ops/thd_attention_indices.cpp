// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <climits>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <flash_train/flash_train.h>

#include "op.hpp"

namespace ftrain_bench {
namespace {

std::vector<std::int32_t> makePrefix(int64_t rows, int64_t sequences) {
    std::vector<std::int32_t> prefix(sequences + 1);
    for (int64_t i = 0; i <= sequences; ++i) { prefix[i] = static_cast<std::int32_t>(2 * rows * i / sequences); }
    return prefix;
}

struct ThdAttentionIndicesSession final : OpSession {
    ThdAttentionIndicesSession(int64_t rows, int64_t window, int64_t sequences, FTrainNumericType precision) {
        static constexpr int64_t empty_shape = 0;
        views_.fill(
            {nullptr, &empty_shape, nullptr, 1, FTRAIN_NUMERIC_TYPE_UINT8, FTRAIN_INDEX_TYPE_CONTINUOUS, false});
        auto prefix = makePrefix(rows, sequences);
        if (precision == FTRAIN_NUMERIC_TYPE_INT64) {
            const std::vector<std::int64_t> wide(prefix.begin(), prefix.end());
            setBuffer(0, {sequences + 1}, precision, sizeof(std::int64_t), wide.data());
        } else {
            setBuffer(0, {sequences + 1}, precision, sizeof(std::int32_t), prefix.data());
        }
        setBuffer(5, {rows, window}, FTRAIN_NUMERIC_TYPE_INT32, sizeof(std::int32_t));
        setBuffer(6, {rows}, FTRAIN_NUMERIC_TYPE_INT32, sizeof(std::int32_t));
        geometry_ = {rows, window - 1, window, 0, 0, 0, 0, 0};
        for (std::size_t i = 0; i < geometry_.size(); ++i) {
            views_[10 + i] = {
                &geometry_[i], nullptr, nullptr, 0, FTRAIN_NUMERIC_TYPE_INT64, FTRAIN_INDEX_TYPE_CONTINUOUS, true};
        }
        for (std::size_t i = 0; i < modes_.size(); ++i) {
            views_[18 + i] = {&modes_[i], nullptr, nullptr, 0, FTRAIN_NUMERIC_TYPE_UINT8, FTRAIN_INDEX_TYPE_CONTINUOUS,
                              true};
        }
    }

    ~ThdAttentionIndicesSession() override {
        for (const auto& view : views_) {
            if (!view.is_host_memory && view.memory) { (void)hipFree(view.memory); }
        }
    }

    void runConvenience(hipStream_t stream) override {
        checkFtrain(ftrainThdAttentionIndices(views_[0], views_[1], views_[2], views_[3], views_[4], views_[5],
                                              views_[6], views_[7], views_[8], views_[9], views_[10], views_[11],
                                              views_[12], views_[13], views_[14], views_[15], views_[16], views_[17],
                                              views_[18], views_[19], views_[20], views_[21], stream),
                    "ftrainThdAttentionIndices");
    }

    void buildPattern(FTrainPattern pattern) override {
        for (auto& id : ids_) { checkFtrain(ftrainPatternAddTensor(pattern, &id), "add thd_attention_indices tensor"); }
        checkFtrain(ftrainPatternAddThdAttentionIndices(pattern, &operation_, ids_[0], ids_[1], ids_[2], ids_[3],
                                                        ids_[4], ids_[5], ids_[6], ids_[7], ids_[8], ids_[9], ids_[10],
                                                        ids_[11], ids_[12], ids_[13], ids_[14], ids_[15], ids_[16],
                                                        ids_[17], ids_[18], ids_[19], ids_[20], ids_[21]),
                    "add thd_attention_indices");
    }

    void bindArgs(FTrainArgs args) override {
        for (std::size_t i = 0; i < views_.size(); ++i) {
            checkFtrain(ftrainArgsSetTensor(args, ids_[i], views_[i]), "set thd_attention_indices tensor");
        }
        checkFtrain(ftrainArgsSetThdAttentionIndices(args, operation_), "set thd_attention_indices attributes");
    }

  private:
    void setBuffer(std::size_t port, std::vector<int64_t> dims, FTrainNumericType type, std::size_t element_bytes,
                   const void* initial = nullptr) {
        auto bytes = element_bytes;
        for (const auto dim : dims) {
            const auto extent = static_cast<std::size_t>(dim);
            require(bytes <= std::numeric_limits<std::size_t>::max() / extent, "THD buffer exceeds size_t");
            bytes *= extent;
        }
        void* memory = nullptr;
        checkHip(hipMalloc(&memory, bytes), "allocate THD buffer");
        if (initial) {
            checkHip(hipMemcpy(memory, initial, bytes, hipMemcpyHostToDevice), "copy THD prefix");
        } else {
            checkHip(hipMemset(memory, 0, bytes), "initialize THD buffer");
        }
        auto& shape  = dims_[port];
        shape        = std::move(dims);
        views_[port] = {
            memory, shape.data(), nullptr, static_cast<std::uint8_t>(shape.size()), type, FTRAIN_INDEX_TYPE_CONTINUOUS,
            false};
    }

    std::array<FTrainStorageView, 22> views_{};
    std::array<std::vector<int64_t>, 10> dims_;
    std::array<FTrainTensorId, 22> ids_{};
    std::array<std::int64_t, 8> geometry_{};
    std::array<std::uint8_t, 4> modes_{0, 1, 0, 0};
    FTrainThdAttentionIndicesOpId operation_{};
};

struct ThdAttentionIndicesCase final : OpCase {
    const char* name() const override { return "thd_attention_indices"; }
    const char* shapeGrammar() const override { return "rows,window,sequences"; }
    const char* convenienceImpl() const override { return "ftrainThdAttentionIndices"; }
    std::vector<std::pair<std::string, FTrainNumericType>> precisions() const override {
        return {
            {"int32", FTRAIN_NUMERIC_TYPE_INT32},
            {"int64", FTRAIN_NUMERIC_TYPE_INT64}
        };
    }

    std::unique_ptr<OpSession> create(const std::vector<int64_t>& shape, FTrainNumericType precision) const override {
        require(shape.size() == 3 && shape[0] >= 1 && shape[0] <= (INT_MAX - 4) / 2 && shape[1] >= 1 &&
                    shape[1] <= INT_MAX && shape[2] >= 1 && shape[2] <= shape[0] * 2,
                "THD layout expects positive dimensions and sequences within the global row count");
        return std::make_unique<ThdAttentionIndicesSession>(shape[0], shape[1], shape[2], precision);
    }
};

const bool kRegistered = [] {
    registerOp(std::make_unique<ThdAttentionIndicesCase>());
    return true;
}();

}  // namespace
}  // namespace ftrain_bench
