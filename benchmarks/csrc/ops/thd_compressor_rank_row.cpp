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

struct ThdCompressorRankRowSession final : OpSession {
    ThdCompressorRankRowSession(int64_t rows, int64_t map_rows, int64_t sequences, FTrainNumericType) {
        auto prefix = makePrefix(rows, sequences);
        std::vector<std::int32_t> compressed(prefix.size());
        for (std::size_t i = 1; i < prefix.size(); ++i) {
            compressed[i] = compressed[i - 1] + (prefix[i] - prefix[i - 1]) / 2;
        }
        setBuffer(0, {sequences + 1}, FTRAIN_NUMERIC_TYPE_INT32, sizeof(std::int32_t), prefix.data());
        setBuffer(1, {sequences + 1}, FTRAIN_NUMERIC_TYPE_INT32, sizeof(std::int32_t), compressed.data());
        setBuffer(2, {map_rows}, FTRAIN_NUMERIC_TYPE_INT32, sizeof(std::int32_t));
        geometry_ = {rows, 2, 2, 1, rows / 2 + 2};
        for (std::size_t i = 0; i < geometry_.size(); ++i) {
            views_[3 + i] = {
                &geometry_[i], nullptr, nullptr, 0, FTRAIN_NUMERIC_TYPE_INT64, FTRAIN_INDEX_TYPE_CONTINUOUS, true};
        }
    }

    ~ThdCompressorRankRowSession() override {
        for (const auto& view : views_) {
            if (!view.is_host_memory && view.memory) { (void)hipFree(view.memory); }
        }
    }

    void runConvenience(hipStream_t stream) override {
        checkFtrain(ftrainThdCompressorRankRow(views_[0], views_[1], views_[2], views_[3], views_[4], views_[5],
                                               views_[6], views_[7], stream),
                    "ftrainThdCompressorRankRow");
    }

    void buildPattern(FTrainPattern pattern) override {
        for (auto& id : ids_) {
            checkFtrain(ftrainPatternAddTensor(pattern, &id), "add thd_compressor_rank_row tensor");
        }
        checkFtrain(ftrainPatternAddThdCompressorRankRow(pattern, &operation_, ids_[0], ids_[1], ids_[2], ids_[3],
                                                         ids_[4], ids_[5], ids_[6], ids_[7]),
                    "add thd_compressor_rank_row");
    }

    void bindArgs(FTrainArgs args) override {
        for (std::size_t i = 0; i < views_.size(); ++i) {
            checkFtrain(ftrainArgsSetTensor(args, ids_[i], views_[i]), "set thd_compressor_rank_row tensor");
        }
        checkFtrain(ftrainArgsSetThdCompressorRankRow(args, operation_), "set thd_compressor_rank_row attributes");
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

    std::array<FTrainStorageView, 8> views_{};
    std::array<std::vector<int64_t>, 3> dims_;
    std::array<FTrainTensorId, 8> ids_{};
    std::array<std::int64_t, 5> geometry_{};
    FTrainThdCompressorRankRowOpId operation_{};
};

struct ThdCompressorRankRowCase final : OpCase {
    const char* name() const override { return "thd_compressor_rank_row"; }
    const char* shapeGrammar() const override { return "rows,map_rows,sequences"; }
    const char* convenienceImpl() const override { return "ftrainThdCompressorRankRow"; }
    std::vector<std::pair<std::string, FTrainNumericType>> precisions() const override {
        return {
            {"int32", FTRAIN_NUMERIC_TYPE_INT32}
        };
    }

    std::unique_ptr<OpSession> create(const std::vector<int64_t>& shape, FTrainNumericType precision) const override {
        require(shape.size() == 3 && shape[0] >= 1 && shape[0] <= (INT_MAX - 4) / 2 && shape[1] >= 1 &&
                    shape[1] <= INT_MAX && shape[2] >= 1 && shape[2] <= shape[0] * 2,
                "THD layout expects positive dimensions and sequences within the global row count");
        return std::make_unique<ThdCompressorRankRowSession>(shape[0], shape[1], shape[2], precision);
    }
};

const bool kRegistered = [] {
    registerOp(std::make_unique<ThdCompressorRankRowCase>());
    return true;
}();

}  // namespace
}  // namespace ftrain_bench
