// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>

#include "flash_train/error.hpp"
#include "flash_train/op/dsa.hpp"
#include "flash_train/common.hpp"

namespace {

// The Indexer forward's name: in the selection cache and at the head of its messages.
constexpr const char* kDSAIndexerFwd = "DSAIndexerFwd";

std::uint64_t elementBytes(FTrainDataType type) noexcept {
    switch (type) {
        case FTRAIN_DATA_TYPE_FP64:
        case FTRAIN_DATA_TYPE_INT64:
        case FTRAIN_DATA_TYPE_UINT64: return 8;
        case FTRAIN_DATA_TYPE_FP32:
        case FTRAIN_DATA_TYPE_INT32:
        case FTRAIN_DATA_TYPE_UINT32: return 4;
        case FTRAIN_DATA_TYPE_FP16:
        case FTRAIN_DATA_TYPE_BF16:
        case FTRAIN_DATA_TYPE_INT16:
        case FTRAIN_DATA_TYPE_UINT16: return 2;
        default: return 1;
    }
}

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSAIndexerFwd, name);
        }
        bytes *= dim;
    }
}

// Appends value's decimal digits to text.
void appendNumber(std::string& text, std::uint64_t value) {
    char digits[20];
    const auto end = std::to_chars(digits, digits + sizeof(digits), value);
    text.append(digits, static_cast<std::size_t>(end.ptr - digits));
}

}  // namespace

namespace ftrain {
namespace dsa {

IndexerFwdProblem::IndexerFwdProblem(const FTrainDSAIndexerFwdArgs& args)
    : q_(args.q), k_(args.k), w_(args.w), scores_(args.scores), ratio_(args.ratio), sm_scale_(args.sm_scale) {
    const FTrainTensor* const tensors[4] = {&q_, &k_, &w_, &scores_};
    const char* const names[4]           = {"q", "k", "w", "scores"};
    for (std::size_t index = 0; index < 4; ++index) {
        FTRAIN_REQUIRE(ftrain::dataTypeToText(tensors[index]->data_type) != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s has an invalid data type %u",
                       kDSAIndexerFwd,
                       names[index],
                       static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }
    FTRAIN_REQUIRE(
        q_.num_dims == 4, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: q must be (B,Sq,Hq,D), got %s", kDSAIndexerFwd, q_);
    FTRAIN_REQUIRE(k_.num_dims == 4 && k_.dims[2] == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: k must be (B,Sk,1,D), got %s",
                   kDSAIndexerFwd,
                   k_);
    FTRAIN_REQUIRE(
        w_.num_dims == 3, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: w must be (B,Sq,Hq), got %s", kDSAIndexerFwd, w_);
    FTRAIN_REQUIRE(scores_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: scores must be (B,Sq,Sk), got %s",
                   kDSAIndexerFwd,
                   scores_);
    FTRAIN_REQUIRE(k_.dims[0] == q_.dims[0] && k_.dims[3] == q_.dims[3],
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: k %s does not match q %s in batch and head dimension",
                   kDSAIndexerFwd,
                   k_,
                   q_);
    FTRAIN_REQUIRE(w_.dims[0] == q_.dims[0] && w_.dims[1] == q_.dims[1] && w_.dims[2] == q_.dims[2],
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: w %s does not match q %s in batch, query length and heads",
                   kDSAIndexerFwd,
                   w_,
                   q_);
    FTRAIN_REQUIRE(scores_.dims[0] == q_.dims[0] && scores_.dims[1] == q_.dims[1] && scores_.dims[2] == k_.dims[1],
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: scores %s does not match q %s and k %s in batch, query length and key length",
                   kDSAIndexerFwd,
                   scores_,
                   q_,
                   k_);
    FTRAIN_REQUIRE(scores_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: scores must be FP32, got %s",
                   kDSAIndexerFwd,
                   scores_);
    FTRAIN_REQUIRE(ratio_ >= 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ratio must be at least 1, got %lld",
                   kDSAIndexerFwd,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(std::isfinite(sm_scale_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: sm_scale must be finite, got %g",
                   kDSAIndexerFwd,
                   static_cast<double>(sm_scale_));
}

std::string IndexerFwdProblem::getKey() const {
    std::string key;
    key.reserve(160);
    const FTrainTensor* const tensors[4] = {&q_, &k_, &w_, &scores_};
    const char* const names[4]           = {"q", "k", "w", "scores"};
    for (std::size_t index = 0; index < 4; ++index) {
        const FTrainTensor& tensor  = *tensors[index];
        key                        += names[index];
        key                        += '=';
        key                        += ftrain::dataTypeToText(tensor.data_type);
        key                        += '[';
        for (std::uint32_t dim = 0; dim < tensor.num_dims; ++dim) {
            if (dim != 0) { key += ','; }
            appendNumber(key, tensor.dims[dim]);
        }
        key += "] mem=";
        appendNumber(key, tensor.memory != nullptr);
        key += " align=";
        appendNumber(key, reinterpret_cast<std::uintptr_t>(tensor.memory) & 15);
        key += "; ";
    }
    key += "ratio=";
    appendNumber(key, static_cast<std::uint64_t>(ratio_));
    return key;
}

Handle::Selection selectIndexerFwd(const IndexerFwdProblem& problem) {
    Handle::Selection selection;
    if (GenericIndexerFwd::supports(problem)) { selection.push_back(kIndexerFwdGeneric); }
    if (OptimizedIndexerFwd::supports(problem)) { selection.push_back(kIndexerFwdOptimized); }
    return selection;
}

std::unique_ptr<Primitive> makeIndexerFwd(uint32_t implementation, const IndexerFwdProblem& problem) {
    switch (implementation) {
        case kIndexerFwdGeneric: return std::make_unique<GenericIndexerFwd>(problem);
        case kIndexerFwdOptimized: return std::make_unique<OptimizedIndexerFwd>(problem);
        default:
            FTRAIN_THROW(
                FTRAIN_STATUS_INTERNAL_ERROR, "%s: there is no implementation %u", kDSAIndexerFwd, implementation);
    }
}

}  // namespace dsa
}  // namespace ftrain

FTrainDSAIndexerFwdPlanStruct::FTrainDSAIndexerFwdPlanStruct(const FTrainDSAIndexerFwdArgs& args) {
    const ftrain::dsa::IndexerFwdProblem problem{args};
    const ftrain::Handle::Key key                      = problem.getKey();
    std::optional<ftrain::Handle::Selection> selection = ftrain::getGlobalHandle().find(kDSAIndexerFwd, key);
    if (!selection) {
        selection = ftrain::dsa::selectIndexerFwd(problem);
        if (!selection->empty()) { ftrain::getGlobalHandle().store(kDSAIndexerFwd, key, *selection); }
    }
    primitives.reserve(selection->size());
    for (const uint32_t implementation : *selection) {
        primitives.push_back(ftrain::dsa::makeIndexerFwd(implementation, problem));
    }
}
