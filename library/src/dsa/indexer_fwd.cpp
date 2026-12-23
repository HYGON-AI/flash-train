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
#include <string_view>
#include <vector>

#include "flash_train/common.hpp"
#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/handle.hpp"
#include "flash_train/dsa/indexer_fwd.hpp"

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
    : IndexerFwdProblem(args, ftrain::currentDevice()) {}

IndexerFwdProblem::IndexerFwdProblem(const FTrainDSAIndexerFwdArgs& args, ftrain::Device device)
    : q_(args.q), k_(args.k), w_(args.w), scores_(args.scores), ratio_(args.ratio), sm_scale_(args.sm_scale),
      device_(device) {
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

bool IndexerFwdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    if (ratio_ > limit) { return false; }
    for (const FTrainTensor* tensor : {&q_, &k_, &w_, &scores_}) {
        std::uint64_t count = 1;
        for (std::uint32_t index = 0; index < tensor->num_dims; ++index) {
            const std::uint32_t dim = tensor->dims[index];
            if (dim > static_cast<std::uint32_t>(limit)) { return false; }
            if (dim != 0 && count > static_cast<std::uint64_t>(limit) / dim) { return false; }
            count *= dim;
        }
    }
    return true;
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
    key += "; arch=";
    key += device_.arch;
    key += "; shm=";
    appendNumber(key, device_.shared_memory);
    return key;
}

namespace {

// The names of the BF16 implementations in the order that follows the preferred one.
constexpr std::string_view kBf16Names[] = {"Bf16IndexerFwdMultiQuery",
                                           "Bf16IndexerFwdTransposed",
                                           "Bf16IndexerFwd",
                                           "Bf16IndexerFwdLargeD",
                                           "Bf16IndexerFwdHoisted",
                                           "Bf16IndexerFwdPrefetch",
                                           "Bf16IndexerFwdScoreRing"};

// The name of the BF16 implementation the call's shape favors.
std::string_view preferredBf16Name(const IndexerFwdProblem& problem) noexcept {
    const std::uint32_t heads        = problem.getQueryHeads();
    const std::uint32_t head_dim     = problem.getHeadDim();
    const std::uint32_t query_length = problem.getQueryLength();
    if (head_dim == 128 && (heads == 16 || heads == 32 || heads == 64)) {
        return (heads == 32 || heads == 64) && query_length >= 512 ? "Bf16IndexerFwdTransposed"
                                                                   : "Bf16IndexerFwdMultiQuery";
    }
    if (heads > 64 || head_dim > 128 || (heads <= 4 && query_length >= 4096)) { return "Bf16IndexerFwdLargeD"; }
    if (heads <= 64 && heads % 16 == 0 && (head_dim == 64 || head_dim == 128) && problem.getKeyLength() >= 256) {
        return "Bf16IndexerFwdPrefetch";
    }
    return "Bf16IndexerFwd";
}

// The names of the call's dtype chain in their preference order: the generic one, then for BF16
// ports the preferred one and the other BF16 ones.
std::vector<std::string_view> findCandidateNames(const IndexerFwdProblem& problem) {
    std::vector<std::string_view> candidates{"GenericIndexerFwd"};
    const FTrainDataType q_type = problem.getQ().data_type;
    if (q_type == FTRAIN_DATA_TYPE_BF16 && problem.getK().data_type == FTRAIN_DATA_TYPE_BF16 &&
        problem.getW().data_type == FTRAIN_DATA_TYPE_BF16) {
        const std::string_view preferred = preferredBf16Name(problem);
        candidates.push_back(preferred);
        for (const std::string_view name : kBf16Names) {
            if (name != preferred) { candidates.push_back(name); }
        }
    } else if (problem.getK().data_type == q_type && problem.getW().data_type == q_type) {
        if (q_type == FTRAIN_DATA_TYPE_FP16) {
            candidates.push_back("Fp16IndexerFwd");
        } else if (q_type == FTRAIN_DATA_TYPE_FP32) {
            candidates.push_back("Fp32IndexerFwd");
        }
    } else {
        candidates.push_back("MixedFp32IndexerFwd");
    }
    return candidates;
}

}  // namespace

const IndexerFwdMetaTable& indexerFwdMetas() {
    ftrain::Handle& handle = ftrain::getGlobalHandle();
    if (const void* table = handle.findOp(kDSAIndexerFwd)) { return *static_cast<const IndexerFwdMetaTable*>(table); }
    static const IndexerFwdMetaTable table = [] {
        IndexerFwdMetaTable table;
        return table;
    }();
    handle.registerOp(kDSAIndexerFwd, &table);
    return table;
}

const IndexerFwdMeta* IndexerFwdMetaTable::find(std::string_view name) const noexcept {
    for (const IndexerFwdMeta& meta : metas_) {
        if (name == meta.name) { return &meta; }
    }
    return nullptr;
}

// The names of the implementations that support problem, the generic one first and then the MMAC
// ones of their dtype chain ranked by shape; empty when none does. Only when no candidate
// supports the call does every implementation follow in registration order.
ftrain::Handle::Selection selectIndexerFwd(const IndexerFwdProblem& problem) {
    const IndexerFwdMetaTable& table = indexerFwdMetas();
    ftrain::Handle::Selection selected;
    for (const std::string_view name : findCandidateNames(problem)) {
        const IndexerFwdMeta* meta = table.find(name);
        if (meta != nullptr && meta->isApplicable(problem)) { selected.push_back(meta->name); }
    }
    if (selected.empty()) {
        for (const IndexerFwdMeta& meta : table.all()) {
            if (meta.isApplicable(problem)) { selected.push_back(meta.name); }
        }
    }
    return selected;
}

// The implementations selected for problem, as the Handle has them cached under the call's key; a
// key without a cached selection gets it selected and stored. Empty when none supports the call.
ftrain::Handle::Selection cachedIndexerFwdSelection(const IndexerFwdProblem& problem) {
    ftrain::Handle& handle        = ftrain::getGlobalHandle();
    const ftrain::Handle::Key key = problem.getKey();
    if (std::optional<ftrain::Handle::Selection> cached = handle.find(kDSAIndexerFwd, key)) { return *cached; }
    const ftrain::Handle::Selection selection = selectIndexerFwd(problem);
    handle.store(kDSAIndexerFwd, key, selection);
    return selection;
}

}  // namespace dsa
}  // namespace ftrain

FTrainDSAIndexerFwdPlanStruct::FTrainDSAIndexerFwdPlanStruct(const FTrainDSAIndexerFwdArgs& args) {
    const ftrain::dsa::IndexerFwdProblem problem{args};
    const ftrain::dsa::IndexerFwdMetaTable& table = ftrain::dsa::indexerFwdMetas();
    const ftrain::Handle::Selection selection     = ftrain::dsa::cachedIndexerFwdSelection(problem);
    primitives.reserve(selection.size());
    names.reserve(selection.size());
    for (const char* name : selection) {
        const ftrain::dsa::IndexerFwdMeta* meta = table.find(name);
        if (meta == nullptr) {
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "%s: no implementation is named %s", kDSAIndexerFwd, name);
        }
        names.push_back(name);
        primitives.push_back(meta->makePrimitive(problem));
    }
}
