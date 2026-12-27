// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "flash_train/common.hpp"
#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/restrict.hpp"
#include "flash_train/dsa/compactify.hpp"
#include "flash_train/dsa/compactify/int32_compactify.hpp"
#include "flash_train/dsa/compactify/generic_compactify.hpp"

namespace {

// The compactify's name: at the head of its messages.
constexpr const char* kDSACompactify = "DSACompactify";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSACompactify, name);
        }
        bytes *= dim;
    }
}

// Whether two Tensors have the same shape.
bool sameShape(const FTrainTensor& a, const FTrainTensor& b) {
    if (a.num_dims != b.num_dims) { return false; }
    for (std::uint32_t index = 0; index < a.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        if (a.dims[index] != b.dims[index]) { return false; }
    }
    return true;
}

}  // namespace

namespace ftrain {
namespace dsa {

CompactifyProblem::CompactifyProblem(const FTrainDSACompactifyArgs& args, const Device& device,
                                     const Restrictions& restrictions)
    : indices_(args.indices), output_(args.output), topk_length_(args.topk_length), device_(device),
      restrictions_(restrictions) {
    const FTrainTensor* const tensors[3] = {&indices_, &output_, &topk_length_};
    const char* const names[3]           = {"indices", "output", "topk_length"};
    for (std::size_t index = 0; index < 3; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSACompactify,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSACompactify,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(indices_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: indices must be INT32, got %s",
                   kDSACompactify,
                   indices_);
    FTRAIN_REQUIRE(output_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: output must be INT32, got %s",
                   kDSACompactify,
                   output_);
    FTRAIN_REQUIRE(topk_length_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_length must be INT32, got %s",
                   kDSACompactify,
                   topk_length_);

    FTRAIN_REQUIRE(indices_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: indices must be (n_rows,topk), got %s",
                   kDSACompactify,
                   indices_);
    FTRAIN_REQUIRE(output_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: output must be (n_rows,topk), got %s",
                   kDSACompactify,
                   output_);
    FTRAIN_REQUIRE(topk_length_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: topk_length must be (n_rows), got %s",
                   kDSACompactify,
                   topk_length_);
    FTRAIN_REQUIRE(sameShape(output_, indices_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: output must have indices's shape, got %s and %s",
                   kDSACompactify,
                   output_,
                   indices_);
    FTRAIN_REQUIRE(static_cast<int64_t>(topk_length_.dims[0]) == static_cast<int64_t>(indices_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of topk_length must equal dimension 0 of indices, got %s and %s",
                   kDSACompactify,
                   topk_length_,
                   indices_);
}

bool CompactifyProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    for (const FTrainTensor* tensor : {&indices_, &output_, &topk_length_}) {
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

// The parallel scatter requires disjoint continuous storage, including lengths.
bool CompactifyProblem::hasOverlappingBuffers() const noexcept {
    const auto overlaps = [](const FTrainTensor& a, const FTrainTensor& b) {
        std::uint64_t a_bytes = ftrain::elementBytes(a.data_type);
        std::uint64_t b_bytes = ftrain::elementBytes(b.data_type);
        // The constructor has already checked these products for overflow.
        for (std::uint32_t index = 0; index < a.num_dims; ++index) { a_bytes *= a.dims[index]; }
        for (std::uint32_t index = 0; index < b.num_dims; ++index) { b_bytes *= b.dims[index]; }
        if (a_bytes == 0 || b_bytes == 0) { return false; }
        const auto a_begin = reinterpret_cast<std::uintptr_t>(a.memory);
        const auto b_begin = reinterpret_cast<std::uintptr_t>(b.memory);
        // Subtract the lower address instead of forming potentially overflowing end pointers.
        return a_begin <= b_begin ? b_begin - a_begin < a_bytes : a_begin - b_begin < b_bytes;
    };
    return overlaps(indices_, output_) || overlaps(indices_, topk_length_) || overlaps(output_, topk_length_);
}

// The Meta of an implementation of the compactify: the entry points a Plan takes it through.
struct CompactifyPrimMeta final {
    bool (*isApplicable)(const CompactifyProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const CompactifyProblem& problem);
};

// The Meta of TImpl, an implementation of the compactify: it has a static isApplicable(const
// CompactifyProblem&) and a constructor from const CompactifyProblem&.
template<typename TImpl>
CompactifyPrimMeta makeCompactifyPrimMeta() {
    return CompactifyPrimMeta{[](const CompactifyProblem& problem) { return TImpl::isApplicable(problem); },
                              [](const CompactifyProblem& problem) -> std::unique_ptr<Primitive> {
                                  return std::make_unique<TImpl>(problem);
                              }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerCompactifyPrim(std::map<std::string, CompactifyPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeCompactifyPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSACompactify: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the compactify, in develop's registration order.
std::map<std::string, CompactifyPrimMeta> registerAllPrims() {
    std::map<std::string, CompactifyPrimMeta> result;
    registerCompactifyPrim<Int32Compactify>(result);
    registerCompactifyPrim<Int32CompactifyLarge>(result);
    return result;
}

// Every registered implementation of the compactify by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, CompactifyPrimMeta> all_prims = registerAllPrims();

// develop's CompactifyRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain, its
// preferred implementation first.
std::vector<std::string> findCandidates(const CompactifyProblem& problem) {
    const char* base = "Compactify";
    const auto preferred =
        (problem.getSelectionWidth() > 256 || (problem.getSelectionWidth() == 256 && problem.getNumRows() >= 4096))
            ? std::string("Large")
            : std::string("");
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"", "Large"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const CompactifyProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const CompactifyProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSACompactifyPlanStruct::FTrainDSACompactifyPlanStruct(const FTrainDSACompactifyArgs& args) {
    const ftrain::dsa::CompactifyProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericCompactify::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSACompactify: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::dsa::GenericCompactify::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericCompactify>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSACompactify: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
