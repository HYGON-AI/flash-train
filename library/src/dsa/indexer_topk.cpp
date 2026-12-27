// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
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
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/indexer_topk.hpp"
#include "flash_train/dsa/indexer_topk/fp32_indexer_topk.hpp"
#include "flash_train/dsa/indexer_topk/generic_indexer_topk.hpp"

namespace {

// The Indexer top-K's name: at the head of its messages.
constexpr const char* kDSAIndexerTopK = "DSAIndexerTopK";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSAIndexerTopK, name);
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

IndexerTopKProblem::IndexerTopKProblem(const FTrainDSAIndexerTopKArgs& args, const Device& device,
                                       const Restrictions& restrictions)
    : input_values_(args.input_values), seq_lens_(args.seq_lens), out_indices_(args.out_indices),
      out_values_(args.out_values), top_k_(args.top_k), next_n_(args.next_n), order_values_(args.order_values),
      device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[4] = {&input_values_, &seq_lens_, &out_indices_, out_values_};
    const char* const names[4]           = {"input_values", "seq_lens", "out_indices", "out_values"};
    for (std::size_t index = 0; index < 4; ++index) {
        if (tensors[index] == nullptr) { continue; }
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSAIndexerTopK,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSAIndexerTopK,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(input_values_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: input_values must be FP32, got %s",
                   kDSAIndexerTopK,
                   input_values_);
    FTRAIN_REQUIRE(seq_lens_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: seq_lens must be INT32, got %s",
                   kDSAIndexerTopK,
                   seq_lens_);
    FTRAIN_REQUIRE(out_indices_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: out_indices must be INT32, got %s",
                   kDSAIndexerTopK,
                   out_indices_);
    if (out_values_ != nullptr) {
        FTRAIN_REQUIRE((*out_values_).data_type == FTRAIN_DATA_TYPE_FP32,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: out_values must be FP32, got %s",
                       kDSAIndexerTopK,
                       (*out_values_));
    }

    FTRAIN_REQUIRE(input_values_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: input_values must be (R,C), got %s",
                   kDSAIndexerTopK,
                   input_values_);
    FTRAIN_REQUIRE(seq_lens_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: seq_lens must be rank one with at least ceil(R / next_n) entries, got %s",
                   kDSAIndexerTopK,
                   seq_lens_);
    FTRAIN_REQUIRE(out_indices_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: out_indices must be (R,top_k), got %s",
                   kDSAIndexerTopK,
                   out_indices_);
    FTRAIN_REQUIRE(out_values_ == nullptr || (*out_values_).num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: out_values must be (R,top_k), got %s",
                   kDSAIndexerTopK,
                   (*out_values_));
    FTRAIN_REQUIRE(top_k_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: top_k must be positive, got %lld",
                   kDSAIndexerTopK,
                   static_cast<long long>(top_k_));
    FTRAIN_REQUIRE(next_n_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: next_n must be positive, got %lld",
                   kDSAIndexerTopK,
                   static_cast<long long>(next_n_));
    FTRAIN_REQUIRE(static_cast<int64_t>(out_indices_.dims[0]) == static_cast<int64_t>(input_values_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of out_indices must equal dimension 0 of input_values, got %s and %s",
                   kDSAIndexerTopK,
                   out_indices_,
                   input_values_);
    FTRAIN_REQUIRE(static_cast<int64_t>(out_indices_.dims[1]) == top_k_,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of out_indices must be top_k, got %s and %lld",
                   kDSAIndexerTopK,
                   out_indices_,
                   static_cast<long long>(top_k_));
    FTRAIN_REQUIRE(out_values_ == nullptr || sameShape((*out_values_), out_indices_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: out_values must have out_indices's shape, got %s and %s",
                   kDSAIndexerTopK,
                   (*out_values_),
                   out_indices_);
    const std::int64_t request_stride = next_n_;
    const std::int64_t needed         = static_cast<int64_t>(input_values_.dims[0]) / request_stride +
                                (static_cast<int64_t>(input_values_.dims[0]) % request_stride != 0);
    FTRAIN_REQUIRE(static_cast<int64_t>(seq_lens_.dims[0]) >= needed,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: seq_lens holds %lld entries but %lld requests need %lld",
                   kDSAIndexerTopK,
                   static_cast<long long>(static_cast<int64_t>(seq_lens_.dims[0])),
                   static_cast<long long>(static_cast<int64_t>(input_values_.dims[0])),
                   static_cast<long long>(needed));
    FTRAIN_REQUIRE(static_cast<int64_t>(input_values_.dims[1]) != 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: input_values must hold at least one column",
                   kDSAIndexerTopK);
}

bool IndexerTopKProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    if (top_k_ > limit) { return false; }
    if (next_n_ > limit) { return false; }
    for (const FTrainTensor* tensor : {&input_values_, &seq_lens_, &out_indices_, out_values_}) {
        if (tensor == nullptr) { continue; }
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

// The Meta of an implementation of the Indexer top-K: the entry points a Plan takes it through.
struct IndexerTopKPrimMeta final {
    bool (*isApplicable)(const IndexerTopKProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const IndexerTopKProblem& problem);
};

// The Meta of TImpl, an implementation of the Indexer top-K: it has a static isApplicable(const
// IndexerTopKProblem&) and a constructor from const IndexerTopKProblem&.
template<typename TImpl>
IndexerTopKPrimMeta makeIndexerTopKPrimMeta() {
    return IndexerTopKPrimMeta{[](const IndexerTopKProblem& problem) { return TImpl::isApplicable(problem); },
                               [](const IndexerTopKProblem& problem) -> std::unique_ptr<Primitive> {
                                   return std::make_unique<TImpl>(problem);
                               }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerIndexerTopKPrim(std::map<std::string, IndexerTopKPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeIndexerTopKPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSAIndexerTopK: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the Indexer top-K, in develop's registration order.
std::map<std::string, IndexerTopKPrimMeta> registerAllPrims() {
    std::map<std::string, IndexerTopKPrimMeta> result;
    registerIndexerTopKPrim<Fp32IndexerTopKStreaming>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKOrderedUInt>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKGroupedAll>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKGroupedRadix>(result);
    registerIndexerTopKPrim<Fp32IndexerTopK>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKSize4>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKSize8>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKSize16>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKSize32>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKSize64>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKSize128>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKSize256>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKSize512>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKWideRadixCapacity16>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKWideRadixCapacity32>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKWideRadixCapacity64>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKWideRadix>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKRadix1024>(result);
    registerIndexerTopKPrim<Fp32IndexerTopKOrderedRows>(result);
    return result;
}

// Every registered implementation of the Indexer top-K by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, IndexerTopKPrimMeta> all_prims = registerAllPrims();

// develop's IndexerTopKRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain, its
// preferred implementation first.
std::vector<std::string> findCandidates(const IndexerTopKProblem& problem) {
    if (problem.getNumColumns() > 16384) { return {"IndexerTopKStreaming"}; }
    const char* base = "IndexerTopK";
    const auto preferred =
        !problem.getOrderValues() && problem.getOutValuesMemory() == nullptr && problem.getNumColumns() >= 1024 &&
                problem.getTopK() >= static_cast<std::int64_t>(problem.getNumColumns()) && problem.getTopK() % 4 == 0
            ? std::string("GroupedAll")
        : (problem.getOrderValues() &&
           ((problem.getNumColumns() == 4096 && problem.getTopK() > 1024 && problem.getTopK() <= 2048) ||
            ((problem.getNumColumns() == 1024 || problem.getNumColumns() == 2048) && problem.getTopK() == 512)))
            ? std::string("OrderedUInt")
        : (!problem.getOrderValues() && problem.getNumColumns() == 4096 && problem.getTopK() == 2048 &&
           problem.getNextN() == 1)
            ? std::string("GroupedRadix")
        : (problem.getNumColumns() > 1024 || (problem.getNumColumns() == 1024 && problem.getTopK() <= 512) ||
           (problem.getNumColumns() > 512 && problem.getTopK() > 1024))
            ? std::string("WideRadix")
            : (problem.getNumColumns() > 512 && problem.getTopK() < 1024 ? std::string("Radix1024") : std::string(""));
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"OrderedUInt", "GroupedAll", "GroupedRadix", "", "WideRadix", "Radix1024"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    // Preserve the established algorithm order, resolving its former internal schedule here.
    const auto algorithms = candidates;
    candidates.clear();
    const auto append = [&](const std::string& name) {
        if (std::find(candidates.begin(), candidates.end(), name) == candidates.end()) candidates.push_back(name);
    };
    const auto columns = static_cast<std::int64_t>(problem.getNumColumns());
    const auto resolve = [&](std::string name) {
        if (name == base) {
            int size = 4;
            while (size < columns && size < 1024) size <<= 1;
            if (size != 1024) name += "Size" + std::to_string(size);
        } else if (name == std::string(base) + "WideRadix") {
            const int capacity = columns <= 2048 ? 8 : columns <= 4096 ? 16 : columns <= 8192 ? 32 : 64;
            if (capacity != 8) name += "Capacity" + std::to_string(capacity);
        }
        return name;
    };
    if (problem.supportsOrderedRows() && columns > 4 && supportsArchitecture(problem.getDevice().arch)) {
        if (preferred == "GroupedAll") append("IndexerTopKGroupedAll");
        append("IndexerTopKOrderedRows");
    }
    for (const auto& algorithm : algorithms) append(resolve(algorithm));
    append(base);
    for (const char* suffix : {"Size4",
                               "Size8",
                               "Size16",
                               "Size32",
                               "Size64",
                               "Size128",
                               "Size256",
                               "Size512",
                               "WideRadix",
                               "WideRadixCapacity16",
                               "WideRadixCapacity32",
                               "WideRadixCapacity64"})
        append(std::string(base) + suffix);
    append("IndexerTopKOrderedRows");

    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const IndexerTopKProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const IndexerTopKProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSAIndexerTopKPlanStruct::FTrainDSAIndexerTopKPlanStruct(const FTrainDSAIndexerTopKArgs& args) {
    const ftrain::dsa::IndexerTopKProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericIndexerTopK::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSAIndexerTopK: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::dsa::GenericIndexerTopK::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericIndexerTopK>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSAIndexerTopK: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
