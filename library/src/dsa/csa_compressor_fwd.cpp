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
#include "flash_train/dsa/csa_compressor_fwd.hpp"
#include "flash_train/dsa/csa_compressor_fwd/bf16_csa_compressor_fwd.hpp"
#include "flash_train/dsa/csa_compressor_fwd/generic_csa_compressor_fwd.hpp"

namespace {

// The CSA compressor forward's name: at the head of its messages.
constexpr const char* kDSACSACompressorFwd = "DSACSACompressorFwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSACSACompressorFwd, name);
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

CSACompressorFwdProblem::CSACompressorFwdProblem(const FTrainDSACSACompressorFwdArgs& args, const Device& device,
                                                 const Restrictions& restrictions)
    : kv_(args.kv), score_(args.score), ape_(args.ape), cu_seqlens_(args.cu_seqlens),
      cu_seqlens_comp_(args.cu_seqlens_comp), compressed_(args.compressed), ratio_(args.ratio),
      head_dim_(args.head_dim), coff_(args.coff), total_comp_(args.total_comp), device_(device),
      restrictions_(restrictions) {
    const FTrainTensor* const tensors[6] = {&kv_, &score_, &ape_, &cu_seqlens_, &cu_seqlens_comp_, &compressed_};
    const char* const names[6]           = {"kv", "score", "ape", "cu_seqlens", "cu_seqlens_comp", "compressed"};
    for (std::size_t index = 0; index < 6; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSACSACompressorFwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSACSACompressorFwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(kv_.data_type == FTRAIN_DATA_TYPE_BF16,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: kv must be BF16, got %s",
                   kDSACSACompressorFwd,
                   kv_);
    FTRAIN_REQUIRE(score_.data_type == FTRAIN_DATA_TYPE_BF16,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: score must be BF16, got %s",
                   kDSACSACompressorFwd,
                   score_);
    FTRAIN_REQUIRE(ape_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ape must be FP32, got %s",
                   kDSACSACompressorFwd,
                   ape_);
    FTRAIN_REQUIRE(cu_seqlens_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens must be INT32, got %s",
                   kDSACSACompressorFwd,
                   cu_seqlens_);
    FTRAIN_REQUIRE(cu_seqlens_comp_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_comp must be INT32, got %s",
                   kDSACSACompressorFwd,
                   cu_seqlens_comp_);
    FTRAIN_REQUIRE(compressed_.data_type == FTRAIN_DATA_TYPE_BF16,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: compressed must be BF16, got %s",
                   kDSACSACompressorFwd,
                   compressed_);

    FTRAIN_REQUIRE(ratio_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ratio must be positive, got %lld",
                   kDSACSACompressorFwd,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(kv_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: kv must be (T,coff*head_dim), got %s",
                   kDSACSACompressorFwd,
                   kv_);
    FTRAIN_REQUIRE(score_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: score must be (T,coff*head_dim), got %s",
                   kDSACSACompressorFwd,
                   score_);
    FTRAIN_REQUIRE(ape_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ape must be (ratio,coff*head_dim), got %s",
                   kDSACSACompressorFwd,
                   ape_);
    FTRAIN_REQUIRE(cu_seqlens_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens must be (B+1), got %s",
                   kDSACSACompressorFwd,
                   cu_seqlens_);
    FTRAIN_REQUIRE(cu_seqlens_comp_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_comp must be (B+1), got %s",
                   kDSACSACompressorFwd,
                   cu_seqlens_comp_);
    FTRAIN_REQUIRE(compressed_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: compressed must be (total_comp,head_dim), got %s",
                   kDSACSACompressorFwd,
                   compressed_);
    FTRAIN_REQUIRE(!(head_dim_ <= 0 || total_comp_ < 0),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: head_dim must be positive and total_comp non-negative",
                   kDSACSACompressorFwd);
    FTRAIN_REQUIRE(coff_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: coff must be positive, got %lld",
                   kDSACSACompressorFwd,
                   static_cast<long long>(coff_));
    FTRAIN_REQUIRE(head_dim_ <= std::numeric_limits<std::int64_t>::max() / coff_,
                   FTRAIN_STATUS_OVERFLOW,
                   "%s: coff * head_dim overflows int64_t",
                   kDSACSACompressorFwd);
    const std::int64_t width = coff_ * head_dim_;
    FTRAIN_REQUIRE(static_cast<int64_t>(kv_.dims[1]) == width,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kDSACSACompressorFwd,
                   "kv");
    FTRAIN_REQUIRE(sameShape(score_, kv_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: score must have kv's shape, got %s and %s",
                   kDSACSACompressorFwd,
                   score_,
                   kv_);
    FTRAIN_REQUIRE(static_cast<int64_t>(ape_.dims[0]) == ratio_,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of ape must be ratio, got %s and %lld",
                   kDSACSACompressorFwd,
                   ape_,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(static_cast<int64_t>(ape_.dims[1]) == width,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kDSACSACompressorFwd,
                   "ape");
    FTRAIN_REQUIRE(static_cast<int64_t>(compressed_.dims[1]) == head_dim_,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of compressed must be head_dim, got %s and %lld",
                   kDSACSACompressorFwd,
                   compressed_,
                   static_cast<long long>(head_dim_));
    FTRAIN_REQUIRE(static_cast<int64_t>(compressed_.dims[0]) == total_comp_,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of compressed must be total_comp, got %s and %lld",
                   kDSACSACompressorFwd,
                   compressed_,
                   static_cast<long long>(total_comp_));
    FTRAIN_REQUIRE(static_cast<int64_t>(cu_seqlens_.dims[0]) == static_cast<int64_t>(cu_seqlens_comp_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of cu_seqlens must equal dimension 0 of cu_seqlens_comp, got %s and %s",
                   kDSACSACompressorFwd,
                   cu_seqlens_,
                   cu_seqlens_comp_);
    FTRAIN_REQUIRE(static_cast<int64_t>(cu_seqlens_.dims[0]) >= 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens must hold at least two entries",
                   kDSACSACompressorFwd);
}

bool CSACompressorFwdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    if (ratio_ > limit) { return false; }
    if (head_dim_ > limit) { return false; }
    if (coff_ > limit) { return false; }
    if (total_comp_ > limit) { return false; }
    for (const FTrainTensor* tensor : {&kv_, &score_, &ape_, &cu_seqlens_, &cu_seqlens_comp_, &compressed_}) {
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

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const CSACompressorFwdProblem& problem) {
    const FTrainDataType first = problem.getKvDataType();
    if (first == problem.getScoreDataType() && (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the CSA compressor forward: the entry points a Plan takes it through.
struct CSACompressorFwdPrimMeta final {
    bool (*isApplicable)(const CSACompressorFwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const CSACompressorFwdProblem& problem);
};

// The Meta of TImpl, an implementation of the CSA compressor forward: it has a static isApplicable(const
// CSACompressorFwdProblem&) and a constructor from const CSACompressorFwdProblem&.
template<typename TImpl>
CSACompressorFwdPrimMeta makeCSACompressorFwdPrimMeta() {
    return CSACompressorFwdPrimMeta{[](const CSACompressorFwdProblem& problem) { return TImpl::isApplicable(problem); },
                                    [](const CSACompressorFwdProblem& problem) -> std::unique_ptr<Primitive> {
                                        return std::make_unique<TImpl>(problem);
                                    }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerCSACompressorFwdPrim(std::map<std::string, CSACompressorFwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeCSACompressorFwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSACSACompressorFwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the CSA compressor forward, in develop's registration order.
std::map<std::string, CSACompressorFwdPrimMeta> registerAllPrims() {
    std::map<std::string, CSACompressorFwdPrimMeta> result;
    registerCSACompressorFwdPrim<Bf16CSACompressorFwd>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdCachedCapacity2>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdCachedCapacity8>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdCachedCapacity16>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdCachedCapacity32>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdCachedCapacity64>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdTiledCapacity128>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdTiledCapacity160>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdTiledCapacity256>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdTiledCapacity256Dim16>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdTiledCapacity256Dim8>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdTiledCapacity256Dim4>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdCached>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdTiled>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdR128>(result);
    registerCSACompressorFwdPrim<Bf16CSACompressorFwdR128WindowMajor>(result);
    return result;
}

// Every registered implementation of the CSA compressor forward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, CSACompressorFwdPrimMeta> all_prims = registerAllPrims();

// develop's CSACompressorFwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain,
// its preferred implementation first.
std::vector<std::string> findCandidates(const CSACompressorFwdProblem& problem) {
    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16 || problem.getKvDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getScoreDataType() != FTRAIN_DATA_TYPE_BF16) {
        return {};
    }
    const char* base     = "CSACompressorFwd";
    const auto preferred = [&] {
        if (problem.getRatio() == 128 && (problem.getHeadDim() == 128 || problem.getHeadDim() == 512)) {
            return problem.getHeadDim() == 512 && problem.getCoff() == 1 ? std::string("R128WindowMajor")
                                                                         : std::string("R128");
        }
        if (problem.getRatio() == 128 && problem.getCoff() == 2 && problem.getHeadDim() >= 256 &&
            problem.getTotalCompressed() >= 64) {
            return std::string("");
        }
        return problem.getRatio() * problem.getCoff() <= 64 ? std::string("Cached") : std::string("Tiled");
    }();
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"", "Cached", "Tiled", "R128", "R128WindowMajor"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    // Preserve the established algorithm order, resolving its former internal schedule here.
    const auto algorithms = candidates;
    candidates.clear();
    const auto append = [&](const std::string& name) {
        if (std::find(candidates.begin(), candidates.end(), name) == candidates.end()) candidates.push_back(name);
    };
    const auto window  = problem.getRatio() * problem.getCoff();
    const auto resolve = [&](std::string name) {
        if (name == std::string(base) + "Cached") {
            const int capacity = window <= 2    ? 2
                                 : window <= 4  ? 4
                                 : window <= 8  ? 8
                                 : window <= 16 ? 16
                                 : window <= 32 ? 32
                                                : 64;
            if (capacity != 4) name += "Capacity" + std::to_string(capacity);
        } else if (name == std::string(base) + "Tiled") {
            const int capacity = window <= 64 ? 64 : window <= 128 ? 128 : window <= 160 ? 160 : 256;
            if (capacity != 64) name += "Capacity" + std::to_string(capacity);
        }
        return name;
    };
    for (const auto& algorithm : algorithms) append(resolve(algorithm));
    for (const char* suffix : {"Cached",
                               "Tiled",
                               "CachedCapacity8",
                               "CachedCapacity16",
                               "CachedCapacity32",
                               "CachedCapacity64",
                               "TiledCapacity128",
                               "TiledCapacity160",
                               "TiledCapacity256",
                               "TiledCapacity256Dim16",
                               "TiledCapacity256Dim8",
                               "TiledCapacity256Dim4"})
        append(std::string(base) + suffix);

    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const CSACompressorFwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const CSACompressorFwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSACSACompressorFwdPlanStruct::FTrainDSACSACompressorFwdPlanStruct(const FTrainDSACSACompressorFwdArgs& args) {
    const ftrain::dsa::CSACompressorFwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericCSACompressorFwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSACSACompressorFwd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::dsa::GenericCSACompressorFwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericCSACompressorFwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSACSACompressorFwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
