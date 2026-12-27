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
#include "flash_train/dsa/csa_compressor_bwd.hpp"
#include "flash_train/dsa/csa_compressor_bwd/bf16_csa_compressor_bwd.hpp"
#include "flash_train/dsa/csa_compressor_bwd/generic_csa_compressor_bwd.hpp"

namespace {

// The CSA compressor backward's name: at the head of its messages.
constexpr const char* kDSACSACompressorBwd = "DSACSACompressorBwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSACSACompressorBwd, name);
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

CSACompressorBwdProblem::CSACompressorBwdProblem(const FTrainDSACSACompressorBwdArgs& args, const Device& device,
                                                 const Restrictions& restrictions)
    : kv_(args.kv), score_(args.score), ape_(args.ape), cu_seqlens_(args.cu_seqlens),
      cu_seqlens_comp_(args.cu_seqlens_comp), grad_compressed_(args.grad_compressed), grad_kv_(args.grad_kv),
      grad_score_(args.grad_score), grad_ape_(args.grad_ape), ratio_(args.ratio), head_dim_(args.head_dim),
      coff_(args.coff), device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[9] = {
        &kv_, &score_, &ape_, &cu_seqlens_, &cu_seqlens_comp_, &grad_compressed_, &grad_kv_, &grad_score_, &grad_ape_};
    const char* const names[9] = {
        "kv", "score", "ape", "cu_seqlens", "cu_seqlens_comp", "grad_compressed", "grad_kv", "grad_score", "grad_ape"};
    for (std::size_t index = 0; index < 9; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSACSACompressorBwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSACSACompressorBwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(kv_.data_type == FTRAIN_DATA_TYPE_BF16,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: kv must be BF16, got %s",
                   kDSACSACompressorBwd,
                   kv_);
    FTRAIN_REQUIRE(score_.data_type == FTRAIN_DATA_TYPE_BF16,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: score must be BF16, got %s",
                   kDSACSACompressorBwd,
                   score_);
    FTRAIN_REQUIRE(ape_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ape must be FP32, got %s",
                   kDSACSACompressorBwd,
                   ape_);
    FTRAIN_REQUIRE(cu_seqlens_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens must be INT32, got %s",
                   kDSACSACompressorBwd,
                   cu_seqlens_);
    FTRAIN_REQUIRE(cu_seqlens_comp_.data_type == FTRAIN_DATA_TYPE_INT32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_comp must be INT32, got %s",
                   kDSACSACompressorBwd,
                   cu_seqlens_comp_);
    FTRAIN_REQUIRE(grad_compressed_.data_type == FTRAIN_DATA_TYPE_BF16,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_compressed must be BF16, got %s",
                   kDSACSACompressorBwd,
                   grad_compressed_);
    FTRAIN_REQUIRE(grad_kv_.data_type == FTRAIN_DATA_TYPE_BF16,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_kv must be BF16, got %s",
                   kDSACSACompressorBwd,
                   grad_kv_);
    FTRAIN_REQUIRE(grad_score_.data_type == FTRAIN_DATA_TYPE_BF16,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_score must be BF16, got %s",
                   kDSACSACompressorBwd,
                   grad_score_);
    FTRAIN_REQUIRE(grad_ape_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_ape must be FP32, got %s",
                   kDSACSACompressorBwd,
                   grad_ape_);

    FTRAIN_REQUIRE(ratio_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ratio must be positive, got %lld",
                   kDSACSACompressorBwd,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(kv_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: kv must be (T,coff*head_dim), got %s",
                   kDSACSACompressorBwd,
                   kv_);
    FTRAIN_REQUIRE(score_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: score must be (T,coff*head_dim), got %s",
                   kDSACSACompressorBwd,
                   score_);
    FTRAIN_REQUIRE(ape_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ape must be (ratio,coff*head_dim), got %s",
                   kDSACSACompressorBwd,
                   ape_);
    FTRAIN_REQUIRE(cu_seqlens_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens must be (B+1), got %s",
                   kDSACSACompressorBwd,
                   cu_seqlens_);
    FTRAIN_REQUIRE(cu_seqlens_comp_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_comp must be (B+1), got %s",
                   kDSACSACompressorBwd,
                   cu_seqlens_comp_);
    FTRAIN_REQUIRE(grad_compressed_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_compressed must be (total_comp,head_dim), got %s",
                   kDSACSACompressorBwd,
                   grad_compressed_);
    FTRAIN_REQUIRE(grad_kv_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_kv must be (T,coff*head_dim), got %s",
                   kDSACSACompressorBwd,
                   grad_kv_);
    FTRAIN_REQUIRE(grad_score_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_score must be (T,coff*head_dim), got %s",
                   kDSACSACompressorBwd,
                   grad_score_);
    FTRAIN_REQUIRE(grad_ape_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_ape must be (ratio,coff*head_dim), got %s",
                   kDSACSACompressorBwd,
                   grad_ape_);
    FTRAIN_REQUIRE(head_dim_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: head_dim must be positive, got %lld",
                   kDSACSACompressorBwd,
                   static_cast<long long>(head_dim_));
    FTRAIN_REQUIRE(coff_ > 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: coff must be positive, got %lld",
                   kDSACSACompressorBwd,
                   static_cast<long long>(coff_));
    FTRAIN_REQUIRE(head_dim_ <= std::numeric_limits<std::int64_t>::max() / coff_,
                   FTRAIN_STATUS_OVERFLOW,
                   "%s: coff * head_dim overflows int64_t",
                   kDSACSACompressorBwd);
    const std::int64_t width = coff_ * head_dim_;
    FTRAIN_REQUIRE(static_cast<int64_t>(kv_.dims[1]) == width,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kDSACSACompressorBwd,
                   "kv");
    FTRAIN_REQUIRE(sameShape(score_, kv_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: score must have kv's shape, got %s and %s",
                   kDSACSACompressorBwd,
                   score_,
                   kv_);
    FTRAIN_REQUIRE(sameShape(grad_kv_, kv_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_kv must have kv's shape, got %s and %s",
                   kDSACSACompressorBwd,
                   grad_kv_,
                   kv_);
    FTRAIN_REQUIRE(sameShape(grad_score_, kv_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_score must have kv's shape, got %s and %s",
                   kDSACSACompressorBwd,
                   grad_score_,
                   kv_);
    FTRAIN_REQUIRE(static_cast<int64_t>(ape_.dims[0]) == ratio_,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of ape must be ratio, got %s and %lld",
                   kDSACSACompressorBwd,
                   ape_,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(static_cast<int64_t>(ape_.dims[1]) == width,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kDSACSACompressorBwd,
                   "ape");
    FTRAIN_REQUIRE(sameShape(grad_ape_, ape_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_ape must have ape's shape, got %s and %s",
                   kDSACSACompressorBwd,
                   grad_ape_,
                   ape_);
    FTRAIN_REQUIRE(static_cast<int64_t>(grad_compressed_.dims[1]) == head_dim_,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of grad_compressed must be head_dim, got %s and %lld",
                   kDSACSACompressorBwd,
                   grad_compressed_,
                   static_cast<long long>(head_dim_));
    FTRAIN_REQUIRE(static_cast<int64_t>(cu_seqlens_.dims[0]) == static_cast<int64_t>(cu_seqlens_comp_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of cu_seqlens must equal dimension 0 of cu_seqlens_comp, got %s and %s",
                   kDSACSACompressorBwd,
                   cu_seqlens_,
                   cu_seqlens_comp_);
    FTRAIN_REQUIRE(static_cast<int64_t>(cu_seqlens_.dims[0]) >= 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens must hold at least two entries",
                   kDSACSACompressorBwd);
}

bool CSACompressorBwdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    if (ratio_ > limit) { return false; }
    if (head_dim_ > limit) { return false; }
    if (coff_ > limit) { return false; }
    for (const FTrainTensor* tensor : {&kv_,
                                       &score_,
                                       &ape_,
                                       &cu_seqlens_,
                                       &cu_seqlens_comp_,
                                       &grad_compressed_,
                                       &grad_kv_,
                                       &grad_score_,
                                       &grad_ape_}) {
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
FTrainDataType computeType(const CSACompressorBwdProblem& problem) {
    const FTrainDataType first = problem.getKvDataType();
    if (first == problem.getScoreDataType() && (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the CSA compressor backward: the entry points a Plan takes it through.
struct CSACompressorBwdPrimMeta final {
    bool (*isApplicable)(const CSACompressorBwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const CSACompressorBwdProblem& problem);
};

// The Meta of TImpl, an implementation of the CSA compressor backward: it has a static isApplicable(const
// CSACompressorBwdProblem&) and a constructor from const CSACompressorBwdProblem&.
template<typename TImpl>
CSACompressorBwdPrimMeta makeCSACompressorBwdPrimMeta() {
    return CSACompressorBwdPrimMeta{[](const CSACompressorBwdProblem& problem) { return TImpl::isApplicable(problem); },
                                    [](const CSACompressorBwdProblem& problem) -> std::unique_ptr<Primitive> {
                                        return std::make_unique<TImpl>(problem);
                                    }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerCSACompressorBwdPrim(std::map<std::string, CSACompressorBwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeCSACompressorBwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSACSACompressorBwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the CSA compressor backward, in develop's registration order.
std::map<std::string, CSACompressorBwdPrimMeta> registerAllPrims() {
    std::map<std::string, CSACompressorBwdPrimMeta> result;
    registerCSACompressorBwdPrim<Bf16CSACompressorBwd>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdCachedCapacity2>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdCachedCapacity8>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdCachedCapacity16>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdCachedCapacity32>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdCachedCapacity64>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdTiledCapacity128>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdTiledCapacity160>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdTiledCapacity256>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdTiledCapacity256Dim16>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdTiledCapacity256Dim8>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdTiledCapacity256Dim4>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdCached>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdTiled>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdR128>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdR128Wide>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdShortRows1>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdShortRows4>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdShortR2Rows4>(result);
    registerCSACompressorBwdPrim<Bf16CSACompressorBwdOrdered>(result);
    return result;
}

// Every registered implementation of the CSA compressor backward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, CSACompressorBwdPrimMeta> all_prims = registerAllPrims();

// develop's CSACompressorBwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain,
// its preferred implementation first.
std::vector<std::string> findCandidates(const CSACompressorBwdProblem& problem) {
    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16 || problem.getKvDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getScoreDataType() != FTRAIN_DATA_TYPE_BF16) {
        return {};
    }
    const char* base     = "CSACompressorBwd";
    const auto preferred = [&] {
        if (problem.getRatio() == 128 && (problem.getHeadDim() == 128 || problem.getHeadDim() == 512)) {
            if (problem.getHeadDim() == 512 && problem.getTotalCompressed() >= 64) { return std::string("R128Wide"); }
            return std::string("R128");
        }
        if ((problem.getRatio() == 2 || problem.getRatio() == 4) && problem.getTotalCompressed() >= 64 &&
            problem.getTotalCompressed() * ((problem.getHeadDim() + 127) / 128) >= 512) {
            if (problem.getRatio() == 2) return std::string("ShortR2Rows4");
            return problem.getCoff() == 2 && problem.getHeadDim() <= 128 && problem.getTotalCompressed() <= 2048
                       ? std::string("ShortRows1")
                       : std::string("ShortRows4");
        }
        if (problem.getRatio() == 128 && problem.getCoff() == 2 && problem.getHeadDim() >= 256 &&
            problem.getTotalCompressed() >= 64) {
            return std::string("");
        }
        return problem.getRatio() * problem.getCoff() <= 64 ? std::string("Cached") : std::string("Tiled");
    }();
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"", "Cached", "Tiled", "R128", "R128Wide", "ShortRows1", "ShortRows4", "ShortR2Rows4"}) {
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
    if (problem.usesOrderedBackward())
        candidates.insert(candidates.begin(), "CSACompressorBwdOrdered");
    else
        append("CSACompressorBwdOrdered");

    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const CSACompressorBwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const CSACompressorBwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSACSACompressorBwdPlanStruct::FTrainDSACSACompressorBwdPlanStruct(const FTrainDSACSACompressorBwdArgs& args) {
    const ftrain::dsa::CSACompressorBwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericCSACompressorBwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSACSACompressorBwd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::dsa::GenericCSACompressorBwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericCSACompressorBwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSACSACompressorBwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
