// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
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
#include "flash_train/mhc/proj_rms_bwd.hpp"
#include "flash_train/mhc/proj_rms_bwd/bf16_proj_rms_bwd.hpp"
#include "flash_train/mhc/proj_rms_bwd/fp16_proj_rms_bwd.hpp"
#include "flash_train/mhc/proj_rms_bwd/fp32_proj_rms_bwd.hpp"
#include "flash_train/mhc/proj_rms_bwd/mixed_fp32_proj_rms_bwd.hpp"
#include "flash_train/mhc/proj_rms_bwd/generic_proj_rms_bwd.hpp"

namespace {

// The projection RMS backward's name: at the head of its messages.
constexpr const char* kMHCProjRmsBwd = "MHCProjRmsBwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kMHCProjRmsBwd, name);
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
namespace mhc {

ProjRmsBwdProblem::ProjRmsBwdProblem(const FTrainMHCProjRmsBwdArgs& args, const Device& device,
                                     const Restrictions& restrictions)
    : grad_proj_(args.grad_proj), grad_r_(args.grad_r), x_(args.x), weight_(args.weight), r_(args.r),
      grad_x_(args.grad_x), grad_weight_(args.grad_weight), eps_(args.eps), device_(device),
      restrictions_(restrictions) {
    const FTrainTensor* const tensors[7] = {&grad_proj_, &grad_r_, &x_, &weight_, &r_, &grad_x_, &grad_weight_};
    const char* const names[7]           = {"grad_proj", "grad_r", "x", "weight", "r", "grad_x", "grad_weight"};
    for (std::size_t index = 0; index < 7; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kMHCProjRmsBwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kMHCProjRmsBwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(grad_proj_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_proj must be (M,N), got %s",
                   kMHCProjRmsBwd,
                   grad_proj_);
    FTRAIN_REQUIRE(grad_r_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_r must be (M,1), got %s",
                   kMHCProjRmsBwd,
                   grad_r_);
    FTRAIN_REQUIRE(r_.num_dims == 2, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: r must be (M,1), got %s", kMHCProjRmsBwd, r_);
    FTRAIN_REQUIRE(x_.num_dims == 2, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: x must be (M,K), got %s", kMHCProjRmsBwd, x_);
    FTRAIN_REQUIRE(weight_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: weight must be (N,K), got %s",
                   kMHCProjRmsBwd,
                   weight_);
    FTRAIN_REQUIRE(grad_x_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_x must be (M,K), got %s",
                   kMHCProjRmsBwd,
                   grad_x_);
    FTRAIN_REQUIRE(grad_weight_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_weight must be (N,K), got %s",
                   kMHCProjRmsBwd,
                   grad_weight_);
    FTRAIN_REQUIRE(static_cast<int64_t>(weight_.dims[1]) == static_cast<int64_t>(x_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of weight must equal dimension 1 of x, got %s and %s",
                   kMHCProjRmsBwd,
                   weight_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(grad_proj_.dims[0]) == static_cast<int64_t>(x_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of grad_proj must equal dimension 0 of x, got %s and %s",
                   kMHCProjRmsBwd,
                   grad_proj_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(grad_proj_.dims[1]) == static_cast<int64_t>(weight_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of grad_proj must equal dimension 0 of weight, got %s and %s",
                   kMHCProjRmsBwd,
                   grad_proj_,
                   weight_);
    FTRAIN_REQUIRE(sameShape(grad_x_, x_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_x must have x's shape, got %s and %s",
                   kMHCProjRmsBwd,
                   grad_x_,
                   x_);
    FTRAIN_REQUIRE(sameShape(grad_weight_, weight_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_weight must have weight's shape, got %s and %s",
                   kMHCProjRmsBwd,
                   grad_weight_,
                   weight_);
    FTRAIN_REQUIRE(static_cast<int64_t>(grad_r_.dims[0]) == static_cast<int64_t>(x_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of grad_r must equal dimension 0 of x, got %s and %s",
                   kMHCProjRmsBwd,
                   grad_r_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(grad_r_.dims[1]) == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of grad_r must be 1, got %s",
                   kMHCProjRmsBwd,
                   grad_r_);
    FTRAIN_REQUIRE(sameShape(r_, grad_r_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: r must have grad_r's shape, got %s and %s",
                   kMHCProjRmsBwd,
                   r_,
                   grad_r_);
    FTRAIN_REQUIRE(static_cast<uint64_t>(x_.dims[1]) != 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: the RMS reduction depth must be positive",
                   kMHCProjRmsBwd);
    FTRAIN_REQUIRE(eps_ > 0.0F && std::isfinite(eps_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: eps must be finite and positive, got %g",
                   kMHCProjRmsBwd,
                   static_cast<double>(eps_));
}

bool ProjRmsBwdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    for (const FTrainTensor* tensor : {&grad_proj_, &grad_r_, &x_, &weight_, &r_, &grad_x_, &grad_weight_}) {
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
FTrainDataType computeType(const ProjRmsBwdProblem& problem) {
    const FTrainDataType first = problem.getGradProjDataType();
    if (first == problem.getGradRDataType() && first == problem.getXDataType() &&
        first == problem.getWeightDataType() && first == problem.getRDataType() &&
        (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the projection RMS backward: the entry points a Plan takes it through.
struct ProjRmsBwdPrimMeta final {
    bool (*isApplicable)(const ProjRmsBwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const ProjRmsBwdProblem& problem);
};

// The Meta of TImpl, an implementation of the projection RMS backward: it has a static isApplicable(const
// ProjRmsBwdProblem&) and a constructor from const ProjRmsBwdProblem&.
template<typename TImpl>
ProjRmsBwdPrimMeta makeProjRmsBwdPrimMeta() {
    return ProjRmsBwdPrimMeta{[](const ProjRmsBwdProblem& problem) { return TImpl::isApplicable(problem); },
                              [](const ProjRmsBwdProblem& problem) -> std::unique_ptr<Primitive> {
                                  return std::make_unique<TImpl>(problem);
                              }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerProjRmsBwdPrim(std::map<std::string, ProjRmsBwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeProjRmsBwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "MHCProjRmsBwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the projection RMS backward, in develop's registration order.
std::map<std::string, ProjRmsBwdPrimMeta> registerAllPrims() {
    std::map<std::string, ProjRmsBwdPrimMeta> result;
    registerProjRmsBwdPrim<Bf16ProjRmsBwd>(result);
    registerProjRmsBwdPrim<Bf16ProjRmsBwdMmac>(result);
    registerProjRmsBwdPrim<Fp32ProjRmsBwd>(result);
    registerProjRmsBwdPrim<Fp32ProjRmsBwdMmac>(result);
    registerProjRmsBwdPrim<Fp16ProjRmsBwd>(result);
    registerProjRmsBwdPrim<Fp16ProjRmsBwdMmac>(result);
    registerProjRmsBwdPrim<MixedFp32ProjRmsBwd>(result);
    registerProjRmsBwdPrim<MixedFp32ProjRmsBwdMmac>(result);
    return result;
}

// Every registered implementation of the projection RMS backward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, ProjRmsBwdPrimMeta> all_prims = registerAllPrims();

// develop's ProjRmsBwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain, its
// preferred implementation first.
std::vector<std::string> findCandidates(const ProjRmsBwdProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16ProjRmsBwd"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16ProjRmsBwd"; break;
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getXDataType() != problem.getWeightDataType()) ? "MixedFp32ProjRmsBwd" : "Fp32ProjRmsBwd";
            break;
        default: return {};
    }
    const auto preferred = (problem.getOutputs() > 0 && problem.getOutputs() <= 32 &&
                            problem.getReduction() % ((computeType(problem) == FTRAIN_DATA_TYPE_BF16 ||
                                                       computeType(problem) == FTRAIN_DATA_TYPE_FP16)
                                                          ? 512
                                                          : 256) ==
                                0)
                               ? std::string("Mmac")
                               : std::string("");
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"", "Mmac"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const ProjRmsBwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const ProjRmsBwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace mhc
}  // namespace ftrain

FTrainMHCProjRmsBwdPlanStruct::FTrainMHCProjRmsBwdPlanStruct(const FTrainMHCProjRmsBwdArgs& args) {
    const ftrain::mhc::ProjRmsBwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::mhc::GenericProjRmsBwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "MHCProjRmsBwd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::mhc::GenericProjRmsBwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::mhc::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::mhc::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::mhc::GenericProjRmsBwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::mhc::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::mhc::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "MHCProjRmsBwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
