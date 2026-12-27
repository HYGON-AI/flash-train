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
#include "flash_train/mhc/sinkhorn_fwd.hpp"
#include "flash_train/mhc/sinkhorn_fwd/bf16_sinkhorn_fwd.hpp"
#include "flash_train/mhc/sinkhorn_fwd/fp16_sinkhorn_fwd.hpp"
#include "flash_train/mhc/sinkhorn_fwd/fp32_sinkhorn_fwd.hpp"
#include "flash_train/mhc/sinkhorn_fwd/generic_sinkhorn_fwd.hpp"

namespace {

// The Sinkhorn forward's name: at the head of its messages.
constexpr const char* kMHCSinkhornFwd = "MHCSinkhornFwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kMHCSinkhornFwd, name);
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

// The elements of a Tensor: its dimensions' product.
std::uint64_t elementCount(const FTrainTensor& tensor) noexcept {
    std::uint64_t count = 1;
    for (std::uint32_t index = 0; index < tensor.num_dims; ++index) { count *= tensor.dims[index]; }
    return count;
}

// The product of a Tensor's dimensions but its last two.
std::uint64_t leadingElements(const FTrainTensor& tensor) noexcept {
    std::uint64_t count = 1;
    for (std::uint32_t index = 0; index + 2 < tensor.num_dims; ++index) { count *= tensor.dims[index]; }
    return count;
}
}  // namespace

namespace ftrain {
namespace mhc {

SinkhornFwdProblem::SinkhornFwdProblem(const FTrainMHCSinkhornFwdArgs& args, const Device& device,
                                       const Restrictions& restrictions)
    : logits_(args.logits), output_(args.output), m_init_(args.m_init), num_iterations_(args.num_iterations),
      eps_(args.eps), device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[3] = {&logits_, &output_, &m_init_};
    const char* const names[3]           = {"logits", "output", "m_init"};
    for (std::size_t index = 0; index < 3; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kMHCSinkhornFwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kMHCSinkhornFwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(m_init_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: m_init must be FP32, got %s",
                   kMHCSinkhornFwd,
                   m_init_);

    FTRAIN_REQUIRE(static_cast<int64_t>(logits_.num_dims) >= 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an invalid rank",
                   kMHCSinkhornFwd,
                   "logits");
    FTRAIN_REQUIRE(sameShape(output_, logits_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: output must have logits's shape, got %s and %s",
                   kMHCSinkhornFwd,
                   output_,
                   logits_);
    FTRAIN_REQUIRE(static_cast<int64_t>(m_init_.num_dims) >= 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an invalid rank",
                   kMHCSinkhornFwd,
                   "m_init");
    const std::int64_t size = static_cast<int64_t>(logits_.dims[logits_.num_dims - 1]);
    FTRAIN_REQUIRE(!(size <= 0 || static_cast<int64_t>(logits_.dims[logits_.num_dims - 2]) != size),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: logits must be nonempty and square",
                   kMHCSinkhornFwd);
    const std::int64_t batch = leadingElements(logits_);
    FTRAIN_REQUIRE(elementCount(m_init_) == batch * static_cast<std::uint64_t>(size) * static_cast<std::uint64_t>(size),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: m_init must hold one FP32 matrix per logit matrix",
                   kMHCSinkhornFwd);
    FTRAIN_REQUIRE(static_cast<int64_t>(m_init_.dims[m_init_.num_dims - 2]) == size,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kMHCSinkhornFwd,
                   "m_init");
    FTRAIN_REQUIRE(static_cast<int64_t>(m_init_.dims[m_init_.num_dims - 1]) == size,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kMHCSinkhornFwd,
                   "m_init");
    FTRAIN_REQUIRE(num_iterations_ >= 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: num_iterations must be non-negative",
                   kMHCSinkhornFwd);
    FTRAIN_REQUIRE(eps_ > 0.0F && std::isfinite(eps_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: eps must be finite and positive, got %g",
                   kMHCSinkhornFwd,
                   static_cast<double>(eps_));
}

bool SinkhornFwdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    if (num_iterations_ > limit) { return false; }
    for (const FTrainTensor* tensor : {&logits_, &output_, &m_init_}) {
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
FTrainDataType computeType(const SinkhornFwdProblem& problem) {
    const FTrainDataType first = problem.getLogitsDataType();
    if (first == problem.getOutputDataType() && (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the Sinkhorn forward: the entry points a Plan takes it through.
struct SinkhornFwdPrimMeta final {
    bool (*isApplicable)(const SinkhornFwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const SinkhornFwdProblem& problem);
};

// The Meta of TImpl, an implementation of the Sinkhorn forward: it has a static isApplicable(const
// SinkhornFwdProblem&) and a constructor from const SinkhornFwdProblem&.
template<typename TImpl>
SinkhornFwdPrimMeta makeSinkhornFwdPrimMeta() {
    return SinkhornFwdPrimMeta{[](const SinkhornFwdProblem& problem) { return TImpl::isApplicable(problem); },
                               [](const SinkhornFwdProblem& problem) -> std::unique_ptr<Primitive> {
                                   return std::make_unique<TImpl>(problem);
                               }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerSinkhornFwdPrim(std::map<std::string, SinkhornFwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeSinkhornFwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "MHCSinkhornFwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the Sinkhorn forward, in develop's registration order.
std::map<std::string, SinkhornFwdPrimMeta> registerAllPrims() {
    std::map<std::string, SinkhornFwdPrimMeta> result;
    registerSinkhornFwdPrim<Bf16SinkhornFwd>(result);
    registerSinkhornFwdPrim<Bf16SinkhornFwdWave>(result);
    registerSinkhornFwdPrim<Fp32SinkhornFwd>(result);
    registerSinkhornFwdPrim<Fp32SinkhornFwdWave>(result);
    registerSinkhornFwdPrim<Fp16SinkhornFwd>(result);
    registerSinkhornFwdPrim<Fp16SinkhornFwdWave>(result);
    return result;
}

// Every registered implementation of the Sinkhorn forward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, SinkhornFwdPrimMeta> all_prims = registerAllPrims();

// develop's SinkhornFwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain, its
// preferred implementation first.
std::vector<std::string> findCandidates(const SinkhornFwdProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16SinkhornFwd"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16SinkhornFwd"; break;
        case FTRAIN_DATA_TYPE_FP32: base = "Fp32SinkhornFwd"; break;
        default: return {};
    }
    const int size              = problem.getMatrixSize();
    const std::string preferred = size == 4 || size == 8 ? "Wave" : "";
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"", "Wave"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const SinkhornFwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const SinkhornFwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace mhc
}  // namespace ftrain

FTrainMHCSinkhornFwdPlanStruct::FTrainMHCSinkhornFwdPlanStruct(const FTrainMHCSinkhornFwdArgs& args) {
    const ftrain::mhc::SinkhornFwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::mhc::GenericSinkhornFwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "MHCSinkhornFwd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::mhc::GenericSinkhornFwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::mhc::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::mhc::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::mhc::GenericSinkhornFwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::mhc::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::mhc::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "MHCSinkhornFwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
