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
#include "flash_train/mhc/sinkhorn_bwd.hpp"
#include "flash_train/mhc/sinkhorn_bwd/bf16_sinkhorn_bwd.hpp"
#include "flash_train/mhc/sinkhorn_bwd/fp16_sinkhorn_bwd.hpp"
#include "flash_train/mhc/sinkhorn_bwd/fp32_sinkhorn_bwd.hpp"
#include "flash_train/mhc/sinkhorn_bwd/generic_sinkhorn_bwd.hpp"

namespace {

// The Sinkhorn backward's name: at the head of its messages.
constexpr const char* kMHCSinkhornBwd = "MHCSinkhornBwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kMHCSinkhornBwd, name);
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
}  // namespace

namespace ftrain {
namespace mhc {

SinkhornBwdProblem::SinkhornBwdProblem(const FTrainMHCSinkhornBwdArgs& args, const Device& device,
                                       const Restrictions& restrictions)
    : grad_output_(args.grad_output), m_init_(args.m_init), grad_logits_(args.grad_logits),
      num_iterations_(args.num_iterations), eps_(args.eps), device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[3] = {&grad_output_, &m_init_, &grad_logits_};
    const char* const names[3]           = {"grad_output", "m_init", "grad_logits"};
    for (std::size_t index = 0; index < 3; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kMHCSinkhornBwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kMHCSinkhornBwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(m_init_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: m_init must be FP32, got %s",
                   kMHCSinkhornBwd,
                   m_init_);

    FTRAIN_REQUIRE(static_cast<int64_t>(grad_output_.num_dims) >= 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an invalid rank",
                   kMHCSinkhornBwd,
                   "grad_output");
    FTRAIN_REQUIRE(sameShape(grad_logits_, grad_output_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_logits must have grad_output's shape, got %s and %s",
                   kMHCSinkhornBwd,
                   grad_logits_,
                   grad_output_);
    FTRAIN_REQUIRE(static_cast<int64_t>(m_init_.num_dims) >= 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an invalid rank",
                   kMHCSinkhornBwd,
                   "m_init");
    const std::int64_t size = static_cast<int64_t>(grad_output_.dims[grad_output_.num_dims - 1]);
    FTRAIN_REQUIRE(!(size <= 0 || static_cast<int64_t>(grad_output_.dims[grad_output_.num_dims - 2]) != size),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_output must be nonempty and square",
                   kMHCSinkhornBwd);
    FTRAIN_REQUIRE(!(static_cast<int64_t>(m_init_.dims[m_init_.num_dims - 1]) != size ||
                     static_cast<int64_t>(m_init_.dims[m_init_.num_dims - 2]) != size ||
                     elementCount(m_init_) != elementCount(grad_output_)),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: m_init must hold one FP32 HC x HC matrix per gradient matrix",
                   kMHCSinkhornBwd);
    FTRAIN_REQUIRE(num_iterations_ >= 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: num_iterations must be non-negative",
                   kMHCSinkhornBwd);
    FTRAIN_REQUIRE(eps_ > 0.0F && std::isfinite(eps_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: eps must be finite and positive, got %g",
                   kMHCSinkhornBwd,
                   static_cast<double>(eps_));
}

bool SinkhornBwdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    if (num_iterations_ > limit) { return false; }
    for (const FTrainTensor* tensor : {&grad_output_, &m_init_, &grad_logits_}) {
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
FTrainDataType computeType(const SinkhornBwdProblem& problem) {
    const FTrainDataType first = problem.getGradOutputDataType();
    if (first == problem.getGradLogitsDataType() &&
        (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the Sinkhorn backward: the entry points a Plan takes it through.
struct SinkhornBwdPrimMeta final {
    bool (*isApplicable)(const SinkhornBwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const SinkhornBwdProblem& problem);
};

// The Meta of TImpl, an implementation of the Sinkhorn backward: it has a static isApplicable(const
// SinkhornBwdProblem&) and a constructor from const SinkhornBwdProblem&.
template<typename TImpl>
SinkhornBwdPrimMeta makeSinkhornBwdPrimMeta() {
    return SinkhornBwdPrimMeta{[](const SinkhornBwdProblem& problem) { return TImpl::isApplicable(problem); },
                               [](const SinkhornBwdProblem& problem) -> std::unique_ptr<Primitive> {
                                   return std::make_unique<TImpl>(problem);
                               }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerSinkhornBwdPrim(std::map<std::string, SinkhornBwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeSinkhornBwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "MHCSinkhornBwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the Sinkhorn backward, in develop's registration order.
std::map<std::string, SinkhornBwdPrimMeta> registerAllPrims() {
    std::map<std::string, SinkhornBwdPrimMeta> result;
    registerSinkhornBwdPrim<Bf16SinkhornBwd>(result);
    registerSinkhornBwdPrim<Bf16SinkhornBwdWave>(result);
    registerSinkhornBwdPrim<Fp32SinkhornBwd>(result);
    registerSinkhornBwdPrim<Fp32SinkhornBwdWave>(result);
    registerSinkhornBwdPrim<Fp16SinkhornBwd>(result);
    registerSinkhornBwdPrim<Fp16SinkhornBwdWave>(result);
    return result;
}

// Every registered implementation of the Sinkhorn backward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, SinkhornBwdPrimMeta> all_prims = registerAllPrims();

// develop's SinkhornBwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain, its
// preferred implementation first.
std::vector<std::string> findCandidates(const SinkhornBwdProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16SinkhornBwd"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16SinkhornBwd"; break;
        case FTRAIN_DATA_TYPE_FP32: base = "Fp32SinkhornBwd"; break;
        default: return {};
    }
    const auto preferred =
        ((problem.getMatrixSize() == 4 || problem.getMatrixSize() == 8) &&
         (problem.getNumIterations() == 3 || problem.getNumIterations() == 5 || problem.getNumIterations() == 7 ||
          problem.getNumIterations() == 10 || problem.getNumIterations() == 15 || problem.getNumIterations() == 20))
            ? std::string("Wave")
            : std::string("");
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"", "Wave"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const SinkhornBwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const SinkhornBwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace mhc
}  // namespace ftrain

FTrainMHCSinkhornBwdPlanStruct::FTrainMHCSinkhornBwdPlanStruct(const FTrainMHCSinkhornBwdArgs& args) {
    const ftrain::mhc::SinkhornBwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::mhc::GenericSinkhornBwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "MHCSinkhornBwd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::mhc::GenericSinkhornBwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::mhc::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::mhc::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::mhc::GenericSinkhornBwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::mhc::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::mhc::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "MHCSinkhornBwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
