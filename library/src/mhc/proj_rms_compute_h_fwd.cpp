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
#include "flash_train/mhc/proj_rms_compute_h_fwd.hpp"
#include "flash_train/mhc/proj_rms_compute_h_fwd/bf16_proj_rms_compute_h_fwd.hpp"
#include "flash_train/mhc/proj_rms_compute_h_fwd/fp16_proj_rms_compute_h_fwd.hpp"
#include "flash_train/mhc/proj_rms_compute_h_fwd/fp32_proj_rms_compute_h_fwd.hpp"
#include "flash_train/mhc/proj_rms_compute_h_fwd/mixed_fp32_proj_rms_compute_h_fwd.hpp"
#include "flash_train/mhc/proj_rms_compute_h_fwd/generic_proj_rms_compute_h_fwd.hpp"

// Whether aicc built the kernel files: defined in the mixed FP32 kernel file.
namespace ftrain::mhc::proj_rms_compute_h_fwd {
bool isAiccBuild() noexcept;
}  // namespace ftrain::mhc::proj_rms_compute_h_fwd

namespace {

// The projection RMS and compute-H forward's name: at the head of its messages.
constexpr const char* kMHCProjRmsComputeHFwd = "MHCProjRmsComputeHFwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kMHCProjRmsComputeHFwd, name);
        }
        bytes *= dim;
    }
}

}  // namespace

namespace ftrain {
namespace mhc {

ProjRmsComputeHFwdProblem::ProjRmsComputeHFwdProblem(const FTrainMHCProjRmsComputeHFwdArgs& args, const Device& device,
                                                     const Restrictions& restrictions)
    : x_(args.x), weight_(args.weight), alpha_pre_(args.alpha_pre), alpha_post_(args.alpha_post),
      alpha_res_(args.alpha_res), bias_(args.bias), h_pre_(args.h_pre), h_post_(args.h_post), h_res_(args.h_res),
      r_(args.r), proj_(args.proj), n_(args.n), eps_(args.eps), compute_h_eps_(args.compute_h_eps), device_(device),
      restrictions_(restrictions) {
    const FTrainTensor* const tensors[11] = {
        &x_, &weight_, &alpha_pre_, &alpha_post_, &alpha_res_, &bias_, &h_pre_, &h_post_, &h_res_, &r_, &proj_};
    const char* const names[11] = {
        "x", "weight", "alpha_pre", "alpha_post", "alpha_res", "bias", "h_pre", "h_post", "h_res", "r", "proj"};
    for (std::size_t index = 0; index < 11; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kMHCProjRmsComputeHFwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kMHCProjRmsComputeHFwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(alpha_pre_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_pre must be FP32, got %s",
                   kMHCProjRmsComputeHFwd,
                   alpha_pre_);
    FTRAIN_REQUIRE(alpha_post_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_post must be FP32, got %s",
                   kMHCProjRmsComputeHFwd,
                   alpha_post_);
    FTRAIN_REQUIRE(alpha_res_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_res must be FP32, got %s",
                   kMHCProjRmsComputeHFwd,
                   alpha_res_);
    FTRAIN_REQUIRE(bias_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: bias must be FP32, got %s",
                   kMHCProjRmsComputeHFwd,
                   bias_);

    FTRAIN_REQUIRE(
        x_.num_dims == 2, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: x must be (M,K), got %s", kMHCProjRmsComputeHFwd, x_);
    FTRAIN_REQUIRE(weight_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: weight must be (N,K), got %s",
                   kMHCProjRmsComputeHFwd,
                   weight_);
    FTRAIN_REQUIRE(alpha_pre_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_pre must be (1), got %s",
                   kMHCProjRmsComputeHFwd,
                   alpha_pre_);
    FTRAIN_REQUIRE(alpha_pre_.num_dims == 1 && alpha_pre_.dims[0] == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_pre must be (1), got %s",
                   kMHCProjRmsComputeHFwd,
                   alpha_pre_);
    FTRAIN_REQUIRE(alpha_post_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_post must be (1), got %s",
                   kMHCProjRmsComputeHFwd,
                   alpha_post_);
    FTRAIN_REQUIRE(alpha_post_.num_dims == 1 && alpha_post_.dims[0] == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_post must be (1), got %s",
                   kMHCProjRmsComputeHFwd,
                   alpha_post_);
    FTRAIN_REQUIRE(alpha_res_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_res must be (1), got %s",
                   kMHCProjRmsComputeHFwd,
                   alpha_res_);
    FTRAIN_REQUIRE(alpha_res_.num_dims == 1 && alpha_res_.dims[0] == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_res must be (1), got %s",
                   kMHCProjRmsComputeHFwd,
                   alpha_res_);
    FTRAIN_REQUIRE(bias_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: bias must be (N), got %s",
                   kMHCProjRmsComputeHFwd,
                   bias_);
    FTRAIN_REQUIRE(h_pre_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: h_pre must be (M,n), got %s",
                   kMHCProjRmsComputeHFwd,
                   h_pre_);
    FTRAIN_REQUIRE(h_post_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: h_post must be (M,n), got %s",
                   kMHCProjRmsComputeHFwd,
                   h_post_);
    FTRAIN_REQUIRE(h_res_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: h_res must be (M,N-2n), got %s",
                   kMHCProjRmsComputeHFwd,
                   h_res_);
    FTRAIN_REQUIRE(
        r_.num_dims == 2, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: r must be (M,1), got %s", kMHCProjRmsComputeHFwd, r_);
    FTRAIN_REQUIRE(proj_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: proj must be (M,N), got %s",
                   kMHCProjRmsComputeHFwd,
                   proj_);
    FTRAIN_REQUIRE(static_cast<int64_t>(weight_.dims[1]) == static_cast<int64_t>(x_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of weight must equal dimension 1 of x, got %s and %s",
                   kMHCProjRmsComputeHFwd,
                   weight_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(proj_.dims[0]) == static_cast<int64_t>(x_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of proj must equal dimension 0 of x, got %s and %s",
                   kMHCProjRmsComputeHFwd,
                   proj_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(proj_.dims[1]) == static_cast<int64_t>(weight_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of proj must equal dimension 0 of weight, got %s and %s",
                   kMHCProjRmsComputeHFwd,
                   proj_,
                   weight_);
    FTRAIN_REQUIRE(static_cast<int64_t>(r_.dims[0]) == static_cast<int64_t>(x_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of r must equal dimension 0 of x, got %s and %s",
                   kMHCProjRmsComputeHFwd,
                   r_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(r_.dims[1]) == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of r must be 1, got %s",
                   kMHCProjRmsComputeHFwd,
                   r_);
    FTRAIN_REQUIRE(static_cast<int64_t>(bias_.dims[0]) == static_cast<int64_t>(weight_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of bias must equal dimension 0 of weight, got %s and %s",
                   kMHCProjRmsComputeHFwd,
                   bias_,
                   weight_);
    const std::int64_t streams = static_cast<uint64_t>(n_);
    FTRAIN_REQUIRE(!(static_cast<uint64_t>(weight_.dims[0]) <= 2 || streams <= 0 ||
                     static_cast<std::uint64_t>(streams) > (static_cast<uint64_t>(weight_.dims[0]) - 1) / 2),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: require 0 < 2*n < N",
                   kMHCProjRmsComputeHFwd);
    FTRAIN_REQUIRE(static_cast<int64_t>(h_pre_.dims[1]) == streams,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kMHCProjRmsComputeHFwd,
                   "h_pre");
    FTRAIN_REQUIRE(static_cast<int64_t>(h_post_.dims[1]) == streams,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kMHCProjRmsComputeHFwd,
                   "h_post");
    FTRAIN_REQUIRE(static_cast<int64_t>(h_res_.dims[1]) ==
                       static_cast<std::int64_t>(static_cast<uint64_t>(weight_.dims[0])) - 2 * streams,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kMHCProjRmsComputeHFwd,
                   "h_res");
    FTRAIN_REQUIRE(static_cast<int64_t>(h_pre_.dims[0]) == static_cast<int64_t>(x_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of h_pre must equal dimension 0 of x, got %s and %s",
                   kMHCProjRmsComputeHFwd,
                   h_pre_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(h_post_.dims[0]) == static_cast<int64_t>(x_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of h_post must equal dimension 0 of x, got %s and %s",
                   kMHCProjRmsComputeHFwd,
                   h_post_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(h_res_.dims[0]) == static_cast<int64_t>(x_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of h_res must equal dimension 0 of x, got %s and %s",
                   kMHCProjRmsComputeHFwd,
                   h_res_,
                   x_);
    FTRAIN_REQUIRE(static_cast<uint64_t>(x_.dims[1]) != 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: the RMS reduction depth must be positive",
                   kMHCProjRmsComputeHFwd);
    FTRAIN_REQUIRE(eps_ > 0.0F && std::isfinite(eps_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: eps must be finite and positive, got %g",
                   kMHCProjRmsComputeHFwd,
                   static_cast<double>(eps_));
    FTRAIN_REQUIRE(compute_h_eps_ >= 0.0F && std::isfinite(compute_h_eps_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: compute_h_eps must be finite and non-negative, got %g",
                   kMHCProjRmsComputeHFwd,
                   static_cast<double>(compute_h_eps_));
}

bool ProjRmsComputeHFwdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    if (n_ > limit) { return false; }
    for (const FTrainTensor* tensor :
         {&x_, &weight_, &alpha_pre_, &alpha_post_, &alpha_res_, &bias_, &h_pre_, &h_post_, &h_res_, &r_, &proj_}) {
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
FTrainDataType computeType(const ProjRmsComputeHFwdProblem& problem) {
    const FTrainDataType first = problem.getXDataType();
    if (first == problem.getWeightDataType() && (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the projection RMS and compute-H forward: the entry points a Plan takes it through.
struct ProjRmsComputeHFwdPrimMeta final {
    bool (*isApplicable)(const ProjRmsComputeHFwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const ProjRmsComputeHFwdProblem& problem);
};

// The Meta of TImpl, an implementation of the projection RMS and compute-H forward: it has a static isApplicable(const
// ProjRmsComputeHFwdProblem&) and a constructor from const ProjRmsComputeHFwdProblem&.
template<typename TImpl>
ProjRmsComputeHFwdPrimMeta makeProjRmsComputeHFwdPrimMeta() {
    return ProjRmsComputeHFwdPrimMeta{
        [](const ProjRmsComputeHFwdProblem& problem) { return TImpl::isApplicable(problem); },
        [](const ProjRmsComputeHFwdProblem& problem) -> std::unique_ptr<Primitive> {
            return std::make_unique<TImpl>(problem);
        }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerProjRmsComputeHFwdPrim(std::map<std::string, ProjRmsComputeHFwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeProjRmsComputeHFwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "MHCProjRmsComputeHFwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the projection RMS and compute-H forward, in develop's registration order.
std::map<std::string, ProjRmsComputeHFwdPrimMeta> registerAllPrims() {
    std::map<std::string, ProjRmsComputeHFwdPrimMeta> result;
    registerProjRmsComputeHFwdPrim<Bf16ProjRmsComputeHFwd>(result);
    registerProjRmsComputeHFwdPrim<Bf16ProjRmsComputeHFwdSplit2>(result);
    registerProjRmsComputeHFwdPrim<Bf16ProjRmsComputeHFwdSplit4>(result);
    registerProjRmsComputeHFwdPrim<Bf16ProjRmsComputeHFwdSplit8>(result);
    registerProjRmsComputeHFwdPrim<Bf16ProjRmsComputeHFwdV2>(result);
    registerProjRmsComputeHFwdPrim<Bf16ProjRmsComputeHFwdV2ConflictFree>(result);
    registerProjRmsComputeHFwdPrim<Bf16ProjRmsComputeHFwdV2FullK>(result);
    registerProjRmsComputeHFwdPrim<Bf16ProjRmsComputeHFwdV2ConflictFreeFullK>(result);
    registerProjRmsComputeHFwdPrim<Fp32ProjRmsComputeHFwd>(result);
    registerProjRmsComputeHFwdPrim<Fp32ProjRmsComputeHFwdSplit2>(result);
    registerProjRmsComputeHFwdPrim<Fp32ProjRmsComputeHFwdSplit4>(result);
    registerProjRmsComputeHFwdPrim<Fp32ProjRmsComputeHFwdSplit8>(result);
    registerProjRmsComputeHFwdPrim<Fp32ProjRmsComputeHFwdV2>(result);
    registerProjRmsComputeHFwdPrim<Fp32ProjRmsComputeHFwdV2ConflictFree>(result);
    registerProjRmsComputeHFwdPrim<Fp32ProjRmsComputeHFwdV2FullK>(result);
    registerProjRmsComputeHFwdPrim<Fp32ProjRmsComputeHFwdV2ConflictFreeFullK>(result);
    registerProjRmsComputeHFwdPrim<Fp16ProjRmsComputeHFwd>(result);
    registerProjRmsComputeHFwdPrim<Fp16ProjRmsComputeHFwdSplit2>(result);
    registerProjRmsComputeHFwdPrim<Fp16ProjRmsComputeHFwdSplit4>(result);
    registerProjRmsComputeHFwdPrim<Fp16ProjRmsComputeHFwdSplit8>(result);
    registerProjRmsComputeHFwdPrim<Fp16ProjRmsComputeHFwdV2>(result);
    registerProjRmsComputeHFwdPrim<Fp16ProjRmsComputeHFwdV2ConflictFree>(result);
    registerProjRmsComputeHFwdPrim<Fp16ProjRmsComputeHFwdV2FullK>(result);
    registerProjRmsComputeHFwdPrim<Fp16ProjRmsComputeHFwdV2ConflictFreeFullK>(result);
    registerProjRmsComputeHFwdPrim<MixedFp32ProjRmsComputeHFwd>(result);
    registerProjRmsComputeHFwdPrim<MixedFp32ProjRmsComputeHFwdSplit2>(result);
    registerProjRmsComputeHFwdPrim<MixedFp32ProjRmsComputeHFwdAllOutputSplit4>(result);
    registerProjRmsComputeHFwdPrim<MixedFp32ProjRmsComputeHFwdAllOutputSplit8>(result);
    registerProjRmsComputeHFwdPrim<MixedFp32ProjRmsComputeHFwdAllOutputSplit16>(result);
    registerProjRmsComputeHFwdPrim<MixedFp32ProjRmsComputeHFwdAllOutputSplit2>(result);
    registerProjRmsComputeHFwdPrim<MixedFp32ProjRmsComputeHFwdSplit4>(result);
    registerProjRmsComputeHFwdPrim<MixedFp32ProjRmsComputeHFwdSplit8>(result);
    registerProjRmsComputeHFwdPrim<MixedFp32ProjRmsComputeHFwdV2>(result);
    registerProjRmsComputeHFwdPrim<MixedFp32ProjRmsComputeHFwdV2ConflictFree>(result);
    registerProjRmsComputeHFwdPrim<MixedFp32ProjRmsComputeHFwdV2FullK>(result);
    registerProjRmsComputeHFwdPrim<MixedFp32ProjRmsComputeHFwdV2ConflictFreeFullK>(result);
    return result;
}

// Every registered implementation of the projection RMS and compute-H forward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, ProjRmsComputeHFwdPrimMeta> all_prims = registerAllPrims();

// develop's ProjRmsComputeHFwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain,
// its preferred implementation first.
std::vector<std::string> findCandidates(const ProjRmsComputeHFwdProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16ProjRmsComputeHFwd"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16ProjRmsComputeHFwd"; break;
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getXDataType() != problem.getWeightDataType()) ? "MixedFp32ProjRmsComputeHFwd"
                                                                           : "Fp32ProjRmsComputeHFwd";
            break;
        default: return {};
    }
    const auto preferred = [&] {
        const auto m = problem.getRows(), n = problem.getOutputs(), k = problem.getReduction();
        const bool fp32_offset = problem.getXDataType() == FTRAIN_DATA_TYPE_FP32 &&
                                 problem.getWeightDataType() == FTRAIN_DATA_TYPE_FP32 &&
                                 ((reinterpret_cast<std::uintptr_t>(problem.getXMemory()) |
                                   reinterpret_cast<std::uintptr_t>(problem.getWeightMemory())) &
                                  15) != 0 &&
                                 (problem.getDevice().arch == "gfx938");
        if (fp32_offset && n == 24) {
            if (k == 8192 && ((m > 512 && m <= 640) || m == 1025)) return std::string("Split8");
            if (m == 2048 && k == 16384) return std::string("Split2");
            if (m == 2048 && k == 28672) return std::string("Split4");
        }
        const bool offset_inputs = ((reinterpret_cast<std::uintptr_t>(problem.getXMemory()) |
                                     reinterpret_cast<std::uintptr_t>(problem.getWeightMemory())) &
                                    15) != 0;
        const auto& device       = problem.getDevice();
        if (problem.supportsAllOutputSplit() ||
            (problem.supportsAllOutputSplit(true) &&
             ((device.arch == "gfx938") || (offset_inputs && (device.arch == "gfx936" || device.arch == "gfx938"))))) {
            // The shorter producer tiles improve gfx936 AICC throughput for V4.1 Flash geometry.
            if (m == 4096 && n == 24 && k == 20480 && !offset_inputs && (device.arch == "gfx936") &&
                proj_rms_compute_h_fwd::isAiccBuild()) {
                return std::string("AllOutputSplit16");
            }
            if (n == 24 && k == 16384 && m >= 8192 && (problem.getDevice().arch == "gfx938"))
                return std::string(m >= 16384 ? "AllOutputSplit2" : "AllOutputSplit4");
            const bool row_tail       = k == 8192 && m > 2048 && m <= 2160 && m % 64 != 0;
            const bool reduction_tail = k == 8208 && m > 2048 && m <= 2176;
            const bool gfx938_tail = n == 24 && (row_tail || reduction_tail) && (problem.getDevice().arch == "gfx938");
            return std::string(m <= 640 || gfx938_tail ? "AllOutputSplit16" : "AllOutputSplit8");
        }
        const auto tiles    = (n + 15) / 16;
        const auto fragment = 8;
        int split           = 1;
        if (((m + 63) / 64) * tiles * 4 < 64 && k >= 4096) {
            for (int s : {8, 4, 2}) {
                if (k % s == 0 && (k / s) % fragment == 0) {
                    split = s;
                    break;
                }
            }
        }
        if (m <= 1024 && tiles <= 2 && k >= 4096) {
            const int first = fragment == 8 && m > 512 ? 4 : 8;
            for (int s = first; s > 1; s /= 2) {
                if (k % s == 0 && (k / s) % fragment == 0) {
                    split = s;
                    break;
                }
            }
        }
        if (split == 1 && tiles <= 2) {
            const bool gfx938      = (problem.getDevice().arch == "gfx938");
            const bool bf16        = computeType(problem) == FTRAIN_DATA_TYPE_BF16;
            const bool native_fp16 = computeType(problem) == FTRAIN_DATA_TYPE_FP16 && gfx938;
            // The gfx936 BF16 tail has its own measured cutoff.
            if (bf16 && !gfx938 && (problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938") &&
                m > 4096 && n == 24 && k >= 4096 && k % 16 == 0 && k % 128 != 0 && problem.getNumStreams() == 4 &&
                problem.getXDataType() == problem.getWeightDataType() &&
                problem.getProjDataType() == FTRAIN_DATA_TYPE_FP32) {
                return std::string("V2");
            }
            // On gfx938 near K=8192, BF16 tails with full operand
            // fragments favor the classic V2 LDS layout above M=2048.
            // The two-output-tile schedule wins at smaller row counts
            // and when a half fragment requires FP32 staging.
            if (bf16 && gfx938 && problem.supportsWideOffsetTail()) {
                return k % 16 == 0 && m > 2048 ? std::string("V2") : std::string();
            }
            if ((bf16 || native_fp16) && k % 128 == 0) return std::string("V2FullK");
            // A whole low-precision MMAC fragment can stay in 16-bit LDS
            // even when the last staging tile is partial. The classic
            // native path uses 16-byte stores. FullK would widen a K=64
            // modulo 128 tail to FP32 to fill its staging tile.
            if (gfx938 && (bf16 || native_fp16) && k % 16 == 0) return std::string("V2");
            return k % 64 == 0 ? std::string("V2ConflictFreeFullK") : std::string("V2ConflictFree");
        }
        switch (split) {
            case 8: return std::string("Split8");
            case 4: return std::string("Split4");
            case 2: return std::string("Split2");
            default: return std::string("");
        }
    }();
    std::vector<std::string> candidates{std::string(base) + preferred};
    // Preserve fixed schedules for precision and tail-specific fallbacks.
    if (std::string(base) == "MixedFp32ProjRmsComputeHFwd") {
        for (const char* suffix : {"AllOutputSplit8", "AllOutputSplit4", "AllOutputSplit2", "AllOutputSplit16"}) {
            if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
        }
    }
    for (const char* suffix :
         {"V2FullK", "V2ConflictFreeFullK", "", "Split2", "Split4", "Split8", "V2", "V2ConflictFree"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const ProjRmsComputeHFwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const ProjRmsComputeHFwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace mhc
}  // namespace ftrain

FTrainMHCProjRmsComputeHFwdPlanStruct::FTrainMHCProjRmsComputeHFwdPlanStruct(
    const FTrainMHCProjRmsComputeHFwdArgs& args) {
    const ftrain::mhc::ProjRmsComputeHFwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::mhc::GenericProjRmsComputeHFwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "MHCProjRmsComputeHFwd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::mhc::GenericProjRmsComputeHFwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::mhc::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::mhc::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::mhc::GenericProjRmsComputeHFwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::mhc::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::mhc::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "MHCProjRmsComputeHFwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
