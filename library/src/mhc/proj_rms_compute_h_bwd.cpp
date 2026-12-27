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
#include "flash_train/mhc/proj_rms_compute_h_bwd.hpp"
#include "flash_train/mhc/proj_rms_compute_h_bwd/bf16_proj_rms_compute_h_bwd.hpp"
#include "flash_train/mhc/proj_rms_compute_h_bwd/fp16_proj_rms_compute_h_bwd.hpp"
#include "flash_train/mhc/proj_rms_compute_h_bwd/fp32_proj_rms_compute_h_bwd.hpp"
#include "flash_train/mhc/proj_rms_compute_h_bwd/mixed_fp32_proj_rms_compute_h_bwd.hpp"
#include "flash_train/mhc/proj_rms_compute_h_bwd/generic_proj_rms_compute_h_bwd.hpp"

namespace {

// The projection RMS and compute-H backward's name: at the head of its messages.
constexpr const char* kMHCProjRmsComputeHBwd = "MHCProjRmsComputeHBwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kMHCProjRmsComputeHBwd, name);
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

ProjRmsComputeHBwdProblem::ProjRmsComputeHBwdProblem(const FTrainMHCProjRmsComputeHBwdArgs& args, const Device& device,
                                                     const Restrictions& restrictions)
    : grad_h_pre_(args.grad_h_pre), grad_h_post_(args.grad_h_post), grad_h_res_(args.grad_h_res), grad_r_(args.grad_r),
      h_pre_(args.h_pre), h_post_(args.h_post), proj_(args.proj), r_(args.r), x_(args.x), weight_(args.weight),
      alpha_pre_(args.alpha_pre), alpha_post_(args.alpha_post), alpha_res_(args.alpha_res), grad_x_(args.grad_x),
      grad_weight_(args.grad_weight), grad_alpha_(args.grad_alpha), grad_bias_(args.grad_bias), n_(args.n),
      eps_(args.eps), compute_h_eps_(args.compute_h_eps), device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[17] = {&grad_h_pre_,
                                             &grad_h_post_,
                                             &grad_h_res_,
                                             &grad_r_,
                                             &h_pre_,
                                             &h_post_,
                                             &proj_,
                                             &r_,
                                             &x_,
                                             &weight_,
                                             &alpha_pre_,
                                             &alpha_post_,
                                             &alpha_res_,
                                             &grad_x_,
                                             &grad_weight_,
                                             &grad_alpha_,
                                             &grad_bias_};
    const char* const names[17]           = {"grad_h_pre",
                                             "grad_h_post",
                                             "grad_h_res",
                                             "grad_r",
                                             "h_pre",
                                             "h_post",
                                             "proj",
                                             "r",
                                             "x",
                                             "weight",
                                             "alpha_pre",
                                             "alpha_post",
                                             "alpha_res",
                                             "grad_x",
                                             "grad_weight",
                                             "grad_alpha",
                                             "grad_bias"};
    for (std::size_t index = 0; index < 17; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kMHCProjRmsComputeHBwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kMHCProjRmsComputeHBwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    FTRAIN_REQUIRE(alpha_pre_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_pre must be FP32, got %s",
                   kMHCProjRmsComputeHBwd,
                   alpha_pre_);
    FTRAIN_REQUIRE(alpha_post_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_post must be FP32, got %s",
                   kMHCProjRmsComputeHBwd,
                   alpha_post_);
    FTRAIN_REQUIRE(alpha_res_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_res must be FP32, got %s",
                   kMHCProjRmsComputeHBwd,
                   alpha_res_);
    FTRAIN_REQUIRE(grad_alpha_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_alpha must be FP32, got %s",
                   kMHCProjRmsComputeHBwd,
                   grad_alpha_);
    FTRAIN_REQUIRE(grad_bias_.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_bias must be FP32, got %s",
                   kMHCProjRmsComputeHBwd,
                   grad_bias_);

    FTRAIN_REQUIRE(grad_h_pre_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_h_pre must be (M,n), got %s",
                   kMHCProjRmsComputeHBwd,
                   grad_h_pre_);
    FTRAIN_REQUIRE(h_pre_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: h_pre must be (M,n), got %s",
                   kMHCProjRmsComputeHBwd,
                   h_pre_);
    FTRAIN_REQUIRE(grad_h_post_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_h_post must be (M,n), got %s",
                   kMHCProjRmsComputeHBwd,
                   grad_h_post_);
    FTRAIN_REQUIRE(h_post_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: h_post must be (M,n), got %s",
                   kMHCProjRmsComputeHBwd,
                   h_post_);
    FTRAIN_REQUIRE(grad_h_res_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_h_res must be (M,N-2n), got %s",
                   kMHCProjRmsComputeHBwd,
                   grad_h_res_);
    FTRAIN_REQUIRE(grad_r_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_r must be (M,1), got %s",
                   kMHCProjRmsComputeHBwd,
                   grad_r_);
    FTRAIN_REQUIRE(
        r_.num_dims == 2, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: r must be (M,1), got %s", kMHCProjRmsComputeHBwd, r_);
    FTRAIN_REQUIRE(proj_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: proj must be (M,N), got %s",
                   kMHCProjRmsComputeHBwd,
                   proj_);
    FTRAIN_REQUIRE(grad_x_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_x must be (M,K), got %s",
                   kMHCProjRmsComputeHBwd,
                   grad_x_);
    FTRAIN_REQUIRE(
        x_.num_dims == 2, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: x must be (M,K), got %s", kMHCProjRmsComputeHBwd, x_);
    FTRAIN_REQUIRE(grad_weight_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_weight must be (N,K), got %s",
                   kMHCProjRmsComputeHBwd,
                   grad_weight_);
    FTRAIN_REQUIRE(weight_.num_dims == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: weight must be (N,K), got %s",
                   kMHCProjRmsComputeHBwd,
                   weight_);
    FTRAIN_REQUIRE(alpha_pre_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_pre must be (1), got %s",
                   kMHCProjRmsComputeHBwd,
                   alpha_pre_);
    FTRAIN_REQUIRE(alpha_pre_.num_dims == 1 && alpha_pre_.dims[0] == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_pre must be (1), got %s",
                   kMHCProjRmsComputeHBwd,
                   alpha_pre_);
    FTRAIN_REQUIRE(alpha_post_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_post must be (1), got %s",
                   kMHCProjRmsComputeHBwd,
                   alpha_post_);
    FTRAIN_REQUIRE(alpha_post_.num_dims == 1 && alpha_post_.dims[0] == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_post must be (1), got %s",
                   kMHCProjRmsComputeHBwd,
                   alpha_post_);
    FTRAIN_REQUIRE(alpha_res_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_res must be (1), got %s",
                   kMHCProjRmsComputeHBwd,
                   alpha_res_);
    FTRAIN_REQUIRE(alpha_res_.num_dims == 1 && alpha_res_.dims[0] == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: alpha_res must be (1), got %s",
                   kMHCProjRmsComputeHBwd,
                   alpha_res_);
    FTRAIN_REQUIRE(grad_alpha_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_alpha must be (3), got %s",
                   kMHCProjRmsComputeHBwd,
                   grad_alpha_);
    FTRAIN_REQUIRE(static_cast<int64_t>(grad_alpha_.dims[0]) == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of grad_alpha must be 3, got %s",
                   kMHCProjRmsComputeHBwd,
                   grad_alpha_);
    FTRAIN_REQUIRE(grad_bias_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_bias must be (N), got %s",
                   kMHCProjRmsComputeHBwd,
                   grad_bias_);
    FTRAIN_REQUIRE(static_cast<int64_t>(weight_.dims[1]) == static_cast<int64_t>(x_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of weight must equal dimension 1 of x, got %s and %s",
                   kMHCProjRmsComputeHBwd,
                   weight_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(proj_.dims[0]) == static_cast<int64_t>(x_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of proj must equal dimension 0 of x, got %s and %s",
                   kMHCProjRmsComputeHBwd,
                   proj_,
                   x_);
    FTRAIN_REQUIRE(static_cast<int64_t>(proj_.dims[1]) == static_cast<int64_t>(weight_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of proj must equal dimension 0 of weight, got %s and %s",
                   kMHCProjRmsComputeHBwd,
                   proj_,
                   weight_);
    FTRAIN_REQUIRE(sameShape(grad_x_, x_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_x must have x's shape, got %s and %s",
                   kMHCProjRmsComputeHBwd,
                   grad_x_,
                   x_);
    FTRAIN_REQUIRE(sameShape(grad_weight_, weight_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_weight must have weight's shape, got %s and %s",
                   kMHCProjRmsComputeHBwd,
                   grad_weight_,
                   weight_);
    FTRAIN_REQUIRE(!(static_cast<int64_t>(r_.num_dims) != 2 ||
                     static_cast<int64_t>(r_.dims[0]) != static_cast<int64_t>(x_.dims[0])),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kMHCProjRmsComputeHBwd,
                   "r");
    FTRAIN_REQUIRE(r_.num_dims == 2 && r_.dims[1] == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: r must be (M,1), got %s",
                   kMHCProjRmsComputeHBwd,
                   r_);
    FTRAIN_REQUIRE(sameShape(grad_r_, r_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_r must have r's shape, got %s and %s",
                   kMHCProjRmsComputeHBwd,
                   grad_r_,
                   r_);
    FTRAIN_REQUIRE(static_cast<int64_t>(grad_bias_.dims[0]) == static_cast<int64_t>(weight_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of grad_bias must equal dimension 0 of weight, got %s and %s",
                   kMHCProjRmsComputeHBwd,
                   grad_bias_,
                   weight_);
    const std::int64_t streams = static_cast<uint64_t>(n_);
    FTRAIN_REQUIRE(!(static_cast<uint64_t>(weight_.dims[0]) <= 2 || streams <= 0 ||
                     static_cast<std::uint64_t>(streams) > (static_cast<uint64_t>(weight_.dims[0]) - 1) / 2),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: require 0 < 2*n < N",
                   kMHCProjRmsComputeHBwd);
    FTRAIN_REQUIRE(!(static_cast<int64_t>(h_pre_.num_dims) != 2 ||
                     static_cast<int64_t>(h_pre_.dims[0]) != static_cast<int64_t>(x_.dims[0])),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kMHCProjRmsComputeHBwd,
                   "a stream port");
    FTRAIN_REQUIRE(!(static_cast<int64_t>(h_pre_.num_dims) != 2 || static_cast<int64_t>(h_pre_.dims[1]) != streams),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kMHCProjRmsComputeHBwd,
                   "a stream port");
    FTRAIN_REQUIRE(!(static_cast<int64_t>(h_post_.num_dims) != 2 ||
                     static_cast<int64_t>(h_post_.dims[0]) != static_cast<int64_t>(x_.dims[0])),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kMHCProjRmsComputeHBwd,
                   "a stream port");
    FTRAIN_REQUIRE(!(static_cast<int64_t>(h_post_.num_dims) != 2 || static_cast<int64_t>(h_post_.dims[1]) != streams),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kMHCProjRmsComputeHBwd,
                   "a stream port");
    FTRAIN_REQUIRE(!(static_cast<int64_t>(grad_h_pre_.num_dims) != 2 ||
                     static_cast<int64_t>(grad_h_pre_.dims[0]) != static_cast<int64_t>(x_.dims[0])),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kMHCProjRmsComputeHBwd,
                   "a stream port");
    FTRAIN_REQUIRE(
        !(static_cast<int64_t>(grad_h_pre_.num_dims) != 2 || static_cast<int64_t>(grad_h_pre_.dims[1]) != streams),
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: %s has an inconsistent dimension",
        kMHCProjRmsComputeHBwd,
        "a stream port");
    FTRAIN_REQUIRE(!(static_cast<int64_t>(grad_h_post_.num_dims) != 2 ||
                     static_cast<int64_t>(grad_h_post_.dims[0]) != static_cast<int64_t>(x_.dims[0])),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kMHCProjRmsComputeHBwd,
                   "a stream port");
    FTRAIN_REQUIRE(
        !(static_cast<int64_t>(grad_h_post_.num_dims) != 2 || static_cast<int64_t>(grad_h_post_.dims[1]) != streams),
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: %s has an inconsistent dimension",
        kMHCProjRmsComputeHBwd,
        "a stream port");
    FTRAIN_REQUIRE(!(static_cast<int64_t>(grad_h_res_.num_dims) != 2 ||
                     static_cast<int64_t>(grad_h_res_.dims[0]) != static_cast<int64_t>(x_.dims[0])),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kMHCProjRmsComputeHBwd,
                   "grad_h_res");
    FTRAIN_REQUIRE(!(static_cast<int64_t>(grad_h_res_.num_dims) != 2 ||
                     static_cast<int64_t>(grad_h_res_.dims[1]) !=
                         static_cast<std::int64_t>(static_cast<uint64_t>(weight_.dims[0])) - 2 * streams),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an inconsistent dimension",
                   kMHCProjRmsComputeHBwd,
                   "grad_h_res");
    FTRAIN_REQUIRE(static_cast<uint64_t>(x_.dims[1]) != 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: the RMS reduction depth must be positive",
                   kMHCProjRmsComputeHBwd);
    FTRAIN_REQUIRE(eps_ > 0.0F && std::isfinite(eps_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: eps must be finite and positive, got %g",
                   kMHCProjRmsComputeHBwd,
                   static_cast<double>(eps_));
    FTRAIN_REQUIRE(compute_h_eps_ >= 0.0F && std::isfinite(compute_h_eps_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: compute_h_eps must be finite and non-negative, got %g",
                   kMHCProjRmsComputeHBwd,
                   static_cast<double>(compute_h_eps_));
}

bool ProjRmsComputeHBwdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    if (n_ > limit) { return false; }
    for (const FTrainTensor* tensor : {&grad_h_pre_,
                                       &grad_h_post_,
                                       &grad_h_res_,
                                       &grad_r_,
                                       &h_pre_,
                                       &h_post_,
                                       &proj_,
                                       &r_,
                                       &x_,
                                       &weight_,
                                       &alpha_pre_,
                                       &alpha_post_,
                                       &alpha_res_,
                                       &grad_x_,
                                       &grad_weight_,
                                       &grad_alpha_,
                                       &grad_bias_}) {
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
FTrainDataType computeType(const ProjRmsComputeHBwdProblem& problem) {
    const FTrainDataType first = problem.getGradHPreDataType();
    if (first == problem.getGradHPostDataType() && first == problem.getGradHResDataType() &&
        first == problem.getGradRDataType() && first == problem.getHPreDataType() &&
        first == problem.getHPostDataType() && first == problem.getRDataType() && first == problem.getXDataType() &&
        first == problem.getWeightDataType() && first == problem.getGradXDataType() &&
        first == problem.getGradWeightDataType() &&
        (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the projection RMS and compute-H backward: the entry points a Plan takes it through.
struct ProjRmsComputeHBwdPrimMeta final {
    bool (*isApplicable)(const ProjRmsComputeHBwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const ProjRmsComputeHBwdProblem& problem);
};

// The Meta of TImpl, an implementation of the projection RMS and compute-H backward: it has a static isApplicable(const
// ProjRmsComputeHBwdProblem&) and a constructor from const ProjRmsComputeHBwdProblem&.
template<typename TImpl>
ProjRmsComputeHBwdPrimMeta makeProjRmsComputeHBwdPrimMeta() {
    return ProjRmsComputeHBwdPrimMeta{
        [](const ProjRmsComputeHBwdProblem& problem) { return TImpl::isApplicable(problem); },
        [](const ProjRmsComputeHBwdProblem& problem) -> std::unique_ptr<Primitive> {
            return std::make_unique<TImpl>(problem);
        }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerProjRmsComputeHBwdPrim(std::map<std::string, ProjRmsComputeHBwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeProjRmsComputeHBwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "MHCProjRmsComputeHBwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the projection RMS and compute-H backward, in develop's registration order.
std::map<std::string, ProjRmsComputeHBwdPrimMeta> registerAllPrims() {
    std::map<std::string, ProjRmsComputeHBwdPrimMeta> result;
    registerProjRmsComputeHBwdPrim<Bf16ProjRmsComputeHBwd>(result);
    registerProjRmsComputeHBwdPrim<Bf16ProjRmsComputeHBwdMmac>(result);
    registerProjRmsComputeHBwdPrim<Bf16ProjRmsComputeHBwdMmacGradX>(result);
    registerProjRmsComputeHBwdPrim<Fp32ProjRmsComputeHBwd>(result);
    registerProjRmsComputeHBwdPrim<Fp32ProjRmsComputeHBwdMmac>(result);
    registerProjRmsComputeHBwdPrim<Fp32ProjRmsComputeHBwdMmacGradX>(result);
    registerProjRmsComputeHBwdPrim<Fp16ProjRmsComputeHBwd>(result);
    registerProjRmsComputeHBwdPrim<Fp16ProjRmsComputeHBwdMmac>(result);
    registerProjRmsComputeHBwdPrim<Fp16ProjRmsComputeHBwdMmacGradX>(result);
    registerProjRmsComputeHBwdPrim<MixedFp32ProjRmsComputeHBwd>(result);
    registerProjRmsComputeHBwdPrim<MixedFp32ProjRmsComputeHBwdMmac>(result);
    registerProjRmsComputeHBwdPrim<MixedFp32ProjRmsComputeHBwdMmacGradX>(result);
    return result;
}

// Every registered implementation of the projection RMS and compute-H backward by name, in name order, registered as
// the program starts; the generic one is not registered.
const std::map<std::string, ProjRmsComputeHBwdPrimMeta> all_prims = registerAllPrims();

// develop's ProjRmsComputeHBwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain,
// its preferred implementation first.
std::vector<std::string> findCandidates(const ProjRmsComputeHBwdProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16ProjRmsComputeHBwd"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16ProjRmsComputeHBwd"; break;
        case FTRAIN_DATA_TYPE_FP32:
            base = (problem.getXDataType() != problem.getWeightDataType()) ? "MixedFp32ProjRmsComputeHBwd"
                                                                           : "Fp32ProjRmsComputeHBwd";
            break;
        default: return {};
    }
    const auto rows         = problem.getRows();
    const auto outputs      = problem.getOutputs();
    const auto dtype        = computeType(problem);
    const bool n24_tile     = outputs == 24 && rows >= 128 && rows <= 513;
    const bool n20_tile     = outputs == 20 && rows >= 128 && rows <= 192;
    const bool n28_tile     = outputs == 28 && rows >= 128 && rows <= 192;
    const bool uniform_fp32 = dtype == FTRAIN_DATA_TYPE_FP32 && problem.getXDataType() == FTRAIN_DATA_TYPE_FP32 &&
                              problem.getWeightDataType() == FTRAIN_DATA_TYPE_FP32;
    const bool short_combined = problem.getReduction() == 1024 && problem.getProjDataType() == FTRAIN_DATA_TYPE_FP32 &&
                                ((dtype == FTRAIN_DATA_TYPE_FP16 && (n24_tile || n20_tile)) ||
                                 (dtype == FTRAIN_DATA_TYPE_BF16 && n24_tile && rows >= 256) ||
                                 (uniform_fp32 && (n24_tile || n20_tile || n28_tile))) &&
                                (problem.getDevice().arch == "gfx938");
    const bool short_ordered = problem.prefersShortOrderedBf16Mmac() && (problem.getDevice().arch == "gfx936");
    const auto preferred =
        ((problem.getOutputs() > 0 && problem.getOutputs() <= 32 && problem.getReduction() % 256 == 0) ||
         ((problem.supportsMaskedMmac() || problem.supportsUniformSeparateGradients()) &&
          (problem.getDevice().arch == "gfx938")))
            ? ((rows >= 64 && outputs >= 16 && !short_combined && !short_ordered) ? std::string("MmacGradX")
                                                                                  : std::string("Mmac"))
            : std::string("");
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"MmacGradX", "", "Mmac"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const ProjRmsComputeHBwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const ProjRmsComputeHBwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace mhc
}  // namespace ftrain

FTrainMHCProjRmsComputeHBwdPlanStruct::FTrainMHCProjRmsComputeHBwdPlanStruct(
    const FTrainMHCProjRmsComputeHBwdArgs& args) {
    const ftrain::mhc::ProjRmsComputeHBwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::mhc::GenericProjRmsComputeHBwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "MHCProjRmsComputeHBwd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::mhc::GenericProjRmsComputeHBwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::mhc::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::mhc::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::mhc::GenericProjRmsComputeHBwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::mhc::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::mhc::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "MHCProjRmsComputeHBwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
