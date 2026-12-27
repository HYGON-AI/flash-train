// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_PROJ_RMS_COMPUTE_H_BWD_HPP_
#define FTRAIN_MHC_PROJ_RMS_COMPUTE_H_BWD_HPP_

#include <cstdint>
#include <memory>
#include <vector>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/plan/mhc.h"
#include "flash_train/primitive.hpp"
#include "flash_train/restrict.hpp"

namespace ftrain {
namespace mhc {

class ProjRmsComputeHBwdProblem;

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const ProjRmsComputeHBwdProblem& problem);
// One projection RMS and compute-H backward call's parameters as a support checklist: walking the
// getters is the whole list of properties an implementation needs to decide whether it supports the
// call. grad_x, grad_weight, grad_alpha and grad_bias are the gradients of the forward's x, weight,
// alphas and bias under the gradients of its h_pre, h_post, h_res and r, with the forward's saved
// activations, proj and r. Whether the gradient must be ordered is the Restrictions'. The tensors are
// args' own: args must outlive the Problem. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when
// args are inconsistent, such as a Tensor whose memory is null, and with FTRAIN_STATUS_OVERFLOW when a
// tensor's byte size does not fit in uint64_t.
class ProjRmsComputeHBwdProblem final {
  public:
    explicit ProjRmsComputeHBwdProblem(const FTrainMHCProjRmsComputeHBwdArgs& args, const Device& device,
                                       const Restrictions& restrictions);

    void* getGradHPreMemory() const noexcept { return grad_h_pre_.memory; }
    void* getGradHPostMemory() const noexcept { return grad_h_post_.memory; }
    void* getGradHResMemory() const noexcept { return grad_h_res_.memory; }
    void* getGradRMemory() const noexcept { return grad_r_.memory; }
    void* getHPreMemory() const noexcept { return h_pre_.memory; }
    void* getHPostMemory() const noexcept { return h_post_.memory; }
    void* getProjMemory() const noexcept { return proj_.memory; }
    void* getRMemory() const noexcept { return r_.memory; }
    void* getXMemory() const noexcept { return x_.memory; }
    void* getWeightMemory() const noexcept { return weight_.memory; }
    void* getAlphaPreMemory() const noexcept { return alpha_pre_.memory; }
    void* getAlphaPostMemory() const noexcept { return alpha_post_.memory; }
    void* getAlphaResMemory() const noexcept { return alpha_res_.memory; }
    void* getGradXMemory() const noexcept { return grad_x_.memory; }
    void* getGradWeightMemory() const noexcept { return grad_weight_.memory; }
    void* getGradAlphaMemory() const noexcept { return grad_alpha_.memory; }
    void* getGradBiasMemory() const noexcept { return grad_bias_.memory; }

    FTrainDataType getGradHPreDataType() const noexcept { return grad_h_pre_.data_type; }
    FTrainDataType getGradHPostDataType() const noexcept { return grad_h_post_.data_type; }
    FTrainDataType getGradHResDataType() const noexcept { return grad_h_res_.data_type; }
    FTrainDataType getGradRDataType() const noexcept { return grad_r_.data_type; }
    FTrainDataType getHPreDataType() const noexcept { return h_pre_.data_type; }
    FTrainDataType getHPostDataType() const noexcept { return h_post_.data_type; }
    FTrainDataType getProjDataType() const noexcept { return proj_.data_type; }
    FTrainDataType getRDataType() const noexcept { return r_.data_type; }
    FTrainDataType getXDataType() const noexcept { return x_.data_type; }
    FTrainDataType getWeightDataType() const noexcept { return weight_.data_type; }
    FTrainDataType getAlphaPreDataType() const noexcept { return alpha_pre_.data_type; }
    FTrainDataType getAlphaPostDataType() const noexcept { return alpha_post_.data_type; }
    FTrainDataType getAlphaResDataType() const noexcept { return alpha_res_.data_type; }
    FTrainDataType getGradXDataType() const noexcept { return grad_x_.data_type; }
    FTrainDataType getGradWeightDataType() const noexcept { return grad_weight_.data_type; }
    FTrainDataType getGradAlphaDataType() const noexcept { return grad_alpha_.data_type; }
    FTrainDataType getGradBiasDataType() const noexcept { return grad_bias_.data_type; }

    int64_t getN() const noexcept { return n_; }
    float getEps() const noexcept { return eps_; }
    float getComputeHEps() const noexcept { return compute_h_eps_; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: n and each operand's
    // element count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    std::uint64_t getNumStreams() const noexcept { return static_cast<std::uint64_t>(n_); }

    std::uint64_t getOutputs() const noexcept { return static_cast<std::uint64_t>(weight_.dims[0]); }

    std::uint64_t getReduction() const noexcept { return static_cast<std::uint64_t>(x_.dims[1]); }

    std::uint64_t getRows() const noexcept { return static_cast<std::uint64_t>(x_.dims[0]); }

    std::int64_t getStreamCount() const noexcept { return n_; }

    bool prefersOrderedUniformMmac() const noexcept {
        const auto rows = getRows(), reduction = getReduction();
        return getProjDataType() == FTRAIN_DATA_TYPE_FP32 && rows <= 1024 && getOutputs() >= 16 && reduction >= 1024 &&
               (rows >= 64 || reduction == 28672);
    }

    bool prefersShortOrderedBf16Mmac() const noexcept {
        return computeType(*this) == FTRAIN_DATA_TYPE_BF16 && getProjDataType() == FTRAIN_DATA_TYPE_FP32 &&
               getReduction() == 512 && getOutputs() == 24 && getRows() >= 64 && getRows() <= 256;
    }

    bool supportsMaskedMmac() const noexcept {
        const auto k = getReduction(), n = getOutputs();
        return getRows() >= 64 && n > 16 && n <= 32 && n % 4 == 0 && k >= 4096 && k % 16 == 0 && k % 256 != 0 &&
               getXDataType() == FTRAIN_DATA_TYPE_BF16 && getWeightDataType() == FTRAIN_DATA_TYPE_FP32 &&
               getProjDataType() == FTRAIN_DATA_TYPE_FP32;
    }

    bool supportsUniformSeparateGradients() const noexcept {
        const auto k = getReduction(), n = getOutputs();
        const auto dtype = getXDataType();
        return getRows() >= 64 && n >= 16 && n <= 32 && k >= 4096 && k % 8 == 0 && k % 256 != 0 &&
               dtype == getWeightDataType() &&
               (dtype == FTRAIN_DATA_TYPE_FP32 || dtype == FTRAIN_DATA_TYPE_BF16 || dtype == FTRAIN_DATA_TYPE_FP16);
    }

    bool usesOrderedBackward() const noexcept { return restrictions_.force_deterministic; }

  private:
    const FTrainTensor& grad_h_pre_;
    const FTrainTensor& grad_h_post_;
    const FTrainTensor& grad_h_res_;
    const FTrainTensor& grad_r_;
    const FTrainTensor& h_pre_;
    const FTrainTensor& h_post_;
    const FTrainTensor& proj_;
    const FTrainTensor& r_;
    const FTrainTensor& x_;
    const FTrainTensor& weight_;
    const FTrainTensor& alpha_pre_;
    const FTrainTensor& alpha_post_;
    const FTrainTensor& alpha_res_;
    const FTrainTensor& grad_x_;
    const FTrainTensor& grad_weight_;
    const FTrainTensor& grad_alpha_;
    const FTrainTensor& grad_bias_;
    int64_t n_{};
    float eps_{};
    float compute_h_eps_{};
    Device device_;
    Restrictions restrictions_;
};

}  // namespace mhc
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainMHCProjRmsComputeHBwdPlanStruct final {
    // Converts args into the Problem of one projection RMS and compute-H backward call, then takes the
    // Primitives that support it, each configured for that Problem: the generic implementation first,
    // then the implementations the finds select for it, falling back to every one that supports it, and
    // never a null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are
    // inconsistent, with FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support
    // them, and with FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainMHCProjRmsComputeHBwdPlanStruct(const FTrainMHCProjRmsComputeHBwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
