// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_H_POST_BDA_BWD_HPP_
#define FTRAIN_MHC_H_POST_BDA_BWD_HPP_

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

class HPostBdaBwdProblem;

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const HPostBdaBwdProblem& problem);
// One H-post BDA backward call's parameters as a support checklist: walking the getters is the whole
// list of properties an implementation needs to decide whether it supports the call. The gradients of
// the forward's residual, x, h_res, h_post and bias under grad_output; grad_bias is optional, absent
// when the call does not produce it. The tensors are args' own: args must outlive the Problem. Throws
// Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, such as a Tensor whose
// memory is null, and with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit in uint64_t.
class HPostBdaBwdProblem final {
  public:
    explicit HPostBdaBwdProblem(const FTrainMHCHPostBdaBwdArgs& args, const Device& device,
                                const Restrictions& restrictions);

    static constexpr int kBiasTileRows           = 128;
    static constexpr int kLowpStoredBiasTileRows = 256;

    void* getGradOutputMemory() const noexcept { return grad_output_.memory; }
    void* getResidualMemory() const noexcept { return residual_.memory; }
    void* getXMemory() const noexcept { return x_.memory; }
    void* getBiasMemory() const noexcept { return bias_ == nullptr ? nullptr : bias_->memory; }
    void* getHResMemory() const noexcept { return h_res_.memory; }
    void* getHPostMemory() const noexcept { return h_post_.memory; }
    void* getGradResidualMemory() const noexcept { return grad_residual_.memory; }
    void* getGradXMemory() const noexcept { return grad_x_.memory; }
    void* getGradHResMemory() const noexcept { return grad_h_res_.memory; }
    void* getGradHPostMemory() const noexcept { return grad_h_post_.memory; }
    void* getGradBiasMemory() const noexcept { return grad_bias_ == nullptr ? nullptr : grad_bias_->memory; }

    FTrainDataType getGradOutputDataType() const noexcept { return grad_output_.data_type; }
    FTrainDataType getResidualDataType() const noexcept { return residual_.data_type; }
    FTrainDataType getXDataType() const noexcept { return x_.data_type; }
    FTrainDataType getHResDataType() const noexcept { return h_res_.data_type; }
    FTrainDataType getHPostDataType() const noexcept { return h_post_.data_type; }
    FTrainDataType getGradResidualDataType() const noexcept { return grad_residual_.data_type; }
    FTrainDataType getGradXDataType() const noexcept { return grad_x_.data_type; }
    FTrainDataType getGradHResDataType() const noexcept { return grad_h_res_.data_type; }
    FTrainDataType getGradHPostDataType() const noexcept { return grad_h_post_.data_type; }
    FTrainDataType getGradBiasDataType() const noexcept {
        return grad_bias_ == nullptr ? FTRAIN_DATA_TYPE_FP32 : grad_bias_->data_type;
    }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: each operand's element
    // count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    std::uint64_t getBatchStride() const noexcept {
        return static_cast<std::uint64_t>(residual_.dims[0]) * static_cast<std::uint64_t>(residual_.dims[1]);
    }

    std::uint64_t getChannels() const noexcept { return static_cast<std::uint64_t>(residual_.dims[3]); }

    std::uint64_t getStreams() const noexcept { return static_cast<std::uint64_t>(h_res_.dims[2]); }

    bool hasBias() const noexcept { return getBiasMemory() != nullptr; }

    bool hasBiasGradient() const noexcept { return getGradBiasMemory() != nullptr; }

    bool hasNarrowBf16BiasShape() const noexcept {
        const auto channels = getChannels();
        return hasBiasGradient() && computeType(*this) == FTRAIN_DATA_TYPE_BF16 && getStreams() == 8 &&
               channels >= 512 && channels < 1024 && channels % 8 == 4 && getBatchStride() > 0;
    }

    bool hasVectorChannels() const noexcept {
        const auto channels = getChannels();
        return channels % 8 == 0 || (computeType(*this) == FTRAIN_DATA_TYPE_FP32 && channels % 4 == 0 &&
                                     getStreams() != 16 && getBatchStride() >= 128 && channels >= 512);
    }

  private:
    const FTrainTensor& grad_output_;
    const FTrainTensor& residual_;
    const FTrainTensor& x_;
    const FTrainTensor* bias_;
    const FTrainTensor& h_res_;
    const FTrainTensor& h_post_;
    const FTrainTensor& grad_residual_;
    const FTrainTensor& grad_x_;
    const FTrainTensor& grad_h_res_;
    const FTrainTensor& grad_h_post_;
    const FTrainTensor* grad_bias_;
    Device device_;
    Restrictions restrictions_;
};

}  // namespace mhc
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainMHCHPostBdaBwdPlanStruct final {
    // Converts args into the Problem of one H-post BDA backward call, then takes the Primitives that
    // support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainMHCHPostBdaBwdPlanStruct(const FTrainMHCHPostBdaBwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
