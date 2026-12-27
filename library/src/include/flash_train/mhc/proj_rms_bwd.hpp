// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_PROJ_RMS_BWD_HPP_
#define FTRAIN_MHC_PROJ_RMS_BWD_HPP_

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

// One projection RMS backward call's parameters as a support checklist: walking the getters is the
// whole list of properties an implementation needs to decide whether it supports the call. grad_x and
// grad_weight are the gradients of the forward's proj and r under grad_proj and grad_r, with the
// forward's x, weight and r. The tensors are args' own: args must outlive the Problem. Throws Exception
// with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, such as a Tensor whose memory is
// null, and with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit in uint64_t.
class ProjRmsBwdProblem final {
  public:
    explicit ProjRmsBwdProblem(const FTrainMHCProjRmsBwdArgs& args, const Device& device,
                               const Restrictions& restrictions);

    void* getGradProjMemory() const noexcept { return grad_proj_.memory; }
    void* getGradRMemory() const noexcept { return grad_r_.memory; }
    void* getXMemory() const noexcept { return x_.memory; }
    void* getWeightMemory() const noexcept { return weight_.memory; }
    void* getRMemory() const noexcept { return r_.memory; }
    void* getGradXMemory() const noexcept { return grad_x_.memory; }
    void* getGradWeightMemory() const noexcept { return grad_weight_.memory; }

    FTrainDataType getGradProjDataType() const noexcept { return grad_proj_.data_type; }
    FTrainDataType getGradRDataType() const noexcept { return grad_r_.data_type; }
    FTrainDataType getXDataType() const noexcept { return x_.data_type; }
    FTrainDataType getWeightDataType() const noexcept { return weight_.data_type; }
    FTrainDataType getRDataType() const noexcept { return r_.data_type; }
    FTrainDataType getGradXDataType() const noexcept { return grad_x_.data_type; }
    FTrainDataType getGradWeightDataType() const noexcept { return grad_weight_.data_type; }

    float getEps() const noexcept { return eps_; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: each operand's element
    // count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    std::uint64_t getOutputs() const noexcept { return static_cast<std::uint64_t>(weight_.dims[0]); }

    std::uint64_t getReduction() const noexcept { return static_cast<std::uint64_t>(x_.dims[1]); }

    std::uint64_t getRows() const noexcept { return static_cast<std::uint64_t>(x_.dims[0]); }

  private:
    const FTrainTensor& grad_proj_;
    const FTrainTensor& grad_r_;
    const FTrainTensor& x_;
    const FTrainTensor& weight_;
    const FTrainTensor& r_;
    const FTrainTensor& grad_x_;
    const FTrainTensor& grad_weight_;
    float eps_{};
    Device device_;
    Restrictions restrictions_;
};

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const ProjRmsBwdProblem& problem);

}  // namespace mhc
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainMHCProjRmsBwdPlanStruct final {
    // Converts args into the Problem of one projection RMS backward call, then takes the Primitives
    // that support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainMHCProjRmsBwdPlanStruct(const FTrainMHCProjRmsBwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
