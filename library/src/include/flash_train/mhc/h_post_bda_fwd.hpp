// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_H_POST_BDA_FWD_HPP_
#define FTRAIN_MHC_H_POST_BDA_FWD_HPP_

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

class HPostBdaFwdProblem;

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const HPostBdaFwdProblem& problem);
// One H-post BDA forward call's parameters as a support checklist: walking the getters is the whole
// list of properties an implementation needs to decide whether it supports the call. Each output
// stream's value is h_res' row times the residual, plus h_post scaling the channel values with the
// bias. The bias is optional: absent, nothing is added. The tensors are args' own: args must outlive
// the Problem. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, such as
// a Tensor whose memory is null, and with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit
// in uint64_t.
class HPostBdaFwdProblem final {
  public:
    explicit HPostBdaFwdProblem(const FTrainMHCHPostBdaFwdArgs& args, const Device& device,
                                const Restrictions& restrictions);

    void* getHResMemory() const noexcept { return h_res_.memory; }
    void* getResidualMemory() const noexcept { return residual_.memory; }
    void* getHPostMemory() const noexcept { return h_post_.memory; }
    void* getXMemory() const noexcept { return x_.memory; }
    void* getBiasMemory() const noexcept { return bias_ == nullptr ? nullptr : bias_->memory; }
    void* getOutputMemory() const noexcept { return output_.memory; }

    FTrainDataType getHResDataType() const noexcept { return h_res_.data_type; }
    FTrainDataType getResidualDataType() const noexcept { return residual_.data_type; }
    FTrainDataType getHPostDataType() const noexcept { return h_post_.data_type; }
    FTrainDataType getXDataType() const noexcept { return x_.data_type; }
    FTrainDataType getOutputDataType() const noexcept { return output_.data_type; }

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

    bool hasEmptyOutput() const noexcept { return getBatchStride() == 0 || getChannels() == 0; }

    bool hasVectorChannels(bool allow_narrow_fp32 = false) const noexcept {
        const auto channels = getChannels();
        return channels % 8 == 0 || (computeType(*this) == FTRAIN_DATA_TYPE_FP32 && channels % 4 == 0 &&
                                     getStreams() != 16 && getBatchStride() >= 128 && channels >= 512 &&
                                     (allow_narrow_fp32 || getStreams() != 8 || channels >= 1024));
    }

  private:
    const FTrainTensor& h_res_;
    const FTrainTensor& residual_;
    const FTrainTensor& h_post_;
    const FTrainTensor& x_;
    const FTrainTensor* bias_;
    const FTrainTensor& output_;
    Device device_;
    Restrictions restrictions_;
};

}  // namespace mhc
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainMHCHPostBdaFwdPlanStruct final {
    // Converts args into the Problem of one H-post BDA forward call, then takes the Primitives that
    // support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainMHCHPostBdaFwdPlanStruct(const FTrainMHCHPostBdaFwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
