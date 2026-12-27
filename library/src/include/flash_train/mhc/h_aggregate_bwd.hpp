// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_H_AGGREGATE_BWD_HPP_
#define FTRAIN_MHC_H_AGGREGATE_BWD_HPP_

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

// One H-aggregate backward call's parameters as a support checklist: walking the getters is the whole
// list of properties an implementation needs to decide whether it supports the call. grad_x is the
// aggregated gradient scaled by each stream's mapping, and grad_h_pre the aggregated gradient's dot
// product with each stream's channels. The tensors are args' own: args must outlive the Problem. Throws
// Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, such as a Tensor whose
// memory is null, and with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit in uint64_t.
class HAggregateBwdProblem final {
  public:
    explicit HAggregateBwdProblem(const FTrainMHCHAggregateBwdArgs& args, const Device& device,
                                  const Restrictions& restrictions);

    void* getGradAggregatedMemory() const noexcept { return grad_aggregated_.memory; }
    void* getXMemory() const noexcept { return x_.memory; }
    void* getHPreMemory() const noexcept { return h_pre_.memory; }
    void* getGradXMemory() const noexcept { return grad_x_.memory; }
    void* getGradHPreMemory() const noexcept { return grad_h_pre_.memory; }

    FTrainDataType getGradAggregatedDataType() const noexcept { return grad_aggregated_.data_type; }
    FTrainDataType getXDataType() const noexcept { return x_.data_type; }
    FTrainDataType getHPreDataType() const noexcept { return h_pre_.data_type; }
    FTrainDataType getGradXDataType() const noexcept { return grad_x_.data_type; }
    FTrainDataType getGradHPreDataType() const noexcept { return grad_h_pre_.data_type; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: each operand's element
    // count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    std::uint64_t getBatchStride() const noexcept {
        return static_cast<std::uint64_t>(x_.dims[0]) * static_cast<std::uint64_t>(x_.dims[1]);
    }

    std::uint64_t getChannels() const noexcept { return static_cast<std::uint64_t>(x_.dims[3]); }

    std::uint64_t getStreams() const noexcept { return static_cast<std::uint64_t>(x_.dims[2]); }

    bool hasEmptyOutput() const noexcept { return getBatchStride() == 0; }

  private:
    const FTrainTensor& grad_aggregated_;
    const FTrainTensor& x_;
    const FTrainTensor& h_pre_;
    const FTrainTensor& grad_x_;
    const FTrainTensor& grad_h_pre_;
    Device device_;
    Restrictions restrictions_;
};

// develop's torch layer always passed this compute type, whatever the operands' dtypes: the
// Primitives' applicability checks read it.
FTrainDataType computeType(const HAggregateBwdProblem& problem);

}  // namespace mhc
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainMHCHAggregateBwdPlanStruct final {
    // Converts args into the Problem of one H-aggregate backward call, then takes the Primitives that
    // support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainMHCHAggregateBwdPlanStruct(const FTrainMHCHAggregateBwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
