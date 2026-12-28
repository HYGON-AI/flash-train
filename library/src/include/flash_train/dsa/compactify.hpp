// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_COMPACTIFY_HPP_
#define FTRAIN_DSA_COMPACTIFY_HPP_

#include <cstdint>
#include <memory>
#include <vector>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/plan/dsa.h"
#include "flash_train/primitive.hpp"
#include "flash_train/restrict.hpp"

namespace ftrain {
namespace dsa {

// One compactify call's parameters as a support checklist: walking the getters is the whole list of
// properties an implementation needs to decide whether it supports the call. The valid entries, those
// not negative, of every INT32 index row are packed to the front of the output row in their order, the
// rest of the row fills with -1, and the row's count of valid entries is written to topk_length. The
// tensors are args' own: args must outlive the Problem. Throws Exception with
// FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, such as a Tensor whose memory is null, and
// with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit in uint64_t.
class CompactifyProblem final {
  public:
    explicit CompactifyProblem(const FTrainDSACompactifyArgs& args, const Device& device,
                               const Restrictions& restrictions);

    void* getIndicesMemory() const noexcept { return indices_.memory; }
    void* getOutputMemory() const noexcept { return output_.memory; }
    void* getTopkLengthMemory() const noexcept { return topk_length_.memory; }

    uint32_t getNumRows() const noexcept { return indices_.dims[0]; }
    uint32_t getSelectionWidth() const noexcept { return indices_.dims[1]; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: each operand's element
    // count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    // The parallel scatter requires disjoint continuous storage, including lengths.
    bool hasOverlappingBuffers() const noexcept;

  private:
    const FTrainTensor& indices_;
    const FTrainTensor& output_;
    const FTrainTensor& topk_length_;
    Device device_;
    Restrictions restrictions_;
};

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSACompactifyPlanStruct final {
    // Converts args into the Problem of one compactify call, then takes the Primitives that support it,
    // each configured for that Problem: the generic implementation first, then the implementations the
    // finds select for it, falling back to every one that supports it, and never a null one. Throws
    // Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainDSACompactifyPlanStruct(const FTrainDSACompactifyArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
