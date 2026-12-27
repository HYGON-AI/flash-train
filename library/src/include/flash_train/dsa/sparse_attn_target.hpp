// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_ATTN_TARGET_HPP_
#define FTRAIN_DSA_SPARSE_ATTN_TARGET_HPP_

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

// One sparse attention target call's parameters as a support checklist: walking the getters is the
// whole list of properties an implementation needs to decide whether it supports the call. A query
// row's score for a selected entry is its heads' scaled dots, each exponentiated less the row's
// log-sum-exp for that head, summed; an entry out of range scores zero, and the row's target is its
// scores over their sum. The tensors are args' own: args must outlive the Problem. Throws Exception
// with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, such as a Tensor whose memory is
// null, and with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit in uint64_t.
class SparseAttnTargetProblem final {
  public:
    explicit SparseAttnTargetProblem(const FTrainDSASparseAttnTargetArgs& args, const Device& device,
                                     const Restrictions& restrictions);

    void* getQueryMemory() const noexcept { return q_.memory; }
    void* getKeyMemory() const noexcept { return k_.memory; }
    void* getLseMemory() const noexcept { return lse_.memory; }
    void* getTopkIndicesMemory() const noexcept { return topk_indices_.memory; }
    void* getTargetMemory() const noexcept { return target_.memory; }

    uint32_t getBatch() const noexcept { return q_.dims[0]; }
    // Sq.
    uint32_t getQueryLength() const noexcept { return q_.dims[1]; }
    uint32_t getQueryHeads() const noexcept { return q_.dims[2]; }
    uint32_t getHeadDim() const noexcept { return q_.dims[3]; }
    // Sk.
    uint32_t getKeyLength() const noexcept { return k_.dims[1]; }
    // topk.
    uint32_t getSelectionWidth() const noexcept { return topk_indices_.dims[2]; }

    FTrainDataType getQueryDataType() const noexcept { return q_.data_type; }
    FTrainDataType getKeyDataType() const noexcept { return k_.data_type; }

    float getSoftmaxScale() const noexcept { return softmax_scale_; }
    bool getTopkIndicesGlobal() const noexcept { return topk_indices_global_; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: each operand's element
    // count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    bool hasFixedTarget576Geometry() const noexcept {
        return hasNativeTarget576Geometry() && getQueryLength() == 4096 && getKeyLength() == 4096 &&
               getSelectionWidth() == 2048;
    }

    bool hasNativePadded512Geometry() const noexcept {
        return getQueryHeads() == 64 && getHeadDim() == 512 && getQueryLength() >= 1024 &&
               hasNativeTargetGeometry(512, getSelectionWidth());
    }

    bool hasNativeSmallHeadsGeometry() const noexcept {
        const auto heads = getQueryHeads();
        const auto width = getHeadDim();
        const auto topk  = getSelectionWidth();
        return (heads == 16 || heads == 32) && (width == 512 || width == 576) && hasNativeTargetGeometry(width, topk);
    }

    bool hasNativeTarget576Geometry() const noexcept {
        const auto heads = getQueryHeads();
        return (heads == 32 || heads == 64) && getHeadDim() == 576 && hasNativeTargetGeometry(576, getSelectionWidth());
    }

  private:
    const FTrainTensor& q_;
    const FTrainTensor& k_;
    const FTrainTensor& lse_;
    const FTrainTensor& topk_indices_;
    const FTrainTensor& target_;
    float softmax_scale_{};
    bool topk_indices_global_{};
    Device device_;
    Restrictions restrictions_;

    bool hasNativeTargetGeometry(std::uint64_t width, std::uint64_t topk) const noexcept {
        return getBatch() == 1 && (topk == 2048 || topk == 2051) && getQueryLength() != 0 && getKeyLength() != 0 &&
               getKeyLength() <= 2147483647ULL / (2 * width);
    }
};

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const SparseAttnTargetProblem& problem);

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSASparseAttnTargetPlanStruct final {
    // Converts args into the Problem of one sparse attention target call, then takes the Primitives
    // that support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainDSASparseAttnTargetPlanStruct(const FTrainDSASparseAttnTargetArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
