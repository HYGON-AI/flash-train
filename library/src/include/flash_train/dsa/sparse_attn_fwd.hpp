// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_ATTN_FWD_HPP_
#define FTRAIN_DSA_SPARSE_ATTN_FWD_HPP_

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

// One sparse attention forward call's parameters as a support checklist: walking the getters is the
// whole list of properties an implementation needs to decide whether it supports the call. A token's
// head attends over its selected entries, each score its scaled dot with the entry's key, and out is
// the softmax's expectation of the entries' leading value_dim elements, the attention sink folded into
// the softmax; lse is the log-sum-exp of the scores without the sink. An entry out of range, or past
// the token's topk_length when there is one, does not contribute. The tensors are args' own: args must
// outlive the Problem. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent,
// such as a Tensor whose memory is null, and with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does
// not fit in uint64_t.
class SparseAttnFwdProblem final {
  public:
    explicit SparseAttnFwdProblem(const FTrainDSASparseAttnFwdArgs& args, const Device& device,
                                  const Restrictions& restrictions);

    void* getQueryMemory() const noexcept { return q_.memory; }
    void* getKvMemory() const noexcept { return kv_.memory; }
    void* getAttnSinkMemory() const noexcept { return attn_sink_.memory; }
    void* getTopkIndicesMemory() const noexcept { return topk_indices_.memory; }
    void* getTopkLengthMemory() const noexcept { return topk_length_ == nullptr ? nullptr : topk_length_->memory; }
    void* getOutMemory() const noexcept { return out_.memory; }
    void* getLseMemory() const noexcept { return lse_.memory; }

    uint32_t getTokens() const noexcept { return q_.dims[0]; }
    uint32_t getKvTokens() const noexcept { return kv_.dims[0]; }
    // Hq.
    uint32_t getHeads() const noexcept { return q_.dims[1]; }
    // D, the head dimension of q and of each KV token.
    uint32_t getHeadDim() const noexcept { return q_.dims[2]; }
    // Dv, the columns of out and the leading columns of each KV token.
    uint32_t getValueDim() const noexcept { return out_.dims[2]; }
    // K.
    uint32_t getSelectionWidth() const noexcept { return topk_indices_.dims[1]; }

    FTrainDataType getQueryDataType() const noexcept { return q_.data_type; }
    FTrainDataType getKvDataType() const noexcept { return kv_.data_type; }
    FTrainDataType getOutDataType() const noexcept { return out_.data_type; }

    float getSoftmaxScale() const noexcept { return softmax_scale_; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: each operand's element
    // count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    bool hasNonEmptyInputs() const noexcept { return getTokens() != 0 && getKvTokens() != 0; }

    bool hasNonEmptySelection() const noexcept { return getSelectionWidth() != 0; }

    bool hasSingleKvHead() const noexcept { return kv_.num_dims == 2 || kv_.dims[1] == 1; }

  private:
    const FTrainTensor& q_;
    const FTrainTensor& kv_;
    const FTrainTensor& attn_sink_;
    const FTrainTensor& topk_indices_;
    const FTrainTensor* topk_length_;
    const FTrainTensor& out_;
    const FTrainTensor& lse_;
    float softmax_scale_{};
    Device device_;
    Restrictions restrictions_;
};

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const SparseAttnFwdProblem& problem);

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSASparseAttnFwdPlanStruct final {
    // Converts args into the Problem of one sparse attention forward call, then takes the Primitives
    // that support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainDSASparseAttnFwdPlanStruct(const FTrainDSASparseAttnFwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
