// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_DENSE_INDEXER_SCORE_THD_HPP_
#define FTRAIN_DSA_DENSE_INDEXER_SCORE_THD_HPP_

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

// One THD dense indexer score call's parameters as a support checklist: walking the getters is the
// whole list of properties an implementation needs to decide whether it supports the call. A query
// row's score for a key of its sequence is the heads' ReLU'd scaled dots, each times its weight,
// summed; the row's denom is the log-sum-exp of its scores, both over the row's ratio-causal range of
// the sequence, a key past it masked out. The tensors are args' own: args must outlive the Problem.
// Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, such as a Tensor
// whose memory is null, and with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit in
// uint64_t.
class DenseIndexerScoreThdProblem final {
  public:
    explicit DenseIndexerScoreThdProblem(const FTrainDSADenseIndexerScoreThdArgs& args, const Device& device,
                                         const Restrictions& restrictions);

    void* getQueryMemory() const noexcept { return q_.memory; }
    void* getKeyMemory() const noexcept { return k_.memory; }
    void* getWeightsMemory() const noexcept { return w_.memory; }
    void* getOutMemory() const noexcept { return out_.memory; }
    void* getDenomMemory() const noexcept { return denom_.memory; }
    void* getCuSeqLensQMemory() const noexcept { return cu_seqlens_q_.memory; }
    void* getCuSeqLensKvMemory() const noexcept { return cu_seqlens_kv_.memory; }
    void* getCausalOffsetsMemory() const noexcept {
        return q_causal_offsets_ == nullptr ? nullptr : q_causal_offsets_->memory;
    }

    uint32_t getTotalQ() const noexcept { return q_.dims[0]; }
    uint32_t getTotalK() const noexcept { return k_.dims[0]; }
    uint32_t getNumSequences() const noexcept { return cu_seqlens_q_.dims[0] - 1; }
    uint32_t getQueryHeads() const noexcept { return q_.dims[1]; }
    uint32_t getHeadDim() const noexcept { return q_.dims[2]; }

    FTrainDataType getQueryDataType() const noexcept { return q_.data_type; }
    FTrainDataType getKeyDataType() const noexcept { return k_.data_type; }
    FTrainDataType getWeightsDataType() const noexcept { return w_.data_type; }

    int64_t getRatio() const noexcept { return ratio_; }
    float getSmScale() const noexcept { return sm_scale_; }
    int64_t getMaxSeqlenKv() const noexcept { return max_seqlen_kv_; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: ratio and max_seqlen_kv and
    // each operand's element count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

  private:
    const FTrainTensor& q_;
    const FTrainTensor& k_;
    const FTrainTensor& w_;
    const FTrainTensor& out_;
    const FTrainTensor& denom_;
    const FTrainTensor& cu_seqlens_q_;
    const FTrainTensor& cu_seqlens_kv_;
    const FTrainTensor* q_causal_offsets_;
    int64_t ratio_{};
    float sm_scale_{};
    int64_t max_seqlen_kv_{};
    Device device_;
    Restrictions restrictions_;
};

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const DenseIndexerScoreThdProblem& problem);

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSADenseIndexerScoreThdPlanStruct final {
    // Converts args into the Problem of one THD dense indexer score call, then takes the Primitives
    // that support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainDSADenseIndexerScoreThdPlanStruct(const FTrainDSADenseIndexerScoreThdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
