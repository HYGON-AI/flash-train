// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_BWD_DENSE_HPP_
#define FTRAIN_DSA_INDEXER_BWD_DENSE_HPP_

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

// One dense indexer backward call's parameters as a support checklist: walking the getters is the whole
// list of properties an implementation needs to decide whether it supports the call. The indexer's loss
// gradient comes back through a query row's logits, in place over the row's key columns, and from there
// to the query's heads and weights and to the keys, each head's score a ReLU'd scaled dot with a key
// times its weight, over the row's ratio-causal range. Whether the backward must be ordered is the
// Restrictions'. The tensors are args' own: args must outlive the Problem. Throws Exception with
// FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, such as a Tensor whose memory is null, and
// with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit in uint64_t.
class IndexerBwdDenseProblem final {
  public:
    explicit IndexerBwdDenseProblem(const FTrainDSAIndexerBwdDenseArgs& args, const Device& device,
                                    const Restrictions& restrictions);

    void* getIndexQMemory() const noexcept { return index_q_.memory; }
    void* getWeightsMemory() const noexcept { return weights_.memory; }
    void* getIndexKMemory() const noexcept { return index_k_.memory; }
    void* getAttnScoreMemory() const noexcept { return attn_score_.memory; }
    void* getAttnL1NormMemory() const noexcept { return attn_l1norm_.memory; }
    void* getIndexScoreMemory() const noexcept { return index_score_.memory; }
    void* getIndexLseMemory() const noexcept { return index_lse_.memory; }
    void* getGradIndexScoreMemory() const noexcept { return grad_index_score_.memory; }
    void* getDqMemory() const noexcept { return dq_.memory; }
    void* getDwMemory() const noexcept { return dw_.memory; }
    void* getDkMemory() const noexcept { return dk_.memory; }
    void* getGradLossMemory() const noexcept { return grad_loss_.memory; }

    uint32_t getBatch() const noexcept { return index_q_.dims[0]; }
    uint32_t getQueryLength() const noexcept { return index_q_.dims[1]; }
    // Hq.
    uint32_t getHeads() const noexcept { return index_q_.dims[2]; }
    uint32_t getHeadDim() const noexcept { return index_q_.dims[3]; }
    // Sk.
    uint32_t getKeyLength() const noexcept { return index_k_.dims[1]; }

    FTrainDataType getIndexQDataType() const noexcept { return index_q_.data_type; }
    FTrainDataType getWeightsDataType() const noexcept { return weights_.data_type; }
    FTrainDataType getIndexKDataType() const noexcept { return index_k_.data_type; }
    FTrainDataType getDqDataType() const noexcept { return dq_.data_type; }
    FTrainDataType getDwDataType() const noexcept { return dw_.data_type; }
    FTrainDataType getDkDataType() const noexcept { return dk_.data_type; }
    FTrainDataType getGradLossDataType() const noexcept { return grad_loss_.data_type; }

    int64_t getRatio() const noexcept { return ratio_; }
    float getSmScale() const noexcept { return sm_scale_; }
    float getLossCoeff() const noexcept { return loss_coeff_; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: ratio and each operand's
    // element count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    bool hasUnitSmScale() const noexcept { return getSmScale() == 1.0f; }

    bool isInPlace() const noexcept { return getIndexScoreMemory() == getGradIndexScoreMemory(); }

    bool usesOrderedBackward() const noexcept { return restrictions_.force_deterministic; }

  private:
    const FTrainTensor& index_q_;
    const FTrainTensor& weights_;
    const FTrainTensor& index_k_;
    const FTrainTensor& attn_score_;
    const FTrainTensor& attn_l1norm_;
    const FTrainTensor& index_score_;
    const FTrainTensor& index_lse_;
    const FTrainTensor& grad_index_score_;
    const FTrainTensor& dq_;
    const FTrainTensor& dw_;
    const FTrainTensor& dk_;
    const FTrainTensor& grad_loss_;
    int64_t ratio_{};
    float sm_scale_{};
    float loss_coeff_{};
    Device device_;
    Restrictions restrictions_;
};

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const IndexerBwdDenseProblem& problem);

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSAIndexerBwdDensePlanStruct final {
    // Converts args into the Problem of one indexer backward call, then takes the Primitives that
    // support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainDSAIndexerBwdDensePlanStruct(const FTrainDSAIndexerBwdDenseArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
