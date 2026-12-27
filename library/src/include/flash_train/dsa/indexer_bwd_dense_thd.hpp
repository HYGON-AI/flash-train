// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_BWD_DENSE_THD_HPP_
#define FTRAIN_DSA_INDEXER_BWD_DENSE_THD_HPP_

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

// One THD dense indexer backward call's parameters as a support checklist: walking the getters is the
// whole list of properties an implementation needs to decide whether it supports the call. The packed
// sequences' indexer loss gradient comes back through each query row's logits, in place over the row's
// score columns, and from there to the row's heads and weights and to its sequence's keys, each head's
// score a ReLU'd scaled dot with a key times its weight, over the row's ratio-causal range of its
// sequence. Whether the backward must be ordered is the Restrictions'. The tensors are args' own: args
// must outlive the Problem. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are
// inconsistent, such as a Tensor whose memory is null, and with FTRAIN_STATUS_OVERFLOW when a tensor's
// byte size does not fit in uint64_t.
class IndexerBwdDenseThdProblem final {
  public:
    explicit IndexerBwdDenseThdProblem(const FTrainDSAIndexerBwdDenseThdArgs& args, const Device& device,
                                       const Restrictions& restrictions);

    void* getIndexQMemory() const noexcept { return index_q_.memory; }
    void* getWeightsMemory() const noexcept { return weights_.memory; }
    void* getIndexKMemory() const noexcept { return index_k_.memory; }
    void* getAttnScoreMemory() const noexcept { return attn_score_.memory; }
    void* getAttnL1NormMemory() const noexcept { return attn_l1norm_.memory; }
    void* getIndexScoreMemory() const noexcept { return index_score_.memory; }
    void* getIndexLseMemory() const noexcept { return index_lse_.memory; }
    void* getCuSeqLensQMemory() const noexcept { return cu_seqlens_q_.memory; }
    void* getCuSeqLensKMemory() const noexcept { return cu_seqlens_k_.memory; }
    void* getCausalOffsetsMemory() const noexcept {
        return q_causal_offsets_ == nullptr ? nullptr : q_causal_offsets_->memory;
    }
    void* getGradIndexScoreMemory() const noexcept { return grad_index_score_.memory; }
    void* getDqMemory() const noexcept { return dq_.memory; }
    void* getDwMemory() const noexcept { return dw_.memory; }
    void* getDkMemory() const noexcept { return dk_.memory; }
    void* getGradLossMemory() const noexcept { return grad_loss_.memory; }

    uint32_t getTotalQ() const noexcept { return index_q_.dims[0]; }
    uint32_t getTotalK() const noexcept { return index_k_.dims[0]; }
    uint32_t getNumSequences() const noexcept { return cu_seqlens_q_.dims[0] - 1; }
    // Hq.
    uint32_t getHeads() const noexcept { return index_q_.dims[1]; }
    uint32_t getHeadDim() const noexcept { return index_q_.dims[2]; }
    uint32_t getMaxSeqlenKv() const noexcept { return attn_score_.dims[1]; }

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

    // The width of a stripe the short-wide kernel takes of a wide score row at a time.
    static constexpr std::uint64_t kShortWideStripe = 8192;

    bool canStripeShortWide() const noexcept {
        const auto rows  = getTotalQ();
        const auto width = getMaxSeqlenKv();
        if (!isShortWideGeometry() || rows > 64 || width < 2 * kShortWideStripe) return false;
        const auto stripes = (width + kShortWideStripe - 1) / kShortWideStripe;
        return stripes * rows * 64 * 129 <= getTotalK() * 128;
    }

    bool isInPlace() const noexcept { return getIndexScoreMemory() == getGradIndexScoreMemory(); }

    bool isShortWideGeometry() const noexcept {
        const auto rows  = getTotalQ();
        const auto width = getMaxSeqlenKv();
        return getHeads() == 64 && getHeadDim() == 128 && getRatio() > 0 && getNumSequences() >= 1 &&
               getNumSequences() <= 16 && rows >= 1 && rows <= 256 && width >= kShortWideStripe && width % 16 == 0 &&
               width <= (std::uint64_t{2} << 30) / (rows * 64 * sizeof(std::uint16_t));
    }

    bool usesOrderedBackward() const noexcept { return restrictions_.force_deterministic; }

  private:
    const FTrainTensor& index_q_;
    const FTrainTensor& weights_;
    const FTrainTensor& index_k_;
    const FTrainTensor& attn_score_;
    const FTrainTensor& attn_l1norm_;
    const FTrainTensor& index_score_;
    const FTrainTensor& index_lse_;
    const FTrainTensor& cu_seqlens_q_;
    const FTrainTensor& cu_seqlens_k_;
    const FTrainTensor* q_causal_offsets_;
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
FTrainDataType computeType(const IndexerBwdDenseThdProblem& problem);

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSAIndexerBwdDenseThdPlanStruct final {
    // Converts args into the Problem of one THD indexer backward call, then takes the Primitives that
    // support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainDSAIndexerBwdDenseThdPlanStruct(const FTrainDSAIndexerBwdDenseThdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
