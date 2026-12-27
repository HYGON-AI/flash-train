// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_TOPK_HPP_
#define FTRAIN_DSA_INDEXER_TOPK_HPP_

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

// One Indexer top-K call's parameters as a support checklist: walking the getters is the whole list of
// properties an implementation needs to decide whether it supports the call. Of every FP32 score row,
// the top_k greatest columns among those its request holds, which are the request's seq_lens entry less
// the tokens after the row's task within next_n and no more than the row's columns, go to out_indices,
// -1 past what the row holds; with order_values they come by score, the greatest first, and out_values
// holds their scores, -infinity past the selection. A non-finite score ranks as develop's kernels rank
// it, a NaN above every other score; an implementation that selects one may list it or leave -1 and
// -infinity in its slot. Whether the selection must be stable is the Restrictions'. The tensors are
// args' own: args must outlive the Problem. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when
// args are inconsistent, such as a Tensor whose memory is null, and with FTRAIN_STATUS_OVERFLOW when a
// tensor's byte size does not fit in uint64_t.
class IndexerTopKProblem final {
  public:
    explicit IndexerTopKProblem(const FTrainDSAIndexerTopKArgs& args, const Device& device,
                                const Restrictions& restrictions);

    void* getInputValuesMemory() const noexcept { return input_values_.memory; }
    void* getSeqLensMemory() const noexcept { return seq_lens_.memory; }
    void* getOutIndicesMemory() const noexcept { return out_indices_.memory; }
    void* getOutValuesMemory() const noexcept { return out_values_ == nullptr ? nullptr : out_values_->memory; }

    uint64_t getNumRows() const noexcept { return input_values_.dims[0]; }
    uint64_t getNumColumns() const noexcept { return input_values_.dims[1]; }
    uint64_t getNumSequences() const noexcept { return seq_lens_.dims[0]; }

    int64_t getTopK() const noexcept { return top_k_; }
    int64_t getNextN() const noexcept { return next_n_; }
    bool getOrderValues() const noexcept { return order_values_; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: top_k and next_n and each
    // operand's element count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    bool supportsOrderedRows() const noexcept {
        return (restrictions_.force_deterministic && getNumColumns() <= 16384 && getTopK() <= 2048) ||
               (getOrderValues() && getNumRows() == 4096 && getNumColumns() == 4096 && getTopK() == 2048);
    }

    bool usesDeterministicSelection() const noexcept { return restrictions_.force_deterministic; }

  private:
    const FTrainTensor& input_values_;
    const FTrainTensor& seq_lens_;
    const FTrainTensor& out_indices_;
    const FTrainTensor* out_values_;
    int64_t top_k_{};
    int64_t next_n_{};
    bool order_values_{};
    Device device_;
    Restrictions restrictions_;
};

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSAIndexerTopKPlanStruct final {
    // Converts args into the Problem of one Indexer top-K call, then takes the Primitives that support
    // it, each configured for that Problem: the generic implementation first, then the implementations
    // the finds select for it, falling back to every one that supports it, and never a null one. Throws
    // Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainDSAIndexerTopKPlanStruct(const FTrainDSAIndexerTopKArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
