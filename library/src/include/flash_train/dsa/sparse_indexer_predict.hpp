// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_SPARSE_INDEXER_PREDICT_HPP_
#define FTRAIN_DSA_SPARSE_INDEXER_PREDICT_HPP_

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/plan/dsa.h"
#include "flash_train/primitive.hpp"
#include "flash_train/restrict.hpp"

namespace ftrain {
namespace dsa {

// One sparse indexer predict call's parameters as a support checklist: walking the getters is the whole
// list of properties an implementation needs to decide whether it supports the call. A query row's raw
// score for a selected entry is the heads' ReLU'd scaled dots, each times its weight, summed; an entry
// out of range scores -INFINITY, and the row's predict is the softmax over its raw scores, zeros when
// every entry is out of range. The tensors are args' own: args must outlive the Problem. Throws
// Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, such as a Tensor whose
// memory is null, and with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit in uint64_t.
class SparseIndexerPredictProblem final {
  public:
    explicit SparseIndexerPredictProblem(const FTrainDSASparseIndexerPredictArgs& args, const Device& device,
                                         const Restrictions& restrictions);

    void* getQueryMemory() const noexcept { return q_.memory; }
    void* getKeyMemory() const noexcept { return k_.memory; }
    void* getWeightsMemory() const noexcept { return w_.memory; }
    void* getTopkIndicesMemory() const noexcept { return topk_indices_.memory; }
    void* getPredictMemory() const noexcept { return predict_.memory; }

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
    FTrainDataType getWeightsDataType() const noexcept { return w_.data_type; }

    float getSmScale() const noexcept { return sm_scale_; }
    bool getTopkIndicesGlobal() const noexcept { return topk_indices_global_; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: each operand's element
    // count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    bool isWideGlobalPool() const noexcept {
        // The direct LDS descriptor uses signed 32-bit byte offsets.
        constexpr auto max_rows = std::numeric_limits<std::int32_t>::max() / (128 * sizeof(std::uint16_t));
        return getTopkIndicesGlobal() && getBatch() == 1 && getHeadDim() == 128 &&
               (getQueryHeads() == 32 || getQueryHeads() == 64) && getSelectionWidth() == 512 &&
               getQueryLength() >= 4096 && getKeyLength() >= 16384 && getKeyLength() <= max_rows;
    }

  private:
    const FTrainTensor& q_;
    const FTrainTensor& k_;
    const FTrainTensor& w_;
    const FTrainTensor& topk_indices_;
    const FTrainTensor& predict_;
    float sm_scale_{};
    bool topk_indices_global_{};
    Device device_;
    Restrictions restrictions_;
};

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const SparseIndexerPredictProblem& problem);

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSASparseIndexerPredictPlanStruct final {
    // Converts args into the Problem of one sparse indexer predict call, then takes the Primitives that
    // support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainDSASparseIndexerPredictPlanStruct(const FTrainDSASparseIndexerPredictArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
