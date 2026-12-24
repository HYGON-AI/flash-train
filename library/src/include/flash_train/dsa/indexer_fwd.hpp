// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_FWD_HPP_
#define FTRAIN_DSA_INDEXER_FWD_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/plan/dsa.h"
#include "flash_train/primitive.hpp"
#include "flash_train/restrict.hpp"

namespace ftrain {
namespace dsa {

// One Indexer forward call's parameters as a support checklist: walking the getters is the whole
// list of properties an implementation needs to decide whether it supports the call. The tensors,
// the Device and the Restrictions are referenced, not copied: args, device and restrictions must
// outlive the Problem. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are
// inconsistent, and with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit in uint64_t.
class IndexerFwdProblem final {
  public:
    explicit IndexerFwdProblem(const FTrainDSAIndexerFwdArgs& args, const Device& device,
                               const Restrictions& restrictions);

    void* getQueryMemory() const noexcept { return q_.memory; }
    void* getKeyMemory() const noexcept { return k_.memory; }
    void* getWeightsMemory() const noexcept { return w_.memory; }
    void* getScoresMemory() const noexcept { return scores_.memory; }

    uint32_t getBatch() const noexcept { return q_.dims[0]; }
    // Sq.
    uint32_t getQueryLength() const noexcept { return q_.dims[1]; }
    uint32_t getQueryHeads() const noexcept { return q_.dims[2]; }
    uint32_t getHeadDim() const noexcept { return q_.dims[3]; }
    // Sk.
    uint32_t getKeyLength() const noexcept { return k_.dims[1]; }

    FTrainDataType getQueryDataType() const noexcept { return q_.data_type; }
    FTrainDataType getKeyDataType() const noexcept { return k_.data_type; }
    FTrainDataType getWeightsDataType() const noexcept { return w_.data_type; }

    int64_t getRatio() const noexcept { return ratio_; }
    float getSmScale() const noexcept { return sm_scale_; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: ratio and each
    // operand's element count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

  private:
    const FTrainTensor& q_;
    const FTrainTensor& k_;
    const FTrainTensor& w_;
    const FTrainTensor& scores_;
    int64_t ratio_{};
    float sm_scale_{};
    const Device& device_;
    const Restrictions& restrictions_;
};

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSAIndexerFwdPlanStruct final {
    // Converts args into the Problem of one Indexer forward call, then takes the Primitives that
    // support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and
    // never a null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are
    // inconsistent, with FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not
    // support them, and with FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current
    // device.
    explicit FTrainDSAIndexerFwdPlanStruct(const FTrainDSAIndexerFwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
