// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_THD_COMPRESSOR_RANK_ROW_HPP_
#define FTRAIN_DSA_THD_COMPRESSOR_RANK_ROW_HPP_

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

// One THD compressor rank-row call's parameters as a support checklist: walking the getters is the
// whole list of properties an implementation needs to decide whether it supports the call. Every
// compressed row of every sequence, as cu_seqlens_comp counts them, gets the local row of it in the
// rank that holds its group's last token, -1 for a row no rank holds. The scalars are the C API's
// values, which develop read as host tensors. The tensors are args' own: args must outlive the Problem.
// Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, such as a Tensor
// whose memory is null, and with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit in
// uint64_t.
class ThdCompressorRankRowProblem final {
  public:
    explicit ThdCompressorRankRowProblem(const FTrainDSAThdCompressorRankRowArgs& args, const Device& device,
                                         const Restrictions& restrictions);

    const int32_t* getCuSeqlens() const noexcept { return static_cast<const int32_t*>(cu_seqlens_.memory); }
    const int32_t* getCuSeqlensComp() const noexcept { return static_cast<const int32_t*>(cu_seqlens_comp_.memory); }
    int32_t* getRankRows() const noexcept { return static_cast<int32_t*>(rank_rows_.memory); }
    int getNumSequences() const noexcept { return static_cast<int>(cu_seqlens_.dims[0]) - 1; }
    int getMappedRows() const noexcept { return static_cast<int>(rank_rows_.dims[0]); }
    int getLocalRows() const noexcept { return static_cast<int>(local_rows_); }
    int getCpSize() const noexcept { return static_cast<int>(cp_size_); }
    int getRatio() const noexcept { return static_cast<int>(ratio_); }
    int getCompressorHalo() const noexcept { return static_cast<int>(compressor_halo_); }
    int getCapacity() const noexcept { return static_cast<int>(capacity_); }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

  private:
    const FTrainTensor& cu_seqlens_;
    const FTrainTensor& cu_seqlens_comp_;
    const FTrainTensor& rank_rows_;
    int64_t local_rows_{};
    int64_t cp_size_{};
    int64_t ratio_{};
    int64_t compressor_halo_{};
    int64_t capacity_{};
    Device device_;
    Restrictions restrictions_;
};

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSAThdCompressorRankRowPlanStruct final {
    // Converts args into the Problem of one THD compressor rank-row call, then takes the Primitives
    // that support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainDSAThdCompressorRankRowPlanStruct(const FTrainDSAThdCompressorRankRowArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
