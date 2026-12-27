// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_THD_COMPRESSOR_COMPACT_FWD_HPP_
#define FTRAIN_DSA_THD_COMPRESSOR_COMPACT_FWD_HPP_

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

// One THD compressor compact forward call's parameters as a support checklist: walking the getters is
// the whole list of properties an implementation needs to decide whether it supports the call. The
// groups of every sequence whose last token reaches past the rank's rows, less the compressor halo, are
// copied into the compact rows, group by group of ratio tokens, each from the local rows or the halo
// rows before them and zeros where neither holds it; group_ids and positions tell each group's place in
// its sequence, and the three prefixes count the local and the global groups of every sequence. The
// scalars are the C API's values, which develop read as host tensors. The tensors are args' own: args
// must outlive the Problem. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are
// inconsistent, such as a Tensor whose memory is null, and with FTRAIN_STATUS_OVERFLOW when a tensor's
// byte size does not fit in uint64_t.
class ThdCompressorCompactFwdProblem final {
  public:
    explicit ThdCompressorCompactFwdProblem(const FTrainDSAThdCompressorCompactFwdArgs& args, const Device& device,
                                            const Restrictions& restrictions);

    const void* getHidden() const noexcept { return hidden_.memory; }
    const void* getHalo() const noexcept { return halo_.memory; }
    const int32_t* getCuSeqlens() const noexcept { return static_cast<const int32_t*>(cu_seqlens_.memory); }
    void* getCompact() const noexcept { return compact_.memory; }
    int32_t* getGroupIds() const noexcept { return static_cast<int32_t*>(group_ids_.memory); }
    int32_t* getPositions() const noexcept { return static_cast<int32_t*>(positions_.memory); }
    int32_t* getLocalCu() const noexcept { return static_cast<int32_t*>(local_cu_.memory); }
    int32_t* getLocalCuComp() const noexcept { return static_cast<int32_t*>(local_cu_comp_.memory); }
    int32_t* getGlobalCuComp() const noexcept { return static_cast<int32_t*>(global_cu_comp_.memory); }
    int getNumSequences() const noexcept { return static_cast<int>(cu_seqlens_.dims[0]) - 1; }
    int getLocalRows() const noexcept { return static_cast<int>(hidden_.dims[0]); }
    int getHaloRows() const noexcept { return static_cast<int>(halo_.dims[0]); }
    int getCapacity() const noexcept { return static_cast<int>(group_ids_.dims[0]); }
    FTrainDataType getHiddenDataType() const noexcept { return hidden_.data_type; }
    std::int64_t getGlobalStart() const noexcept { return global_start_; }
    int getRatio() const noexcept { return static_cast<int>(ratio_); }
    int getCompressorHalo() const noexcept { return static_cast<int>(compressor_halo_); }
    std::int64_t getRowBytes() const noexcept { return row_bytes_; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

  private:
    const FTrainTensor& hidden_;
    const FTrainTensor& halo_;
    const FTrainTensor& cu_seqlens_;
    const FTrainTensor& compact_;
    const FTrainTensor& group_ids_;
    const FTrainTensor& positions_;
    const FTrainTensor& local_cu_;
    const FTrainTensor& local_cu_comp_;
    const FTrainTensor& global_cu_comp_;
    int64_t global_start_{};
    int64_t ratio_{};
    int64_t compressor_halo_{};
    std::int64_t row_bytes_ = 0;
    Device device_;
    Restrictions restrictions_;
};

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSAThdCompressorCompactFwdPlanStruct final {
    // Converts args into the Problem of one THD compressor compact forward call, then takes the
    // Primitives that support it, each configured for that Problem: the generic implementation first,
    // then the implementations the finds select for it, falling back to every one that supports it, and
    // never a null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are
    // inconsistent, with FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support
    // them, and with FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainDSAThdCompressorCompactFwdPlanStruct(const FTrainDSAThdCompressorCompactFwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
