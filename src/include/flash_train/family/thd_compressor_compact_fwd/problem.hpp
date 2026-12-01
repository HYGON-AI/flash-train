// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_THD_COMPRESSOR_COMPACT_FWD_PROBLEM_HPP_
#define FTRAIN_FAMILY_THD_COMPRESSOR_COMPACT_FWD_PROBLEM_HPP_

#include <cstdint>
#include <vector>

#include "flash_train/tensor.hpp"
#include "flash_train/operation/thd_compressor_compact_fwd.hpp"

namespace ftrain {

class ThdCompressorCompactFwdProblem final {
  public:
    ThdCompressorCompactFwdProblem(Tensor hidden, Tensor halo, Tensor cu_seqlens, Tensor compact, Tensor group_ids,
                                   Tensor positions, Tensor local_cu, Tensor local_cu_comp, Tensor global_cu_comp,
                                   Tensor global_start, Tensor ratio, Tensor compressor_halo,
                                   ThdCompressorCompactFwdAttributes attributes);

    const void* getHidden() const noexcept { return hidden_.getStorageView().getMemory(); }
    const void* getHalo() const noexcept { return halo_.getStorageView().getMemory(); }
    const int32_t* getCuSeqlens() const noexcept {
        return static_cast<const int32_t*>(cu_seqlens_.getStorageView().getMemory());
    }
    void* getCompact() const noexcept { return compact_.getStorageView().getMemory(); }
    int32_t* getGroupIds() const noexcept { return static_cast<int32_t*>(group_ids_.getStorageView().getMemory()); }
    int32_t* getPositions() const noexcept { return static_cast<int32_t*>(positions_.getStorageView().getMemory()); }
    int32_t* getLocalCu() const noexcept { return static_cast<int32_t*>(local_cu_.getStorageView().getMemory()); }
    int32_t* getLocalCuComp() const noexcept {
        return static_cast<int32_t*>(local_cu_comp_.getStorageView().getMemory());
    }
    int32_t* getGlobalCuComp() const noexcept {
        return static_cast<int32_t*>(global_cu_comp_.getStorageView().getMemory());
    }
    int getNumSequences() const noexcept {
        return static_cast<int>(cu_seqlens_.getStorageView().getDims().front()) - 1;
    }
    int getLocalRows() const noexcept { return static_cast<int>(hidden_.getStorageView().getDims().front()); }
    int getHaloRows() const noexcept { return static_cast<int>(halo_.getStorageView().getDims().front()); }
    int getCapacity() const noexcept { return static_cast<int>(group_ids_.getStorageView().getDims().front()); }
    int64_t getRowBytes() const;
    FTrainNumericType getNumericType() const noexcept { return hidden_.getStorageView().getNumericType(); }
    std::int64_t getGlobalStart() const noexcept;
    int getRatio() const noexcept;
    int getCompressorHalo() const noexcept;

    // The row storage dtype selects the primitive. Shape and buffer
    // alignment are bound and used by the launch for each problem.
    std::vector<std::uint64_t> getProblemKey() const;

  private:
    Tensor hidden_;
    Tensor halo_;
    Tensor cu_seqlens_;
    Tensor compact_;
    Tensor group_ids_;
    Tensor positions_;
    Tensor local_cu_;
    Tensor local_cu_comp_;
    Tensor global_cu_comp_;
    Tensor global_start_;
    Tensor ratio_;
    Tensor compressor_halo_;
};

}  // namespace ftrain

#endif
