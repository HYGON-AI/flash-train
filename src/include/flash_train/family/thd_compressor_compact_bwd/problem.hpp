// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_THD_COMPRESSOR_COMPACT_BWD_PROBLEM_HPP_
#define FTRAIN_FAMILY_THD_COMPRESSOR_COMPACT_BWD_PROBLEM_HPP_

#include <cstdint>
#include <vector>

#include "flash_train/tensor.hpp"
#include "flash_train/operation/thd_compressor_compact_bwd.hpp"

namespace ftrain {

class ThdCompressorCompactBwdProblem final {
  public:
    ThdCompressorCompactBwdProblem(Tensor grad_compact, Tensor cu_seqlens, Tensor grad_hidden, Tensor grad_halo,
                                   Tensor global_start, Tensor ratio, Tensor compressor_halo,
                                   ThdCompressorCompactBwdAttributes attributes);

    const void* getGradCompact() const noexcept { return grad_compact_.getStorageView().getMemory(); }
    const int32_t* getCuSeqlens() const noexcept {
        return static_cast<const int32_t*>(cu_seqlens_.getStorageView().getMemory());
    }
    void* getGradHidden() const noexcept { return grad_hidden_.getStorageView().getMemory(); }
    void* getGradHalo() const noexcept { return grad_halo_.getStorageView().getMemory(); }
    int getNumSequences() const noexcept {
        return static_cast<int>(cu_seqlens_.getStorageView().getDims().front()) - 1;
    }
    int getLocalRows() const noexcept { return static_cast<int>(grad_hidden_.getStorageView().getDims().front()); }
    int getHaloRows() const noexcept { return static_cast<int>(grad_halo_.getStorageView().getDims().front()); }
    int getCapacity() const noexcept {
        return static_cast<int>(grad_compact_.getStorageView().getDims().front()) / getRatio();
    }
    int64_t getRowBytes() const;
    FTrainNumericType getNumericType() const noexcept { return grad_compact_.getStorageView().getNumericType(); }
    std::int64_t getGlobalStart() const noexcept;
    int getRatio() const noexcept;
    int getCompressorHalo() const noexcept;

    // The row storage dtype selects the primitive. Shape and buffer
    // alignment are bound and used by the launch for each problem.
    std::vector<std::uint64_t> getProblemKey() const;

  private:
    Tensor grad_compact_;
    Tensor cu_seqlens_;
    Tensor grad_hidden_;
    Tensor grad_halo_;
    Tensor global_start_;
    Tensor ratio_;
    Tensor compressor_halo_;
};

}  // namespace ftrain

#endif
