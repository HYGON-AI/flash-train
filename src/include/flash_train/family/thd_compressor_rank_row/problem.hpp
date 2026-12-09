// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_THD_COMPRESSOR_RANK_ROW_PROBLEM_HPP_
#define FTRAIN_FAMILY_THD_COMPRESSOR_RANK_ROW_PROBLEM_HPP_

#include <cstdint>
#include <vector>

#include "flash_train/tensor.hpp"
#include "flash_train/operation/thd_compressor_rank_row.hpp"

namespace ftrain {

class ThdCompressorRankRowProblem final {
  public:
    ThdCompressorRankRowProblem(Tensor cu_seqlens, Tensor cu_seqlens_comp, Tensor rank_rows, Tensor local_rows,
                                Tensor cp_size, Tensor ratio, Tensor compressor_halo, Tensor capacity,
                                ThdCompressorRankRowAttributes attributes);

    const int32_t* getCuSeqlens() const noexcept {
        return static_cast<const int32_t*>(cu_seqlens_.getStorageView().getMemory());
    }
    const int32_t* getCuSeqlensComp() const noexcept {
        return static_cast<const int32_t*>(cu_seqlens_comp_.getStorageView().getMemory());
    }
    int32_t* getRankRows() const noexcept { return static_cast<int32_t*>(rank_rows_.getStorageView().getMemory()); }
    int getNumSequences() const noexcept {
        return static_cast<int>(cu_seqlens_.getStorageView().getDims().front()) - 1;
    }
    int getMappedRows() const noexcept { return static_cast<int>(rank_rows_.getStorageView().getDims().front()); }
    int getLocalRows() const noexcept;
    int getCpSize() const noexcept;
    int getRatio() const noexcept;
    int getCompressorHalo() const noexcept;
    int getCapacity() const noexcept;

    // Every validated problem selects Int32ThdCompressorRankRow. The launch
    // selects the kernel using the geometry bound during configure().
    std::vector<std::uint64_t> getProblemKey() const;

  private:
    Tensor cu_seqlens_;
    Tensor cu_seqlens_comp_;
    Tensor rank_rows_;
    Tensor local_rows_;
    Tensor cp_size_;
    Tensor ratio_;
    Tensor compressor_halo_;
    Tensor capacity_;
};

}  // namespace ftrain

#endif
