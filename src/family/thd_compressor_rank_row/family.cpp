// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/control.h"
#include "flash_train/family/thd_compressor_rank_row/family.hpp"

#include "flash_train/primitive/hygon/thd_compressor_rank_row/int32_thd_compressor_rank_row.hpp"


namespace ftrain {

std::vector<std::shared_ptr<const Primitive<ThdCompressorRankRowProblem>>> ThdCompressorRankRowFamily::makeRecords() {
    return {std::make_shared<Int32ThdCompressorRankRow>()};
}

}  // namespace ftrain
