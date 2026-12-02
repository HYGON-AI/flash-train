// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/control.h"
#include "flash_train/family/thd_compressor_compact_bwd/family.hpp"

#include "flash_train/primitive/hygon/thd_compressor_compact_bwd/bf16_thd_compressor_compact_bwd.hpp"
#include "flash_train/primitive/hygon/thd_compressor_compact_bwd/fp16_thd_compressor_compact_bwd.hpp"
#include "flash_train/primitive/hygon/thd_compressor_compact_bwd/fp32_thd_compressor_compact_bwd.hpp"

namespace ftrain {

std::vector<std::shared_ptr<const Primitive<ThdCompressorCompactBwdProblem>>>
ThdCompressorCompactBwdFamily::makeRecords() {
    return {std::make_shared<Bf16ThdCompressorCompactBwd>(), std::make_shared<Fp16ThdCompressorCompactBwd>(),
            std::make_shared<Fp32ThdCompressorCompactBwd>()};

}

}  // namespace ftrain
