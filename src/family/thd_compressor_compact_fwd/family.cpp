// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/control.h"
#include "flash_train/family/thd_compressor_compact_fwd/family.hpp"

#include "flash_train/primitive/hygon/thd_compressor_compact_fwd/bf16_thd_compressor_compact_fwd.hpp"
#include "flash_train/primitive/hygon/thd_compressor_compact_fwd/fp16_thd_compressor_compact_fwd.hpp"
#include "flash_train/primitive/hygon/thd_compressor_compact_fwd/fp32_thd_compressor_compact_fwd.hpp"

namespace ftrain {

std::vector<std::shared_ptr<const Primitive<ThdCompressorCompactFwdProblem>>>
ThdCompressorCompactFwdFamily::makeRecords() {
    return {std::make_shared<Bf16ThdCompressorCompactFwd>(), std::make_shared<Fp16ThdCompressorCompactFwd>(),
            std::make_shared<Fp32ThdCompressorCompactFwd>()};

}

}  // namespace ftrain
