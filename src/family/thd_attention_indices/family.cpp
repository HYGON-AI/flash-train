// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/control.h"
#include "flash_train/family/thd_attention_indices/family.hpp"

#include "flash_train/primitive/hygon/thd_attention_indices/int32_thd_attention_indices.hpp"
#include "flash_train/primitive/hygon/thd_attention_indices/int64_thd_attention_indices.hpp"

namespace ftrain {

std::vector<std::shared_ptr<const Primitive<ThdAttentionIndicesProblem>>> ThdAttentionIndicesFamily::makeRecords() {
    return {std::make_shared<Int32ThdAttentionIndices>(), std::make_shared<Int64ThdAttentionIndices>()};
}

}  // namespace ftrain
