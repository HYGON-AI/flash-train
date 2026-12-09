// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "attention_indices_kernel.hpp"
#include "flash_train/primitive/hygon/thd_attention_indices/int64_thd_attention_indices.hpp"

namespace ftrain {

void launchInt64ThdAttentionIndices(const ThdAttentionIndicesLaunchArgs& args, FTrainStream stream) {
    launchThdAttentionIndices<int64_t>(args, stream);
}

}  // namespace ftrain
