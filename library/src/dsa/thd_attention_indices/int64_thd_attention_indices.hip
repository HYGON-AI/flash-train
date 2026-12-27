// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/thd_attention_indices/attention_indices_kernel.hpp"
#include "flash_train/dsa/thd_attention_indices/int64_thd_attention_indices.hpp"

namespace ftrain {
namespace dsa {

void launchInt64ThdAttentionIndices(const ThdAttentionIndicesLaunchArgs& args, hipStream_t stream) {
    launchThdAttentionIndices<int64_t>(args, stream);
}

}  // namespace dsa
}  // namespace ftrain
