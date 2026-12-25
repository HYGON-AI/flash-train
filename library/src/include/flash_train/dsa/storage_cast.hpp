// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_STORAGE_CAST_HPP_
#define FTRAIN_DSA_STORAGE_CAST_HPP_

#include <cstdint>

#include "flash_train/common.h"

namespace ftrain {
namespace dsa {

// Enqueues on stream the widening of source's elements, in source_type, to FP32 in destination, which holds
// elements times 4 bytes; nothing when elements is 0. Throws Exception with FTRAIN_STATUS_UNSUPPORTED when
// source_type is not FP16 or BF16, and with FTRAIN_STATUS_INTERNAL_ERROR when a HIP call fails.
void castToFp32(hipStream_t stream, const void* source, FTrainDataType source_type, void* destination,
                std::uint64_t elements);

}  // namespace dsa
}  // namespace ftrain

#endif
