// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/common.hpp"
#include "flash_train/dsa/storage_cast.hpp"
#include "flash_train/error.hpp"

namespace ftrain {
namespace dsa {

namespace {

template<typename T>
__global__ void widenToFp32Kernel(const T* source, float* destination, std::uint64_t elements) {
    const std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < elements) { destination[index] = static_cast<float>(source[index]); }
}

}  // namespace

void castToFp32(hipStream_t stream, const void* source, FTrainDataType source_type, void* destination,
                std::uint64_t elements) {
    if (elements == 0) { return; }
    const auto blocks    = dim3(static_cast<unsigned int>((elements + 255) / 256));
    float* const widened = static_cast<float*>(destination);
    switch (source_type) {
        case FTRAIN_DATA_TYPE_BF16:
            hipLaunchKernelGGL((widenToFp32Kernel<__hip_bfloat16>),
                               blocks,
                               dim3(256),
                               0,
                               stream,
                               static_cast<const __hip_bfloat16*>(source),
                               widened,
                               elements);
            break;
        case FTRAIN_DATA_TYPE_FP16:
            hipLaunchKernelGGL((widenToFp32Kernel<__half>),
                               blocks,
                               dim3(256),
                               0,
                               stream,
                               static_cast<const __half*>(source),
                               widened,
                               elements);
            break;
        default:
            FTRAIN_THROW(FTRAIN_STATUS_UNSUPPORTED, "castToFp32 does not read %s", ftrain::dataTypeToText(source_type));
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}

}  // namespace dsa
}  // namespace ftrain
