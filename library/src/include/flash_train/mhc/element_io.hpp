// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_ELEMENT_IO_HPP_
#define FTRAIN_MHC_ELEMENT_IO_HPP_

#include <cstdint>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/common.h"

namespace ftrain {
namespace mhc {

// One element of a Tensor in FP32, FP16 or BF16 read as FP32, and an FP32 value written back in that dtype: the
// generic implementations' kernels, which compute in FP32 whatever their operands' dtypes.
__device__ float loadElement(const void* memory, std::uint64_t index, FTrainDataType type) noexcept {
    switch (type) {
        case FTRAIN_DATA_TYPE_FP32: return static_cast<const float*>(memory)[index];
        case FTRAIN_DATA_TYPE_FP16: return static_cast<const __half*>(memory)[index];
        case FTRAIN_DATA_TYPE_BF16: return static_cast<const __hip_bfloat16*>(memory)[index];
        default: return 0.0f;
    }
}

__device__ void storeElement(void* memory, std::uint64_t index, FTrainDataType type, float value) noexcept {
    switch (type) {
        case FTRAIN_DATA_TYPE_FP32: static_cast<float*>(memory)[index] = value; return;
        case FTRAIN_DATA_TYPE_FP16: static_cast<__half*>(memory)[index] = __float2half(value); return;
        case FTRAIN_DATA_TYPE_BF16: static_cast<__hip_bfloat16*>(memory)[index] = __float2bfloat16(value); return;
        default: return;
    }
}

// The sum of a block's values, one per thread, every thread of the block calling: a tree in shared memory, so the
// order of the additions does not depend on the wave scheduling.
template<unsigned Threads>
__device__ float blockSum(float value) noexcept {
    __shared__ float partials[Threads];
    const unsigned tid = threadIdx.x;
    // Every thread has read the last sum before any writes its partial again.
    __syncthreads();
    partials[tid] = value;
    __syncthreads();
    for (unsigned stride = Threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) { partials[tid] += partials[tid + stride]; }
        __syncthreads();
    }
    return partials[0];
}

}  // namespace mhc
}  // namespace ftrain

#endif  // FTRAIN_MHC_ELEMENT_IO_HPP_
