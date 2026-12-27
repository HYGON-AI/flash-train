// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "flash_train/common.hpp"
#include "flash_train/error.hpp"
#include "flash_train/mhc/element_io.hpp"
#include "flash_train/mhc/h_aggregate_bwd.hpp"
#include "flash_train/mhc/h_aggregate_bwd/generic_h_aggregate_bwd.hpp"

namespace ftrain {
namespace mhc {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* grad_aggregated;
    const void* x;
    const void* h_pre;
    void* grad_x;
    void* grad_h_pre;
    FTrainDataType grad_aggregated_type;
    FTrainDataType x_type;
    FTrainDataType h_pre_type;
    FTrainDataType grad_x_type;
    FTrainDataType grad_h_pre_type;
    std::uint64_t rows;
    std::uint64_t streams;
    std::uint64_t channels;
};

// A thread per x element: its mapping's value times the aggregated gradient of its channel.
__global__ void genericHAggregateBwdXKernel(GenericCall call) {
    const std::uint64_t total = call.rows * call.streams * call.channels;
    for (std::uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total; index += gridDim.x * blockDim.x) {
        const std::uint64_t row_channels = call.streams * call.channels;
        const std::uint64_t row          = index / row_channels;
        const std::uint64_t stream       = (index - row * row_channels) / call.channels;
        const std::uint64_t channel      = index % call.channels;
        const float grad = loadElement(call.grad_aggregated, row * call.channels + channel, call.grad_aggregated_type);
        storeElement(call.grad_x,
                     index,
                     call.grad_x_type,
                     loadElement(call.h_pre, row * call.streams + stream, call.h_pre_type) * grad);
    }
}

// A thread per mapping element: the aggregated gradient's dot product with its channel values.
__global__ void genericHAggregateBwdHKernel(GenericCall call) {
    const std::uint64_t total = call.rows * call.streams;
    for (std::uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total; index += gridDim.x * blockDim.x) {
        const std::uint64_t row = index / call.streams;
        float sum               = 0.0f;
        for (std::uint64_t channel = 0; channel < call.channels; ++channel) {
            sum += loadElement(call.grad_aggregated, row * call.channels + channel, call.grad_aggregated_type) *
                   loadElement(call.x, index * call.channels + channel, call.x_type);
        }
        storeElement(call.grad_h_pre, index, call.grad_h_pre_type, sum);
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    {
        const std::uint64_t total = call.rows * call.streams * call.channels;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericHAggregateBwdXKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }

    {
        const std::uint64_t total = call.rows * call.streams;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericHAggregateBwdHKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericHAggregateBwd::isApplicable(const HAggregateBwdProblem& problem) {
    for (const FTrainDataType type : {problem.getGradAggregatedDataType(),
                                      problem.getXDataType(),
                                      problem.getHPreDataType(),
                                      problem.getGradXDataType(),
                                      problem.getGradHPreDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    return true;
}

GenericHAggregateBwd::GenericHAggregateBwd(const HAggregateBwdProblem& problem)
    : grad_aggregated_(problem.getGradAggregatedMemory()), x_(problem.getXMemory()), h_pre_(problem.getHPreMemory()),
      grad_x_(problem.getGradXMemory()), grad_h_pre_(problem.getGradHPreMemory()),
      grad_aggregated_type_(problem.getGradAggregatedDataType()), x_type_(problem.getXDataType()),
      h_pre_type_(problem.getHPreDataType()), grad_x_type_(problem.getGradXDataType()),
      grad_h_pre_type_(problem.getGradHPreDataType()), rows_(problem.getBatchStride()), streams_(problem.getStreams()),
      channels_(problem.getChannels()) {}

void GenericHAggregateBwd::execute(void*, uint64_t, hipStream_t stream) const {
    const GenericCall call{grad_aggregated_,
                           x_,
                           h_pre_,
                           grad_x_,
                           grad_h_pre_,
                           grad_aggregated_type_,
                           x_type_,
                           h_pre_type_,
                           grad_x_type_,
                           grad_h_pre_type_,
                           rows_,
                           streams_,
                           channels_};
    launch(call, stream);
}

}  // namespace mhc
}  // namespace ftrain
