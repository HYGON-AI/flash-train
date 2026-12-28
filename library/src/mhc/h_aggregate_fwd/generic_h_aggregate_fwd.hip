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
#include "flash_train/mhc/h_aggregate_fwd.hpp"
#include "flash_train/mhc/h_aggregate_fwd/generic_h_aggregate_fwd.hpp"

namespace ftrain {
namespace mhc {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* x;
    const void* h_pre;
    void* aggregated;
    FTrainDataType x_type;
    FTrainDataType h_pre_type;
    FTrainDataType aggregated_type;
    std::uint64_t rows;
    std::uint64_t streams;
    std::uint64_t channels;
};

// A thread per aggregated element: the streams' weighted sum of the row's values.
__global__ void genericHAggregateFwdKernel(GenericCall call) {
    const std::uint64_t total = call.rows * call.channels;
    for (std::uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total; index += gridDim.x * blockDim.x) {
        const std::uint64_t row     = index / call.channels;
        const std::uint64_t channel = index - row * call.channels;
        float sum                   = 0.0f;
        for (std::uint64_t stream = 0; stream < call.streams; ++stream) {
            const std::uint64_t mapping  = row * call.streams + stream;
            sum                         += loadElement(call.h_pre, mapping, call.h_pre_type) *
                   loadElement(call.x, mapping * call.channels + channel, call.x_type);
        }
        storeElement(call.aggregated, index, call.aggregated_type, sum);
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    {
        const std::uint64_t total = call.rows * call.channels;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericHAggregateFwdKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericHAggregateFwd::isApplicable(const HAggregateFwdProblem& problem) {
    for (const FTrainDataType type :
         {problem.getXDataType(), problem.getHPreDataType(), problem.getAggregatedDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    return true;
}

GenericHAggregateFwd::GenericHAggregateFwd(const HAggregateFwdProblem& problem)
    : x_(problem.getXMemory()), h_pre_(problem.getHPreMemory()), aggregated_(problem.getAggregatedMemory()),
      x_type_(problem.getXDataType()), h_pre_type_(problem.getHPreDataType()),
      aggregated_type_(problem.getAggregatedDataType()), rows_(problem.getBatchStride()),
      streams_(problem.getStreams()), channels_(problem.getChannels()) {}

void GenericHAggregateFwd::execute(void*, uint64_t, hipStream_t stream) const {
    const GenericCall call{x_, h_pre_, aggregated_, x_type_, h_pre_type_, aggregated_type_, rows_, streams_, channels_};
    launch(call, stream);
}

}  // namespace mhc
}  // namespace ftrain
