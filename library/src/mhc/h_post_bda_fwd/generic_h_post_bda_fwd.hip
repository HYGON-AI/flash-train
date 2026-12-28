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
#include "flash_train/mhc/h_post_bda_fwd.hpp"
#include "flash_train/mhc/h_post_bda_fwd/generic_h_post_bda_fwd.hpp"

namespace ftrain {
namespace mhc {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* h_res;
    const void* residual;
    const void* h_post;
    const void* x;
    const float* bias;
    void* output;
    FTrainDataType h_res_type;
    FTrainDataType residual_type;
    FTrainDataType h_post_type;
    FTrainDataType x_type;
    FTrainDataType output_type;
    std::uint64_t rows;
    std::uint64_t streams;
    std::uint64_t channels;
};

// A thread per output element: h_res' row times the residual's column, plus the stream's scaled channel value.
__global__ void genericHPostBdaFwdKernel(GenericCall call) {
    const std::uint64_t total = call.rows * call.streams * call.channels;
    for (std::uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total; index += gridDim.x * blockDim.x) {
        const std::uint64_t row_streams = call.streams * call.channels;
        const std::uint64_t row         = index / row_streams;
        const std::uint64_t stream      = (index - row * row_streams) / call.channels;
        const std::uint64_t channel     = index % call.channels;
        const std::uint64_t row_offset  = row * call.streams;
        float sum                       = 0.0f;
        for (std::uint64_t source = 0; source < call.streams; ++source) {
            sum += loadElement(call.h_res, (row_offset + source) * call.streams + stream, call.h_res_type) *
                   loadElement(call.residual, (row_offset + source) * call.channels + channel, call.residual_type);
        }
        const float value = loadElement(call.x, row * call.channels + channel, call.x_type) +
                            (call.bias != nullptr ? call.bias[channel] : 0.0f);
        storeElement(call.output,
                     index,
                     call.output_type,
                     sum + loadElement(call.h_post, row_offset + stream, call.h_post_type) * value);
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    {
        const std::uint64_t total = call.rows * call.streams * call.channels;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericHPostBdaFwdKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericHPostBdaFwd::isApplicable(const HPostBdaFwdProblem& problem) {
    for (const FTrainDataType type : {problem.getHResDataType(),
                                      problem.getResidualDataType(),
                                      problem.getHPostDataType(),
                                      problem.getXDataType(),
                                      problem.getOutputDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    return true;
}

GenericHPostBdaFwd::GenericHPostBdaFwd(const HPostBdaFwdProblem& problem)
    : h_res_(problem.getHResMemory()), residual_(problem.getResidualMemory()), h_post_(problem.getHPostMemory()),
      x_(problem.getXMemory()), bias_(static_cast<const float*>(problem.getBiasMemory())),
      output_(problem.getOutputMemory()), h_res_type_(problem.getHResDataType()),
      residual_type_(problem.getResidualDataType()), h_post_type_(problem.getHPostDataType()),
      x_type_(problem.getXDataType()), output_type_(problem.getOutputDataType()), rows_(problem.getBatchStride()),
      streams_(problem.getStreams()), channels_(problem.getChannels()) {}

void GenericHPostBdaFwd::execute(void*, uint64_t, hipStream_t stream) const {
    const GenericCall call{h_res_,
                           residual_,
                           h_post_,
                           x_,
                           bias_,
                           output_,
                           h_res_type_,
                           residual_type_,
                           h_post_type_,
                           x_type_,
                           output_type_,
                           rows_,
                           streams_,
                           channels_};
    launch(call, stream);
}

}  // namespace mhc
}  // namespace ftrain
