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
#include "flash_train/mhc/h_post_bda_bwd.hpp"
#include "flash_train/mhc/h_post_bda_bwd/generic_h_post_bda_bwd.hpp"

namespace ftrain {
namespace mhc {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* grad_output;
    const void* residual;
    const void* x;
    const float* bias;
    const void* h_res;
    const void* h_post;
    void* grad_residual;
    void* grad_x;
    void* grad_h_res;
    void* grad_h_post;
    void* grad_bias;
    FTrainDataType grad_output_type;
    FTrainDataType residual_type;
    FTrainDataType x_type;
    FTrainDataType h_res_type;
    FTrainDataType h_post_type;
    FTrainDataType grad_residual_type;
    FTrainDataType grad_x_type;
    FTrainDataType grad_h_res_type;
    FTrainDataType grad_h_post_type;
    FTrainDataType grad_bias_type;
    std::uint64_t rows;
    std::uint64_t streams;
    std::uint64_t channels;
};

// A thread per residual element: h_res' row times the output gradient's column of the channel.
__global__ void genericHPostBdaBwdResidualKernel(GenericCall call) {
    const std::uint64_t total = call.rows * call.streams * call.channels;
    for (std::uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total; index += gridDim.x * blockDim.x) {
        const std::uint64_t row_streams = call.streams * call.channels;
        const std::uint64_t row         = index / row_streams;
        const std::uint64_t stream      = (index - row * row_streams) / call.channels;
        const std::uint64_t channel     = index % call.channels;
        const std::uint64_t row_offset  = row * call.streams;
        float sum                       = 0.0f;
        for (std::uint64_t output = 0; output < call.streams; ++output) {
            sum +=
                loadElement(call.h_res, (row_offset + stream) * call.streams + output, call.h_res_type) *
                loadElement(call.grad_output, (row_offset + output) * call.channels + channel, call.grad_output_type);
        }
        storeElement(call.grad_residual, index, call.grad_residual_type, sum);
    }
}

// A thread per h_res element: the residual's row times the output gradient's row of the column stream.
__global__ void genericHPostBdaBwdHResKernel(GenericCall call) {
    const std::uint64_t total = call.rows * call.streams * call.streams;
    for (std::uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total; index += gridDim.x * blockDim.x) {
        // The matrix of the element, its row's stream offset, and the element's two streams within it.
        const std::uint64_t cells      = call.streams * call.streams;
        const std::uint64_t matrix     = index / cells;
        const std::uint64_t row_offset = matrix * call.streams;
        const std::uint64_t source     = (index - matrix * cells) / call.streams;
        const std::uint64_t stream     = index % call.streams;
        float sum                      = 0.0f;
        for (std::uint64_t channel = 0; channel < call.channels; ++channel) {
            sum +=
                loadElement(call.residual, (row_offset + source) * call.channels + channel, call.residual_type) *
                loadElement(call.grad_output, (row_offset + stream) * call.channels + channel, call.grad_output_type);
        }
        storeElement(call.grad_h_res, index, call.grad_h_res_type, sum);
    }
}

// A thread per row and stream: the output gradient's dot product with the row's channel values.
__global__ void genericHPostBdaBwdHPostKernel(GenericCall call) {
    const std::uint64_t total = call.rows * call.streams;
    for (std::uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total; index += gridDim.x * blockDim.x) {
        const std::uint64_t row = index / call.streams;
        float sum               = 0.0f;
        for (std::uint64_t channel = 0; channel < call.channels; ++channel) {
            const float value = loadElement(call.x, row * call.channels + channel, call.x_type) +
                                (call.bias != nullptr ? call.bias[channel] : 0.0f);
            sum += loadElement(call.grad_output, index * call.channels + channel, call.grad_output_type) * value;
        }
        storeElement(call.grad_h_post, index, call.grad_h_post_type, sum);
    }
}

// A thread per row and channel: the output gradient's dot product with the row's streams' h_post values.
__global__ void genericHPostBdaBwdXKernel(GenericCall call) {
    const std::uint64_t total = call.rows * call.channels;
    for (std::uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total; index += gridDim.x * blockDim.x) {
        const std::uint64_t row        = index / call.channels;
        const std::uint64_t channel    = index % call.channels;
        const std::uint64_t row_offset = row * call.streams;
        float sum                      = 0.0f;
        for (std::uint64_t stream = 0; stream < call.streams; ++stream) {
            sum +=
                loadElement(call.grad_output, (row_offset + stream) * call.channels + channel, call.grad_output_type) *
                loadElement(call.h_post, row_offset + stream, call.h_post_type);
        }
        storeElement(call.grad_x, index, call.grad_x_type, sum);
    }
}

// A thread per channel: the output gradient's product with h_post, summed over every row and stream.
__global__ void genericHPostBdaBwdBiasKernel(GenericCall call) {
    for (std::uint64_t channel  = blockIdx.x * blockDim.x + threadIdx.x; channel < call.channels;
         channel               += gridDim.x * blockDim.x) {
        float sum = 0.0f;
        for (std::uint64_t index = 0; index < call.rows * call.streams; ++index) {
            sum += loadElement(call.grad_output, index * call.channels + channel, call.grad_output_type) *
                   loadElement(call.h_post, index, call.h_post_type);
        }
        storeElement(call.grad_bias, channel, call.grad_bias_type, sum);
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    {
        const std::uint64_t total = call.rows * call.streams * call.channels;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericHPostBdaBwdResidualKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }

    {
        const std::uint64_t total = call.rows * call.streams * call.streams;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericHPostBdaBwdHResKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }

    {
        const std::uint64_t total = call.rows * call.streams;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericHPostBdaBwdHPostKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }

    {
        const std::uint64_t total = call.rows * call.channels;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericHPostBdaBwdXKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }

    if (call.grad_bias != nullptr) {
        {
            const std::uint64_t total = call.channels;
            if (total != 0) {
                const unsigned blocks =
                    static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
                genericHPostBdaBwdBiasKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
            }
        }
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericHPostBdaBwd::isApplicable(const HPostBdaBwdProblem& problem) {
    for (const FTrainDataType type : {problem.getGradOutputDataType(),
                                      problem.getResidualDataType(),
                                      problem.getXDataType(),
                                      problem.getHResDataType(),
                                      problem.getHPostDataType(),
                                      problem.getGradResidualDataType(),
                                      problem.getGradXDataType(),
                                      problem.getGradHResDataType(),
                                      problem.getGradHPostDataType(),
                                      problem.getGradBiasDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    return true;
}

GenericHPostBdaBwd::GenericHPostBdaBwd(const HPostBdaBwdProblem& problem)
    : grad_output_(problem.getGradOutputMemory()), residual_(problem.getResidualMemory()), x_(problem.getXMemory()),
      bias_(static_cast<const float*>(problem.getBiasMemory())), h_res_(problem.getHResMemory()),
      h_post_(problem.getHPostMemory()), grad_residual_(problem.getGradResidualMemory()),
      grad_x_(problem.getGradXMemory()), grad_h_res_(problem.getGradHResMemory()),
      grad_h_post_(problem.getGradHPostMemory()), grad_bias_(problem.getGradBiasMemory()),
      grad_output_type_(problem.getGradOutputDataType()), residual_type_(problem.getResidualDataType()),
      x_type_(problem.getXDataType()), h_res_type_(problem.getHResDataType()), h_post_type_(problem.getHPostDataType()),
      grad_residual_type_(problem.getGradResidualDataType()), grad_x_type_(problem.getGradXDataType()),
      grad_h_res_type_(problem.getGradHResDataType()), grad_h_post_type_(problem.getGradHPostDataType()),
      grad_bias_type_(problem.getGradBiasDataType()), rows_(problem.getBatchStride()), streams_(problem.getStreams()),
      channels_(problem.getChannels()) {}

void GenericHPostBdaBwd::execute(void*, uint64_t, hipStream_t stream) const {
    const GenericCall call{grad_output_,
                           residual_,
                           x_,
                           bias_,
                           h_res_,
                           h_post_,
                           grad_residual_,
                           grad_x_,
                           grad_h_res_,
                           grad_h_post_,
                           grad_bias_,
                           grad_output_type_,
                           residual_type_,
                           x_type_,
                           h_res_type_,
                           h_post_type_,
                           grad_residual_type_,
                           grad_x_type_,
                           grad_h_res_type_,
                           grad_h_post_type_,
                           grad_bias_type_,
                           rows_,
                           streams_,
                           channels_};
    launch(call, stream);
}

}  // namespace mhc
}  // namespace ftrain
