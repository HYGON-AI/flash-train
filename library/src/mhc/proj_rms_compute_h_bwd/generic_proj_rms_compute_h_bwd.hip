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
#include "flash_train/mhc/proj_rms_compute_h_bwd.hpp"
#include "flash_train/mhc/proj_rms_compute_h_bwd/generic_proj_rms_compute_h_bwd.hpp"

namespace ftrain {
namespace mhc {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* grad_h_pre;
    const void* grad_h_post;
    const void* grad_h_res;
    const void* grad_r;
    const void* h_pre;
    const void* h_post;
    const void* proj;
    const void* r;
    const void* x;
    const void* weight;
    const float* alpha_pre;
    const float* alpha_post;
    const float* alpha_res;
    void* grad_x;
    void* grad_weight;
    float* grad_bias;
    float* grad_alpha;
    FTrainDataType grad_h_pre_type;
    FTrainDataType grad_h_post_type;
    FTrainDataType grad_h_res_type;
    FTrainDataType grad_r_type;
    FTrainDataType h_pre_type;
    FTrainDataType h_post_type;
    FTrainDataType proj_type;
    FTrainDataType r_type;
    FTrainDataType x_type;
    FTrainDataType weight_type;
    FTrainDataType grad_x_type;
    FTrainDataType grad_weight_type;
    std::uint64_t rows;
    std::uint64_t outputs;
    std::uint64_t streams;
    std::uint64_t reduction;
    float eps;
    float compute_h_eps;
};

// The gradient of a column's pre-activation h, off the saved activation: develop's dh.
__device__ float computeHDh(const GenericCall& call, std::uint64_t row, std::uint64_t column) {
    if (column < call.streams) {
        const float sig = loadElement(call.h_pre, row * call.streams + column, call.h_pre_type) - call.compute_h_eps;
        return loadElement(call.grad_h_pre, row * call.streams + column, call.grad_h_pre_type) * sig * (1.0f - sig);
    }
    if (column < 2 * call.streams) {
        const std::uint64_t stream = column - call.streams;
        const float sig            = loadElement(call.h_post, row * call.streams + stream, call.h_post_type) * 0.5f;
        return loadElement(call.grad_h_post, row * call.streams + stream, call.grad_h_post_type) * 2.0f * sig *
               (1.0f - sig);
    }
    return loadElement(
        call.grad_h_res, row * (call.outputs - 2 * call.streams) + column - 2 * call.streams, call.grad_h_res_type);
}

// The column's group's alpha, a scalar each.
__device__ float computeHAlpha(const GenericCall& call, std::uint64_t column) {
    if (column < call.streams) { return call.alpha_pre[0]; }
    return column < 2 * call.streams ? call.alpha_post[0] : call.alpha_res[0];
}

// The reciprocal of the row's saved r plus eps.
__device__ float computeHReciprocal(const GenericCall& call, std::uint64_t row) {
    return 1.0f / (loadElement(call.r, row, call.r_type) + call.eps);
}

// A thread per weight element: the projection gradients' product with x, summed over the rows.
__global__ void genericProjRmsComputeHBwdWeightKernel(GenericCall call) {
    const std::uint64_t total = call.outputs * call.reduction;
    for (std::uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total; index += gridDim.x * blockDim.x) {
        const std::uint64_t output = index / call.reduction;
        const std::uint64_t k      = index % call.reduction;
        float sum                  = 0.0f;
        for (std::uint64_t row = 0; row < call.rows; ++row) {
            sum += computeHDh(call, row, output) * computeHAlpha(call, output) * computeHReciprocal(call, row) *
                   loadElement(call.x, row * call.reduction + k, call.x_type);
        }
        storeElement(call.grad_weight, index, call.grad_weight_type, sum);
    }
}

// A block per row: the r gradient's term by the block's sum over the columns, then each K tile of grad_x with
// the columns in tiles of the projection gradients in shared memory.
__global__ void genericProjRmsComputeHBwdXKernel(GenericCall call) {
    __shared__ float tile[kGenericThreads];
    for (std::uint64_t row = blockIdx.x; row < call.rows; row += gridDim.x) {
        const float reciprocal = fmaxf(computeHReciprocal(call, row), 1e-10f);
        float partial          = 0.0f;
        for (std::uint64_t column = threadIdx.x; column < call.outputs; column += blockDim.x) {
            partial += computeHDh(call, row, column) * computeHAlpha(call, column) *
                       loadElement(call.proj, row * call.outputs + column, call.proj_type);
        }
        const float root            = sqrtf(static_cast<float>(call.reduction));
        const float norm            = root * (1.0f / reciprocal - call.eps);
        const float through_outputs = blockSum<kGenericThreads>(partial);
        // The norm's gradient is the row's value over the norm; a zero row has none.
        const float factor =
            norm > 0.0f
                ? (through_outputs - loadElement(call.grad_r, row, call.grad_r_type) / (reciprocal * reciprocal)) *
                      (-reciprocal * reciprocal) / (norm * root)
                : 0.0f;
        for (std::uint64_t k_base = 0; k_base < call.reduction; k_base += blockDim.x) {
            const std::uint64_t k = k_base + threadIdx.x;
            float sum             = 0.0f;
            for (std::uint64_t base = 0; base < call.outputs; base += blockDim.x) {
                const std::uint64_t width = std::min<std::uint64_t>(blockDim.x, call.outputs - base);
                if (threadIdx.x < width) {
                    tile[threadIdx.x] = computeHDh(call, row, base + threadIdx.x) *
                                        computeHAlpha(call, base + threadIdx.x) * reciprocal;
                }
                __syncthreads();
                if (k < call.reduction) {
                    for (std::uint64_t t = 0; t < width; ++t) {
                        sum += tile[t] * loadElement(call.weight, (base + t) * call.reduction + k, call.weight_type);
                    }
                }
                __syncthreads();
            }
            if (k < call.reduction) {
                storeElement(call.grad_x,
                             row * call.reduction + k,
                             call.grad_x_type,
                             sum + factor * loadElement(call.x, row * call.reduction + k, call.x_type));
            }
        }
    }
}

// One block: a thread per column with the bias gradient over the rows, then a thread per group with the alpha
// gradient over the rows and the group's columns.
__global__ void genericProjRmsComputeHBwdScalarKernel(GenericCall call) {
    for (std::uint64_t column = threadIdx.x; column < call.outputs; column += blockDim.x) {
        float sum = 0.0f;
        for (std::uint64_t row = 0; row < call.rows; ++row) { sum += computeHDh(call, row, column); }
        call.grad_bias[column] = sum;
    }
    __syncthreads();
    if (threadIdx.x < 3) {
        const std::uint64_t first = threadIdx.x < 2 ? threadIdx.x * call.streams : 2 * call.streams;
        const std::uint64_t width = threadIdx.x < 2 ? call.streams : call.outputs - 2 * call.streams;
        float sum                 = 0.0f;
        for (std::uint64_t row = 0; row < call.rows; ++row) {
            for (std::uint64_t t = 0; t < width; ++t) {
                const std::uint64_t column  = first + t;
                sum                        += computeHDh(call, row, column) *
                       loadElement(call.proj, row * call.outputs + column, call.proj_type) *
                       computeHReciprocal(call, row);
            }
        }
        call.grad_alpha[threadIdx.x] = sum;
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    {
        const std::uint64_t total = call.outputs * call.reduction;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericProjRmsComputeHBwdWeightKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }

    {
        const std::uint64_t total = call.rows;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericProjRmsComputeHBwdXKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }

    genericProjRmsComputeHBwdScalarKernel<<<dim3(1), kGenericThreads, 0, stream>>>(call);
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericProjRmsComputeHBwd::isApplicable(const ProjRmsComputeHBwdProblem& problem) {
    for (const FTrainDataType type : {problem.getGradHPreDataType(),
                                      problem.getGradHPostDataType(),
                                      problem.getGradHResDataType(),
                                      problem.getGradRDataType(),
                                      problem.getHPreDataType(),
                                      problem.getHPostDataType(),
                                      problem.getProjDataType(),
                                      problem.getRDataType(),
                                      problem.getXDataType(),
                                      problem.getWeightDataType(),
                                      problem.getGradXDataType(),
                                      problem.getGradWeightDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    return true;
}

GenericProjRmsComputeHBwd::GenericProjRmsComputeHBwd(const ProjRmsComputeHBwdProblem& problem)
    : grad_h_pre_(problem.getGradHPreMemory()), grad_h_post_(problem.getGradHPostMemory()),
      grad_h_res_(problem.getGradHResMemory()), grad_r_(problem.getGradRMemory()), h_pre_(problem.getHPreMemory()),
      h_post_(problem.getHPostMemory()), proj_(problem.getProjMemory()), r_(problem.getRMemory()),
      x_(problem.getXMemory()), weight_(problem.getWeightMemory()),
      alpha_pre_(static_cast<const float*>(problem.getAlphaPreMemory())),
      alpha_post_(static_cast<const float*>(problem.getAlphaPostMemory())),
      alpha_res_(static_cast<const float*>(problem.getAlphaResMemory())), grad_x_(problem.getGradXMemory()),
      grad_weight_(problem.getGradWeightMemory()), grad_bias_(static_cast<float*>(problem.getGradBiasMemory())),
      grad_alpha_(static_cast<float*>(problem.getGradAlphaMemory())), grad_h_pre_type_(problem.getGradHPreDataType()),
      grad_h_post_type_(problem.getGradHPostDataType()), grad_h_res_type_(problem.getGradHResDataType()),
      grad_r_type_(problem.getGradRDataType()), h_pre_type_(problem.getHPreDataType()),
      h_post_type_(problem.getHPostDataType()), proj_type_(problem.getProjDataType()), r_type_(problem.getRDataType()),
      x_type_(problem.getXDataType()), weight_type_(problem.getWeightDataType()),
      grad_x_type_(problem.getGradXDataType()), grad_weight_type_(problem.getGradWeightDataType()),
      rows_(problem.getRows()), outputs_(problem.getOutputs()), streams_(problem.getNumStreams()),
      reduction_(problem.getReduction()), eps_(problem.getEps()), compute_h_eps_(problem.getComputeHEps()) {}

void GenericProjRmsComputeHBwd::execute(void*, uint64_t, hipStream_t stream) const {
    const GenericCall call{grad_h_pre_,
                           grad_h_post_,
                           grad_h_res_,
                           grad_r_,
                           h_pre_,
                           h_post_,
                           proj_,
                           r_,
                           x_,
                           weight_,
                           alpha_pre_,
                           alpha_post_,
                           alpha_res_,
                           grad_x_,
                           grad_weight_,
                           grad_bias_,
                           grad_alpha_,
                           grad_h_pre_type_,
                           grad_h_post_type_,
                           grad_h_res_type_,
                           grad_r_type_,
                           h_pre_type_,
                           h_post_type_,
                           proj_type_,
                           r_type_,
                           x_type_,
                           weight_type_,
                           grad_x_type_,
                           grad_weight_type_,
                           rows_,
                           outputs_,
                           streams_,
                           reduction_,
                           eps_,
                           compute_h_eps_};
    launch(call, stream);
}

}  // namespace mhc
}  // namespace ftrain
