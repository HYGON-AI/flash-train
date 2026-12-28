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
#include "flash_train/mhc/proj_rms_bwd.hpp"
#include "flash_train/mhc/proj_rms_bwd/generic_proj_rms_bwd.hpp"

namespace ftrain {
namespace mhc {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* grad_proj;
    const void* grad_r;
    const void* x;
    const void* weight;
    const void* r;
    void* grad_x;
    void* grad_weight;
    FTrainDataType grad_proj_type;
    FTrainDataType grad_r_type;
    FTrainDataType x_type;
    FTrainDataType weight_type;
    FTrainDataType r_type;
    FTrainDataType grad_x_type;
    FTrainDataType grad_weight_type;
    std::uint64_t rows;
    std::uint64_t outputs;
    std::uint64_t reduction;
    float eps;
};

// A thread per weight element: the projection gradient's product with x, summed over the rows.
__global__ void genericProjRmsBwdWeightKernel(GenericCall call) {
    const std::uint64_t total = call.outputs * call.reduction;
    for (std::uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total; index += gridDim.x * blockDim.x) {
        const std::uint64_t output = index / call.reduction;
        const std::uint64_t k      = index % call.reduction;
        float sum                  = 0.0f;
        for (std::uint64_t row = 0; row < call.rows; ++row) {
            sum += loadElement(call.grad_proj, row * call.outputs + output, call.grad_proj_type) *
                   loadElement(call.x, row * call.reduction + k, call.x_type);
        }
        storeElement(call.grad_weight, index, call.grad_weight_type, sum);
    }
}

// A thread per x element: the projection gradient's product with the weights, plus the r gradient's term.
__global__ void genericProjRmsBwdXKernel(GenericCall call) {
    const std::uint64_t total = call.rows * call.reduction;
    for (std::uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total; index += gridDim.x * blockDim.x) {
        const std::uint64_t row = index / call.reduction;
        const std::uint64_t k   = index % call.reduction;
        const float value       = loadElement(call.x, index, call.x_type);
        const float reciprocal  = fmaxf(loadElement(call.r, row, call.r_type), 1e-10f);
        const float root        = sqrtf(static_cast<float>(call.reduction));
        const float norm        = root * (1.0f / reciprocal - call.eps);
        float sum               = 0.0f;
        for (std::uint64_t output = 0; output < call.outputs; ++output) {
            sum += loadElement(call.grad_proj, row * call.outputs + output, call.grad_proj_type) *
                   loadElement(call.weight, output * call.reduction + k, call.weight_type);
        }
        // The norm's gradient is the row's value over the norm; a zero row has none.
        if (norm > 0.0f) {
            sum += loadElement(call.grad_r, row, call.grad_r_type) * (-reciprocal * reciprocal) * value / (norm * root);
        }
        storeElement(call.grad_x, index, call.grad_x_type, sum);
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    {
        const std::uint64_t total = call.outputs * call.reduction;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericProjRmsBwdWeightKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }

    {
        const std::uint64_t total = call.rows * call.reduction;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericProjRmsBwdXKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericProjRmsBwd::isApplicable(const ProjRmsBwdProblem& problem) {
    for (const FTrainDataType type : {problem.getGradProjDataType(),
                                      problem.getGradRDataType(),
                                      problem.getXDataType(),
                                      problem.getWeightDataType(),
                                      problem.getRDataType(),
                                      problem.getGradXDataType(),
                                      problem.getGradWeightDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    return true;
}

GenericProjRmsBwd::GenericProjRmsBwd(const ProjRmsBwdProblem& problem)
    : grad_proj_(problem.getGradProjMemory()), grad_r_(problem.getGradRMemory()), x_(problem.getXMemory()),
      weight_(problem.getWeightMemory()), r_(problem.getRMemory()), grad_x_(problem.getGradXMemory()),
      grad_weight_(problem.getGradWeightMemory()), grad_proj_type_(problem.getGradProjDataType()),
      grad_r_type_(problem.getGradRDataType()), x_type_(problem.getXDataType()),
      weight_type_(problem.getWeightDataType()), r_type_(problem.getRDataType()),
      grad_x_type_(problem.getGradXDataType()), grad_weight_type_(problem.getGradWeightDataType()),
      rows_(problem.getRows()), outputs_(problem.getOutputs()), reduction_(problem.getReduction()),
      eps_(problem.getEps()) {}

void GenericProjRmsBwd::execute(void*, uint64_t, hipStream_t stream) const {
    const GenericCall call{grad_proj_,
                           grad_r_,
                           x_,
                           weight_,
                           r_,
                           grad_x_,
                           grad_weight_,
                           grad_proj_type_,
                           grad_r_type_,
                           x_type_,
                           weight_type_,
                           r_type_,
                           grad_x_type_,
                           grad_weight_type_,
                           rows_,
                           outputs_,
                           reduction_,
                           eps_};
    launch(call, stream);
}

}  // namespace mhc
}  // namespace ftrain
