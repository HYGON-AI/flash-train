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
#include "flash_train/mhc/proj_rms_fwd.hpp"
#include "flash_train/mhc/proj_rms_fwd/generic_proj_rms_fwd.hpp"

namespace ftrain {
namespace mhc {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* x;
    const void* weight;
    void* proj;
    void* r;
    FTrainDataType x_type;
    FTrainDataType weight_type;
    FTrainDataType proj_type;
    FTrainDataType r_type;
    std::uint64_t rows;
    std::uint64_t outputs;
    std::uint64_t reduction;
    float eps;
};

// A thread per projection element: the row's dot product with the output's weights.
__global__ void genericProjRmsFwdProjKernel(GenericCall call) {
    const std::uint64_t total = call.rows * call.outputs;
    for (std::uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total; index += gridDim.x * blockDim.x) {
        const std::uint64_t row    = index / call.outputs;
        const std::uint64_t output = index % call.outputs;
        float sum                  = 0.0f;
        for (std::uint64_t k = 0; k < call.reduction; ++k) {
            sum += loadElement(call.x, row * call.reduction + k, call.x_type) *
                   loadElement(call.weight, output * call.reduction + k, call.weight_type);
        }
        storeElement(call.proj, index, call.proj_type, sum);
    }
}

// A thread per row: the reciprocal of the row's root mean square plus eps.
__global__ void genericProjRmsFwdRKernel(GenericCall call) {
    for (std::uint64_t row = blockIdx.x * blockDim.x + threadIdx.x; row < call.rows; row += gridDim.x * blockDim.x) {
        float squares = 0.0f;
        for (std::uint64_t k = 0; k < call.reduction; ++k) {
            const float value  = loadElement(call.x, row * call.reduction + k, call.x_type);
            squares           += value * value;
        }
        storeElement(call.r, row, call.r_type, 1.0f / (sqrtf(squares / static_cast<float>(call.reduction)) + call.eps));
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    {
        const std::uint64_t total = call.rows * call.outputs;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericProjRmsFwdProjKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }

    {
        const std::uint64_t total = call.rows;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericProjRmsFwdRKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericProjRmsFwd::isApplicable(const ProjRmsFwdProblem& problem) {
    for (const FTrainDataType type :
         {problem.getXDataType(), problem.getWeightDataType(), problem.getProjDataType(), problem.getRDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    return true;
}

GenericProjRmsFwd::GenericProjRmsFwd(const ProjRmsFwdProblem& problem)
    : x_(problem.getXMemory()), weight_(problem.getWeightMemory()), proj_(problem.getProjMemory()),
      r_(problem.getRMemory()), x_type_(problem.getXDataType()), weight_type_(problem.getWeightDataType()),
      proj_type_(problem.getProjDataType()), r_type_(problem.getRDataType()), rows_(problem.getRows()),
      outputs_(problem.getOutputs()), reduction_(problem.getReduction()), eps_(problem.getEps()) {}

void GenericProjRmsFwd::execute(void*, uint64_t, hipStream_t stream) const {
    const GenericCall call{
        x_, weight_, proj_, r_, x_type_, weight_type_, proj_type_, r_type_, rows_, outputs_, reduction_, eps_};
    launch(call, stream);
}

}  // namespace mhc
}  // namespace ftrain
