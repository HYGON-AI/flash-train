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
#include "flash_train/mhc/proj_rms_compute_h_fwd.hpp"
#include "flash_train/mhc/proj_rms_compute_h_fwd/generic_proj_rms_compute_h_fwd.hpp"

namespace ftrain {
namespace mhc {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* x;
    const void* weight;
    const float* alpha_pre;
    const float* alpha_post;
    const float* alpha_res;
    const float* bias;
    void* proj;
    void* r;
    void* h_pre;
    void* h_post;
    void* h_res;
    FTrainDataType x_type;
    FTrainDataType weight_type;
    FTrainDataType proj_type;
    FTrainDataType r_type;
    FTrainDataType h_pre_type;
    FTrainDataType h_post_type;
    FTrainDataType h_res_type;
    std::uint64_t rows;
    std::uint64_t outputs;
    std::uint64_t streams;
    std::uint64_t reduction;
    float eps;
    float compute_h_eps;
};

// A block per row: the row's norm by the block's sum, then a thread per column with its projection and activation.
__global__ void genericProjRmsComputeHFwdKernel(GenericCall call) {
    const float alphas[3] = {call.alpha_pre[0], call.alpha_post[0], call.alpha_res[0]};
    for (std::uint64_t row = blockIdx.x; row < call.rows; row += gridDim.x) {
        float squares = 0.0f;
        for (std::uint64_t k = threadIdx.x; k < call.reduction; k += blockDim.x) {
            const float value  = loadElement(call.x, row * call.reduction + k, call.x_type);
            squares           += value * value;
        }
        const float norm  = sqrtf(blockSum<kGenericThreads>(squares) / static_cast<float>(call.reduction));
        const float inv_r = 1.0f / (norm + call.eps);
        if (threadIdx.x == 0) { storeElement(call.r, row, call.r_type, norm); }
        for (std::uint64_t column = threadIdx.x; column < call.outputs; column += blockDim.x) {
            float projection = 0.0f;
            for (std::uint64_t k = 0; k < call.reduction; ++k) {
                projection += loadElement(call.x, row * call.reduction + k, call.x_type) *
                              loadElement(call.weight, column * call.reduction + k, call.weight_type);
            }
            storeElement(call.proj, row * call.outputs + column, call.proj_type, projection);
            // h is the projection scaled by its group's alpha over the norm, plus the bias.
            const float h = projection *
                                alphas[column < call.streams       ? 0
                                       : column < 2 * call.streams ? 1
                                                                   : 2] *
                                inv_r +
                            call.bias[column];
            if (column < call.streams) {
                storeElement(call.h_pre,
                             row * call.streams + column,
                             call.h_pre_type,
                             1.0f / (1.0f + expf(-h)) + call.compute_h_eps);
            } else if (column < 2 * call.streams) {
                storeElement(call.h_post,
                             row * call.streams + column - call.streams,
                             call.h_post_type,
                             2.0f / (1.0f + expf(-h)));
            } else {
                storeElement(call.h_res,
                             row * (call.outputs - 2 * call.streams) + column - 2 * call.streams,
                             call.h_res_type,
                             h);
            }
        }
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    {
        const std::uint64_t total = call.rows;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericProjRmsComputeHFwdKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericProjRmsComputeHFwd::isApplicable(const ProjRmsComputeHFwdProblem& problem) {
    for (const FTrainDataType type : {problem.getXDataType(),
                                      problem.getWeightDataType(),
                                      problem.getProjDataType(),
                                      problem.getRDataType(),
                                      problem.getHPreDataType(),
                                      problem.getHPostDataType(),
                                      problem.getHResDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    return true;
}

GenericProjRmsComputeHFwd::GenericProjRmsComputeHFwd(const ProjRmsComputeHFwdProblem& problem)
    : x_(problem.getXMemory()), weight_(problem.getWeightMemory()),
      alpha_pre_(static_cast<const float*>(problem.getAlphaPreMemory())),
      alpha_post_(static_cast<const float*>(problem.getAlphaPostMemory())),
      alpha_res_(static_cast<const float*>(problem.getAlphaResMemory())),
      bias_(static_cast<const float*>(problem.getBiasMemory())), proj_(problem.getProjMemory()),
      r_(problem.getRMemory()), h_pre_(problem.getHPreMemory()), h_post_(problem.getHPostMemory()),
      h_res_(problem.getHResMemory()), x_type_(problem.getXDataType()), weight_type_(problem.getWeightDataType()),
      proj_type_(problem.getProjDataType()), r_type_(problem.getRDataType()), h_pre_type_(problem.getHPreDataType()),
      h_post_type_(problem.getHPostDataType()), h_res_type_(problem.getHResDataType()), rows_(problem.getRows()),
      outputs_(problem.getOutputs()), streams_(problem.getNumStreams()), reduction_(problem.getReduction()),
      eps_(problem.getEps()), compute_h_eps_(problem.getComputeHEps()) {}

void GenericProjRmsComputeHFwd::execute(void*, uint64_t, hipStream_t stream) const {
    const GenericCall call{x_,           weight_,    alpha_pre_, alpha_post_, alpha_res_,   bias_,
                           proj_,        r_,         h_pre_,     h_post_,     h_res_,       x_type_,
                           weight_type_, proj_type_, r_type_,    h_pre_type_, h_post_type_, h_res_type_,
                           rows_,        outputs_,   streams_,   reduction_,  eps_,         compute_h_eps_};
    launch(call, stream);
}

}  // namespace mhc
}  // namespace ftrain
