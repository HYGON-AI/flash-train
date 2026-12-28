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
#include "flash_train/mhc/sinkhorn_fwd.hpp"
#include "flash_train/mhc/sinkhorn_fwd/generic_sinkhorn_fwd.hpp"

namespace ftrain {
namespace mhc {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* logits;
    void* output;
    float* m_init;
    FTrainDataType logits_type;
    FTrainDataType output_type;
    std::uint64_t batch;
    std::uint64_t size;
    std::uint64_t iterations;
    float eps;
};

// The rows' softmax of a matrix's logits plus eps, written as its initial state: a thread per row.
__device__ void sinkhornInitialState(GenericCall call, std::uint64_t matrix) {
    const std::uint64_t base = matrix * call.size * call.size;
    for (std::uint64_t row = threadIdx.x; row < call.size; row += blockDim.x) {
        const std::uint64_t offset = base + row * call.size;
        float maximum              = loadElement(call.logits, offset, call.logits_type);
        float sum                  = 0.0f;
        for (std::uint64_t column = 0; column < call.size; ++column) {
            maximum = fmaxf(maximum, loadElement(call.logits, offset + column, call.logits_type));
        }
        for (std::uint64_t column = 0; column < call.size; ++column) {
            const float value             = expf(loadElement(call.logits, offset + column, call.logits_type) - maximum);
            call.m_init[offset + column]  = value;
            sum                          += value;
        }
        for (std::uint64_t column = 0; column < call.size; ++column) {
            call.m_init[offset + column] = call.m_init[offset + column] / sum + call.eps;
        }
    }
}

// A block per matrix: the iterations in m_init, the end written as the output, then m_init restored.
__global__ void genericSinkhornFwdKernel(GenericCall call) {
    const std::uint64_t cells = call.size * call.size;
    for (std::uint64_t matrix = blockIdx.x; matrix < call.batch; matrix += gridDim.x) {
        const std::uint64_t base = matrix * cells;
        sinkhornInitialState(call, matrix);
        __syncthreads();
        // The first row normalization is the initial softmax: the iterations start with a column's.
        for (std::uint64_t step = 0; step < call.iterations; ++step) {
            if (step > 0) {
                for (std::uint64_t row = threadIdx.x; row < call.size; row += blockDim.x) {
                    const std::uint64_t offset = base + row * call.size;
                    float sum                  = 0.0f;
                    for (std::uint64_t column = 0; column < call.size; ++column) {
                        sum += call.m_init[offset + column];
                    }
                    for (std::uint64_t column = 0; column < call.size; ++column) {
                        call.m_init[offset + column] /= sum + call.eps;
                    }
                }
                __syncthreads();
            }
            for (std::uint64_t column = threadIdx.x; column < call.size; column += blockDim.x) {
                const std::uint64_t offset = base + column;
                float sum                  = 0.0f;
                for (std::uint64_t row = 0; row < call.size; ++row) { sum += call.m_init[offset + row * call.size]; }
                for (std::uint64_t row = 0; row < call.size; ++row) {
                    call.m_init[offset + row * call.size] /= sum + call.eps;
                }
            }
            __syncthreads();
        }
        for (std::uint64_t index = threadIdx.x; index < cells; index += blockDim.x) {
            storeElement(call.output, base + index, call.output_type, call.m_init[base + index]);
        }
        if (call.iterations > 0) {
            __syncthreads();
            sinkhornInitialState(call, matrix);
        }
        __syncthreads();
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    {
        const std::uint64_t total = call.batch;
        if (total != 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min((total + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
            genericSinkhornFwdKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
        }
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericSinkhornFwd::isApplicable(const SinkhornFwdProblem& problem) {
    for (const FTrainDataType type : {problem.getLogitsDataType(), problem.getOutputDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    return true;
}

GenericSinkhornFwd::GenericSinkhornFwd(const SinkhornFwdProblem& problem)
    : logits_(problem.getLogitsMemory()), output_(problem.getOutputMemory()),
      m_init_(static_cast<float*>(problem.getMInitMemory())), logits_type_(problem.getLogitsDataType()),
      output_type_(problem.getOutputDataType()), batch_(problem.getBatch()), size_(problem.getMatrixSize()),
      iterations_(static_cast<std::uint64_t>(problem.getNumIterations())), eps_(problem.getEps()) {}

void GenericSinkhornFwd::execute(void*, uint64_t, hipStream_t stream) const {
    const GenericCall call{logits_, output_, m_init_, logits_type_, output_type_, batch_, size_, iterations_, eps_};
    launch(call, stream);
}

}  // namespace mhc
}  // namespace ftrain
