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
#include "flash_train/mhc/sinkhorn_bwd.hpp"
#include "flash_train/mhc/sinkhorn_bwd/generic_sinkhorn_bwd.hpp"

namespace ftrain {
namespace mhc {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* grad_output;
    const float* m_init;
    void* grad_logits;
    FTrainDataType grad_output_type;
    FTrainDataType grad_logits_type;
    std::uint64_t batch;
    std::uint64_t size;
    std::uint64_t iterations;
    float eps;
};

// A block per matrix: the adjoint of each iteration's normalizations undone in shared memory, the factors
// of the forward's diagonal scalings replayed off m_init, then the softmax's.
__global__ void genericSinkhornBwdKernel(GenericCall call) {
    extern __shared__ float shared[];
    const std::uint64_t size = call.size, cells = size * size;
    // The adjoint, then the row and column factors of the forward's scalings: at an iteration's end, and its row
    // factors after its row normalization and column factors after its column normalization.
    float* adjoint  = shared;
    float* a        = adjoint + cells;
    float* b        = a + size;
    float* a_row    = b + size;
    float* b_column = a_row + size;
    for (std::uint64_t matrix = blockIdx.x; matrix < call.batch; matrix += gridDim.x) {
        const std::uint64_t base = matrix * cells;
        const float* state       = call.m_init + base;
        for (std::uint64_t index = threadIdx.x; index < cells; index += blockDim.x) {
            adjoint[index] = loadElement(call.grad_output, base + index, call.grad_output_type);
        }
        __syncthreads();
        for (std::uint64_t step = call.iterations; step-- > 0;) {
            for (std::uint64_t index = threadIdx.x; index < size; index += blockDim.x) {
                a[index] = 1.0f;
                b[index] = 1.0f;
            }
            __syncthreads();
            // The iterations before this one, each a row normalization of the factors then a column's.
            for (std::uint64_t done = 0; done < step; ++done) {
                if (done > 0) {
                    for (std::uint64_t row = threadIdx.x; row < size; row += blockDim.x) {
                        float sum = 0.0f;
                        for (std::uint64_t column = 0; column < size; ++column) {
                            sum += state[row * size + column] * b[column];
                        }
                        a[row] = a[row] / (a[row] * sum + call.eps);
                    }
                    __syncthreads();
                }
                for (std::uint64_t column = threadIdx.x; column < size; column += blockDim.x) {
                    float sum = 0.0f;
                    for (std::uint64_t row = 0; row < size; ++row) { sum += a[row] * state[row * size + column]; }
                    b[column] = b[column] / (b[column] * sum + call.eps);
                }
                __syncthreads();
            }
            // This iteration's row normalization: a_row and b as its row factors and column factors.
            for (std::uint64_t row = threadIdx.x; row < size; row += blockDim.x) { a_row[row] = a[row]; }
            if (step > 0) {
                __syncthreads();
                for (std::uint64_t row = threadIdx.x; row < size; row += blockDim.x) {
                    float sum = 0.0f;
                    for (std::uint64_t column = 0; column < size; ++column) {
                        sum += state[row * size + column] * b[column];
                    }
                    a_row[row] = a[row] / (a[row] * sum + call.eps);
                }
            }
            __syncthreads();
            // Its column normalization: b_column.
            for (std::uint64_t column = threadIdx.x; column < size; column += blockDim.x) {
                float sum = 0.0f;
                for (std::uint64_t row = 0; row < size; ++row) { sum += a_row[row] * state[row * size + column]; }
                b_column[column] = b[column] / (b[column] * sum + call.eps);
            }
            __syncthreads();
            // Through the column normalization: a thread per column; the divisor is the input's sum under the
            // factors before it; the dot the output's under b_column, taken off whole.
            for (std::uint64_t column = threadIdx.x; column < size; column += blockDim.x) {
                float sum = 0.0f, dot = 0.0f;
                for (std::uint64_t row = 0; row < size; ++row) {
                    const float input   = a_row[row] * state[row * size + column] * b[column];
                    const float output  = a_row[row] * state[row * size + column] * b_column[column];
                    sum                += input;
                    dot                += adjoint[row * size + column] * output;
                }
                const float divisor = sum + call.eps;
                for (std::uint64_t row = 0; row < size; ++row) {
                    adjoint[row * size + column] = (adjoint[row * size + column] - dot) / divisor;
                }
            }
            __syncthreads();
            // Through the row normalization: a thread per row; the divisor is the input's sum, the dot the
            // output's, the input under a and the output under a_row.
            if (step > 0) {
                for (std::uint64_t row = threadIdx.x; row < size; row += blockDim.x) {
                    float sum = 0.0f, dot = 0.0f;
                    for (std::uint64_t column = 0; column < size; ++column) {
                        sum += a[row] * state[row * size + column] * b[column];
                        dot += adjoint[row * size + column] * a_row[row] * state[row * size + column] * b[column];
                    }
                    const float divisor = sum + call.eps;
                    for (std::uint64_t column = 0; column < size; ++column) {
                        adjoint[row * size + column] = (adjoint[row * size + column] - dot) / divisor;
                    }
                }
                __syncthreads();
            }
        }
        // Through the softmax: a thread per row.
        for (std::uint64_t row = threadIdx.x; row < size; row += blockDim.x) {
            float dot = 0.0f;
            for (std::uint64_t column = 0; column < size; ++column) {
                dot += adjoint[row * size + column] * (state[row * size + column] - call.eps);
            }
            for (std::uint64_t column = 0; column < size; ++column) {
                const float softmax = state[row * size + column] - call.eps;
                storeElement(call.grad_logits,
                             base + row * size + column,
                             call.grad_logits_type,
                             softmax * (adjoint[row * size + column] - dot));
            }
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
            genericSinkhornBwdKernel<<<dim3(blocks),
                                       kGenericThreads,
                                       4 * call.size * call.size + 16 * call.size,
                                       stream>>>(call);
        }
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericSinkhornBwd::isApplicable(const SinkhornBwdProblem& problem) {
    for (const FTrainDataType type : {problem.getGradOutputDataType(), problem.getGradLogitsDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    // The adjoint and the four factor vectors stand in the block's shared memory.
    const std::uint64_t size = problem.getMatrixSize();
    if (4 * size * size + 16 * size > problem.getDevice().shared_memory) { return false; }
    return true;
}

GenericSinkhornBwd::GenericSinkhornBwd(const SinkhornBwdProblem& problem)
    : grad_output_(problem.getGradOutputMemory()), m_init_(static_cast<const float*>(problem.getMInitMemory())),
      grad_logits_(problem.getGradLogitsMemory()), grad_output_type_(problem.getGradOutputDataType()),
      grad_logits_type_(problem.getGradLogitsDataType()), batch_(problem.getBatch()), size_(problem.getMatrixSize()),
      iterations_(static_cast<std::uint64_t>(problem.getNumIterations())), eps_(problem.getEps()) {}

void GenericSinkhornBwd::execute(void*, uint64_t, hipStream_t stream) const {
    const GenericCall call{
        grad_output_, m_init_, grad_logits_, grad_output_type_, grad_logits_type_, batch_, size_, iterations_, eps_};
    launch(call, stream);
}

}  // namespace mhc
}  // namespace ftrain
