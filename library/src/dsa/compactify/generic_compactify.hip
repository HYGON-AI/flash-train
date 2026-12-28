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
#include "flash_train/dsa/compactify.hpp"
#include "flash_train/dsa/compactify/generic_compactify.hpp"

namespace ftrain {
namespace dsa {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const int* indices;
    int* output;
    int* topk_length;
    uint64_t rows;
    uint64_t selection_width;
};

// One thread takes rows in strides of the grid: the valid entries, those not negative, go to the front of the
// output row in their order and the rest of the row fills with -1. A write never passes the entry it reads, so
// the output may be the input.
__global__ __launch_bounds__(kGenericThreads) void genericCompactifyKernel(GenericCall call) {
    for (uint64_t row  = blockIdx.x * kGenericThreads + threadIdx.x; row < call.rows;
         row          += uint64_t(gridDim.x) * kGenericThreads) {
        const int* entries = call.indices + row * call.selection_width;
        int* out           = call.output + row * call.selection_width;
        uint64_t count     = 0;
        for (uint64_t col = 0; col < call.selection_width; ++col) {
            const int value = entries[col];
            if (value >= 0) {
                out[count] = value;
                ++count;
            }
        }
        call.topk_length[row] = static_cast<int>(count);
        for (; count < call.selection_width; ++count) { out[count] = -1; }
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(std::min(call.rows, kGenericMaxBlocks));
    genericCompactifyKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericCompactify::isApplicable([[maybe_unused]] const CompactifyProblem& problem) { return true; }

GenericCompactify::GenericCompactify(const CompactifyProblem& problem)
    : indices_(static_cast<const int*>(problem.getIndicesMemory())),
      output_(static_cast<int*>(problem.getOutputMemory())),
      topk_length_(static_cast<int*>(problem.getTopkLengthMemory())), rows_(problem.getNumRows()),
      selection_width_(problem.getSelectionWidth()) {}

void GenericCompactify::execute(void*, uint64_t, hipStream_t stream) const {
    // A launch of no blocks fails.
    if (rows_ == 0) { return; }
    const GenericCall call{indices_, output_, topk_length_, rows_, selection_width_};
    launch(call, stream);
}

}  // namespace dsa
}  // namespace ftrain
