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
#include "flash_train/dsa/csa_compressor_fwd.hpp"
#include "flash_train/dsa/csa_compressor_fwd/generic_csa_compressor_fwd.hpp"

namespace ftrain {
namespace dsa {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* kv;
    const void* score;
    const float* ape;
    const int* cu_seqlens;
    const int* cu_seqlens_comp;
    void* compressed;
    uint64_t blocks;
    uint64_t sequences;
    uint64_t tokens;
    uint64_t head_dim;
    uint64_t width;
    uint64_t ratio;
    uint64_t coff;
};

// A window element: its score with the position bias, and its value.
struct GenericElement final {
    float score    = -INFINITY;
    float value    = 0.0f;
    int64_t offset = -1;
};

// The segment owning a compressed block: a search over the compressed prefix.
__device__ __forceinline__ uint64_t genericSegment(const int* prefix, uint64_t sequences, uint64_t block) {
    uint64_t low = 0, high = sequences;
    while (low + 1 < high) {
        const uint64_t middle = low + (high - low) / 2;
        if (static_cast<uint64_t>(prefix[middle]) <= block) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

// One compressed block's window: whether it is whole, its first token, and its place in its segment. A block past
// those the compressed prefix counts is padding: as develop's kernels do, it takes the first segment's first window.
struct GenericWindow final {
    bool valid      = false;
    int64_t first   = 0;
    uint64_t inside = 0;
};

// The compressed blocks the prefix counts: none of a negative count, none past the call's own blocks.
__device__ __forceinline__ int64_t genericLive(const GenericCall& call) {
    const int64_t counted = call.cu_seqlens_comp[call.sequences];
    return counted < 0 ? 0
                       : (static_cast<uint64_t>(counted) < call.blocks ? counted : static_cast<int64_t>(call.blocks));
}

__device__ __forceinline__ GenericWindow genericWindow(const GenericCall& call, uint64_t block) {
    const int64_t live = genericLive(call);
    GenericWindow window;
    uint64_t segment = 0;
    if (static_cast<int64_t>(block) < live) {
        segment       = genericSegment(call.cu_seqlens_comp, call.sequences, block);
        window.inside = block - static_cast<uint64_t>(call.cu_seqlens_comp[segment]);
    }
    const int64_t begin  = call.cu_seqlens[segment];
    const int64_t end    = call.cu_seqlens[segment + 1];
    const int64_t tokens = static_cast<int64_t>(call.tokens), ratio = static_cast<int64_t>(call.ratio);
    const int64_t first = begin + static_cast<int64_t>(window.inside) * ratio;
    const int64_t blocks_in_segment =
        static_cast<int64_t>(call.cu_seqlens_comp[segment + 1]) - static_cast<int64_t>(call.cu_seqlens_comp[segment]);
    const bool whole = call.cu_seqlens_comp[segment] >= 0 && begin >= 0 && end >= begin && end <= tokens &&
                       first >= begin && first + ratio <= tokens;
    // A padding block's window needs no more; one the prefix counts must cover its segment's tokens exactly.
    window.valid = whole && (static_cast<int64_t>(block) >= live ||
                             (first + ratio <= end && blocks_in_segment == (end - begin) / ratio));
    window.first = window.valid ? first : 0;
    return window;
}

// Entry k of a window at a column. With coff two the window is twice the ratio: its first half is the previous
// block's tokens at the column, its second this block's tokens at the column past the head dimension; the first
// block of a segment has no previous block, and those entries score minus infinity over a zero value.
__device__ __forceinline__ GenericElement genericElement(const GenericCall& call, const GenericWindow& window,
                                                         uint64_t column, uint64_t k) {
    GenericElement element;
    const bool overlap = call.coff == 2 && k < call.ratio;
    if (overlap && window.inside == 0) { return element; }
    const int64_t row = static_cast<int64_t>(window.first) + static_cast<int64_t>(k) -
                        (call.coff == 2 ? static_cast<int64_t>(call.ratio) : 0);
    const uint64_t col     = call.coff == 2 && !overlap ? call.head_dim + column : column;
    const uint64_t ape_row = k >= call.ratio ? k - call.ratio : k;
    element.offset         = row * static_cast<int64_t>(call.width) + static_cast<int64_t>(col);
    element.score          = __bfloat162float(reinterpret_cast<const __hip_bfloat16*>(call.score)[element.offset]) +
                    call.ape[ape_row * call.width + col];
    element.value = __bfloat162float(reinterpret_cast<const __hip_bfloat16*>(call.kv)[element.offset]);
    return element;
}

// A block to a compressed block, its threads to the head's columns: a window's softmax over its entries weighs their
// values into the output; a window that is not whole leaves zero.
__global__ __launch_bounds__(kGenericThreads) void genericCSACompressorFwdKernel(GenericCall call) {
    const uint64_t entries = call.coff == 2 ? 2 * call.ratio : call.ratio;
    for (uint64_t block = blockIdx.x; block < call.blocks; block += gridDim.x) {
        const GenericWindow window = genericWindow(call, block);
        for (uint64_t column = threadIdx.x; column < call.head_dim; column += kGenericThreads) {
            float out = 0.0f;
            if (window.valid) {
                float maximum = -INFINITY;
                for (uint64_t k = 0; k < entries; ++k) {
                    maximum = fmaxf(maximum, genericElement(call, window, column, k).score);
                }
                float denominator = 0.0f;
                for (uint64_t k = 0; k < entries; ++k) {
                    denominator += expf(genericElement(call, window, column, k).score - maximum);
                }
                for (uint64_t k = 0; k < entries; ++k) {
                    const GenericElement element  = genericElement(call, window, column, k);
                    out                          += element.value * expf(element.score - maximum) / denominator;
                }
            }
            reinterpret_cast<__hip_bfloat16*>(call.compressed)[block * call.head_dim + column] = __float2bfloat16(out);
        }
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    // A launch of no blocks fails.
    if (call.blocks == 0) { return; }
    const unsigned blocks = static_cast<unsigned>(std::min(call.blocks, kGenericMaxBlocks));
    genericCSACompressorFwdKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericCSACompressorFwd::isApplicable([[maybe_unused]] const CSACompressorFwdProblem& problem) { return true; }

GenericCSACompressorFwd::GenericCSACompressorFwd(const CSACompressorFwdProblem& problem)
    : kv_(problem.getKvMemory()), score_(problem.getScoreMemory()),
      ape_(static_cast<const float*>(problem.getApeMemory())),
      cu_seqlens_(static_cast<const int*>(problem.getCuSeqLensMemory())),
      cu_seqlens_comp_(static_cast<const int*>(problem.getCuSeqLensCompMemory())),
      compressed_(problem.getCompressedMemory()), blocks_(problem.getTotalCompressed()),
      sequences_(problem.getNumSequences()), tokens_(problem.getTotalTokens()), head_dim_(problem.getHeadDim()),
      width_(problem.getWidth()), ratio_(problem.getRatio()), coff_(problem.getCoff()) {}

void GenericCSACompressorFwd::execute(void*, uint64_t, hipStream_t stream) const {
    const GenericCall call{kv_,
                           score_,
                           ape_,
                           cu_seqlens_,
                           cu_seqlens_comp_,
                           compressed_,
                           blocks_,
                           sequences_,
                           tokens_,
                           head_dim_,
                           width_,
                           ratio_,
                           coff_};

    launch(call, stream);
}

}  // namespace dsa
}  // namespace ftrain
