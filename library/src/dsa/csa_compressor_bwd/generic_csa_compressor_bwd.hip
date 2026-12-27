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
#include "flash_train/dsa/csa_compressor_bwd.hpp"
#include "flash_train/dsa/csa_compressor_bwd/generic_csa_compressor_bwd.hpp"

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
    const void* grad_compressed;
    void* grad_kv;
    void* grad_score;
    float* grad_ape;
    float* partials;
    uint64_t blocks;
    uint64_t groups;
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
// The boundary the workspace's partials start at.
constexpr std::uintptr_t kGenericWorkspaceAlign = 16;

// The compressed blocks one block takes, a lane each.
constexpr unsigned kGenericBlocksPerGroup = 32;

// A block takes kGenericBlocksPerGroup compressed blocks, a wavefront half to a head's column and its lanes to the
// blocks, each lane one window. The window's softmax comes back as in the forward; the incoming gradient times an
// entry's value, weighted and summed over the window, is what the entry's own weighted value is measured against:
// the difference times the entry's weight is its score's gradient, the weight times the incoming gradient its value's,
// and both go to the token's slots. The score's gradient also belongs to the entry's position bias, whose gradient
// over the block's blocks the lanes add in a fixed tree and keep in the workspace, a row a block.
__global__ __launch_bounds__(kGenericThreads) void genericCSACompressorBwdKernel(GenericCall call) {
    const unsigned lanes             = warpSize;
    const unsigned wave              = threadIdx.x / lanes;
    const unsigned lane              = threadIdx.x % lanes;
    const unsigned column_lane       = lane / kGenericBlocksPerGroup;
    const unsigned block_lane        = lane % kGenericBlocksPerGroup;
    const unsigned columns_per_wave  = lanes / kGenericBlocksPerGroup;
    const unsigned columns_per_block = (kGenericThreads / lanes) * columns_per_wave;
    const uint64_t entries           = call.coff == 2 ? 2 * call.ratio : call.ratio;

    const int64_t live = genericLive(call);
    for (uint64_t group = blockIdx.x; group < call.groups; group += gridDim.x) {
        // A block past those the prefix counts is padding: its window pools the first one in the forward, but its
        // incoming gradient is ignored, as it is in develop's kernels.
        const uint64_t block       = group * kGenericBlocksPerGroup + block_lane;
        const GenericWindow window = block < static_cast<uint64_t>(live) ? genericWindow(call, block) : GenericWindow{};
        for (uint64_t column  = wave * columns_per_wave + column_lane; column < call.head_dim;
             column          += columns_per_block) {
            float maximum = -INFINITY, denominator = 0.0f, measure = 0.0f, incoming = 0.0f;
            if (window.valid) {
                incoming = __bfloat162float(
                    reinterpret_cast<const __hip_bfloat16*>(call.grad_compressed)[block * call.head_dim + column]);
                for (uint64_t k = 0; k < entries; ++k) {
                    maximum = fmaxf(maximum, genericElement(call, window, column, k).score);
                }
                for (uint64_t k = 0; k < entries; ++k) {
                    denominator += expf(genericElement(call, window, column, k).score - maximum);
                }
                for (uint64_t k = 0; k < entries; ++k) {
                    const GenericElement element = genericElement(call, window, column, k);
                    if (element.offset >= 0) {
                        measure += incoming * element.value * expf(element.score - maximum) / denominator;
                    }
                }
            }
            for (uint64_t k = 0; k < entries; ++k) {
                float score_gradient = 0.0f;
                if (window.valid) {
                    const GenericElement element = genericElement(call, window, column, k);
                    if (element.offset >= 0) {
                        const float weight = expf(element.score - maximum) / denominator;
                        score_gradient     = weight * (incoming * element.value - measure);
                        reinterpret_cast<__hip_bfloat16*>(call.grad_kv)[element.offset] =
                            __float2bfloat16(incoming * weight);
                        reinterpret_cast<__hip_bfloat16*>(call.grad_score)[element.offset] =
                            __float2bfloat16(score_gradient);
                    }
                }
                // The block's blocks' shares of the bias's gradient: a fixed tree over the lanes.
                float total = score_gradient;
                for (unsigned offset = kGenericBlocksPerGroup / 2; offset > 0; offset >>= 1) {
                    total += __shfl_xor(total, offset);
                }
                if (block_lane == 0) {
                    const uint64_t row = k >= call.ratio ? k - call.ratio : k;
                    const uint64_t col = call.coff == 2 ? (k < call.ratio ? column : call.head_dim + column) : column;
                    call.partials[(group * call.ratio + row) * call.width + col] = total;
                }
            }
        }
    }
}

// The position bias's gradient: each entry's over the blocks' blocks, in their order.
__global__ __launch_bounds__(kGenericThreads) void genericCSACompressorBwdBiasKernel(GenericCall call) {
    const uint64_t count = call.ratio * call.width;
    for (uint64_t at  = blockIdx.x * kGenericThreads + threadIdx.x; at < count;
         at          += uint64_t(gridDim.x) * kGenericThreads) {
        float sum = 0.0f;
        for (uint64_t group = 0; group < call.groups; ++group) { sum += call.partials[group * count + at]; }
        call.grad_ape[at] = sum;
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    if (call.groups > 0) {
        const unsigned blocks = static_cast<unsigned>(std::min(call.groups, kGenericMaxBlocks));
        genericCSACompressorBwdKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    }
    if (call.ratio * call.width > 0) {
        const unsigned blocks = static_cast<unsigned>(
            std::min((call.ratio * call.width + kGenericThreads - 1) / kGenericThreads, kGenericMaxBlocks));
        genericCSACompressorBwdBiasKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericCSACompressorBwd::isApplicable([[maybe_unused]] const CSACompressorBwdProblem& problem) { return true; }

GenericCSACompressorBwd::GenericCSACompressorBwd(const CSACompressorBwdProblem& problem)
    : kv_(problem.getKvMemory()), score_(problem.getScoreMemory()),
      ape_(static_cast<const float*>(problem.getApeMemory())),
      cu_seqlens_(static_cast<const int*>(problem.getCuSeqLensMemory())),
      cu_seqlens_comp_(static_cast<const int*>(problem.getCuSeqLensCompMemory())),
      grad_compressed_(problem.getGradCompressedMemory()), grad_kv_(problem.getGradKvMemory()),
      grad_score_(problem.getGradScoreMemory()), grad_ape_(static_cast<float*>(problem.getGradApeMemory())),
      blocks_(problem.getTotalCompressed()),
      groups_((problem.getTotalCompressed() + kGenericBlocksPerGroup - 1) / kGenericBlocksPerGroup),
      sequences_(problem.getNumSequences()), tokens_(problem.getTotalTokens()), head_dim_(problem.getHeadDim()),
      width_(problem.getWidth()), ratio_(problem.getRatio()), coff_(problem.getCoff()),
      workspace_bytes_(groups_ * ratio_ * width_ * sizeof(float) + kGenericWorkspaceAlign) {}

uint64_t GenericCSACompressorBwd::getRequiredWorkspaceBytes() const { return workspace_bytes_; }

void GenericCSACompressorBwd::execute(void* workspace, uint64_t, hipStream_t stream) const {
    // The workspace is aligned only as far as its allocator: the partials start at its first 16-byte boundary.
    float* const partials =
        reinterpret_cast<float*>((reinterpret_cast<std::uintptr_t>(workspace) + kGenericWorkspaceAlign - 1) &
                                 ~std::uintptr_t{kGenericWorkspaceAlign - 1});
    // A window writes the slots it consumes; the rest of the tokens' gradients stay zero.
    FTRAIN_CHECK_HIP(hipMemsetAsync, grad_kv_, 0, tokens_ * width_ * sizeof(__hip_bfloat16), stream);
    FTRAIN_CHECK_HIP(hipMemsetAsync, grad_score_, 0, tokens_ * width_ * sizeof(__hip_bfloat16), stream);
    const GenericCall call{kv_,
                           score_,
                           ape_,
                           cu_seqlens_,
                           cu_seqlens_comp_,
                           grad_compressed_,
                           grad_kv_,
                           grad_score_,
                           grad_ape_,
                           partials,
                           blocks_,
                           groups_,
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
