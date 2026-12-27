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
#include "flash_train/dsa/indexer_topk.hpp"
#include "flash_train/dsa/indexer_topk/generic_indexer_topk.hpp"

namespace ftrain {
namespace dsa {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const float* input;
    const int32_t* seq_lens;
    int32_t* out_indices;
    float* out_values;
    uint64_t num_rows;
    uint64_t num_columns;
    uint64_t top_k;
    uint64_t num_sequences;
    uint64_t next_n;
};

// The entries a block keeps in shared memory while it sorts them.
constexpr uint64_t kGenericSortEntries = 4096;

// A value's rank, an unsigned integer that orders floats as develop's kernels order them: the negatives below the
// positives, and a NaN above all.
__device__ __forceinline__ uint32_t genericTopKRank(float value) {
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) { return 0xffffffffu; }
    return bits ^ ((0u - (bits >> 31)) | 0x80000000u);
}

// The key a selection the call asks values for is sorted by: the rank over the column upside down, so that the
// greater rank comes first and, of equal ranks, the lower column.
__device__ __forceinline__ uint64_t genericTopKScoreKey(float value, int32_t column) {
    return (uint64_t(genericTopKRank(value)) << 32) | (0xffffffffu - static_cast<uint32_t>(column));
}

// The key a selection without values is sorted by: the column upside down, the lower column first.
__device__ __forceinline__ uint64_t genericTopKColumnKey(int32_t column) {
    return 0xffffffffu - static_cast<uint32_t>(column);
}

// The column of a sorted key.
__device__ __forceinline__ int32_t genericTopKColumn(uint64_t key) {
    return static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(key));
}

// A selection past what the shared memory holds, sorted by one thread: an in-place heap sort of the row's columns
// by their keys.
__device__ __forceinline__ void genericTopKHeapSort(const float* input, int32_t* columns, uint64_t taken,
                                                    bool ordered) {
    const auto key = [&](uint64_t slot) {
        return ordered ? genericTopKScoreKey(input[columns[slot]], columns[slot]) : genericTopKColumnKey(columns[slot]);
    };
    // Whether the entry at a comes after the one at b.
    const auto after = [&](uint64_t a, uint64_t b) { return key(a) < key(b); };
    const auto trade = [&](uint64_t a, uint64_t b) {
        const int32_t held = columns[a];
        columns[a]         = columns[b];
        columns[b]         = held;
    };
    // A heap with the entry that comes last at its top sinks a root down to its place below end.
    const auto sift = [&](uint64_t root, uint64_t end) {
        while (2 * root + 1 < end) {
            uint64_t child = 2 * root + 1;
            if (child + 1 < end && after(child + 1, child)) { ++child; }
            if (!after(root, child)) { break; }
            trade(root, child);
            root = child;
        }
    };
    for (int64_t parent = static_cast<int64_t>(taken / 2) - 1; parent >= 0; --parent) {
        sift(static_cast<uint64_t>(parent), taken);
    }
    for (uint64_t end = taken; end > 1; --end) {
        trade(0, end - 1);
        sift(0, end - 1);
    }
}

// One block takes a row at a time. Of the columns its request holds, the top_k greatest ranks: thirty-two passes
// count the ranks' bits from the top down and settle the taken-th greatest rank; the greater ranks go to the output
// in any order, then as many of that rank as it takes, the lowest columns first, and the rest of the row fills with
// -1 and -infinity. The selection is then sorted, so that a row's result is always the same: by score when the call
// asks for values, the greatest first, and by column otherwise; in shared memory, or past what it holds, by one
// thread. The values follow.
__global__ __launch_bounds__(kGenericThreads) void genericTopKKernel(GenericCall call) {
    __shared__ uint32_t total;
    __shared__ unsigned write;
    __shared__ uint64_t entries[kGenericSortEntries];
    for (uint64_t row = blockIdx.x; row < call.num_rows; row += gridDim.x) {
        // The last row's entries are all read before this row's are written.
        __syncthreads();
        const float* input = call.input + row * call.num_columns;
        int32_t* columns   = call.out_indices + row * call.top_k;
        float* values      = call.out_values == nullptr ? nullptr : call.out_values + row * call.top_k;
        const bool ordered = values != nullptr;
        // A row holds its request's length less the tokens after its task, as develop's kernels count it.
        const uint64_t request = row / call.next_n;
        int64_t length         = request < call.num_sequences
                                     ? static_cast<int64_t>(call.seq_lens[request]) - static_cast<int64_t>(call.next_n) +
                                   static_cast<int64_t>(row % call.next_n) + 1
                                     : 0;
        const int64_t widths   = static_cast<int64_t>(call.num_columns);
        length                 = length < 0 ? 0 : length > widths ? widths : length;
        const uint64_t held = static_cast<uint64_t>(length) < call.top_k ? static_cast<uint64_t>(length) : call.top_k;
        // The taken-th greatest rank's bits, settled from the top, and how many of exactly that rank the selection
        // takes.
        uint32_t threshold = 0, need = static_cast<uint32_t>(held);
        if (threadIdx.x == 0) { total = 0; }
        __syncthreads();
        for (int bit = 31; bit >= 0 && need > 0; --bit) {
            // The bits over this one, which the threshold has settled.
            const uint32_t above = ~((2u << bit) - 1u);
            uint32_t count       = 0;
            for (int64_t col = threadIdx.x; col < length; col += kGenericThreads) {
                const uint32_t rank  = genericTopKRank(input[col]);
                count               += (rank & above) == threshold && ((rank >> bit) & 1u) != 0;
            }
            if (count != 0) { atomicAdd(&total, count); }
            __syncthreads();
            if (total >= need) {
                threshold |= 1u << bit;
            } else {
                need -= total;
            }
            if (threadIdx.x == 0) { total = 0; }
            __syncthreads();
        }
        if (threadIdx.x == 0) { write = 0; }
        __syncthreads();
        if (held > 0) {
            for (int64_t col = threadIdx.x; col < length; col += kGenericThreads) {
                if (genericTopKRank(input[col]) > threshold) {
                    columns[atomicAdd(&write, 1u)] = static_cast<int32_t>(col);
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                for (int64_t col = 0; col < length && need > 0; ++col) {
                    if (genericTopKRank(input[col]) == threshold) {
                        columns[write] = static_cast<int32_t>(col);
                        ++write;
                        --need;
                    }
                }
            }
        }
        __syncthreads();
        for (uint64_t slot = write + threadIdx.x; slot < call.top_k; slot += kGenericThreads) {
            columns[slot] = -1;
            if (values != nullptr) { values[slot] = -INFINITY; }
        }
        // A pad ranks below every column, and below every score.
        if (held >= 2) {
            if (held <= kGenericSortEntries) {
                uint64_t span = 1;
                while (span < held) { span <<= 1; }
                for (uint64_t slot = threadIdx.x; slot < span; slot += kGenericThreads) {
                    entries[slot] = slot < held ? (ordered ? genericTopKScoreKey(input[columns[slot]], columns[slot])
                                                           : genericTopKColumnKey(columns[slot]))
                                                : 0;
                }
                __syncthreads();
                for (uint64_t width = 2; width <= span; width <<= 1) {
                    for (uint64_t step = width >> 1; step > 0; step >>= 1) {
                        for (uint64_t slot = threadIdx.x; slot < span; slot += kGenericThreads) {
                            const uint64_t partner = slot ^ step;
                            // A descending run keeps the greater key at the lower slot.
                            if (partner > slot && ((entries[slot] < entries[partner]) == ((slot & width) == 0))) {
                                const uint64_t kept = entries[slot];
                                entries[slot]       = entries[partner];
                                entries[partner]    = kept;
                            }
                        }
                        __syncthreads();
                    }
                }
                for (uint64_t slot = threadIdx.x; slot < held; slot += kGenericThreads) {
                    columns[slot] = genericTopKColumn(entries[slot]);
                }
            } else if (threadIdx.x == 0) {
                genericTopKHeapSort(input, columns, held, ordered);
            }
            __syncthreads();
        }
        if (values == nullptr) { continue; }
        for (uint64_t slot = threadIdx.x; slot < write; slot += kGenericThreads) {
            values[slot] = input[columns[slot]];
        }
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    genericTopKKernel<<<dim3(static_cast<unsigned>(std::min(call.num_rows, kGenericMaxBlocks))),
                        kGenericThreads,
                        0,
                        stream>>>(call);
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericIndexerTopK::isApplicable([[maybe_unused]] const IndexerTopKProblem& problem) { return true; }

GenericIndexerTopK::GenericIndexerTopK(const IndexerTopKProblem& problem)
    : input_(static_cast<const float*>(problem.getInputValuesMemory())),
      seq_lens_(static_cast<const int32_t*>(problem.getSeqLensMemory())),
      out_indices_(static_cast<int32_t*>(problem.getOutIndicesMemory())),
      out_values_(problem.getOrderValues() ? static_cast<float*>(problem.getOutValuesMemory()) : nullptr),
      num_rows_(problem.getNumRows()), num_columns_(problem.getNumColumns()), top_k_(problem.getTopK()),
      num_sequences_(problem.getNumSequences()), next_n_(problem.getNextN()) {}

void GenericIndexerTopK::execute(void*, uint64_t, hipStream_t stream) const {
    // A launch of no blocks fails.
    if (num_rows_ == 0) { return; }
    const GenericCall call{
        input_, seq_lens_, out_indices_, out_values_, num_rows_, num_columns_, top_k_, num_sequences_, next_n_};
    launch(call, stream);
}

}  // namespace dsa
}  // namespace ftrain
