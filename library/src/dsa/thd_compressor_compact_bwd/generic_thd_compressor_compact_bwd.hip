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
#include "flash_train/dsa/thd_compressor_compact_bwd.hpp"
#include "flash_train/dsa/thd_compressor_compact_bwd/generic_thd_compressor_compact_bwd.hpp"

namespace ftrain {
namespace dsa {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const std::uint8_t* grad_compact;
    const int32_t* cu_seqlens;
    std::uint8_t* grad_hidden;
    std::uint8_t* grad_halo;
    int num_sequences;
    int global_start;
    int local_rows;
    int ratio;
    int compressor_halo;
    int halo_rows;
    int capacity;
    std::int64_t row_bytes;
};

// One rank's rows: where they start and end among the tokens, the groups' ratio, and the halo the compressor reads.
struct GenericRows final {
    int start;
    int end;
    int ratio;
    int halo;
};

// The segment holding row, the first whose end lies past it; n_seqs for a row past the last.
__device__ __forceinline__ int genericSegment(const int32_t* cu, int n_seqs, int64_t row) {
    int first = 0;
    int last  = n_seqs;
    while (first < last) {
        const int middle = first + (last - first) / 2;
        if (cu[middle + 1] <= row) {
            first = middle + 1;
        } else {
            last = middle;
        }
    }
    return first;
}

// The first group of the sequence whose last token reaches past the rank's rows less the halo.
__device__ __forceinline__ int genericFirstGroup(int seq_start, const GenericRows& rows) {
    const int offset = rows.start - seq_start;
    const int value  = offset - rows.halo;
    return offset > rows.halo ? value / rows.ratio + (value % rows.ratio != 0) : 0;
}
// The groups of one sequence: where the first lies, counted from the sequence's start, and how many there are.
struct GenericGroups final {
    int first;
    int count;
};

// The groups of one sequence, from seq_start to seq_end, that reach the rank's rows.
__device__ __forceinline__ GenericGroups genericVisibleGroups(int seq_start, int seq_end, const GenericRows& rows) {
    const int stop = min(rows.end, seq_end);
    if (stop <= max(rows.start, seq_start)) { return {0, 0}; }
    const int first = genericFirstGroup(seq_start, rows);
    return {first, max(0, (stop - seq_start) / rows.ratio - first)};
}
// One row of words from source to output, zeros where there is no source; the threads of a block share the row.
__device__ __forceinline__ void genericCopyRow(std::uint16_t* output, const std::uint16_t* source, int64_t words) {
    for (int64_t word = threadIdx.x; word < words; word += blockDim.x) {
        output[word] = source == nullptr ? std::uint16_t{0} : source[word];
    }
}

// One block takes a destination row, the halo's first and the local rows behind them: its first thread finds the
// compact row whose token the destination holds, as develop's kernel does without its parallel prefix, counting the
// groups of the sequences before it; then every thread copies the row, or clears it.
__global__ __launch_bounds__(kGenericThreads) void genericCompactBwdKernel(GenericCall call) {
    const int64_t rows = static_cast<int64_t>(call.local_rows) + call.halo_rows;
    __shared__ int source_shared;
    for (int64_t destination = blockIdx.x; destination < rows; destination += gridDim.x) {
        const GenericRows local{
            call.global_start, call.global_start + call.local_rows, call.ratio, call.compressor_halo};
        if (threadIdx.x == 0) {
            int source              = -1;
            const int64_t token_row = static_cast<int64_t>(local.start) + (destination - call.halo_rows);
            const int seq           = genericSegment(call.cu_seqlens, call.num_sequences, token_row);
            if (seq < call.num_sequences && token_row >= call.cu_seqlens[seq]) {
                const GenericGroups groups =
                    genericVisibleGroups(call.cu_seqlens[seq], call.cu_seqlens[seq + 1], local);
                const int token = static_cast<int>(token_row) - call.cu_seqlens[seq] - groups.first * call.ratio;
                if (token >= 0 && token < groups.count * call.ratio) {
                    int previous_groups = 0;
                    for (int before = genericSegment(call.cu_seqlens, call.num_sequences, local.start); before < seq;
                         ++before) {
                        previous_groups +=
                            genericVisibleGroups(call.cu_seqlens[before], call.cu_seqlens[before + 1], local).count;
                    }
                    source = previous_groups * call.ratio + token;
                }
            }
            source_shared = source;
        }
        __syncthreads();
        const int64_t words  = call.row_bytes / 2;
        const int64_t source = source_shared;
        // Within one rank each source token occupies at most one compact row.
        const std::uint16_t* input = source >= 0 && source < static_cast<int64_t>(call.capacity) * call.ratio
                                         ? reinterpret_cast<const std::uint16_t*>(call.grad_compact) + source * words
                                         : nullptr;
        std::uint16_t* output =
            destination < call.halo_rows
                ? reinterpret_cast<std::uint16_t*>(call.grad_halo) + destination * words
                : reinterpret_cast<std::uint16_t*>(call.grad_hidden) + (destination - call.halo_rows) * words;
        genericCopyRow(output, input, words);
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    const int64_t rows    = static_cast<int64_t>(call.local_rows) + call.halo_rows;
    const unsigned blocks = static_cast<unsigned>(std::min(rows, static_cast<int64_t>(kGenericMaxBlocks)));
    genericCompactBwdKernel<<<dim3(blocks), dim3(kGenericThreads), 0, stream>>>(call);
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericThdCompressorCompactBwd::isApplicable(const ThdCompressorCompactBwdProblem& problem) {
    // The kernels copy rows of FP32, FP16 and BF16 as they are stored.
    const FTrainDataType type = problem.getGradCompactDataType();
    if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
        return false;
    }
    return true;
}

GenericThdCompressorCompactBwd::GenericThdCompressorCompactBwd(const ThdCompressorCompactBwdProblem& problem)
    : grad_compact_(static_cast<const std::uint8_t*>(problem.getGradCompact())), cu_seqlens_(problem.getCuSeqlens()),
      grad_hidden_(static_cast<std::uint8_t*>(problem.getGradHidden())),
      grad_halo_(static_cast<std::uint8_t*>(problem.getGradHalo())), num_sequences_(problem.getNumSequences()),
      global_start_(static_cast<int>(problem.getGlobalStart())), local_rows_(problem.getLocalRows()),
      ratio_(problem.getRatio()), compressor_halo_(problem.getCompressorHalo()), halo_rows_(problem.getHaloRows()),
      capacity_(problem.getCapacity()), row_bytes_(problem.getRowBytes()) {}

void GenericThdCompressorCompactBwd::execute(void*, uint64_t, hipStream_t stream) const {
    // Nothing to write: no row, or rows of no bytes.
    if (local_rows_ + halo_rows_ == 0 || row_bytes_ == 0) { return; }
    const GenericCall call{grad_compact_,
                           cu_seqlens_,
                           grad_hidden_,
                           grad_halo_,
                           num_sequences_,
                           global_start_,
                           local_rows_,
                           ratio_,
                           compressor_halo_,
                           halo_rows_,
                           capacity_,
                           row_bytes_};
    launch(call, stream);
}

}  // namespace dsa
}  // namespace ftrain
