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
#include "flash_train/dsa/thd_compressor_compact_fwd.hpp"
#include "flash_train/dsa/thd_compressor_compact_fwd/generic_thd_compressor_compact_fwd.hpp"

namespace ftrain {
namespace dsa {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const std::uint8_t* hidden;
    const std::uint8_t* halo;
    const int32_t* cu_seqlens;
    std::uint8_t* compact;
    int32_t* group_ids;
    int32_t* positions;
    int32_t* local_cu;
    int32_t* local_cu_comp;
    int32_t* global_cu_comp;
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

// One block takes a compact row: its first thread finds the row's source as develop's kernel without the prefix
// does, walking the sequences from the first the rank's rows reach, and the first row's thread writes the prefixes
// for every sequence; then every thread copies the row, or clears it.
__global__ __launch_bounds__(kGenericThreads) void genericCompactFwdKernel(GenericCall call) {
    const int64_t rows = static_cast<int64_t>(call.capacity) * call.ratio;
    __shared__ int64_t source_shared;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const GenericRows local{
            call.global_start, call.global_start + call.local_rows, call.ratio, call.compressor_halo};
        const int group = static_cast<int>(row / call.ratio);
        const int token = static_cast<int>(row % call.ratio);
        if (threadIdx.x == 0) {
            int comp_id        = -1;
            int64_t source_row = -1;
            int remaining      = group;
            for (int seq = genericSegment(call.cu_seqlens, call.num_sequences, local.start);
                 seq < call.num_sequences && call.cu_seqlens[seq] < local.end;
                 ++seq) {
                const GenericGroups groups =
                    genericVisibleGroups(call.cu_seqlens[seq], call.cu_seqlens[seq + 1], local);
                if (remaining < groups.count) {
                    comp_id    = groups.first + remaining;
                    source_row = call.cu_seqlens[seq] + comp_id * call.ratio + token;
                    break;
                }
                remaining -= groups.count;
            }
            if (token == 0) {
                call.group_ids[group] = comp_id;
                call.positions[group] = comp_id >= 0 ? comp_id * call.ratio : 0;
            }
            if (row == 0) {
                // The prefixes of the local and the global groups of every sequence, which the contract asks for.
                call.local_cu[0] = call.local_cu_comp[0] = call.global_cu_comp[0] = 0;
                int local_groups                                                  = 0;
                int global_groups                                                 = 0;
                for (int seq = 0; seq < call.num_sequences; ++seq) {
                    const int start               = call.cu_seqlens[seq];
                    const int end                 = call.cu_seqlens[seq + 1];
                    local_groups                 += genericVisibleGroups(start, end, local).count;
                    global_groups                += (end - start) / call.ratio;
                    call.local_cu[seq + 1]        = local_groups * call.ratio;
                    call.local_cu_comp[seq + 1]   = local_groups;
                    call.global_cu_comp[seq + 1]  = global_groups;
                }
            }
            source_shared = source_row;
        }
        __syncthreads();
        if (call.row_bytes == 0) { continue; }
        const int64_t words        = call.row_bytes / 2;
        const int64_t source       = source_shared;
        const std::uint16_t* input = nullptr;
        if (source >= local.start) {
            input = reinterpret_cast<const std::uint16_t*>(call.hidden) + (source - local.start) * words;
        } else if (source >= 0 && source >= local.start - call.halo_rows) {
            input = reinterpret_cast<const std::uint16_t*>(call.halo) + (source - local.start + call.halo_rows) * words;
        }
        genericCopyRow(reinterpret_cast<std::uint16_t*>(call.compact) + row * words, input, words);
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    const int64_t rows    = static_cast<int64_t>(call.capacity) * call.ratio;
    const unsigned blocks = static_cast<unsigned>(std::min(rows, static_cast<int64_t>(kGenericMaxBlocks)));
    genericCompactFwdKernel<<<dim3(blocks), dim3(kGenericThreads), 0, stream>>>(call);
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericThdCompressorCompactFwd::isApplicable(const ThdCompressorCompactFwdProblem& problem) {
    // The kernels copy rows of FP32, FP16 and BF16 as they are stored.
    const FTrainDataType type = problem.getHiddenDataType();
    if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
        return false;
    }
    return true;
}

GenericThdCompressorCompactFwd::GenericThdCompressorCompactFwd(const ThdCompressorCompactFwdProblem& problem)
    : hidden_(static_cast<const std::uint8_t*>(problem.getHidden())),
      halo_(static_cast<const std::uint8_t*>(problem.getHalo())), cu_seqlens_(problem.getCuSeqlens()),
      compact_(static_cast<std::uint8_t*>(problem.getCompact())), group_ids_(problem.getGroupIds()),
      positions_(problem.getPositions()), local_cu_(problem.getLocalCu()), local_cu_comp_(problem.getLocalCuComp()),
      global_cu_comp_(problem.getGlobalCuComp()), num_sequences_(problem.getNumSequences()),
      global_start_(static_cast<int>(problem.getGlobalStart())), local_rows_(problem.getLocalRows()),
      ratio_(problem.getRatio()), compressor_halo_(problem.getCompressorHalo()), halo_rows_(problem.getHaloRows()),
      capacity_(problem.getCapacity()), row_bytes_(problem.getRowBytes()) {}

void GenericThdCompressorCompactFwd::execute(void*, uint64_t, hipStream_t stream) const {
    // A launch of no blocks fails.
    if (capacity_ == 0) { return; }
    const GenericCall call{hidden_,
                           halo_,
                           cu_seqlens_,
                           compact_,
                           group_ids_,
                           positions_,
                           local_cu_,
                           local_cu_comp_,
                           global_cu_comp_,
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
