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
#include "flash_train/dsa/thd_compressor_rank_row.hpp"
#include "flash_train/dsa/thd_compressor_rank_row/generic_thd_compressor_rank_row.hpp"

namespace ftrain {
namespace dsa {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const int32_t* cu_seqlens;
    const int32_t* cu_seqlens_comp;
    int32_t* rank_rows;
    int num_sequences;
    int local_rows;
    int cp_size;
    int ratio;
    int compressor_halo;
    int capacity;
    int mapped_rows;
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

// One thread takes a compressed row: -1 unless a rank holds the group, then that rank's local row of it.
__global__ __launch_bounds__(kGenericThreads) void genericRankRowKernel(GenericCall call) {
    for (uint64_t row  = blockIdx.x * kGenericThreads + threadIdx.x; row < static_cast<uint64_t>(call.mapped_rows);
         row          += uint64_t(gridDim.x) * kGenericThreads) {
        int physical_row = -1;
        if (static_cast<int64_t>(row) < call.cu_seqlens_comp[call.num_sequences]) {
            const int seq        = genericSegment(call.cu_seqlens_comp, call.num_sequences, static_cast<int64_t>(row));
            const int comp_id    = static_cast<int>(row) - call.cu_seqlens_comp[seq];
            const int last_token = call.cu_seqlens[seq] + (comp_id + 1) * call.ratio - 1;
            // The rank whose rows hold the group's last token, the first and the last rank bounding it.
            const int owner      = min(call.cp_size - 1, max(0, last_token / call.local_rows));
            const int rank_start = owner * call.local_rows;
            const GenericRows rows{rank_start, rank_start + call.local_rows, call.ratio, call.compressor_halo};
            const int first_seq =
                min(call.num_sequences - 1, genericSegment(call.cu_seqlens, call.num_sequences, rank_start));
            const int first_comp  = genericFirstGroup(call.cu_seqlens[first_seq], rows);
            const int local_group = static_cast<int>(row) - call.cu_seqlens_comp[first_seq] - first_comp;
            if (local_group >= 0 && local_group < call.capacity) { physical_row = owner * call.capacity + local_group; }
        }
        call.rank_rows[row] = physical_row;
    }
}

void launch(const GenericCall& call, hipStream_t stream) {
    const uint64_t blocks = (static_cast<uint64_t>(call.mapped_rows) + kGenericThreads - 1) / kGenericThreads;
    genericRankRowKernel<<<dim3(static_cast<unsigned>(std::min(blocks, kGenericMaxBlocks))),
                           dim3(kGenericThreads),
                           0,
                           stream>>>(call);
    FTRAIN_CHECK_HIP(hipGetLastError);
}
}  // namespace

bool GenericThdCompressorRankRow::isApplicable([[maybe_unused]] const ThdCompressorRankRowProblem& problem) {
    return true;
}

GenericThdCompressorRankRow::GenericThdCompressorRankRow(const ThdCompressorRankRowProblem& problem)
    : cu_seqlens_(problem.getCuSeqlens()), cu_seqlens_comp_(problem.getCuSeqlensComp()),
      rank_rows_(problem.getRankRows()), num_sequences_(problem.getNumSequences()), local_rows_(problem.getLocalRows()),
      cp_size_(problem.getCpSize()), ratio_(problem.getRatio()), compressor_halo_(problem.getCompressorHalo()),
      capacity_(problem.getCapacity()), mapped_rows_(problem.getMappedRows()) {}

void GenericThdCompressorRankRow::execute(void*, uint64_t, hipStream_t stream) const {
    // A launch of no blocks fails.
    if (mapped_rows_ == 0) { return; }
    const GenericCall call{cu_seqlens_,
                           cu_seqlens_comp_,
                           rank_rows_,
                           num_sequences_,
                           local_rows_,
                           cp_size_,
                           ratio_,
                           compressor_halo_,
                           capacity_,
                           mapped_rows_};
    launch(call, stream);
}

}  // namespace dsa
}  // namespace ftrain
