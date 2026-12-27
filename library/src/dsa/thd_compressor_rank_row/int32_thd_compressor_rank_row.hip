// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/thd_compressor_compact_fwd/row_copy.hpp"
#include "flash_train/dsa/thd_compressor_rank_row/int32_thd_compressor_rank_row.hpp"

namespace ftrain {
namespace dsa {
namespace {
using namespace thd_compressor;

constexpr int kRankMapThreads = 128;

template<bool ShiftLocal>
__global__ void compressor_rank_row(const int32_t* cu, const int32_t* cu_comp, int32_t* rank_rows, int n_seqs,
                                    int l_local, int cp_size, int ratio, int d_comp, int c_cap, int total_groups,
                                    int local_shift) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= total_groups) { return; }
    int physical_row = -1;
    if (row < cu_comp[n_seqs]) {
        const int seq        = segment_for_row(cu_comp, n_seqs, static_cast<int>(row));
        const int comp_id    = static_cast<int>(row) - cu_comp[seq];
        const int last_token = cu[seq] + (comp_id + 1) * ratio - 1;
        int owner;
        if constexpr (ShiftLocal)
            owner = last_token <= 0 ? 0 : last_token >> local_shift;
        else
            owner = last_token / l_local;
        owner                = min(cp_size - 1, max(0, owner));
        const int rank_start = owner * l_local;
        int first_seq        = 0;
        if constexpr (!ShiftLocal) first_seq = min(n_seqs - 1, segment_for_row(cu, n_seqs, rank_start));
        const int first_comp  = first_visible_group(cu[first_seq], {rank_start, rank_start + l_local, ratio, d_comp});
        const int local_group = static_cast<int>(row) - cu_comp[first_seq] - first_comp;
        if (local_group >= 0 && local_group < c_cap) { physical_row = owner * c_cap + local_group; }
    }
    rank_rows[row] = physical_row;
}

}  // namespace

void launchThdCompressorRankRow(const ThdCompressorRankRowLaunchArgs& args, hipStream_t stream) {
    const auto* cu_seqlens      = args.cu_seqlens;
    const auto* cu_seqlens_comp = args.cu_seqlens_comp;
    auto* seq_to_rank_row       = args.rank_rows;
    const int n_seqs            = args.num_sequences;
    const int l_local           = args.local_rows;
    const int cp_size           = args.cp_size;
    const int ratio             = args.ratio;
    const int d_comp            = args.compressor_halo;
    const int c_cap             = args.capacity;
    const int seq_major_rows    = args.mapped_rows;
    if (seq_major_rows == 0) { return; }
    const int blocks = seq_major_rows / kRankMapThreads + (seq_major_rows % kRankMapThreads != 0);
    if (n_seqs == 1 && (l_local & (l_local - 1)) == 0) {
        hipLaunchKernelGGL((compressor_rank_row<true>),
                           dim3(blocks),
                           dim3(kRankMapThreads),
                           0,
                           stream,
                           cu_seqlens,
                           cu_seqlens_comp,
                           seq_to_rank_row,
                           n_seqs,
                           l_local,
                           cp_size,
                           ratio,
                           d_comp,
                           c_cap,
                           seq_major_rows,
                           __builtin_ctz(static_cast<unsigned>(l_local)));
    } else {
        hipLaunchKernelGGL((compressor_rank_row<false>),
                           dim3(blocks),
                           dim3(kRankMapThreads),
                           0,
                           stream,
                           cu_seqlens,
                           cu_seqlens_comp,
                           seq_to_rank_row,
                           n_seqs,
                           l_local,
                           cp_size,
                           ratio,
                           d_comp,
                           c_cap,
                           seq_major_rows,
                           0);
    }
    checkLaunch(hipGetLastError());
}

}  // namespace dsa
}  // namespace ftrain
