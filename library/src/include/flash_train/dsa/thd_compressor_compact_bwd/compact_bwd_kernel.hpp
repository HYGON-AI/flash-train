// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_THD_COMPRESSOR_COMPACT_BWD_KERNEL_HPP_
#define FTRAIN_DSA_THD_COMPRESSOR_COMPACT_BWD_KERNEL_HPP_

#include "flash_train/dsa/thd_compressor_compact_fwd/row_copy.hpp"
#include "flash_train/dsa/thd_compressor_compact_bwd/bf16_thd_compressor_compact_bwd.hpp"

namespace ftrain {
namespace dsa {
namespace {
using namespace thd_compressor;

// The launcher fixes Element. Word describes the buffer alignment for the bitwise copy.
template<typename Element, typename Word, typename Storage, bool ParallelPrefix, bool StreamCopy>
__global__ void compressor_input_compact_bwd(const Storage* grad_compact, const int32_t* cu, Storage* grad_hidden,
                                             Storage* grad_boundary, int n_seqs, LocalRows rows, int window,
                                             int compact_len, int64_t words_per_row) {
    const int dest_row  = blockIdx.x;
    const int token_row = rows.start + (dest_row - window);
    __shared__ int compact_source;

    if constexpr (ParallelPrefix) {
        // One wave supplies the prefix and one workgroup barrier publishes
        // the source row. The backward ABI only needs the original segments.
        if (threadIdx.x < 64) {
            const int lane = threadIdx.x;
            int first = 0, seq = 0, token = -1;
            if (lane == 0) {
                seq = segment_for_row(cu, n_seqs, token_row);
                if (seq < n_seqs && token_row >= cu[seq]) {
                    const auto groups = visible_groups(cu[seq], cu[seq + 1], rows);
                    const int offset  = token_row - cu[seq] - groups.first * rows.ratio;
                    if (offset >= 0 && offset < groups.count * rows.ratio) {
                        token = offset;
                        first = segment_for_row(cu, n_seqs, rows.start);
                    }
                }
            }
            token = __shfl(token, 0, 64);
            if (token >= 0) {
                first      = __shfl(first, 0, 64);
                seq        = __shfl(seq, 0, 64);
                int groups = 0;
                for (int before = first + lane; before < seq; before += 64)
                    groups += visible_groups(cu[before], cu[before + 1], rows).count;
#pragma unroll
                for (int offset = 32; offset > 0; offset /= 2) groups += __shfl_down(groups, offset, 64);
                if (lane == 0) compact_source = groups * rows.ratio + token;
            } else if (lane == 0) {
                compact_source = -1;
            }
        }
    } else {
        if (threadIdx.x == 0) {
            compact_source = -1;
            const int seq  = segment_for_row(cu, n_seqs, token_row);
            if (seq < n_seqs && token_row >= cu[seq]) {
                const auto groups = visible_groups(cu[seq], cu[seq + 1], rows);
                const int token   = token_row - cu[seq] - groups.first * rows.ratio;
                if (token >= 0 && token < groups.count * rows.ratio) {
                    int previous_groups = 0;
                    for (int before = segment_for_row(cu, n_seqs, rows.start); before < seq; ++before) {
                        previous_groups += visible_groups(cu[before], cu[before + 1], rows).count;
                    }
                    compact_source = previous_groups * rows.ratio + token;
                }
            }
        }
    }
    __syncthreads();

    const int source  = compact_source;
    const Word* input = source >= 0 && source < compact_len
                            ? reinterpret_cast<const Word*>(grad_compact) + static_cast<int64_t>(source) * words_per_row
                            : nullptr;
    Word* output      = dest_row < window
                            ? reinterpret_cast<Word*>(grad_boundary) + static_cast<int64_t>(dest_row) * words_per_row
                            : reinterpret_cast<Word*>(grad_hidden) + static_cast<int64_t>(dest_row - window) * words_per_row;

    // Within one rank each source token occupies at most one compact row.
    // Writing each destination once also clears unused rows without atomics.
    copy_or_zero_row<Word, StreamCopy>(output, input, words_per_row);
}

template<typename Element>
void launchThdCompressorCompactBwd(const ThdCompressorCompactBwdLaunchArgs& args, hipStream_t stream) {
    const auto* grad_hidden_compact = args.grad_compact;
    const auto* cu_seqlens          = args.cu_seqlens;
    auto* grad_hidden_local         = args.grad_hidden;
    auto* grad_boundary_hidden      = args.grad_halo;
    const int n_seqs                = args.num_sequences;
    const int global_start          = static_cast<int>(args.global_start);
    const int l_local               = args.local_rows;
    const int ratio                 = args.ratio;
    const int d_comp                = args.compressor_halo;
    const int d_window              = args.halo_rows;
    const int c_cap                 = args.capacity;
    const auto row_bytes            = args.row_bytes;
    if (l_local + d_window == 0 || row_bytes == 0) { return; }
    const LocalRows rows{global_start, global_start + l_local, ratio, d_comp};
    const bool use_prefix = n_seqs >= 64 && l_local >= 4096;
    dispatch_copy_word(grad_hidden_compact, grad_hidden_local, grad_boundary_hidden, row_bytes, [&](auto word) {
        using Word        = decltype(word);
        using Storage     = CopyStorage<Element, Word>;
        const auto launch = [&](auto parallel, auto copy) {
            hipLaunchKernelGGL((compressor_input_compact_bwd<Element,
                                                             Word,
                                                             Storage,
                                                             decltype(parallel)::value,
                                                             decltype(copy)::value>),
                               dim3(l_local + d_window),
                               dim3(kCopyThreads),
                               0,
                               stream,
                               static_cast<const Storage*>(grad_hidden_compact),
                               cu_seqlens,
                               static_cast<Storage*>(grad_hidden_local),
                               static_cast<Storage*>(grad_boundary_hidden),
                               n_seqs,
                               rows,
                               d_window,
                               c_cap * ratio,
                               row_bytes / sizeof(Word));
        };
        const auto select_copy = [&](auto prefix) {
            if constexpr (sizeof(Word) == sizeof(uint4)) {
                if (row_bytes == 8192 && l_local >= 4096) {
                    launch(prefix, std::true_type{});
                    return;
                }
            }
            launch(prefix, std::false_type{});
        };
        if (use_prefix)
            select_copy(std::true_type{});
        else
            select_copy(std::false_type{});
    });
    checkLaunch(hipGetLastError());
}

}  // namespace
}  // namespace dsa
}  // namespace ftrain

#endif
