// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_THD_COMPRESSOR_COMPACT_FWD_KERNEL_HPP_
#define FTRAIN_DSA_THD_COMPRESSOR_COMPACT_FWD_KERNEL_HPP_

#include <hip/hip_runtime.h>
#include <hipcub/block/block_scan.hpp>

#include "flash_train/dsa/thd_compressor_compact_fwd/row_copy.hpp"
#include "flash_train/dsa/thd_compressor_compact_fwd/bf16_thd_compressor_compact_fwd.hpp"

namespace ftrain {
namespace dsa {
namespace {
using namespace thd_compressor;

// Prefix outputs are already part of the public compressor contract.
template<typename Element>
__global__ void compressor_visible_prefix(const int32_t* cu, int32_t* local_cu, int32_t* local_cu_comp,
                                          int32_t* global_cu_comp, int n_seqs, LocalRows rows) {
    constexpr int Threads = kCopyThreads;
    using Scan            = hipcub::BlockScan<uint64_t, Threads>;
    __shared__ typename Scan::TempStorage temp;
    if (threadIdx.x == 0) local_cu[0] = local_cu_comp[0] = global_cu_comp[0] = 0;
    uint64_t carry = 0;
    for (int base = 0; base < n_seqs; base += Threads) {
        const int seq  = base + threadIdx.x;
        uint64_t count = 0;
        if (seq < n_seqs) {
            const int start = cu[seq], end = cu[seq + 1];
            // Each prefix fits int32_t. Keep both scans in one addition.
            count = uint64_t((end - start) / rows.ratio) << 32 | uint32_t(visible_groups(start, end, rows).count);
        }
        uint64_t prefix, total;
        Scan(temp).InclusiveSum(count, prefix, total);
        if (seq < n_seqs) {
            const uint64_t value    = carry + prefix;
            const int local         = int(uint32_t(value));
            local_cu[seq + 1]       = local * rows.ratio;
            local_cu_comp[seq + 1]  = local;
            global_cu_comp[seq + 1] = int(value >> 32);
        }
        carry += total;
        __syncthreads();
    }
}

// The launcher fixes Element. Word describes the buffer alignment for the bitwise copy.
template<typename Element, typename Word, typename Storage, bool UsePrefix, bool StreamCopy>
__global__ void compressor_input_compact_fwd(const Storage* hidden, const Storage* boundary, const int32_t* cu,
                                             Storage* compact, int32_t* comp_ids, int32_t* position_ids,
                                             int32_t* local_cu, int32_t* local_cu_comp, int32_t* global_cu_comp,
                                             int n_seqs, LocalRows rows, int window, int64_t words_per_row) {
    const int row = blockIdx.x;
    __shared__ int source_row;
    if (threadIdx.x == 0) {
        if (!UsePrefix && row == 0) {
            int local_groups  = 0;
            int global_groups = 0;
            local_cu[0] = local_cu_comp[0] = global_cu_comp[0] = 0;
            for (int seq = 0; seq < n_seqs; ++seq) {
                const int start          = cu[seq];
                const int end            = cu[seq + 1];
                local_groups            += visible_groups(start, end, rows).count;
                global_groups           += (end - start) / rows.ratio;
                local_cu[seq + 1]        = local_groups * rows.ratio;
                local_cu_comp[seq + 1]   = local_groups;
                global_cu_comp[seq + 1]  = global_groups;
            }
        }

        const int group = row / rows.ratio;
        const int token = row % rows.ratio;
        int comp_id     = -1;
        source_row      = -1;
        if constexpr (UsePrefix) {
            const int seq = segment_for_row(local_cu, n_seqs, row);
            if (seq < n_seqs) {
                const int seq_start = cu[seq];
                comp_id             = first_visible_group(seq_start, rows) + (row - local_cu[seq]) / rows.ratio;
                source_row          = seq_start + comp_id * rows.ratio + token;
            }
        } else {
            int remaining = group;
            for (int seq = segment_for_row(cu, n_seqs, rows.start); seq < n_seqs && cu[seq] < rows.end; ++seq) {
                const int seq_start = cu[seq];
                const auto groups   = visible_groups(seq_start, cu[seq + 1], rows);
                if (remaining < groups.count) {
                    comp_id    = groups.first + remaining;
                    source_row = seq_start + comp_id * rows.ratio + token;
                    break;
                }
                remaining -= groups.count;
            }
        }
        if (token == 0) {
            comp_ids[group]     = comp_id;
            position_ids[group] = comp_id >= 0 ? comp_id * rows.ratio : 0;
        }
    }
    __syncthreads();

    if (words_per_row == 0) { return; }
    const int source  = source_row;
    const Word* input = nullptr;
    if (source >= rows.start) {
        input = reinterpret_cast<const Word*>(hidden) + static_cast<int64_t>(source - rows.start) * words_per_row;
    } else if (source >= 0 && source >= rows.start - window) {
        input = reinterpret_cast<const Word*>(boundary) +
                static_cast<int64_t>(source - rows.start + window) * words_per_row;
    }
    auto* output = reinterpret_cast<Word*>(compact) + static_cast<int64_t>(row) * words_per_row;
    copy_or_zero_row<Word, StreamCopy>(output, input, words_per_row);
}

template<typename Element>
void launchThdCompressorCompactFwd(const ThdCompressorCompactFwdLaunchArgs& args, hipStream_t stream) {
    const auto* hidden_local    = args.hidden;
    const auto* boundary_hidden = args.halo;
    const auto* cu_seqlens      = args.cu_seqlens;
    auto* hidden_compact        = args.compact;
    auto* comp_ids              = args.group_ids;
    auto* position_ids          = args.positions;
    auto* local_cu              = args.local_cu;
    auto* local_cu_comp         = args.local_cu_comp;
    auto* global_cu_comp        = args.global_cu_comp;
    const int n_seqs            = args.num_sequences;
    const int global_start      = static_cast<int>(args.global_start);
    const int l_local           = args.local_rows;
    const int ratio             = args.ratio;
    const int d_comp            = args.compressor_halo;
    const int d_window          = args.halo_rows;
    const int c_cap             = args.capacity;
    const auto row_bytes        = args.row_bytes;
    const LocalRows rows{global_start, global_start + l_local, ratio, d_comp};
    const bool use_prefix = n_seqs >= 64 && c_cap * ratio >= 4096;
    if (use_prefix) {
        hipLaunchKernelGGL((compressor_visible_prefix<Element>),
                           dim3(1),
                           dim3(kCopyThreads),
                           0,
                           stream,
                           cu_seqlens,
                           local_cu,
                           local_cu_comp,
                           global_cu_comp,
                           n_seqs,
                           rows);
        checkLaunch(hipGetLastError());
    }
    dispatch_copy_word(hidden_local, boundary_hidden, hidden_compact, row_bytes, [&](auto word) {
        using Word        = decltype(word);
        using Storage     = CopyStorage<Element, Word>;
        const auto launch = [&](auto use_scan, auto copy) {
            hipLaunchKernelGGL((compressor_input_compact_fwd<Element,
                                                             Word,
                                                             Storage,
                                                             decltype(use_scan)::value,
                                                             decltype(copy)::value>),
                               dim3(c_cap * ratio),
                               dim3(kCopyThreads),
                               0,
                               stream,
                               static_cast<const Storage*>(hidden_local),
                               static_cast<const Storage*>(boundary_hidden),
                               cu_seqlens,
                               static_cast<Storage*>(hidden_compact),
                               comp_ids,
                               position_ids,
                               local_cu,
                               local_cu_comp,
                               global_cu_comp,
                               n_seqs,
                               rows,
                               d_window,
                               row_bytes / sizeof(Word));
        };
        const auto select_copy = [&](auto prefix) {
            if constexpr (sizeof(Word) == sizeof(uint4)) {
                if (n_seqs == 1 && row_bytes == 8192 && l_local >= 4096) {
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
