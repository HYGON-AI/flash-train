// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <hipcub/block/block_radix_sort.hpp>
#if __clang_major__ >= 22 && __has_include(<rocprim/block/block_radix_rank.hpp>)
#include <rocprim/block/block_radix_rank.hpp>
#endif
#include <math.h>

#include <hip/hip_runtime.h>

#include "flash_train/error.hpp"
#include "flash_train/family/indexer_topk_thd/problem.hpp"
#include "flash_train/primitive/hygon/indexer_topk/fp32_indexer_topk.hpp"
#include "flash_train/primitive/hygon/indexer_topk_thd/fp32_indexer_topk_thd.hpp"

// Adapted from fused_dsa/hip_dsa/kernels/indexer_topk.hip.

__device__ inline uint32_t streaming_topk_key(float value) {
    const uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
}

__device__ inline uint32_t ordered_topk_score_bits(uint32_t key) {
    return key ^ ((key & 0x80000000u) ? 0x80000000u : 0xffffffffu);
}

// NaNs rank above +infinity. Padding ranks below every valid value, including
// -infinity. Use the same ordering in selection and sorting implementations.
__device__ static inline uint32_t itk_twiddle(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t flip = (0u - (bits >> 31)) | 0x80000000u;
    const uint32_t key  = bits ^ flip;
    return (bits & 0x7fffffffu) > 0x7f800000u ? 0xffffffffu : key;
}

// Sort keys once instead of re-reading indices and canonicalizing every
// compare-exchange. Only NaN keys need the original bits to preserve payloads.
__device__ static inline float itk_value(uint32_t key, const float* row_values, int index) {
    if (key == 0xffffffffu) return row_values[index];
    return __uint_as_float(key ^ ((key & 0x80000000u) ? 0x80000000u : 0xffffffffu));
}

// Once partners are in the same wave, finish the merge in registers. Every
// active lane keeps its own key/index; strict comparisons retain distinct ties.
__device__ static inline void itk_wave_merge(uint32_t& key, int& index, int position, int k, int j) {
    for (int step = j; step > 0; step >>= 1) {
        const uint32_t other_key = __shfl_xor(key, step);
        const int other_index    = __shfl_xor(index, step);
        const bool keep_max      = ((position & k) == 0) == ((position & step) == 0);
        const bool take_other    = keep_max ? other_key > key : other_key < key;
        if (take_other) {
            key   = other_key;
            index = other_index;
        }
    }
}

template<int NTHREADS, int VPT>
static __global__ void indexer_topk_bitonic_kernel(const float* __restrict__ input_values,
                                                   const int* __restrict__ seq_lens, int* __restrict__ out_indices,
                                                   float* __restrict__ out_values, int n_rows, int n_cols, int top_k,
                                                   int batch_size, int next_n) {
    constexpr int N2 = NTHREADS * VPT;  // padded sort length (power of two)
    const int row    = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;

    int effective_len = n_cols;
    if (seq_lens != NULL) {
        int batch_idx = (next_n > 0) ? row / next_n : 0;
        int task_id   = (next_n > 0) ? row % next_n : 0;
        if (batch_idx >= batch_size) effective_len = 0;
        if (batch_idx < batch_size) {
            effective_len = seq_lens[batch_idx] - next_n + task_id + 1;
            if (effective_len > n_cols) effective_len = n_cols;
            if (effective_len < 0) effective_len = 0;
        }
    }
    const int k_eff = (top_k < effective_len) ? top_k : effective_len;

    uint32_t val[VPT];
    int idx[VPT];
    const float* row_values = input_values + (size_t)row * n_cols;
#pragma unroll
    for (int v = 0; v < VPT; v++) {
        int col = v * NTHREADS + tid;
        if (col < effective_len) {
            val[v] = itk_twiddle(row_values[col]);
            idx[v] = col;
        } else {
            val[v] = 0u;
            idx[v] = -1;
        }
    }

    extern __shared__ char smem_raw[];
    uint32_t* s_val = (uint32_t*)smem_raw;
    int* s_idx   = (int*)(smem_raw + N2 * sizeof(float));

    bool in_lds = false;
    // ---- Bitonic network: k = 2,4,...,N2 ; j = k/2 ... 1 ------------------
    for (int k = 2; k <= N2; k <<= 1) {
        for (int j = k >> 1; j >= 1; j >>= 1) {
            if (j >= NTHREADS) {
                // Register compare-exchange (same thread, partner v ^ shift).
                if (in_lds) {
// Read the LDS state back into registers first.
#pragma unroll
                    for (int v = 0; v < VPT; v++) {
                        val[v] = s_val[v * NTHREADS + tid];
                        idx[v] = s_idx[v * NTHREADS + tid];
                    }
                    __syncthreads();
                    in_lds = false;
                }
                const int vshift = j / NTHREADS;
#pragma unroll
                for (int v = 0; v < VPT; v++) {
                    int vp = v ^ vshift;
                    if (vp > v) {
                        const bool desc = ((v * NTHREADS + tid) & k) == 0;
                        const bool swap = desc ? (val[v] < val[vp]) : (val[v] > val[vp]);
                        if (swap) {
                            uint32_t tv = val[v];
                            val[v]   = val[vp];
                            val[vp]  = tv;
                            int ti   = idx[v];
                            idx[v]   = idx[vp];
                            idx[vp]  = ti;
                        }
                    }
                }
            } else if (j < warpSize) {
                if (in_lds) {
#pragma unroll
                    for (int v = 0; v < VPT; v++) {
                        val[v] = s_val[v * NTHREADS + tid];
                        idx[v] = s_idx[v * NTHREADS + tid];
                    }
                    __syncthreads();
                    in_lds = false;
                }
#pragma unroll
                for (int v = 0; v < VPT; v++) itk_wave_merge(val[v], idx[v], v * NTHREADS + tid, k, j);
                break;
            } else {
                // Only partners in different waves exchange through LDS.
                if (!in_lds) {
#pragma unroll
                    for (int v = 0; v < VPT; v++) {
                        s_val[v * NTHREADS + tid] = val[v];
                        s_idx[v * NTHREADS + tid] = idx[v];
                    }
                    __syncthreads();
                    in_lds = true;
                }
#pragma unroll
                for (int v = 0; v < VPT; v++) {
                    int i = v * NTHREADS + tid;
                    int l = i ^ j;
                    if (l > i) {
                        const bool desc = (i & k) == 0;
                        const bool swap = desc ? (s_val[i] < s_val[l]) : (s_val[i] > s_val[l]);
                        if (swap) {
                            uint32_t tv = s_val[i];
                            s_val[i] = s_val[l];
                            s_val[l] = tv;
                            int ti   = s_idx[i];
                            s_idx[i] = s_idx[l];
                            s_idx[l] = ti;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    if (in_lds) {
#pragma unroll
        for (int v = 0; v < VPT; v++) {
            val[v] = s_val[v * NTHREADS + tid];
            idx[v] = s_idx[v * NTHREADS + tid];
        }
        __syncthreads();
    }

    for (int p = N2 + tid; p < top_k; p += NTHREADS) {
        out_indices[(size_t)row * top_k + p] = -1;
        if (out_values) out_values[(size_t)row * top_k + p] = -INFINITY;
    }

// ---- Write top_k results (descending) --------------------------------
#pragma unroll
    for (int v = 0; v < VPT; v++) {
        int p = v * NTHREADS + tid;
        if (p < top_k) {
            if (p < k_eff) {
                out_indices[(size_t)row * top_k + p] = idx[v];
                if (out_values) out_values[(size_t)row * top_k + p] = itk_value(val[v], row_values, idx[v]);
            } else {
                out_indices[(size_t)row * top_k + p] = -1;
                if (out_values) out_values[(size_t)row * top_k + p] = -INFINITY;
            }
        }
    }
}


template<int NTHREADS, int VPT, bool ORDER_VALUES>
static __global__ void __launch_bounds__(1024, 2)
    indexer_topk_radix_kernel(const float* __restrict__ input_values, const int* __restrict__ seq_lens,
                              int* __restrict__ out_indices, float* __restrict__ out_values, int n_rows, int n_cols,
                              int top_k, int batch_size, int next_n) {
    constexpr int N2 = NTHREADS * VPT;  // 1024 padded row length
    __shared__ int hist[257];           // [0..255] suffix scan, [256] spare
    __shared__ int s_counter;           // selected-so-far output slot
    __shared__ int s_num[2];            // staged counts (double buffered)
    __shared__ int s_threshold;
    __shared__ int s_remaining;

    // Dynamic LDS: s_idx0 | s_idx1 | cand_key | cand_idx (ORDER only).
    extern __shared__ char smem_raw[];
    int* s_idx0     = (int*)smem_raw;
    int* s_idx1     = (int*)(smem_raw + 4096);
    uint32_t* cand_key = (uint32_t*)(smem_raw + 8192);
    int* cand_idx   = (int*)(smem_raw + 12288);

    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tx   = threadIdx.x;
    const int lane = tx & 63;

    int effective_len = n_cols;
    if (seq_lens != NULL) {
        int batch_idx = (next_n > 0) ? row / next_n : 0;
        int task_id   = (next_n > 0) ? row % next_n : 0;
        if (batch_idx >= batch_size) effective_len = 0;
        if (batch_idx < batch_size) {
            effective_len = seq_lens[batch_idx] - next_n + task_id + 1;
            if (effective_len > n_cols) effective_len = n_cols;
            if (effective_len < 0) effective_len = 0;
        }
    }
    const int k_eff = (top_k < effective_len) ? top_k : effective_len;

    if (k_eff == 0) {
        for (int p = tx; p < top_k; p += NTHREADS) {
            out_indices[(size_t)row * top_k + p] = -1;
            if (out_values) out_values[(size_t)row * top_k + p] = -INFINITY;
        }
        return;
    }

    const float* row_values = input_values + (size_t)row * n_cols;

    // ---- One element per thread (VPT == 1) -------------------------------
    const bool live    = (tx < effective_len);
    const int col0     = live ? tx : -1;
    const float fv0    = live ? row_values[tx] : -INFINITY;
    const uint32_t tw0 = live ? itk_twiddle(fv0) : 0u;

    // ---- Selection sink ----------------------------------------------------
    auto sink = [&](int pos, int col, float fv) {
        if (ORDER_VALUES) {
            cand_key[pos] = itk_twiddle(fv);
            cand_idx[pos] = col;
        } else {
            out_indices[(size_t)row * top_k + pos] = col;
            if (out_values) out_values[(size_t)row * top_k + pos] = fv;
        }
    };

    auto fill_pad = [&]() {
        for (int p = k_eff + tx; p < top_k; p += NTHREADS) {
            out_indices[(size_t)row * top_k + p] = -1;
            if (out_values) out_values[(size_t)row * top_k + p] = -INFINITY;
        }
    };

    if (k_eff == effective_len) {
        // Every live element is selected.
        if (!ORDER_VALUES) {
            if (live) {
                out_indices[(size_t)row * top_k + tx] = col0;
                if (out_values) out_values[(size_t)row * top_k + tx] = fv0;
            }
            fill_pad();
            return;
        }
        cand_key[tx] = tw0;
        cand_idx[tx] = col0;
        __syncthreads();
    } else {
        // ---- Round 0: histogram of the top key byte -----------------------
        if (tx < 257) hist[tx] = 0;
        if (tx == 0) {
            s_counter   = 0;
            s_num[0]    = 0;
            s_num[1]    = 0;
            s_threshold = -1;
            s_remaining = 0;
        }
        __syncthreads();
        if (live) {
            const int byte = (int)(tw0 >> 24);
            atomicAdd(&hist[byte], 1);
        }
        __syncthreads();

// Suffix scan: hist[b] -> count(byte >= b).
#pragma unroll
        for (int step = 1; step < 256; step <<= 1) {
            int v = 0, v2 = 0;
            if (tx < 256) {
                v = hist[tx];
                if (tx + step < 256) v2 = hist[tx + step];
            }
            __syncthreads();
            if (tx < 256) hist[tx] = v + v2;
            __syncthreads();
        }

        // Threshold bin b: hist[b] >= k_eff > hist[b+1].
        if (tx < 256) {
            const int above = (tx < 255) ? hist[tx + 1] : 0;
            if (hist[tx] >= k_eff && above < k_eff) {
                s_threshold = tx;
                s_remaining = k_eff - above;
            }
        }
        __syncthreads();

        int threshold = s_threshold;
        int remaining = s_remaining;
        bool done     = (remaining == 0);

        // ---- Byte rounds 0..3 (offsets 24,16,8,0) -------------------------
        int r = 0;
        while (!done && r < 4) {
            // Reset the next-round histogram before the fused staging
            // atomics; also reset the staging counter of this round.
            if (tx < 257) hist[tx] = 0;
            if (r > 0 && tx == 0) s_num[r & 1] = 0;
            __syncthreads();

            const int byte_off = 24 - r * 8;
            bool is_above = false, is_bound = false;
            int col_r    = -1;
            float fvr    = -INFINITY;
            uint32_t twr = 0u;

            if (r == 0) {
                col_r    = col0;
                fvr      = fv0;
                twr      = tw0;
                is_above = live && ((int)(twr >> 24) > threshold);
                is_bound = live && ((int)(twr >> 24) == threshold);
            } else {
                const int src_r   = (r - 1) & 1;
                const int num_src = s_num[src_r];
                if (tx < num_src) {
                    col_r            = (src_r == 0) ? s_idx0[tx] : s_idx1[tx];
                    fvr              = row_values[col_r];
                    twr              = itk_twiddle(fvr);
                    const int byte_r = (int)((twr >> byte_off) & 0xFFu);
                    is_above         = (byte_r > threshold);
                    is_bound         = (byte_r == threshold);
                }
            }

            // "Above" elements: final slot via warp-ballot prefix.
            const unsigned long long ball_a = __ballot(is_above ? 1 : 0);
            int base_a                      = 0;
            if (lane == 0) base_a = atomicAdd(&s_counter, (int)__popcll(ball_a));
            base_a = __shfl(base_a, 0);
            if (is_above) {
                const int intra = (int)__popcll(ball_a & ((1ull << lane) - 1ull));
                sink(base_a + intra, col_r, fvr);
            }

            // Threshold-bin survivors: stage (index only) + fused
            // next-byte histogram.  The last round needs no staging.
            if (r < 3) {
                const unsigned long long ball_b = __ballot(is_bound ? 1 : 0);
                int base_b                      = 0;
                if (lane == 0) base_b = atomicAdd(&s_num[r & 1], (int)__popcll(ball_b));
                base_b = __shfl(base_b, 0);
                if (is_bound) {
                    const int intra = (int)__popcll(ball_b & ((1ull << lane) - 1ull));
                    const int p     = base_b + intra;
                    if ((r & 1) == 0)
                        s_idx0[p] = col_r;
                    else
                        s_idx1[p] = col_r;
                    const int byte_n = (int)((twr >> (byte_off - 8)) & 0xFFu);
                    atomicAdd(&hist[byte_n], 1);
                }
            }
            __syncthreads();

            if (r < 3) {
                const int n_staged = s_num[r & 1];
                if (n_staged == remaining) {
                    // All staged survivors are selected.
                    const int base = k_eff - remaining;
                    for (int i = tx; i < n_staged; i += NTHREADS) {
                        const int c = ((r & 1) == 0) ? s_idx0[i] : s_idx1[i];
                        sink(base + i, c, row_values[c]);
                    }
                    done = true;
                } else {
// Suffix scan of the fused next-byte histogram.
#pragma unroll
                    for (int step = 1; step < 256; step <<= 1) {
                        int v = 0, v2 = 0;
                        if (tx < 256) {
                            v = hist[tx];
                            if (tx + step < 256) v2 = hist[tx + step];
                        }
                        __syncthreads();
                        if (tx < 256) hist[tx] = v + v2;
                        __syncthreads();
                    }
                    if (tx < 256) {
                        const int above = (tx < 255) ? hist[tx + 1] : 0;
                        if (hist[tx] >= remaining && above < remaining) {
                            s_threshold = tx;
                            s_remaining = remaining - above;
                        }
                    }
                    __syncthreads();
                    threshold = s_threshold;
                    remaining = s_remaining;
                    if (remaining == 0) done = true;
                }
            } else {
                // r == 3: lowest byte; all threshold-bin survivors share
                // one 32-bit key (identical value), so take exactly
                // `remaining` of them in any order.
                if (is_bound) {
                    const int p = atomicAdd(&s_counter, 1);
                    if (p < k_eff) sink(p, col_r, fvr);
                }
                done = true;
            }
            r++;
        }

        if (!ORDER_VALUES) {
            fill_pad();
            return;
        }
        // ORDER_VALUES: selected (value,index) pairs sit in cand arrays.
        __syncthreads();
    }

    // ---- Final ordering (ORDER_VALUES only): bitonic sort the k_eff
    // candidates by their precomputed key, descending, carrying the index.
    {
        int N2c = 1;
        while (N2c < k_eff) N2c <<= 1;
        for (int i = k_eff + tx; i < N2c; i += NTHREADS) {
            cand_key[i] = 0u;
            cand_idx[i] = -1;
        }
        __syncthreads();
        // N2c <= N2 == NTHREADS: one element per thread (slot i == tx).
        for (int k = 2; k <= N2c; k <<= 1) {
            for (int j = k >> 1; j >= 1; j >>= 1) {
                if (j < warpSize) {
                    if (tx < N2c) {
                        uint32_t key = cand_key[tx];
                        int index    = cand_idx[tx];
                        itk_wave_merge(key, index, tx, k, j);
                        cand_key[tx] = key;
                        cand_idx[tx] = index;
                    }
                    __syncthreads();
                    break;
                }
                const int i = tx;
                const int l = i ^ j;
                if (i < N2c && l > i) {
                    const bool desc = ((i & k) == 0);
                    const bool swap = desc ? (cand_key[i] < cand_key[l]) : (cand_key[i] > cand_key[l]);
                    if (swap) {
                        const uint32_t tv = cand_key[i];
                        cand_key[i]       = cand_key[l];
                        cand_key[l]       = tv;
                        const int ti   = cand_idx[i];
                        cand_idx[i]    = cand_idx[l];
                        cand_idx[l]    = ti;
                    }
                }
                __syncthreads();
            }
        }
        __syncthreads();
    }

// ---- Write the top_k row ----------------------------------------------
#pragma unroll
    for (int v = 0; v < VPT; v++) {
        const int p = v * NTHREADS + tx;
        if (p < top_k) {
            if (p < k_eff && cand_idx[p] >= 0) {
                out_indices[(size_t)row * top_k + p] = cand_idx[p];
                if (out_values) out_values[(size_t)row * top_k + p] = itk_value(cand_key[p], row_values, cand_idx[p]);
            } else {
                out_indices[(size_t)row * top_k + p] = -1;
                if (out_values) out_values[(size_t)row * top_k + p] = -INFINITY;
            }
        }
    }
}

#include <hipcub/hipcub.hpp>

__device__ inline int topk_wave_slot(bool take, int* count) {
    const int lane                = threadIdx.x & 63;
    const unsigned long long mask = __ballot(take);
    int base                      = 0;
    if (mask) {
        const int leader = __ffsll(mask) - 1;
        if (lane == leader) base = atomicAdd(count, __popcll(mask));
        base = __shfl(base, leader, 64);
    }
    return base + __popcll(mask & ((1ull << lane) - 1));
}

// Wide rows: four radix histogram passes find the exact kth float key.
// Values stay in registers; LDS usage depends on the selected K, not N*K.
// The optional bitonic network sorts only the selected candidates.
template<int VPT, bool ORDER_VALUES, bool THD, int EMIT_GROUP = 0>
static __global__ __launch_bounds__(256) void indexer_topk_wide_radix_kernel(
    const float* __restrict__ input_values, const int* __restrict__ seq_lens, const int* __restrict__ cu_kv,
    const int* __restrict__ q_offsets, int* __restrict__ out_indices, float* __restrict__ out_values, int n_cols,
    int top_k, int n_seqs, int next_n, int sort_n) {
    const int tx = threadIdx.x, row = blockIdx.x;
    int effective_len = 0;
    if constexpr (THD) {
        if (row < seq_lens[n_seqs]) {
            int lo = 0, hi = n_seqs;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) / 2;
                if (seq_lens[mid] <= row)
                    lo = mid;
                else
                    hi = mid;
            }
            const int pos = row - seq_lens[lo] + (q_offsets ? q_offsets[lo] : 0);
            effective_len = min((pos + 1) / next_n, cu_kv[lo + 1] - cu_kv[lo]);
        }
    } else {
        // One length per independent row is the common BSHD contract. Read
        // current device metadata on every replay, without generic division.
        if (!ORDER_VALUES && next_n == 1) {
            if (row < n_seqs) effective_len = seq_lens[row];
        } else
        {
            const int batch = row / next_n;
            if (batch < n_seqs) effective_len = seq_lens[batch] - next_n + row % next_n + 1;
        }
    }
    effective_len        = max(0, min(n_cols, effective_len));
    const int k_eff      = min(top_k, effective_len);
    const size_t out_row = (size_t)row * top_k;
    // BSHD indices-only always fills every selected slot, including NaN keys.
    // Initialize only the padding tail. THD nonfinite filtering can leave holes
    // and therefore retains full initialization.
    const int init_begin = (!ORDER_VALUES && !THD) ? k_eff : 0;
    for (int p = tx + init_begin; p < top_k; p += 256) {
        out_indices[out_row + p] = -1;
        if constexpr (ORDER_VALUES) out_values[out_row + p] = -INFINITY;
    }
    if (k_eff == 0) return;
    if constexpr (!ORDER_VALUES) {
        if (k_eff == effective_len) {
            for (int p = tx; p < k_eff; p += 256) {
                if (!THD || isfinite(input_values[(size_t)row * n_cols + p])) out_indices[out_row + p] = p;
            }
            return;
        }
    }
    float values[VPT];
    unsigned keys[VPT];
#pragma unroll
    for (int v = 0; v < VPT; ++v) {
        int col       = v * 256 + tx;
        values[v]     = col < effective_len ? input_values[(size_t)row * n_cols + col] : -INFINITY;
        // Consumers mask invalid columns. Keep key conversion outside the
        // guarded load so independent loads can remain in flight together.
        keys[v]       = itk_twiddle(values[v]);
    }
    constexpr bool SplitHistogram = VPT == 8 && EMIT_GROUP == 8 && !ORDER_VALUES && !THD;
    constexpr int Copies = SplitHistogram ? 8 : 4;
    const int lane_group = SplitHistogram ? tx / 64 * 2 + (tx & 1) : tx / 64;
    const auto address = [](int copy, unsigned digit) {
        // Neighboring lanes update different banks when their radix bytes agree.
        return SplitHistogram ? digit ^ ((copy & 1) << 4) : digit;
    };
    __shared__ unsigned hist[Copies][256];
    __shared__ unsigned wave_totals[4];
    __shared__ unsigned prefix;
    __shared__ int remaining, count;
    __shared__ int bucket_complete;
    extern __shared__ char candidates[];
    unsigned* cand_key = reinterpret_cast<unsigned*>(candidates);
    int* cand_idx      = reinterpret_cast<int*>(cand_key + sort_n);
    if (tx == 0) {
        prefix    = 0;
        remaining = k_eff;
        count     = 0;
    }
    if constexpr (ORDER_VALUES) {
        for (int p = tx; p < sort_n; p += 256) {
            cand_key[p] = 0u;
            cand_idx[p] = -1;
        }
    }
    __syncthreads();
    unsigned prefix_mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int copy = 0; copy < Copies; ++copy) hist[copy][tx] = 0;
        __syncthreads();
        const unsigned wanted = prefix;
#pragma unroll
        for (int v = 0; v < VPT; ++v) {
            if (v * 256 + tx < effective_len && (keys[v] & prefix_mask) == wanted)
                atomicAdd(&hist[lane_group][address(lane_group, (keys[v] >> shift) & 255)], 1u);
        }
        __syncthreads();
        unsigned sum, above;
        if constexpr (ORDER_VALUES) {
            sum = hist[0][tx] + hist[1][tx] + hist[2][tx] + hist[3][tx];
            __syncthreads();
            hist[0][tx] = sum;
            __syncthreads();
            // Inclusive suffix sum: one lane locates the kth radix bucket.
            for (int delta = 1; delta < 256; delta <<= 1) {
                unsigned add = tx + delta < 256 ? hist[0][tx + delta] : 0;
                __syncthreads();
                sum         += add;
                hist[0][tx]  = sum;
                __syncthreads();
            }
            above = tx < 255 ? hist[0][tx + 1] : 0;
        } else {
            unsigned own = 0;
#pragma unroll
            for (int copy = 0; copy < Copies; ++copy) own += hist[copy][address(copy, tx)];
            // Exact integer suffix scan: six wave shuffles and four wave totals.
            if constexpr (!SplitHistogram) __syncthreads();
            sum            = own;
            const int lane = tx & 63, wave = tx >> 6;
#pragma unroll
            for (int delta = 1; delta < 64; delta <<= 1) {
                const unsigned other = __shfl_down(sum, delta, 64);
                if (lane + delta < 64) sum += other;
            }
            if (lane == 0) {
                if constexpr (SplitHistogram) wave_totals[wave] = sum;
                else hist[0][wave] = sum;
            }
            __syncthreads();
#pragma unroll
            for (int w = 0; w < 4; w++)
                if (w > wave) sum += SplitHistogram ? wave_totals[w] : hist[0][w];
            above = sum - own;
        }
        const int rank = remaining;
        __syncthreads();
        if (above < rank && sum >= rank) {
            prefix    = wanted | ((unsigned)tx << shift);
            remaining = rank - above;
            if constexpr (!ORDER_VALUES && !THD) bucket_complete = (sum == rank);
        }
        prefix_mask |= 255u << shift;
        __syncthreads();
        // All keys in this bucket exactly fill the remaining slots, so its
        // lower radix bytes cannot change the selected set. Keep the existing
        // winners/equality and optional sorting stages unchanged.
        if constexpr (!ORDER_VALUES && !THD)
            if (bucket_complete) break;
    }
    const unsigned threshold = prefix;
    // Strict winners precede equality exactly as before. Reserve several
    // coalesced wave groups at once; BSHD indices-only has no order promise.
    for (int pass = 0; pass < 2; ++pass) {
        if constexpr (EMIT_GROUP > 0 && !ORDER_VALUES && !THD) {
            const int lane                 = tx & 63;
            const unsigned long long lower = (1ull << lane) - 1;
#pragma unroll
            for (int vb = 0; vb < VPT; vb += EMIT_GROUP) {
                unsigned long long masks[EMIT_GROUP];
                unsigned total = 0;
#pragma unroll
                for (int j = 0; j < EMIT_GROUP; j++) {
                    const int v = vb + j, col = v * 256 + tx;
                    const bool take  = col < effective_len && (pass == 0 ? keys[v] > threshold : keys[v] == threshold);
                    masks[j]         = __ballot(take);
                    total           += (unsigned)__popcll(masks[j]);
                }
                int base = 0;
                if (lane == 0 && total) base = atomicAdd(&count, (int)total);
                base = __shfl(base, 0, 64);
#pragma unroll
                for (int j = 0; j < EMIT_GROUP; j++) {
                    const unsigned long long mask = masks[j];
                    const int pos                 = base + __popcll(mask & lower);
                    if (((mask >> lane) & 1ull) && pos < k_eff) out_indices[out_row + pos] = (vb + j) * 256 + tx;
                    base += __popcll(mask);
                }
            }
        } else {
#pragma unroll
            for (int v = 0; v < VPT; ++v) {
                const int col   = v * 256 + tx;
                const bool take = col < effective_len && (pass == 0 ? keys[v] > threshold : keys[v] == threshold);
                const int p     = topk_wave_slot(take, &count);
                if (take && p < k_eff) {
                    if constexpr (ORDER_VALUES) {
                        cand_key[p] = keys[v];
                        cand_idx[p] = col;
                    } else if (!THD || isfinite(values[v])) {
                        out_indices[out_row + p] = col;
                    }
                }
            }
        }
        __syncthreads();
        // BSHD indices-only writes every reserved strict-winner slot.
        // After this CTA barrier, count>=K proves equality cannot add output.
        if constexpr (EMIT_GROUP > 0 && !ORDER_VALUES && !THD) {
            if (pass == 0 && count >= k_eff) break;
        }
    }
    if constexpr (ORDER_VALUES) {
        for (int k = 2; k <= sort_n; k <<= 1) {
            for (int j = k >> 1; j; j >>= 1) {
                if (j < warpSize) {
                    for (int p = tx; p < sort_n; p += 256) {
                        uint32_t key = cand_key[p];
                        int index    = cand_idx[p];
                        itk_wave_merge(key, index, p, k, j);
                        cand_key[p] = key;
                        cand_idx[p] = index;
                    }
                    __syncthreads();
                    break;
                }
                for (int p = tx; p < sort_n; p += 256) {
                    const int other = p ^ j;
                    if (other > p) {
                        const bool swap = (p & k) == 0 ? cand_key[p] < cand_key[other] : cand_key[p] > cand_key[other];
                        if (swap) {
                            unsigned val    = cand_key[p];
                            cand_key[p]     = cand_key[other];
                            cand_key[other] = val;
                            int idx         = cand_idx[p];
                            cand_idx[p]     = cand_idx[other];
                            cand_idx[other] = idx;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int p = tx; p < k_eff; p += 256) {
            if (cand_idx[p] >= 0) {
                const float value = itk_value(cand_key[p], input_values + (size_t)row * n_cols, cand_idx[p]);
                if (!THD || isfinite(value)) {
                    out_indices[out_row + p] = cand_idx[p];
                    out_values[out_row + p]  = value;
                }
            }
        }
    }
}

// Sort the shared value keys and retain original indices so NaN payloads are
// copied from the input rather than reconstructed from the canonical NaN key.
#if defined(__HIP_DEVICE_COMPILE__)
template<int ITEMS, bool MaskNonfinite = false, bool WarpStriped = false, bool BlockedIndices = false, int Threads = 256>
__device__ __forceinline__ void topk_ordered_uint_row(const float* input, int* output_indices, float* output_values,
                                                      int row, int n_cols, int effective_len, int top_k, int k_eff,
                                                      char* storage) {
    using Sort = hipcub::BlockRadixSort<unsigned int, Threads, ITEMS, int>;
    unsigned keys[ITEMS];
    int ids[ITEMS];
#    pragma unroll
    for (int u = 0; u < ITEMS; u++) {
        const int col = WarpStriped ? (threadIdx.x / 64) * 64 * ITEMS + u * 64 + threadIdx.x % 64
                                   : threadIdx.x * ITEMS + u;
        const bool valid = col < effective_len;
        if constexpr (MaskNonfinite) {
            keys[u] = valid ? streaming_topk_key(input[(size_t)row * n_cols + col]) : 0u;
        } else {
            keys[u] = valid ? itk_twiddle(input[(size_t)row * n_cols + col]) : 0u;
        }
        ids[u]              = valid ? col : -1;
    }
    if constexpr (BlockedIndices) {
        static_assert(!MaskNonfinite && !WarpStriped);
        constexpr int output_width = 512;
        Sort(*reinterpret_cast<typename Sort::TempStorage*>(storage)).SortDescending(keys, ids);
        // Each thread already owns adjacent sorted positions. Write their
        // indices directly to skip the final LDS transpose.
        using IndexVector = int __attribute__((ext_vector_type(ITEMS)));
        const int first = threadIdx.x * ITEMS;
        auto* const row_indices = output_indices + static_cast<size_t>(row) * output_width;
        if (first < output_width) {
            IndexVector packed;
#pragma unroll
            for (int u = 0; u < ITEMS; ++u) {
                packed[u] = first + u < k_eff ? ids[u] : -1;
            }
            *reinterpret_cast<IndexVector*>(row_indices + first) = packed;
        }
        for (int pos = threadIdx.x + Threads * ITEMS; pos < output_width; pos += Threads) {
            row_indices[pos] = -1;
        }
        return;
    }
#if __has_include(<rocprim/block/config.hpp>)
    if constexpr (WarpStriped) {
        using StripedSort = rocprim::block_radix_sort<unsigned int, Threads, ITEMS, int>;
        static_assert(sizeof(typename StripedSort::storage_type) == sizeof(typename Sort::TempStorage));
        // The wave-striped input enumerates the same ascending columns
        // while skipping rocPRIM's initial blocked-to-striped LDS exchange.
        StripedSort().sort_desc_warp_striped_to_striped(
            keys, ids, *reinterpret_cast<typename StripedSort::storage_type*>(storage));
    } else
#endif
    {
        Sort(*reinterpret_cast<typename Sort::TempStorage*>(storage)).SortDescendingBlockedToStriped(keys, ids);
    }
#    pragma unroll
    for (int u = 0; u < ITEMS; u++) {
        const int pos = u * Threads + threadIdx.x;
        if (pos < top_k) {
            bool valid = pos < k_eff && ids[u] >= 0;
            if constexpr (MaskNonfinite) {
                const auto bits = ordered_topk_score_bits(keys[u]);
                valid = valid && (bits & 0x7f800000u) != 0x7f800000u;
                output_indices[(size_t)row * top_k + pos] = valid ? ids[u] : -1;
                if (output_values) output_values[(size_t)row * top_k + pos] = valid ? __uint_as_float(bits) : -INFINITY;
            } else {
                output_indices[(size_t)row * top_k + pos] = valid ? ids[u] : -1;
                if (output_values) output_values[(size_t)row * top_k + pos] =
                    valid ? itk_value(keys[u], input + (size_t)row * n_cols, ids[u]) : -INFINITY;
            }
        }
    }
    for (int pos = threadIdx.x + Threads * ITEMS; pos < top_k; pos += Threads) {
        output_indices[(size_t)row * top_k + pos] = -1;
        if (output_values) output_values[(size_t)row * top_k + pos] = -INFINITY;
    }
}
#endif
template<int MaxColumns>
static __global__ __launch_bounds__(256) void indexer_topk_ordered_uint_kernel(const float* input, const int* seq,
                                                                               int* output_indices,
                                                                               float* output_values, int n_cols,
                                                                               int top_k, int n_seqs, int next_n) {
#if defined(__HIP_DEVICE_COMPILE__)
    const int row           = blockIdx.x;
    const int batch         = row / next_n;
    const long long length  = batch < n_seqs ? (long long)seq[batch] - next_n + row % next_n + 1 : 0;
    const int effective_len = (int)max(0LL, min((long long)n_cols, length)), k_eff = min(top_k, effective_len);
    if (k_eff == 0) {
        for (int p = threadIdx.x; p < top_k; p += 256) {
            output_indices[(size_t)row * top_k + p] = -1;
            output_values[(size_t)row * top_k + p]  = -INFINITY;
        }
        return;
    }
    extern __shared__ __align__(16) char storage[];
    if (effective_len <= 256)
        topk_ordered_uint_row<1>(input, output_indices, output_values, row, n_cols, effective_len, top_k, k_eff,
                                 storage);
    else if (effective_len <= 512)
        topk_ordered_uint_row<2>(input, output_indices, output_values, row, n_cols, effective_len, top_k, k_eff,
                                 storage);
    else if (MaxColumns <= 1024 || effective_len <= 1024)
        topk_ordered_uint_row<4>(input, output_indices, output_values, row, n_cols, effective_len, top_k, k_eff,
                                 storage);
    else if constexpr (MaxColumns > 1024) {
        if (MaxColumns <= 2048 || effective_len <= 2048)
            topk_ordered_uint_row<8>(input, output_indices, output_values, row, n_cols, effective_len, top_k, k_eff,
                                     storage);
        else if constexpr (MaxColumns > 2048)
            topk_ordered_uint_row<16>(input, output_indices, output_values, row, n_cols, effective_len, top_k, k_eff,
                                      storage);
    }
#endif
}

template<int ROWS>
static __global__ __launch_bounds__(256) void indexer_topk_all_grouped(int* dst, const int* lengths, int rows, int cols,
                                                                       int k, int batches, int next_n) {
    const int lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
#pragma unroll
    for (int h = 0; h < ROWS / 4; h++) {
        const int row = blockIdx.x * ROWS + wave + h * 4;
        if (row < rows) {
            int valid = cols;
            if (lengths) {
                const int b = next_n > 0 ? row / next_n : 0, t = next_n > 0 ? row % next_n : 0;
                valid = b < batches ? max(0, min(cols, lengths[b] - next_n + t + 1)) : 0;
            }
            for (int p = lane * 4; p < k; p += 64 * 4) {
                const int4 x = make_int4(p < valid ? p : -1, p + 1 < valid ? p + 1 : -1, p + 2 < valid ? p + 2 : -1,
                                         p + 3 < valid ? p + 3 : -1);
                *((int4*)(dst + (size_t)row * k + p)) = x;
            }
        }
    }
}

namespace ftrain {
namespace {
template<bool ORDER_VALUES, bool THD, int CAPACITY>
static void launch_topk_wide(hipStream_t stream, const float* input, const int* seq, const int* cu_kv,
                             const int* offsets, int* indices, float* values, int rows, int cols, int k, int n_seqs,
                             int next_n);

template<bool ORDER_VALUES, bool THD, int CAPACITY>
static void launch_topk_wide(hipStream_t stream, const float* input, const int* seq, const int* cu_kv,
                             const int* offsets, int* indices, float* values, int rows, int cols, int k, int n_seqs,
                             int next_n) {
    int sort_n = 1;
    while (sort_n < min(k, cols)) sort_n <<= 1;
    const size_t smem = ORDER_VALUES ? sort_n * 8 : 0;
#define WIDE_CASE(V)                                                                                                 \
    hipLaunchKernelGGL((indexer_topk_wide_radix_kernel<V, ORDER_VALUES, THD>), dim3(rows), 256, smem, stream, input, \
                       seq, cu_kv, offsets, indices, values, cols, k, n_seqs, next_n, sort_n)
    WIDE_CASE(CAPACITY);
#undef WIDE_CASE
    {
        const hipError_t status = hipGetLastError();
        if (status != hipSuccess) {
            throw ftrain::Exception(FTRAIN_STATUS_INTERNAL_ERROR, "fp32_indexer_topk HIP call failed: %s",
                                    hipGetErrorString(status));
        }
    }
}

template<bool Stable, bool VectorOutput = true>
static __global__ __launch_bounds__(256) void indexer_topk_4096_aligned(
    const float* __restrict__ input, const int* __restrict__ lengths,
    int* __restrict__ indices, int batches) {
    constexpr int cols = 4096, top_k = 2048;
    constexpr int items = 16;
    const int row = blockIdx.x;
    const int tx = threadIdx.x, lane = tx & 63, wave = tx >> 6;
    const int len = row < batches ? max(0, min(cols, lengths[row])) : 0;
    const float* scores = input + size_t(row) * cols;
    int* output = indices + size_t(row) * top_k;
    if (len <= top_k) {
        if constexpr (VectorOutput) {
            auto* dst = reinterpret_cast<int4*>(output);
            for (int p = tx * 4; p < top_k; p += 1024) {
                dst[p / 4] = make_int4(p < len ? p : -1, p + 1 < len ? p + 1 : -1,
                                      p + 2 < len ? p + 2 : -1, p + 3 < len ? p + 3 : -1);
            }
        } else {
            for (int p = tx; p < top_k; p += 256) output[p] = p < len ? p : -1;
        }
        return;
    }

    // Each lane loads four consecutive scores. The four waves together
    // cover one contiguous 1024-column stripe per group.
    const auto column = [tx](int item) { return (item / 4) * 1024 + tx * 4 + item % 4; };
    unsigned keys[items];
    #pragma unroll
    for (int group = 0; group < items / 4; ++group) {
        const int first = column(4 * group);
        float4 loaded = make_float4(0, 0, 0, 0);
        if (first < len) loaded = reinterpret_cast<const float4*>(scores)[first / 4];
        const float values[4] = {loaded.x, loaded.y, loaded.z, loaded.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            keys[group * 4 + i] = itk_twiddle(values[i]);
        }
    }

    __shared__ unsigned hist[8][256];
    __shared__ unsigned wave_totals[4];
    __shared__ unsigned prefix;
    __shared__ int remaining, count;
    __shared__ bool bucket_complete;
    if (tx == 0) {
        prefix = 0;
        remaining = top_k;
        count = 0;
    }
    // Place the two copies belonging to a wave on different banks even
    // when adjacent lanes update the same logical bin.
    const auto bin_address = [](int copy, unsigned digit) {
        return digit ^ ((copy & 1) << 4);
    };
    const int copy = wave * 2 + (lane & 1);
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) hist[w][tx] = 0;
        __syncthreads();
        const unsigned wanted = prefix;
        const unsigned rank = remaining;
        #pragma unroll
        for (int item = 0; item < items; ++item) {
            const unsigned key = keys[item];
            if (column(item) < len && (key & mask) == wanted)
                atomicAdd(&hist[copy][bin_address(copy, (key >> shift) & 255)], 1u);
        }
        __syncthreads();

        unsigned own = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) own += hist[w][bin_address(w, tx)];
        unsigned sum = own;
        #pragma unroll
        for (int delta = 1; delta < 64; delta <<= 1) {
            const unsigned other = __shfl_down(sum, delta, 64);
            if (lane + delta < 64) sum += other;
        }
        if (lane == 0) wave_totals[wave] = sum;
        __syncthreads();
        #pragma unroll
        for (int w = 0; w < 4; ++w)
            if (w > wave) sum += wave_totals[w];
        const unsigned above = sum - own;
        if (above < rank && sum >= rank) {
            prefix = wanted | (unsigned(tx) << shift);
            remaining = rank - above;
            bucket_complete = sum == rank;
        }
        mask |= 255u << shift;
        __syncthreads();
        if (bucket_complete) break;
    }

    const unsigned cutoff = prefix;
    const uint64_t lower = (uint64_t{1} << lane) - 1;
    if constexpr (Stable) {
        // Count each (stripe, wave) group first and arrange the groups in
        // column order. Ties then consume only the first remaining slots.
        unsigned* group_prefix = hist[0];
        const int remain = remaining;
        const auto emit = [&](auto track_ties) {
            constexpr bool TracksTies = decltype(track_ties)::value;
            uint64_t strict[items], ties[items];
            #pragma unroll
            for (int group = 0; group < 4; ++group) {
                unsigned counts = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int item = group * 4 + i;
                    const bool valid = column(item) < len;
                    strict[item] = __ballot(valid && (TracksTies ? keys[item] > cutoff : keys[item] >= cutoff));
                    ties[item] = TracksTies ? __ballot(valid && keys[item] == cutoff) : 0;
                    counts += unsigned(__popcll(strict[item])) | (unsigned(__popcll(ties[item])) << 16);
                }
                if (lane == 0) group_prefix[group * 4 + wave] = counts;
            }
            __syncthreads();
            if (wave == 0) {
                const unsigned own = lane < 16 ? group_prefix[lane] : 0;
                unsigned inclusive = own;
                #pragma unroll
                for (int delta = 1; delta < 16; delta <<= 1) {
                    const unsigned other = __shfl_up(inclusive, delta, 64);
                    if (lane >= delta) inclusive += other;
                }
                if (lane < 16) group_prefix[lane] = inclusive - own;
            }
            __syncthreads();

            #pragma unroll
            for (int group = 0; group < 4; ++group) {
                const unsigned before = group_prefix[group * 4 + wave];
                int strict_count = int(before & 65535u);
                int equal_count = int(before >> 16);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int item = group * 4 + i;
                    strict_count += __popcll(strict[item] & lower);
                    equal_count += __popcll(ties[item] & lower);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int item = group * 4 + i;
                    const bool choose = (strict[item] >> lane) & 1ull;
                    const bool equal = (ties[item] >> lane) & 1ull;
                    if (choose || (equal && equal_count < remain)) {
                        const int pos = strict_count + (TracksTies ? min(equal_count, remain) : 0);
                        output[pos] = column(item);
                    }
                    strict_count += choose;
                    equal_count += equal;
                }
            }
        };
        if (bucket_complete) emit(std::false_type{});
        else emit(std::true_type{});
    } else {
        // Indices-only ordinary mode permits unordered winners. Reserve a
        // wave's eight masks in one LDS atomic as in the general kernel.
        for (int pass = 0; pass < 2; ++pass) {
            #pragma unroll
            for (int base = 0; base < items; base += 8) {
                uint64_t masks[8];
                int total = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int item = base + j;
                    const unsigned key = keys[item];
                    masks[j] = __ballot(column(item) < len && (pass == 0 ? key > cutoff : key == cutoff));
                    total += __popcll(masks[j]);
                }
                int start = 0;
                if (lane == 0 && total) start = atomicAdd(&count, total);
                start = __shfl(start, 0, 64);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const auto selected = masks[j];
                    const int pos = start + __popcll(selected & lower);
                    if (((selected >> lane) & 1ull) && pos < top_k) output[pos] = column(base + j);
                    start += __popcll(selected);
                }
            }
            __syncthreads();
            if (pass == 0 && count >= top_k) break;
        }
    }
}

template<char ArchitectureDigit>
static bool topk_gfx_supported() {
    static thread_local int cached_device = -1;
    static thread_local bool supported = false;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return false;
    if (device != cached_device) {
        hipDeviceProp_t properties{};
        if (hipGetDeviceProperties(&properties, device) != hipSuccess) return false;
        supported = strncmp(properties.gcnArchName, "gfx93", 5) == 0 &&
                    properties.gcnArchName[5] == ArchitectureDigit;
        cached_device = device;
    }
    return supported;
}

static bool topk_4096_vector_input_supported(const float* input) {
    return (reinterpret_cast<uintptr_t>(input) & 15u) == 0 && topk_gfx_supported<'8'>();
}

static bool topk_4096_aligned_supported(const float* input, const int* indices) {
    return (reinterpret_cast<uintptr_t>(indices) & 15u) == 0 && topk_4096_vector_input_supported(input);
}

template<class Implementation, int SORT_SIZE, int CAPACITY, bool ORDER>
static void launch_indexer_topk(hipStream_t stream, const float* input_values, const int* seq_lens, int* out_indices,
                                float* out_values, int n_rows, int n_cols, int top_k, int batch_size, int next_n,
                                bool order_values, bool deterministic) {
    if constexpr ((Implementation::kOrderedUInt) || (Implementation::kGroupedAll) || (Implementation::kGroupedRadix)) {
        if constexpr ((Implementation::kOrderedUInt)) {
            const auto launch_ordered = [&](auto items) {
                constexpr int items_per_thread = decltype(items)::value;
                using Sort = hipcub::BlockRadixSort<unsigned int, 256, items_per_thread, int>;
                hipLaunchKernelGGL((indexer_topk_ordered_uint_kernel<256 * items_per_thread>), dim3(n_rows), 256,
                                   sizeof(typename Sort::TempStorage), stream, input_values, seq_lens, out_indices,
                                   out_values, n_cols, top_k, batch_size, next_n);
            };
            if (n_cols == 1024) launch_ordered(std::integral_constant<int, 4>{});
            else if (n_cols == 2048) launch_ordered(std::integral_constant<int, 8>{});
            else launch_ordered(std::integral_constant<int, 16>{});
        } else if constexpr ((Implementation::kGroupedAll)) {
            hipLaunchKernelGGL((indexer_topk_all_grouped<4>), dim3((n_rows + 3) / 4), 256, 0, stream, out_indices,
                               seq_lens, n_rows, n_cols, top_k, batch_size, next_n);
        } else if constexpr ((Implementation::kGroupedRadix)) {
            if (topk_4096_aligned_supported(input_values, out_indices)) {
                if (deterministic) {
                    hipLaunchKernelGGL((indexer_topk_4096_aligned<true>), dim3(n_rows), 256, 0,
                                       stream, input_values, seq_lens, out_indices, batch_size);
                } else {
                    hipLaunchKernelGGL((indexer_topk_4096_aligned<false>), dim3(n_rows), 256, 0,
                                       stream, input_values, seq_lens, out_indices, batch_size);
                }
            } else {
                hipLaunchKernelGGL((indexer_topk_wide_radix_kernel<16, false, false, 8>), dim3(n_rows), 256, 0, stream,
                                   input_values, seq_lens, nullptr, nullptr, out_indices, out_values, n_cols, top_k,
                                   batch_size, next_n, 2048);
            }
        }
        {
            const auto status = hipGetLastError();
            if (status != hipSuccess)
                throw ftrain::Exception(FTRAIN_STATUS_INTERNAL_ERROR, "top-K launch: %s", hipGetErrorString(status));
        }
        return;
    }
    if constexpr ((Implementation::kWideRadix)) {
        if constexpr (ORDER)
            launch_topk_wide<true, false, CAPACITY>(stream, input_values, seq_lens, nullptr, nullptr, out_indices,
                                                    out_values, n_rows, n_cols, top_k, batch_size, next_n);
        else {
            if constexpr (CAPACITY == 8) {
                if (!deterministic && !order_values && n_rows == 4096 && top_k == 512 && next_n == 1 &&
                    (n_cols == 1024 || n_cols == 2048)) {
                    hipLaunchKernelGGL((indexer_topk_wide_radix_kernel<8, false, false, 8>), dim3(n_rows), 256, 0,
                                       stream, input_values, seq_lens, nullptr, nullptr, out_indices, out_values,
                                       n_cols, top_k, batch_size, next_n, 512);
                    const auto status = hipGetLastError();
                    if (status != hipSuccess)
                        throw ftrain::Exception(FTRAIN_STATUS_INTERNAL_ERROR, "grouped top-K: %s", hipGetErrorString(status));
                    return;
                }
            }
            launch_topk_wide<false, false, CAPACITY>(stream, input_values, seq_lens, nullptr, nullptr, out_indices,
                                                     out_values, n_rows, n_cols, top_k, batch_size, next_n);
        }
        return;
    }
    // ---- Bitonic fast path: padded sort length <= 1024 --------------------
    {
        constexpr int n2 = SORT_SIZE;
        if constexpr (n2 >= 4 && n2 <= 1024) {
            size_t smem = (size_t)n2 * 2 * sizeof(float);
            if constexpr ((Implementation::kRadix1024)) {
                // Radix-select beats the full 1024-element bitonic sort for
                // top_k < 1024: O(8 passes) selection + already-sorted
                // candidates instead of O(log^2 n) compare-exchange rounds.
                const size_t smem = order_values ? (16 * 1024) : (8 * 1024);
                if constexpr (ORDER) {
                    hipLaunchKernelGGL((indexer_topk_radix_kernel<1024, 1, true>), dim3(n_rows), 1024, smem, stream,
                                       input_values, seq_lens, out_indices, out_values, n_rows, n_cols, top_k,
                                       batch_size, next_n);
                } else {
                    hipLaunchKernelGGL((indexer_topk_radix_kernel<1024, 1, false>), dim3(n_rows), 1024, smem, stream,
                                       input_values, seq_lens, out_indices, out_values, n_rows, n_cols, top_k,
                                       batch_size, next_n);
                }
            } else {
                constexpr int threads = SORT_SIZE < 256 ? SORT_SIZE : 256;
                constexpr int items   = SORT_SIZE / threads;
                hipLaunchKernelGGL((indexer_topk_bitonic_kernel<threads, items>), dim3(n_rows), threads, smem, stream,
                                   input_values, seq_lens, out_indices, out_values, n_rows, n_cols, top_k, batch_size,
                                   next_n);
            }
            {
                const hipError_t status = hipGetLastError();
                if (status != hipSuccess) {
                    throw ftrain::Exception(FTRAIN_STATUS_INTERNAL_ERROR, "fp32_indexer_topk HIP call failed: %s",
                                            hipGetErrorString(status));
                }
            }
            return;
        }
    }
}
}  // namespace

}  // namespace ftrain

namespace ftrain {

namespace {

constexpr int kStreamingThreads = 256;
constexpr int kStreamingWaves = 4;
constexpr int kStreamingHistogramCopies = 2 * kStreamingWaves;
constexpr int kStreamingHistogramBytes = kStreamingHistogramCopies * 256 * sizeof(unsigned);
constexpr int kStreamingCachePerWave = 512;
constexpr int kStreamingCacheBytes = kStreamingWaves * kStreamingCachePerWave * sizeof(unsigned);

struct BatchedTopKLengths {
    const int* lengths;

    __device__ int operator()(int row, int cols, int batches, int next_n) const {
        const int batch = row / next_n;
        const int len = batch < batches ? lengths[batch] : 0;
        return len < 0 ? 0 : max(0, min(cols, len - next_n + row % next_n + 1));
    }
};

struct PackedTopKLengths {
    const int* cu_q;
    const int* cu_kv;
    const int* offsets;

    __device__ int operator()(int row, int cols, int sequences, int ratio) const {
        if (row >= cu_q[sequences]) return 0;
        int lo = 0, hi = sequences;
        while (lo + 1 < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (cu_q[mid] <= row) lo = mid;
            else hi = mid;
        }
        const int query_begin = cu_q[lo], query_end = cu_q[lo + 1];
        const int key_begin = cu_kv[lo], key_end = cu_kv[lo + 1];
        if (query_begin < 0 || row < query_begin || row >= query_end || key_begin < 0 || key_end < key_begin)
            return 0;
        const auto position = static_cast<int64_t>(row) - query_begin + (offsets ? offsets[lo] : 0) + 1;
        const auto key_length = static_cast<int64_t>(key_end) - key_begin;
        return static_cast<int>(max(int64_t{0}, min(static_cast<int64_t>(cols), min(position / ratio, key_length))));
    }
};

// The bounded donor keeps one row's keys in registers. The histogram and
// scan data occupy the same 16 KiB as the compacted candidates and radix sort.
constexpr int kOrderedRowCandidates = 2048;
constexpr int kOrderedRowSharedBytes = 2 * kOrderedRowCandidates * sizeof(unsigned);

#if defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ int ordered_row_exclusive_scan(int value, int* wave_sums) {
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    int inclusive = value;
#    pragma unroll
    for (int delta = 1; delta < 64; delta *= 2) {
        const int previous = __shfl_up(inclusive, delta, 64);
        if (lane >= delta) inclusive += previous;
    }
    if (lane == 63) wave_sums[wave] = inclusive;
    __syncthreads();
#    pragma unroll
    for (int previous = 0; previous < kStreamingWaves; ++previous)
        if (previous < wave) inclusive += wave_sums[previous];
    __syncthreads();
    return inclusive - value;
}

#if __clang_major__ >= 22 && __has_include(<rocprim/block/block_radix_rank.hpp>)
__device__ __forceinline__ unsigned ordered_row_bank_offset(unsigned slot) {
    // Permute the eight slots in each thread's block across the LDS banks.
    return slot ^ ((slot >> 4) & 7);
}

__device__ __forceinline__ void ordered_row_sort_packed(const float* input, int* indices, float* values,
                                                        char* storage) {
    constexpr int items = kOrderedRowCandidates / kStreamingThreads;
    constexpr unsigned radix_bits = 4;
    using Rank = rocprim::block_radix_rank<kStreamingThreads, radix_bits,
                                          rocprim::block_radix_rank_algorithm::basic_memoize>;
    static_assert(sizeof(typename Rank::storage_type) <= kOrderedRowSharedBytes);

    const int tid = threadIdx.x;
    const auto* keys = reinterpret_cast<const unsigned*>(storage);
    const auto* ids = reinterpret_cast<const unsigned*>(keys + kOrderedRowCandidates);
    uint64_t pairs[items];
#    pragma unroll
    for (int item = 0; item < items; ++item) {
        const int slot = tid * items + item;
        pairs[item] = (static_cast<uint64_t>(keys[slot]) << 32) | ids[slot];
    }
    __syncthreads();

    auto& rank_storage = *reinterpret_cast<typename Rank::storage_type*>(storage);
    auto* ordered = reinterpret_cast<uint64_t*>(storage);
    for (unsigned shift = 0; shift < 32; shift += radix_bits) {
        unsigned ranks[items];
        Rank().rank_keys_desc(pairs, ranks, rank_storage, [shift](uint64_t pair) {
            return (static_cast<unsigned>(pair >> 32) >> shift) & ((1u << radix_bits) - 1);
        });
        __syncthreads();
#    pragma unroll
        for (int item = 0; item < items; ++item)
            ordered[ordered_row_bank_offset(ranks[item])] = pairs[item];
        __syncthreads();
        const bool last = shift == 32 - radix_bits;
#    pragma unroll
        for (int item = 0; item < items; ++item) {
            const int slot = last ? item * kStreamingThreads + tid : tid * items + item;
            pairs[item] = ordered[ordered_row_bank_offset(slot)];
        }
        __syncthreads();
    }

#    pragma unroll
    for (int item = 0; item < items; ++item) {
        const int slot = item * kStreamingThreads + tid;
        const unsigned index = static_cast<unsigned>(pairs[item]);
        indices[slot] = index;
        values[slot] = itk_value(static_cast<unsigned>(pairs[item] >> 32), input, index);
    }
}
#endif

template<int Items, bool MaskNonfinite, int SortItems
#if __clang_major__ >= 22
         , bool SwizzleHistogram = false
#endif
         >
__device__ __forceinline__ void ordered_row_select(const float* input, int* indices, float* values, int length,
                                                   int k, char* storage) {
    const int tid = threadIdx.x;
    const int lane = tid % 64;
    const int wave = tid / 64;
    auto* histogram = reinterpret_cast<unsigned (*)[256]>(storage);
    auto* selected = reinterpret_cast<unsigned*>(storage + kStreamingHistogramBytes);
    auto* wave_sums = reinterpret_cast<int*>(selected + 4);

    unsigned keys[Items];
#    pragma unroll
    for (int item = 0; item < Items; ++item) {
        const int column = tid * Items + item;
        if constexpr (MaskNonfinite)
            keys[item] = column < length ? streaming_topk_key(input[column]) : 0;
        else
            keys[item] = column < length ? itk_twiddle(input[column]) : 0;
    }

    unsigned prefix = 0;
    unsigned mask = 0;
    unsigned remaining = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
#    pragma unroll
        for (int shard = 0; shard < kStreamingHistogramCopies; ++shard) histogram[shard][tid] = 0;
        __syncthreads();
#    pragma unroll
        for (int item = 0; item < Items; ++item) {
            if ((keys[item] & mask) == prefix) {
                const unsigned bin = (keys[item] >> shift) & 255;
#if __clang_major__ >= 22
                if constexpr (SwizzleHistogram) {
                    // Give adjacent lanes different shards and shift every shard's banks.
                    const unsigned shard = (tid + 2 * wave) & 7;
                    atomicAdd(&histogram[shard][(bin + 4 * shard) & 255], 1u);
                } else
#endif
                    atomicAdd(&histogram[2 * wave + (tid & 1)][bin], 1u);
            }
        }
        __syncthreads();
        unsigned bin = 0;
#    pragma unroll
        for (int shard = 0; shard < kStreamingHistogramCopies; ++shard) {
#if __clang_major__ >= 22
            if constexpr (SwizzleHistogram)
                bin += histogram[shard][(tid + 4 * shard) & 255];
            else
#endif
                bin += histogram[shard][tid];
        }
        unsigned inclusive = bin;
#    pragma unroll
        for (int delta = 1; delta < 64; delta *= 2) {
            const unsigned next = __shfl_down(inclusive, delta, 64);
            if (lane + delta < 64) inclusive += next;
        }
        if (lane == 0) wave_sums[wave] = static_cast<int>(inclusive);
        __syncthreads();
#    pragma unroll
        for (int next = 0; next < kStreamingWaves; ++next)
            if (next > wave) inclusive += wave_sums[next];
        const unsigned above = inclusive - bin;
        if (above < remaining && remaining <= inclusive) {
            selected[0] = prefix | (static_cast<unsigned>(tid) << shift);
            selected[1] = remaining - above;
            selected[2] = remaining == inclusive;
        }
        __syncthreads();
        prefix = selected[0];
        remaining = selected[1];
        const bool whole_bin = selected[2];
        mask |= 255u << shift;
        __syncthreads();
        if (whole_bin) break;
    }

    int strict = 0;
    int ties = 0;
#    pragma unroll
    for (int item = 0; item < Items; ++item) {
        const unsigned partial = keys[item] & mask;
        strict += partial > prefix;
        ties += partial == prefix;
    }
    const int tie_begin = ordered_row_exclusive_scan(ties, wave_sums);
    const int take_ties = max(0, min(ties, static_cast<int>(remaining) - tie_begin));
    int position = ordered_row_exclusive_scan(strict + take_ties, wave_sums);
    auto* candidate_keys = reinterpret_cast<unsigned*>(storage);
    auto* candidate_ids = reinterpret_cast<int*>(candidate_keys + kOrderedRowCandidates);
    int ties_seen = 0;
#    pragma unroll
    for (int item = 0; item < Items; ++item) {
        const unsigned partial = keys[item] & mask;
        const bool tie = partial == prefix;
        if (partial > prefix || (tie && ties_seen < take_ties)) {
            candidate_keys[position] = keys[item];
            candidate_ids[position] = tid * Items + item;
            ++position;
        }
        ties_seen += tie;
    }
    __syncthreads();
#if __clang_major__ >= 22 && __has_include(<rocprim/block/block_radix_rank.hpp>)
    if constexpr (SwizzleHistogram) {
        static_assert(!MaskNonfinite && SortItems == 8);
        ordered_row_sort_packed(input, indices, values, storage);
    } else
#endif
    if constexpr (SortItems == 0) {
        for (int slot = tid; slot < k; slot += kStreamingThreads) {
            if constexpr (MaskNonfinite) {
                const auto bits = ordered_topk_score_bits(candidate_keys[slot]);
                indices[slot] = (bits & 0x7f800000u) != 0x7f800000u ? candidate_ids[slot] : -1;
            } else {
                indices[slot] = candidate_ids[slot];
            }
        }
    } else {
        using Sort = hipcub::BlockRadixSort<unsigned, kStreamingThreads, SortItems, int>;
        static_assert(sizeof(typename Sort::TempStorage) <= kOrderedRowSharedBytes);
        unsigned sorted_keys[SortItems];
        int sorted_ids[SortItems];
#    pragma unroll
        for (int item = 0; item < SortItems; ++item) {
            const int slot = tid * SortItems + item;
            sorted_keys[item] = slot < k ? candidate_keys[slot] : 0;
            sorted_ids[item] = slot < k ? candidate_ids[slot] : -1;
        }
        __syncthreads();
        Sort(*reinterpret_cast<typename Sort::TempStorage*>(storage)).SortDescendingBlockedToStriped(
            sorted_keys, sorted_ids);
#    pragma unroll
        for (int item = 0; item < SortItems; ++item) {
            const int slot = item * kStreamingThreads + tid;
            if (slot < k) {
                if constexpr (MaskNonfinite) {
                    const auto bits = ordered_topk_score_bits(sorted_keys[item]);
                    const bool valid = (bits & 0x7f800000u) != 0x7f800000u;
                    indices[slot] = valid ? sorted_ids[item] : -1;
                    values[slot] = valid ? __uint_as_float(bits) : -INFINITY;
                } else {
                    indices[slot] = sorted_ids[item];
                    values[slot] = itk_value(sorted_keys[item], input, sorted_ids[item]);
                }
            }
        }
    }
}
#endif

template<int Items, bool MaskNonfinite, int SortItems, typename Lengths, bool WarpStriped = false,
         bool BlockedIndices = false
#if __clang_major__ >= 22
         , bool SwizzleHistogram = false
#endif
         >
__global__ __launch_bounds__(kStreamingThreads) void indexer_topk_ordered_rows(
    const float* input, Lengths lengths, int* indices, float* values, int cols, int k, int batches, int next_n) {
#if HIP_DSA_SUPPORTED_DEVICE
#if __clang_major__ >= 22 && defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx936__)
    if constexpr (SwizzleHistogram) return;
#endif
    const int row = blockIdx.x;
    const int length = lengths(row, cols, batches, next_n);
    if (length == 0) {
        for (int slot = threadIdx.x; slot < k; slot += kStreamingThreads) {
            indices[static_cast<size_t>(row) * k + slot] = -1;
            if (values) values[static_cast<size_t>(row) * k + slot] = -INFINITY;
        }
        return;
    }
    extern __shared__ __align__(16) char storage[];
    const int selected = min(k, length);
    if (length <= 256)
        topk_ordered_uint_row<1, MaskNonfinite, false, BlockedIndices>(input, indices, values, row, cols, length, k, selected, storage);
    else if (length <= 512)
        topk_ordered_uint_row<2, MaskNonfinite, WarpStriped, BlockedIndices>(input, indices, values, row, cols, length, k, selected, storage);
    else if (length <= 1024)
        topk_ordered_uint_row<4, MaskNonfinite, WarpStriped, BlockedIndices>(input, indices, values, row, cols, length, k, selected, storage);
    else if constexpr (Items > 4) {
        if (length <= 2048)
            topk_ordered_uint_row<8, MaskNonfinite, WarpStriped, BlockedIndices>(input, indices, values, row, cols, length, k, selected, storage);
        else if constexpr (Items > 8)
            ordered_row_select<Items, MaskNonfinite, SortItems
#if __clang_major__ >= 22
                , SwizzleHistogram
#endif
                >(input + static_cast<size_t>(row) * cols,
                indices + static_cast<size_t>(row) * k, values ? values + static_cast<size_t>(row) * k : nullptr,
                length, k, storage);
    }
#endif
}

#if defined(__gfx938__) && __clang_major__ >= 22 && __has_include(<rocprim/block/config.hpp>)
template<int Items, int Threads = kStreamingThreads>
__device__ __forceinline__ bool topk_ordered_prefix_row(
    const float* input, int* indices, float* values, int row, int cols, int length, int top_k, char* storage) {
    using Sort = rocprim::block_radix_sort<unsigned, Threads, Items, int>;
    constexpr int capacity = Threads * Items;
    constexpr int max_run = 24;
    static_assert(sizeof(typename Sort::storage_type) >= sizeof(unsigned) * capacity);

    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int warp_start = (tid - lane) * Items + lane;
    const auto* const row_input = input + static_cast<size_t>(row) * cols;
    unsigned keys[Items];
    int columns[Items];
#pragma unroll
    for (int item = 0; item < Items; ++item) {
        const int column = warp_start + item * 64;
        const bool live = column < length;
        keys[item] = live ? streaming_topk_key(row_input[column]) : 0u;
        columns[item] = live ? column : -1;
    }

    // Order by the upper half, preserving ascending source columns within
    // each run. The remaining rank repair uses the full integer key.
    Sort().sort_desc_warp_striped_to_striped(
        keys, columns, *reinterpret_cast<typename Sort::storage_type*>(storage), 16, 32);
    auto* const key_exchange = reinterpret_cast<unsigned*>(storage);
    __syncthreads();
#pragma unroll
    for (int item = 0; item < Items; ++item) {
        key_exchange[tid + item * Threads] = keys[item];
    }
    __syncthreads();

    const int selected = min(top_k, length);
    bool long_run = false;
#pragma unroll
    for (int item = 0; item < Items; ++item) {
        const int position = tid + item * Threads;
        if (position < selected && position + max_run < length) {
            long_run |= (keys[item] >> 16) == (key_exchange[position + max_run] >> 16);
        }
    }
    // Protect the baseline's LDS view from peers still checking the cap.
    if (__syncthreads_or(long_run)) return false;

    auto* const row_indices = indices + static_cast<size_t>(row) * top_k;
    auto* const row_values = values + static_cast<size_t>(row) * top_k;
#pragma unroll
    for (int item = 0; item < Items; ++item) {
        const int position = tid + item * Threads;
        if (position >= length || position >= selected + max_run - 1) continue;
        const unsigned key = keys[item];
        const unsigned prefix = key >> 16;
        if (position >= selected && prefix != (key_exchange[selected - 1] >> 16)) continue;
        int destination = position;
        // Equal keys do not cross. Earlier positions have smaller source columns.
        for (int p = position - 1; p >= 0; --p) {
            const unsigned neighbor = key_exchange[p];
            if ((neighbor >> 16) != prefix) break;
            destination -= neighbor < key;
        }
        for (int p = position + 1; p < length; ++p) {
            const unsigned neighbor = key_exchange[p];
            if ((neighbor >> 16) != prefix) break;
            destination += neighbor > key;
        }
        if (destination < selected) {
            const unsigned bits = ordered_topk_score_bits(key);
            const bool finite = (bits & 0x7f800000u) != 0x7f800000u;
            row_indices[destination] = finite ? columns[item] : -1;
            row_values[destination] = finite ? __uint_as_float(bits) : -INFINITY;
        }
    }
    for (int slot = tid + selected; slot < top_k; slot += Threads) {
        row_indices[slot] = -1;
        row_values[slot] = -INFINITY;
    }
    return true;
}
#endif

#if __clang_major__ >= 22 && __has_include(<rocprim/block/config.hpp>)
template<int Items>
__global__ __launch_bounds__(kStreamingThreads) void indexer_topk_ordered_prefix_rows(
    const float* input, PackedTopKLengths lengths, int* indices, float* values, int cols, int k,
    int batches, int ratio) {
#if defined(__gfx938__)
    const int row = blockIdx.x;
    const int length = lengths(row, cols, batches, ratio);
    extern __shared__ __align__(16) char storage[];
    const int selected = min(k, length);
    if (!length) {
        const size_t offset = static_cast<size_t>(row) * k;
        for (int slot = threadIdx.x; slot < k; slot += kStreamingThreads) {
            indices[offset + slot] = -1;
            values[offset + slot] = -INFINITY;
        }
    } else if (length <= 256) {
        topk_ordered_uint_row<1, true>(input, indices, values, row, cols, length, k, selected, storage);
    } else if (length <= 512) {
        if (!topk_ordered_prefix_row<2>(input, indices, values, row, cols, length, k, storage)) {
            topk_ordered_uint_row<2, true, true>(input, indices, values, row, cols, length, k, selected, storage);
        }
    } else if (length <= 1024 || Items == 4) {
        if (!topk_ordered_prefix_row<4>(input, indices, values, row, cols, length, k, storage)) {
            topk_ordered_uint_row<4, true, true>(input, indices, values, row, cols, length, k, selected, storage);
        }
    } else if constexpr (Items == 8) {
        if (!topk_ordered_prefix_row<8>(input, indices, values, row, cols, length, k, storage)) {
            topk_ordered_uint_row<8, true, true>(input, indices, values, row, cols, length, k, selected, storage);
        }
    }
#endif
}

template<int Threads>
__global__ __launch_bounds__(Threads) void indexer_topk_thd_narrow(
    const float* input, PackedTopKLengths lengths, int* indices, float* values, int cols, int ratio) {
#if defined(__gfx938__)
    // Interleave the two halves and present the longer prefixes first.
    const int row = (blockIdx.x & 1) * 2048 + 2047 - (blockIdx.x >> 1);
    const int length = lengths(row, cols, 2, ratio);
    constexpr int top_k = 512;
    extern __shared__ __align__(16) char storage[];
    const int selected = min(top_k, length);
    if (!length) {
        const size_t offset = static_cast<size_t>(row) * top_k;
        for (int slot = threadIdx.x; slot < top_k; slot += Threads) {
            indices[offset + slot] = -1;
            values[offset + slot] = -INFINITY;
        }
        return;
    }

    // Keep the same stable prefix repair with fewer waves for these shorter rows.
    const auto run = [&](auto items) {
        constexpr int count = decltype(items)::value;
        if (!topk_ordered_prefix_row<count, Threads>(input, indices, values, row, cols, length, top_k, storage))
            topk_ordered_uint_row<count, true, true, false, Threads>(
                input, indices, values, row, cols, length, top_k, selected, storage);
    };
    if (length <= Threads) run(std::integral_constant<int, 1>{});
    else if (length <= Threads * 2) run(std::integral_constant<int, 2>{});
    else if (length <= Threads * 4) run(std::integral_constant<int, 4>{});
    else if (length <= Threads * 8) run(std::integral_constant<int, 8>{});
    else if constexpr (Threads == 64) run(std::integral_constant<int, 16>{});
#endif
}

#endif

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || (defined(__gfx938__) && __clang_major__ >= 22))
__device__ __forceinline__ uint64_t topk_thd_exchange(uint64_t value, int lanes) {
    int low = static_cast<uint32_t>(value);
    int high = static_cast<uint32_t>(value >> 32);
    switch (lanes) {
        case 1:
            low = __builtin_amdgcn_ds_swizzle(low, 0x041f);
            high = __builtin_amdgcn_ds_swizzle(high, 0x041f);
            break;
        case 2:
            low = __builtin_amdgcn_ds_swizzle(low, 0x081f);
            high = __builtin_amdgcn_ds_swizzle(high, 0x081f);
            break;
        case 4:
            low = __builtin_amdgcn_ds_swizzle(low, 0x101f);
            high = __builtin_amdgcn_ds_swizzle(high, 0x101f);
            break;
        case 8:
            low = __builtin_amdgcn_ds_swizzle(low, 0x201f);
            high = __builtin_amdgcn_ds_swizzle(high, 0x201f);
            break;
        case 16:
            low = __builtin_amdgcn_ds_swizzle(low, 0x401f);
            high = __builtin_amdgcn_ds_swizzle(high, 0x401f);
            break;
        default:
            low = __shfl_xor(low, 32);
            high = __shfl_xor(high, 32);
            break;
    }
    return (static_cast<uint64_t>(static_cast<uint32_t>(high)) << 32) | static_cast<uint32_t>(low);
}

template<int Items, bool Vectorized>
__device__ __forceinline__ void topk_thd_wave_sort_row(const float* input, int* indices, float* values,
                                                       int length, int lane) {
    using InputVector = float __attribute__((ext_vector_type(Items)));
    const int first_column = lane * Items;
    InputVector scores{};
    if constexpr (Vectorized) {
        if (first_column < length)
            scores = reinterpret_cast<const InputVector*>(input)[lane];
    }
    uint64_t entries[Items];
#pragma unroll
    for (int item = 0; item < Items; ++item) {
        const int column = first_column + item;
        entries[item] = 0;
        if (column < length) {
            float score;
            if constexpr (Vectorized)
                score = scores[item];
            else
                score = input[column];
            entries[item] = (static_cast<uint64_t>(streaming_topk_key(score)) << 32) | unsigned(512 - column);
        }
    }
    // Descending key and inverted column reproduce the stable radix order.
#pragma unroll
    for (int span = 2; span <= 64 * Items; span *= 2) {
#pragma unroll
        for (int distance = span / 2; distance > 0; distance /= 2) {
            uint64_t exchanged[Items];
#pragma unroll
            for (int item = 0; item < Items; ++item) {
                const uint64_t other = distance < Items ? entries[item ^ distance]
                                                        : topk_thd_exchange(entries[item], distance / Items);
                const int position = lane * Items + item;
                const bool keep_larger = ((position & span) == 0) == ((position & distance) == 0);
                exchanged[item] = ((entries[item] > other) == keep_larger) ? entries[item] : other;
            }
#pragma unroll
            for (int item = 0; item < Items; ++item) entries[item] = exchanged[item];
        }
    }
    using IndexVector = int __attribute__((ext_vector_type(Items)));
    using ValueVector = float __attribute__((ext_vector_type(Items)));
    IndexVector packed_indices;
    ValueVector packed_values;
#pragma unroll
    for (int item = 0; item < Items; ++item) {
        const int slot = lane * Items + item;
        const unsigned bits = ordered_topk_score_bits(static_cast<unsigned>(entries[item] >> 32));
        const int column = 512 - static_cast<unsigned>(entries[item] & 0xffffffffu);
        const bool valid = slot < length && (bits & 0x7f800000u) != 0x7f800000u;
        const int index = valid ? column : -1;
        const float value = valid ? __uint_as_float(bits) : -INFINITY;
        if constexpr (Vectorized) {
            packed_indices[item] = index;
            packed_values[item] = value;
        } else {
            indices[slot] = index;
            values[slot] = value;
        }
    }
    if constexpr (Vectorized) {
        reinterpret_cast<IndexVector*>(indices)[lane] = packed_indices;
        reinterpret_cast<ValueVector*>(values)[lane] = packed_values;
        if constexpr (Items < 8) {
            const int4 empty_indices = make_int4(-1, -1, -1, -1);
            const float4 empty_values = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            for (int slot = 16 * Items + lane; slot < 128; slot += 64) {
                reinterpret_cast<int4*>(indices)[slot] = empty_indices;
                reinterpret_cast<float4*>(values)[slot] = empty_values;
            }
        }
    } else {
        for (int slot = 64 * Items + lane; slot < 512; slot += 64) {
            indices[slot] = -1;
            values[slot] = -INFINITY;
        }
    }
}
#endif

template<bool Vectorized>
__global__ __launch_bounds__(kStreamingThreads) void indexer_topk_thd_wave_sort(
    const float* input, PackedTopKLengths lengths, int* indices, float* values, int rows) {
#if HIP_DSA_SUPPORTED_DEVICE && (defined(__gfx936__) || (defined(__gfx938__) && __clang_major__ >= 22))
    const int lane = threadIdx.x % 64;
    #if defined(__gfx938__) && __clang_major__ >= 22
    const int group = (blockIdx.x & 1) * 512 + 511 - (blockIdx.x >> 1);
#else
    const int group = blockIdx.x;
#endif
    const int row = group * kStreamingWaves + threadIdx.x / 64;
    if (row >= rows) return;
    const int length = lengths(row, 512, 2, 4);
    const size_t offset = static_cast<size_t>(row) * 512;
    if (length <= 64)
        topk_thd_wave_sort_row<1, Vectorized>(input + offset, indices + offset, values + offset, length, lane);
    else if (length <= 128)
        topk_thd_wave_sort_row<2, Vectorized>(input + offset, indices + offset, values + offset, length, lane);
    else if (length <= 256)
        topk_thd_wave_sort_row<4, Vectorized>(input + offset, indices + offset, values + offset, length, lane);
    else
        topk_thd_wave_sort_row<8, Vectorized>(input + offset, indices + offset, values + offset, length, lane);
#endif
}

template<bool MaskNonfinite, typename Lengths>
__global__ __launch_bounds__(kStreamingThreads) void indexer_topk_ordered_select_all(
    const float* input, Lengths lengths, int* indices, int rows, int cols, int k, int batches, int next_n) {
#if HIP_DSA_SUPPORTED_DEVICE
    const int lane = threadIdx.x % 64;
    const int row = blockIdx.x * kStreamingWaves + threadIdx.x / 64;
    if (row >= rows) return;
    const int length = lengths(row, cols, batches, next_n);
    const float* scores = input + static_cast<size_t>(row) * cols;
    int* result = indices + static_cast<size_t>(row) * k;
    for (int slot = lane; slot < k; slot += 64)
        result[slot] = slot < length && (!MaskNonfinite || isfinite(scores[slot])) ? slot : -1;
#endif
}

// One CTA selects a row without retaining all columns in registers. Shared
// storage is reused for the candidate sort after the radix threshold is known.
template<int SortItems, bool CacheCandidates, int Stripes, typename Lengths>
__global__ __launch_bounds__(kStreamingThreads) void indexer_topk_streaming_kernel(
    const float* input, Lengths lengths, int* indices, float* values,
    int cols, int k, int batches, int next_n, bool reject_nonfinite,
    int stripe_width, int* stripe_candidates
) {
#if HIP_DSA_SUPPORTED_DEVICE
    const int tid = threadIdx.x;
    const int lane = tid % 64;
    const int wave = tid / 64;
    const int row = blockIdx.x;
    const int full_length = lengths(row, cols, batches, next_n);
    const bool split = Stripes > 1 && full_length > stripe_width;
    const int stripe = Stripes == 1 ? 0 : blockIdx.y;
    if (Stripes > 1 && !split && stripe != 0) return;
    const int offset = split ? stripe * stripe_width : 0;
    const int len = split ? max(0, min(full_length - offset, stripe_width)) : full_length;
    const int selected = min(k, len);
    const float* row_input = input + static_cast<size_t>(row) * cols + offset;
    int* row_indices = split ? stripe_candidates + (static_cast<size_t>(row) * Stripes + stripe) * k
                             : indices + static_cast<size_t>(row) * k;
    const bool with_values = SortItems > 0 && !split;
    float* row_values = with_values ? values + static_cast<size_t>(row) * k : nullptr;
    reject_nonfinite = reject_nonfinite && !split;

    for (int i = selected + tid; i < k; i += kStreamingThreads) {
        row_indices[i] = -1;
        if (with_values) {
            row_values[i] = -INFINITY;
        }
    }
    if (selected == 0) {
        return;
    }
    if (!with_values) {
        if (selected == len) {
            for (int i = tid; i < len; i += kStreamingThreads) {
                row_indices[i] = !reject_nonfinite || isfinite(row_input[i]) ? i : -1;
            }
            return;
        }
    }

    if (selected < len && len > 16384) {
        const float first_value = row_input[0];
        const unsigned first_key = streaming_topk_key(first_value);
        const int sample_col = (len / kStreamingThreads) * tid;
        if (__syncthreads_and(streaming_topk_key(row_input[sample_col]) == first_key)) {
            // Check every column before taking the shortcut so sampled ties
            // never change the selected set. Offsets still delimit valid K.
            bool equal = true;
            for (int64_t tile = wave * 64; tile < len; tile += kStreamingThreads) {
                const int64_t col = tile + lane;
                if (__any(col < len && streaming_topk_key(row_input[col]) != first_key)) {
                    equal = false;
                    break;
                }
            }
            if (__syncthreads_and(equal)) {
                const bool valid = !reject_nonfinite || isfinite(first_value);
                for (int i = tid; i < selected; i += kStreamingThreads) {
                    row_indices[i] = valid ? i : -1;
                    if (with_values) {
                        row_values[i] = valid ? first_value : -INFINITY;
                    }
                }
                return;
            }
        }
    }

    extern __shared__ __align__(16) char storage[];
    auto* hist = reinterpret_cast<unsigned (*)[256]>(storage);
    __shared__ unsigned wave_sums[kStreamingWaves];
    __shared__ unsigned cutoff;
    __shared__ unsigned ties_needed;
    __shared__ bool complete;
    __shared__ unsigned strict_counts[kStreamingWaves];
    __shared__ unsigned tie_counts[kStreamingWaves];

    // Keep the column stripes identical in the histogram and output sweep.
    // Each wave then knows its strict winners and ties without rereading logits.
    const int64_t tiles = (static_cast<int64_t>(len) + 63) / 64;
    const int64_t span = ((tiles + kStreamingWaves - 1) / kStreamingWaves) * 64;
    const int64_t begin = span * wave;
    const int64_t end = min(begin + span, static_cast<int64_t>(len));
    if (lane == 0) {
        strict_counts[wave] = 0;
        tie_counts[wave] = end > begin ? end - begin : 0;
    }

    unsigned prefix = 0;
    unsigned mask = 0;
    unsigned remaining = selected;
    auto* candidates = reinterpret_cast<unsigned*>(storage + kStreamingHistogramBytes) + wave * kStreamingCachePerWave;
    int cached = -1;
    const uint64_t lower_lanes = (uint64_t{1} << lane) - 1;
    if (selected < len) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int copy = 0; copy < kStreamingHistogramCopies; ++copy) {
                hist[copy][tid] = 0;
            }
            __syncthreads();
            auto& local_hist = hist[2 * wave + (lane & 1)];
            if constexpr (CacheCandidates) {
                if (cached >= 0) {
                    for (int j = lane; j < cached; j += 64) {
                        const unsigned key = candidates[j];
                        if ((key & mask) == prefix)
                            atomicAdd(&local_hist[(key >> shift) & 255u], 1u);
                    }
                } else if (tie_counts[wave] != 0) {
                    // Once the cutoff falls into a small bucket, keep those keys
                    // in LDS while processing the remaining radix digits.
                    const bool retain = shift < 24 && shift > 0 && tie_counts[wave] <= kStreamingCachePerWave;
                    int count = 0;
                    for (int64_t col = begin; col < end; col += 64) {
                        const int64_t index = col + lane;
                        const unsigned key = index < end ? streaming_topk_key(row_input[index]) : 0;
                        const bool match = index < end && (key & mask) == prefix;
                        if (match)
                            atomicAdd(&local_hist[(key >> shift) & 255u], 1u);
                        if (retain) {
                            const uint64_t peers = __ballot(match);
                            if (match)
                                candidates[count + __popcll(peers & lower_lanes)] = key;
                            count += __popcll(peers);
                        }
                    }
                    if (retain) cached = count;
                }
            } else {
                for (int64_t col = begin + lane; col < end; col += 64) {
                    const unsigned key = streaming_topk_key(row_input[col]);
                    if ((key & mask) == prefix) {
                        atomicAdd(&local_hist[(key >> shift) & 255u], 1u);
                    }
                }
            }
            __syncthreads();
            unsigned own = 0;
            for (int copy = 0; copy < kStreamingHistogramCopies; ++copy) {
                own += hist[copy][tid];
            }
            unsigned inclusive = own;
            for (int delta = 1; delta < 64; delta *= 2) {
                const unsigned other = __shfl_down(inclusive, delta, 64);
                if (lane + delta < 64) {
                    inclusive += other;
                }
            }
            if (lane == 0) {
                wave_sums[wave] = inclusive;
            }
            __syncthreads();
            for (int other = wave + 1; other < kStreamingWaves; ++other) {
                inclusive += wave_sums[other];
            }
            const unsigned above = inclusive - own;
            if (above < remaining && inclusive >= remaining) {
                cutoff = prefix | (static_cast<unsigned>(tid) << shift);
                ties_needed = remaining - above;
                complete = inclusive == remaining;
            }
            __syncthreads();
            prefix = cutoff;
            remaining = ties_needed;
            mask |= 255u << shift;
            const unsigned bucket = (prefix >> shift) & 255u;
            if (tid >= bucket) {
                for (int w = 0; w < kStreamingWaves; ++w) {
                    const unsigned count = hist[2 * w][tid] + hist[2 * w + 1][tid];
                    if (tid == bucket) {
                        tie_counts[w] = count;
                    } else if (count != 0) {
                        atomicAdd(&strict_counts[w], count);
                    }
                }
            }
            __syncthreads();
            if (complete) {
                break;
            }
        }
    }

    __syncthreads();
    int position = 0;
    int tie_limit = remaining;
    for (int other = 0; other < wave; ++other) {
        const int take = min(tie_limit, static_cast<int>(tie_counts[other]));
        position += strict_counts[other] + take;
        tie_limit -= take;
    }

    const int output_end = position + strict_counts[wave] +
        min(tie_limit, static_cast<int>(tie_counts[wave]));
    auto* candidate_keys = reinterpret_cast<unsigned*>(storage);
    auto* candidate_ids = reinterpret_cast<int*>(candidate_keys + kStreamingThreads * SortItems);
    const uint64_t before = (uint64_t{1} << lane) - 1;
    for (int64_t tile = begin; tile < end && position < output_end; tile += 64) {
        const int64_t col = tile + lane;
        const bool in_row = col < end;
        const float value = in_row ? row_input[col] : -INFINITY;
        const unsigned key = streaming_topk_key(value);
        const unsigned digit = key & mask;
        const bool equal = in_row && digit == prefix;
        const uint64_t ties = __ballot(equal);
        const bool take = in_row && (digit > prefix || (equal && __popcll(ties & before) < tie_limit));
        const uint64_t taken = __ballot(take);
        if (take) {
            const int dst = position + __popcll(taken & before);
            if (with_values) {
                candidate_keys[dst] = key;
                candidate_ids[dst] = static_cast<int>(col);
            } else {
                row_indices[dst] = !reject_nonfinite || isfinite(value) ? static_cast<int>(col) : -1;
            }
        }
        position += __popcll(taken);
        tie_limit -= min(tie_limit, __popcll(ties));
    }

    if constexpr (SortItems > 0) if (with_values) {
        using Sort = hipcub::BlockRadixSort<unsigned, kStreamingThreads, SortItems, int>;
        __syncthreads();
        unsigned sorted_keys[SortItems];
        int sorted_ids[SortItems];
        for (int item = 0; item < SortItems; ++item) {
            const int idx = tid * SortItems + item;
            sorted_keys[item] = idx < selected ? candidate_keys[idx] : 0;
            sorted_ids[item] = idx < selected ? candidate_ids[idx] : -1;
        }
        __syncthreads();
        // Candidate positions already follow increasing column order.
        // The stable block radix sort preserves that order for equal keys.
        Sort(*reinterpret_cast<typename Sort::TempStorage*>(storage)).SortDescendingBlockedToStriped(
            sorted_keys, sorted_ids);
        for (int item = 0; item < SortItems; ++item) {
            const int idx = item * kStreamingThreads + tid;
            if (idx < selected) {
                const unsigned key = sorted_keys[item];
                const unsigned bits = key ^ ((key & 0x80000000u) ? 0x80000000u : UINT32_MAX);
                const float value = __uint_as_float(bits);
                const bool valid = !reject_nonfinite || isfinite(value);
                row_indices[idx] = valid ? sorted_ids[item] : -1;
                row_values[idx] = valid ? value : -INFINITY;
            }
        }
    }
#endif
}


template<bool ReturnValues, int Stripes, typename Lengths>
__global__ __launch_bounds__(256) void indexer_topk_merge_stripes(
    const float* input, Lengths lengths,
    const int* candidates, int* indices, float* values,
    int cols, int stripe_cols, int batches, int next_n, bool reject_nonfinite) {
#if HIP_DSA_SUPPORTED_DEVICE
    constexpr int Threads = 256, K = 512, Items = Stripes * K / Threads;
    using ScoreSort = hipcub::BlockRadixSort<uint64_t, Threads, Items, int>;
    using IndexSort = hipcub::BlockRadixSort<unsigned, Threads, K / Threads>;
    __shared__ union {
        typename ScoreSort::TempStorage scores;
        typename IndexSort::TempStorage indices;
    } storage;
    const int tid = threadIdx.x, row = blockIdx.x;
    if (lengths(row, cols, batches, next_n) <= stripe_cols) return;
    const auto* from = input + size_t(row) * cols;
    const auto* local = candidates + size_t(row) * Stripes * K;
    uint64_t keys[Items];
    int ids[Items];
    #pragma unroll
    for (int item = 0; item < Items; ++item) {
        const int i = tid * Items + item;
        const int id = local[i];
        if (id >= 0) {
            ids[item] = (i / K) * stripe_cols + id;
            keys[item] = (uint64_t(streaming_topk_key(from[ids[item]])) << 1) | 1u;
        } else {
            ids[item] = -1;
            keys[item] = 0;
        }
    }
    ScoreSort(storage.scores).SortDescendingBlockedToStriped(keys, ids, 0, 33);
    auto* output = indices + size_t(row) * K;
    if constexpr (ReturnValues) {
        auto* scores = values + size_t(row) * K;
        #pragma unroll
        for (int item = 0; item < K / Threads; ++item) {
            const int j = item * Threads + tid, id = ids[item];
            const float value = id >= 0 ? from[id] : -INFINITY;
            const bool keep = id >= 0 && (!reject_nonfinite || isfinite(value));
            output[j] = keep ? id : -1;
            scores[j] = keep ? value : -INFINITY;
        }
    } else {
        unsigned positions[K / Threads];
        #pragma unroll
        for (int item = 0; item < K / Threads; ++item)
            positions[item] = ids[item] >= 0 ? unsigned(ids[item]) : UINT32_MAX;
        __syncthreads();
        // The streaming indices-only contract emits the selected columns
        // in their original order, including placeholders for nonfinite values.
        IndexSort(storage.indices).SortBlockedToStriped(positions);
        #pragma unroll
        for (int item = 0; item < K / Threads; ++item) {
            const unsigned id = positions[item];
            const bool keep = id != UINT32_MAX && (!reject_nonfinite || isfinite(from[id]));
            output[item * Threads + tid] = keep ? int(id) : -1;
        }
    }
#endif
}

template<int SortItems, bool Cache, int Stripes = 1, typename Lengths>
void launchStreamingTopK(FTrainStream stream, const float* input, Lengths lengths, int* indices, float* values,
                         int rows, int cols, int k, int batches, int next_n, bool reject_nonfinite, int* candidates = nullptr) {
    size_t shared = kStreamingHistogramBytes + (Cache ? kStreamingCacheBytes : 0);
    if constexpr (SortItems > 0) {
        using Sort = hipcub::BlockRadixSort<unsigned, kStreamingThreads, SortItems, int>;
        shared = max(shared, max(sizeof(typename Sort::TempStorage), kStreamingThreads * SortItems * sizeof(uint64_t)));
    }
    const int stripe_width = Stripes > 1 ? int(((int64_t(cols) + Stripes - 1) / Stripes + 63) & ~int64_t{63}) : 0;
    hipLaunchKernelGGL((indexer_topk_streaming_kernel<SortItems, Cache, Stripes, Lengths>), dim3(rows, Stripes),
                       kStreamingThreads, shared, stream, input, lengths, indices, values,
                       cols, k, batches, next_n, reject_nonfinite, stripe_width, candidates);
    const auto select_status = hipGetLastError();
    if (select_status != hipSuccess)
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "streaming IndexerTopK selection: %s",
                        hipGetErrorString(select_status));
    if constexpr (Stripes > 1) {
        hipLaunchKernelGGL((indexer_topk_merge_stripes<(SortItems > 0), Stripes, Lengths>), dim3(rows), 256, 0, stream,
                           input, lengths, candidates, indices, values, cols, stripe_width, batches, next_n,
                           reject_nonfinite);
        const auto merge_status = hipGetLastError();
        if (merge_status != hipSuccess)
            throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "streaming IndexerTopK merge: %s",
                            hipGetErrorString(merge_status));
    }
}

template<bool MaskNonfinite, typename Lengths>
void launchOrderedTopKRows(FTrainStream stream, const float* input, Lengths lengths, int* indices, float* values,
                           int rows, int cols, int k, int batches, int next_n) {
    using Sort2048 = hipcub::BlockRadixSort<unsigned, kStreamingThreads, 8, int>;
    const auto launch = [&](auto items, auto sorter) {
        constexpr int count = decltype(items)::value;
        constexpr int sort_items = decltype(sorter)::value;
        using ShortSort = hipcub::BlockRadixSort<unsigned, kStreamingThreads, 4, int>;
        constexpr auto shared = count <= 4 ? sizeof(typename ShortSort::TempStorage) :
            count == 8 ? sizeof(typename Sort2048::TempStorage) : kOrderedRowSharedBytes;
        hipLaunchKernelGGL((indexer_topk_ordered_rows<count, MaskNonfinite, sort_items, Lengths>), dim3(rows),
                           kStreamingThreads, shared, stream, input, lengths, indices, values, cols, k, batches, next_n);
    };
    if (values == nullptr && k >= cols) {
        hipLaunchKernelGGL((indexer_topk_ordered_select_all<MaskNonfinite, Lengths>), dim3((rows - 1) / kStreamingWaves + 1),
                           kStreamingThreads, 0, stream, input, lengths, indices, rows, cols, k, batches, next_n);
    } else if (cols <= 1024) {
        launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{});
    } else if (cols <= 2048) {
        launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{});
    } else {
        const auto select = [&](auto sorter) {
            if (cols <= 4096) launch(std::integral_constant<int, 16>{}, sorter);
            else if (cols <= 8192) launch(std::integral_constant<int, 32>{}, sorter);
            else launch(std::integral_constant<int, 64>{}, sorter);
        };
        if (values == nullptr) select(std::integral_constant<int, 0>{});
        else if (k <= 512) select(std::integral_constant<int, 2>{});
        else select(std::integral_constant<int, 8>{});
    }
    const auto status = hipGetLastError();
    if (status != hipSuccess)
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "ordered IndexerTopK rows: %s", hipGetErrorString(status));
}

}  // namespace

void launchOrderedIndexerTopKBshd(FTrainStream stream, const float* input, const int* seq_lens, int* indices,
                                  float* values, int rows, int cols, int k, int batches, int next_n) {
    if (values == nullptr && cols == 4096 && k == 2048 && next_n == 1 && topk_4096_vector_input_supported(input)) {
        if ((reinterpret_cast<uintptr_t>(indices) & 15u) == 0) {
            hipLaunchKernelGGL((indexer_topk_4096_aligned<true>), dim3(rows), 256, 0,
                               stream, input, seq_lens, indices, batches);
        } else {
            hipLaunchKernelGGL((indexer_topk_4096_aligned<true, false>), dim3(rows), 256, 0,
                               stream, input, seq_lens, indices, batches);
        }
        const auto status = hipGetLastError();
        if (status != hipSuccess)
            throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "ordered IndexerTopK 4096: %s", hipGetErrorString(status));
        return;
    }
    if (!values && rows == 4096 && cols == 2048 && k == 512 && next_n == 1 &&
        (reinterpret_cast<uintptr_t>(indices) & 31u) == 0 && topk_gfx_supported<'6'>()) {
        using Sort = hipcub::BlockRadixSort<unsigned, kStreamingThreads, 8, int>;
        hipLaunchKernelGGL((indexer_topk_ordered_rows<8, false, 8, BatchedTopKLengths, false, true>),
                           dim3(rows), kStreamingThreads, sizeof(typename Sort::TempStorage), stream,
                           input, BatchedTopKLengths{seq_lens}, indices, values, cols, k, batches, next_n);
        const auto status = hipGetLastError();
        if (status != hipSuccess)
            throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "ordered IndexerTopK blocked: %s", hipGetErrorString(status));
        return;
    }
#if __clang_major__ >= 22 && __has_include(<rocprim/block/block_radix_rank.hpp>)
    if (values && rows == 4096 && cols == 4096 && k == 2048 && next_n == 1 &&
        topk_gfx_supported<'6'>()) {
        hipLaunchKernelGGL(
            (indexer_topk_ordered_rows<16, false, 8, BatchedTopKLengths, false, false, true>),
            dim3(rows), kStreamingThreads, kOrderedRowSharedBytes, stream,
            input, BatchedTopKLengths{seq_lens}, indices, values, cols, k, batches, next_n);
        const auto status = hipGetLastError();
        if (status != hipSuccess)
            throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "ordered IndexerTopK histogram and packed sort: %s", hipGetErrorString(status));
        return;
    }
#endif
    launchOrderedTopKRows<false>(stream, input, BatchedTopKLengths{seq_lens}, indices, values,
                                 rows, cols, k, batches, next_n);
}

void launchOrderedIndexerTopKThd(FTrainStream stream, const float* input, const int* cu_seqlens_q,
                                 const int* cu_seqlens_kv, const int* q_causal_offsets, int* indices, float* values,
                                 int rows, int cols, int k, int sequences, int ratio) {
    const PackedTopKLengths lengths{cu_seqlens_q, cu_seqlens_kv, q_causal_offsets};
    if (values && rows == 4096 && cols == 512 && k == 512 &&
        sequences == 2 && ratio == 4 &&
        (topk_gfx_supported<'6'>() || (__clang_major__ >= 22 && topk_gfx_supported<'8'>()))) {
        const auto addresses = reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(indices) |
                               reinterpret_cast<uintptr_t>(values);
        const dim3 blocks((rows + kStreamingWaves - 1) / kStreamingWaves);
        if ((addresses & 31u) == 0)
            hipLaunchKernelGGL((indexer_topk_thd_wave_sort<true>), blocks, kStreamingThreads, 0, stream,
                               input, lengths, indices, values, rows);
        else
            hipLaunchKernelGGL((indexer_topk_thd_wave_sort<false>), blocks, kStreamingThreads, 0, stream,
                               input, lengths, indices, values, rows);
        const auto status = hipGetLastError();
        if (status != hipSuccess)
            throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "wave IndexerTopK THD K512: %s", hipGetErrorString(status));
        return;
    }
#if __has_include(<rocprim/block/config.hpp>)
    const bool csa_cp2 = rows == 2048 && cols == 1024 && sequences == 1 && ratio == 4 && q_causal_offsets;
    const bool csa_thd = rows == 4096 && sequences == 2 &&
                         ((cols == 512 && ratio == 4) || (cols == 1024 && ratio == 2));
#if __clang_major__ >= 22
    if (values && k == 512 && csa_thd && cols == 1024 && topk_gfx_supported<'8'>()) {
        constexpr int threads = 128;
        using Sort = hipcub::BlockRadixSort<unsigned, threads, 1024 / threads, int>;
        hipLaunchKernelGGL((indexer_topk_thd_narrow<threads>), dim3(rows), threads,
                           sizeof(typename Sort::TempStorage), stream,
                           input, lengths, indices, values, cols, ratio);
        const auto status = hipGetLastError();
        if (status != hipSuccess)
            throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "narrow IndexerTopK THD K512: %s",
                            hipGetErrorString(status));
        return;
    }
    if (values && ((cols == 2048 && k == 2048) || (csa_cp2 && k == 512)) && topk_gfx_supported<'8'>()) {
        if (csa_cp2) {
            using Sort = hipcub::BlockRadixSort<unsigned, kStreamingThreads, 4, int>;
            hipLaunchKernelGGL(indexer_topk_ordered_prefix_rows<4>, dim3(rows), kStreamingThreads,
                               sizeof(typename Sort::TempStorage), stream,
                               input, lengths, indices, values, cols, k, sequences, ratio);
        } else {
            using Sort = hipcub::BlockRadixSort<unsigned, kStreamingThreads, 8, int>;
            hipLaunchKernelGGL(indexer_topk_ordered_prefix_rows<8>, dim3(rows), kStreamingThreads,
                               sizeof(typename Sort::TempStorage), stream,
                               input, lengths, indices, values, cols, k, sequences, ratio);
        }
        const auto status = hipGetLastError();
        if (status != hipSuccess)
            throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "ordered prefix IndexerTopK THD: %s",
                            hipGetErrorString(status));
        return;
    }
#endif
    if (values && k == 512 && (csa_cp2 || csa_thd) && topk_gfx_supported<'8'>()) {
        using Sort = hipcub::BlockRadixSort<unsigned, kStreamingThreads, 4, int>;
        hipLaunchKernelGGL((indexer_topk_ordered_rows<4, true, 8, PackedTopKLengths, true>), dim3(rows),
                           kStreamingThreads, sizeof(typename Sort::TempStorage), stream,
                           input, lengths, indices, values, cols, k, sequences, ratio);
        const auto status = hipGetLastError();
        if (status != hipSuccess)
            throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "ordered IndexerTopK THD K512: %s", hipGetErrorString(status));
        return;
    }
    if (values && cols == 2048 && k == 2048 && topk_gfx_supported<'8'>()) {
        using Sort = hipcub::BlockRadixSort<unsigned int, kStreamingThreads, 8, int>;
        hipLaunchKernelGGL((indexer_topk_ordered_rows<8, true, 8, PackedTopKLengths, true>), dim3(rows),
                           kStreamingThreads, sizeof(typename Sort::TempStorage), stream,
                           input, lengths, indices, values, cols, k, sequences, ratio);
        const auto status = hipGetLastError();
        if (status != hipSuccess)
            throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "ordered IndexerTopK THD 2048: %s",
                            hipGetErrorString(status));
        return;
    }
#endif
    launchOrderedTopKRows<true>(stream, input, lengths,
                                indices, values, rows, cols, k, sequences, ratio);
}

void launchStreamingIndexerTopKThd(FTrainStream stream, const float* input, const int* cu_seqlens_q,
                                    const int* cu_seqlens_kv, const int* q_causal_offsets, int* indices,
                                    float* values, int rows, int cols, int k, int sequences, int ratio,
                                    int* stripe_candidates) {
    const PackedTopKLengths lengths{cu_seqlens_q, cu_seqlens_kv, q_causal_offsets};
    if (values && !stripe_candidates && rows == 4096 && cols == 2048 && k == 2048 &&
        sequences == 2 && ratio == 1) {
        int device = 0;
        if (hipGetDevice(&device) == hipSuccess && indexer_topk_thd::isDeviceArch(device, {"gfx936"})) {
            // Every eligible column fits in K. Sort its key and source column
            // directly, preserving stable ties and masked nonfinite positions.
            launchOrderedTopKRows<true>(stream, input, lengths, indices, values, rows, cols, k, sequences, ratio);
            return;
        }
    }
    const auto launch = [&](auto items, auto cache, auto stripes) {
        launchStreamingTopK<decltype(items)::value, decltype(cache)::value, decltype(stripes)::value>(
            stream, input, lengths, indices, values, rows, cols, k, sequences, ratio, true, stripe_candidates);
    };
    using OneStripe = std::integral_constant<int, 1>;
    using IndicesOnly = std::integral_constant<int, 0>;
    using Sort512 = std::integral_constant<int, 2>;
    if (stripe_candidates) {
        const auto striped = [&](auto stripes) {
            if (values) launch(Sort512{}, std::true_type{}, stripes);
            else launch(IndicesOnly{}, std::true_type{}, stripes);
        };
        if (cols < 131072) striped(std::integral_constant<int, 2>{});
        else striped(std::integral_constant<int, 4>{});
    } else if (rows <= 256 && k == 512) {
        if (values) launch(Sort512{}, std::true_type{}, OneStripe{});
        else launch(IndicesOnly{}, std::true_type{}, OneStripe{});
    } else {
        if (!values) launch(IndicesOnly{}, std::false_type{}, OneStripe{});
        else if (k <= 512) launch(Sort512{}, std::false_type{}, OneStripe{});
        else if (k <= 2048) launch(std::integral_constant<int, 8>{}, std::false_type{}, OneStripe{});
        else launch(std::integral_constant<int, 16>{}, std::false_type{}, OneStripe{});
    }
}

template<class Implementation, int SORT_SIZE, int CAPACITY, bool ORDER>
bool launchFp32IndexerTopK(FTrainStream stream, const float* input_values, const int* seq_lens, int* out_indices,
                           float* out_values, int num_rows, int num_columns, int top_k, int batch_size, int next_n,
                           bool order_values, void* workspace, uint64_t workspace_bytes, bool deterministic) {
    if constexpr (Implementation::kStreaming) {
        const bool reject_nonfinite = ORDER || deterministic;
        if (top_k != 512) {
            // Only the K512 specialization uses a fixed-size striped merge.
            const BatchedTopKLengths lengths{seq_lens};
            const auto launch = [&](auto items) {
                launchStreamingTopK<decltype(items)::value, false>(
                    stream, input_values, lengths, out_indices, out_values, num_rows, num_columns,
                    top_k, batch_size, next_n, reject_nonfinite);
            };
            if constexpr (!ORDER) {
                launch(std::integral_constant<int, 0>{});
            } else if (top_k < 512) {
                launch(std::integral_constant<int, 2>{});
            } else if (top_k <= 2048) {
                launch(std::integral_constant<int, 8>{});
            } else {
                launch(std::integral_constant<int, 16>{});
            }
            return true;
        }
        const int stripes = num_columns < 131072 ? 2 : 4;
        const size_t candidate_bytes = size_t(num_rows) * stripes * 512 * sizeof(int);
        if (workspace && workspace_bytes >= candidate_bytes &&
            reinterpret_cast<uintptr_t>(workspace) % alignof(int) == 0 && num_rows <= 128 && num_columns >= 65536) {
            auto* candidates = static_cast<int*>(workspace);
            if (stripes == 2) {
                launchStreamingTopK<ORDER ? 2 : 0, true, 2>(stream, input_values, BatchedTopKLengths{seq_lens}, out_indices, out_values,
                                                   num_rows, num_columns, top_k, batch_size, next_n,
                                                   reject_nonfinite, candidates);
            } else {
                launchStreamingTopK<ORDER ? 2 : 0, true, 4>(stream, input_values, BatchedTopKLengths{seq_lens}, out_indices, out_values,
                                                   num_rows, num_columns, top_k, batch_size, next_n,
                                                   reject_nonfinite, candidates);
            }
        } else if (num_rows <= 256) {
            launchStreamingTopK<ORDER ? 2 : 0, true>(stream, input_values, BatchedTopKLengths{seq_lens}, out_indices, out_values,
                                             num_rows, num_columns, top_k, batch_size, next_n, reject_nonfinite);
        } else {
            launchStreamingTopK<ORDER ? 2 : 0, false>(stream, input_values, BatchedTopKLengths{seq_lens}, out_indices, out_values,
                                              num_rows, num_columns, top_k, batch_size, next_n, reject_nonfinite);
        }
    } else {
        launch_indexer_topk<Implementation, SORT_SIZE, CAPACITY, ORDER>(stream, input_values, seq_lens, out_indices,
                                                                        out_values, num_rows, num_columns, top_k,
                                                                        batch_size, next_n, order_values, deterministic);
    }
    return true;
}

// Explicit fixed launch instances used by the C++ configuration code.
#define FTRAIN_INSTANTIATE_LAUNCH(Implementation, SORT_SIZE, CAPACITY, ORDER)                                     \
    template bool launchFp32IndexerTopK<Implementation, SORT_SIZE, CAPACITY, ORDER>(                              \
        FTrainStream stream, const float* input_values, const int* seq_lens, int* out_indices, float* out_values, \
        int num_rows, int num_columns, int top_k, int batch_size, int next_n, bool order_values, void*, uint64_t, bool);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKStreaming, 1024, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKStreaming, 1024, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopK, 1024, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopK, 1024, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKGroupedAll, 1024, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKGroupedAll, 1024, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKGroupedRadix, 1024, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKGroupedRadix, 1024, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKOrderedUInt, 1024, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKOrderedUInt, 1024, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKRadix1024, 1024, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKRadix1024, 1024, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize128, 128, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize128, 128, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize16, 16, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize16, 16, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize256, 256, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize256, 256, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize32, 32, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize32, 32, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize4, 4, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize4, 4, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize512, 512, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize512, 512, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize64, 64, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize64, 64, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize8, 8, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKSize8, 8, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKWideRadix, 1024, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKWideRadix, 1024, 8, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKWideRadixCapacity16, 1024, 16, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKWideRadixCapacity16, 1024, 16, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKWideRadixCapacity32, 1024, 32, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKWideRadixCapacity32, 1024, 32, true);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKWideRadixCapacity64, 1024, 64, false);
FTRAIN_INSTANTIATE_LAUNCH(Fp32IndexerTopKWideRadixCapacity64, 1024, 64, true);
#undef FTRAIN_INSTANTIATE_LAUNCH

}  // namespace ftrain
