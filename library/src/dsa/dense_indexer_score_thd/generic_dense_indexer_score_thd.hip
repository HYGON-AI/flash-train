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
#include "flash_train/dsa/dense_indexer_score_thd.hpp"
#include "flash_train/dsa/dense_indexer_score_thd/generic_dense_indexer_score_thd.hpp"

namespace ftrain {
namespace dsa {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* q;
    const void* k;
    const void* w;
    const int* cu_seqlens_q;
    const int* cu_seqlens_kv;
    const int* q_causal_offsets;
    float* out;
    float* denom;
    uint64_t rows;
    uint64_t total_k;
    uint64_t score_stride;
    uint64_t sequences;
    uint64_t heads;
    uint64_t head_dim;
    uint64_t ratio;
    float scale;
};

// A row's segment: the sequence owning it, where it sits in it, and where the segment's keys start.
struct GenericRowMeta final {
    uint64_t sequence;
    int64_t position;
    uint64_t kv_offset;
    uint64_t seqlen_kv;
};

// The sequence owning row, by a binary search over cu_seqlens_q as develop's kernels do; a row outside
// every segment reads as no work.
__device__ __forceinline__ GenericRowMeta genericRowMeta(const int* __restrict__ cu_seqlens_q,
                                                         const int* __restrict__ cu_seqlens_kv, uint64_t sequences,
                                                         uint64_t row, uint64_t total_k) {
    uint64_t low = 0, high = sequences;
    while (low + 1 < high) {
        const uint64_t middle = (low + high) >> 1;
        if (static_cast<uint64_t>(cu_seqlens_q[middle]) <= row) {
            low = middle;
        } else {
            high = middle;
        }
    }
    GenericRowMeta meta{low, 0, 0, 0};
    const int64_t q_start = cu_seqlens_q[low], q_end = cu_seqlens_q[low + 1];
    const int64_t k_start = cu_seqlens_kv[low], k_end = cu_seqlens_kv[low + 1];
    if (q_start >= 0 && q_start <= static_cast<int64_t>(row) && static_cast<int64_t>(row) < q_end && k_start >= 0 &&
        k_start <= k_end && k_end <= static_cast<int64_t>(total_k)) {
        meta.position  = static_cast<int64_t>(row) - q_start;
        meta.kv_offset = static_cast<uint64_t>(k_start);
        meta.seqlen_kv = static_cast<uint64_t>(k_end - k_start);
    }
    return meta;
}

// How many of its segment's keys the row scores: the ratio-causal cut of its position and its sequence's
// causal offset, never negative and never past the segment.
__device__ __forceinline__ uint64_t genericColumnLimit(const GenericRowMeta& meta, uint64_t ratio,
                                                       const int* __restrict__ q_causal_offsets) {
    const int64_t offset = q_causal_offsets == nullptr ? 0 : q_causal_offsets[meta.sequence];
    int64_t limit        = (offset + meta.position + 1) / static_cast<int64_t>(ratio);
    if (limit < 0) { limit = 0; }
    if (limit > static_cast<int64_t>(meta.seqlen_kv)) { limit = static_cast<int64_t>(meta.seqlen_kv); }
    return static_cast<uint64_t>(limit);
}

// Blocks of kGenericThreads take the packed query rows in strides of the grid, and a row gets one wave
// per key inside its ratio-causal range: the lanes share the head dimension and add their parts up. A key
// past the range is masked out.
template<typename TQuery, typename TKey, typename TWeight>
__global__ __launch_bounds__(kGenericThreads) void genericDenseIndexerScoreThdKernel(GenericCall call) {
    const auto* __restrict__ q = static_cast<const TQuery*>(call.q);
    const auto* __restrict__ k = static_cast<const TKey*>(call.k);
    const auto* __restrict__ w = static_cast<const TWeight*>(call.w);
    auto* __restrict__ out     = call.out;

    for (uint64_t row = blockIdx.x; row < call.rows; row += gridDim.x) {
        const GenericRowMeta meta =
            genericRowMeta(call.cu_seqlens_q, call.cu_seqlens_kv, call.sequences, row, call.total_k);
        uint64_t limit = genericColumnLimit(meta, call.ratio, call.q_causal_offsets);
        if (limit > call.score_stride) { limit = call.score_stride; }

        const unsigned lanes = warpSize;
        const unsigned wave  = threadIdx.x / lanes;
        const unsigned lane  = threadIdx.x % lanes;
        for (uint64_t key = wave; key < limit; key += kGenericThreads / lanes) {
            const TKey* keys = k + (meta.kv_offset + key) * call.head_dim;
            float score      = 0.0f;
            for (uint64_t head = 0; head < call.heads; ++head) {
                const TQuery* queries = q + (row * call.heads + head) * call.head_dim;
                float part            = 0.0f;
                for (uint32_t d = lane; d < call.head_dim; d += lanes) {
                    part += static_cast<float>(queries[d]) * static_cast<float>(keys[d]);
                }
                for (unsigned offset = lanes / 2; offset > 0; offset >>= 1) { part += __shfl_xor(part, offset); }
                // ReLU as torch spells it, NaN staying NaN.
                const float logits  = part * call.scale;
                score              += (logits > 0.0f ? logits : (logits != logits ? logits : 0.0f)) *
                         static_cast<float>(w[row * call.heads + head]);
            }
            if (lane == 0) { out[row * call.score_stride + key] = score; }
        }
        // Past the range a key is masked out.
        for (uint64_t key = limit + threadIdx.x; key < call.score_stride; key += kGenericThreads) {
            out[row * call.score_stride + key] = -INFINITY;
        }
    }
}

// Blocks of kGenericThreads take rows in strides of the grid: a block finds its row's scores' maximum
// and their exponential sum past it, as develop's kernels do.
__global__ __launch_bounds__(kGenericThreads) void genericDenseIndexerScoreThdDenominatorKernel(GenericCall call) {
    __shared__ float reduction[kGenericThreads];
    for (uint64_t row = blockIdx.x; row < call.rows; row += gridDim.x) {
        const GenericRowMeta meta =
            genericRowMeta(call.cu_seqlens_q, call.cu_seqlens_kv, call.sequences, row, call.total_k);
        uint64_t limit = genericColumnLimit(meta, call.ratio, call.q_causal_offsets);
        if (limit > call.score_stride) { limit = call.score_stride; }
        const float* scores = call.out + row * call.score_stride;

        float maximum = -INFINITY;
        for (uint64_t key = threadIdx.x; key < limit; key += kGenericThreads) { maximum = fmaxf(maximum, scores[key]); }
        reduction[threadIdx.x] = maximum;
        __syncthreads();
        for (unsigned stride = kGenericThreads / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
            }
            __syncthreads();
        }
        maximum = reduction[0];
        // Every thread must read the maximum before the sum reuses reduction.
        __syncthreads();
        float sum = 0.0f;
        for (uint64_t key = threadIdx.x; key < limit; key += kGenericThreads) { sum += expf(scores[key] - maximum); }
        reduction[threadIdx.x] = sum;
        __syncthreads();
        for (unsigned stride = kGenericThreads / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) { reduction[threadIdx.x] += reduction[threadIdx.x + stride]; }
            __syncthreads();
        }
        if (threadIdx.x == 0) { call.denom[row] = limit == 0 ? -INFINITY : maximum + logf(reduction[0]); }
        // No thread starts the next row's maximum while one still reads the sum.
        __syncthreads();
    }
}

template<typename TQuery, typename TKey, typename TWeight>
void launch(const GenericCall& call, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(std::min(call.rows, kGenericMaxBlocks));
    genericDenseIndexerScoreThdKernel<TQuery, TKey, TWeight><<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    genericDenseIndexerScoreThdDenominatorKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    FTRAIN_CHECK_HIP(hipGetLastError);
}

template<typename TQuery, typename TKey>
void launchForWeights(const GenericCall& call, FTrainDataType type, hipStream_t stream) {
    switch (type) {
        case FTRAIN_DATA_TYPE_FP32: launch<TQuery, TKey, float>(call, stream); return;
        case FTRAIN_DATA_TYPE_FP16: launch<TQuery, TKey, __half>(call, stream); return;
        case FTRAIN_DATA_TYPE_BF16: launch<TQuery, TKey, __hip_bfloat16>(call, stream); return;
        default:
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "DSADenseIndexerScoreThd: GenericDenseIndexerScoreThd does not read w in data type %u",
                         static_cast<unsigned>(type));
    }
}

template<typename TQuery>
void launchForKeys(const GenericCall& call, FTrainDataType key_type, FTrainDataType weights_type, hipStream_t stream) {
    switch (key_type) {
        case FTRAIN_DATA_TYPE_FP32: launchForWeights<TQuery, float>(call, weights_type, stream); return;
        case FTRAIN_DATA_TYPE_FP16: launchForWeights<TQuery, __half>(call, weights_type, stream); return;
        case FTRAIN_DATA_TYPE_BF16: launchForWeights<TQuery, __hip_bfloat16>(call, weights_type, stream); return;
        default:
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "DSADenseIndexerScoreThd: GenericDenseIndexerScoreThd does not read k in data type %u",
                         static_cast<unsigned>(key_type));
    }
}

void launchGeneric(const GenericCall& call, FTrainDataType query_type, FTrainDataType key_type,
                   FTrainDataType weights_type, hipStream_t stream) {
    switch (query_type) {
        case FTRAIN_DATA_TYPE_FP32: launchForKeys<float>(call, key_type, weights_type, stream); return;
        case FTRAIN_DATA_TYPE_FP16: launchForKeys<__half>(call, key_type, weights_type, stream); return;
        case FTRAIN_DATA_TYPE_BF16: launchForKeys<__hip_bfloat16>(call, key_type, weights_type, stream); return;
        default:
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "DSADenseIndexerScoreThd: GenericDenseIndexerScoreThd does not read q in data type %u",
                         static_cast<unsigned>(query_type));
    }
}
}  // namespace

bool GenericDenseIndexerScoreThd::isApplicable(const DenseIndexerScoreThdProblem& problem) {
    for (const FTrainDataType type :
         {problem.getQueryDataType(), problem.getKeyDataType(), problem.getWeightsDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    return true;
}

GenericDenseIndexerScoreThd::GenericDenseIndexerScoreThd(const DenseIndexerScoreThdProblem& problem)
    : q_(problem.getQueryMemory()), k_(problem.getKeyMemory()), w_(problem.getWeightsMemory()),
      cu_seqlens_q_(static_cast<const int*>(problem.getCuSeqLensQMemory())),
      cu_seqlens_kv_(static_cast<const int*>(problem.getCuSeqLensKvMemory())),
      q_causal_offsets_(static_cast<const int*>(problem.getCausalOffsetsMemory())),
      out_(static_cast<float*>(problem.getOutMemory())), denom_(static_cast<float*>(problem.getDenomMemory())),
      total_k_(problem.getTotalK()), score_stride_(static_cast<uint64_t>(problem.getMaxSeqlenKv())),
      sequences_(problem.getNumSequences()), heads_(problem.getQueryHeads()), head_dim_(problem.getHeadDim()),
      ratio_(static_cast<uint64_t>(problem.getRatio())), scale_(problem.getSmScale()),
      query_type_(problem.getQueryDataType()), key_type_(problem.getKeyDataType()),
      weights_type_(problem.getWeightsDataType()), rows_(static_cast<uint64_t>(problem.getTotalQ())) {}

void GenericDenseIndexerScoreThd::execute(void*, uint64_t, hipStream_t stream) const {
    // A launch of no blocks fails.
    if (rows_ == 0) { return; }
    const GenericCall call{q_,
                           k_,
                           w_,
                           cu_seqlens_q_,
                           cu_seqlens_kv_,
                           q_causal_offsets_,
                           out_,
                           denom_,
                           rows_,
                           total_k_,
                           score_stride_,
                           sequences_,
                           heads_,
                           head_dim_,
                           ratio_,
                           scale_};
    launchGeneric(call, query_type_, key_type_, weights_type_, stream);
}

}  // namespace dsa
}  // namespace ftrain
