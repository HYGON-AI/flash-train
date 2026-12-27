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
#include "flash_train/dsa/indexer_bwd_dense_thd.hpp"
#include "flash_train/dsa/indexer_bwd_dense_thd/generic_indexer_bwd_dense_thd.hpp"

namespace ftrain {
namespace dsa {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* index_q;
    const void* weights;
    const void* index_k;
    const float* attn_score;
    const float* attn_l1norm;
    float* index_score;
    const float* index_lse;
    const int* cu_seqlens_q;
    const int* cu_seqlens_k;
    const int* causal_offsets;
    void* dq;
    void* dw;
    void* dk;
    const void* grad_loss;
    FTrainDataType grad_loss_type;
    float sm_scale;
    float loss_coeff;
    uint64_t rows;
    uint64_t query_length;
    uint64_t key_length;
    uint64_t heads;
    uint64_t head_dim;
    uint64_t ratio;
    uint64_t sequences;
    uint64_t total_k;
};

// A value in the output's storage.
template<typename TStored>
__device__ __forceinline__ TStored genericStored(float value) {
    return value;
}
template<>
__device__ __forceinline__ __half genericStored<__half>(float value) {
    return __float2half(value);
}
template<>
__device__ __forceinline__ __hip_bfloat16 genericStored<__hip_bfloat16>(float value) {
    return __float2bfloat16(value);
}

// The loss's scale, read on the device in its own storage.
__device__ __forceinline__ float genericGradLoss(const void* memory, FTrainDataType type) {
    return type == FTRAIN_DATA_TYPE_BF16 ? static_cast<float>(static_cast<const __hip_bfloat16*>(memory)[0])
                                         : static_cast<const float*>(memory)[0];
}
// One query row's score gradient, in place over the row's key columns: under each of the first limit columns the
// target's share of the row's norm, floored at exp(-100) and gated by the logit's distance from the row's
// log-sum-exp, negated and scaled by the loss's scale, is the row's sum; a column's gradient is its own negated
// term less its probability times that sum, and a column past the limit takes zero.
__device__ __forceinline__ void genericIndexerBwdRowGradient(const GenericCall& call, uint64_t row, uint64_t limit) {
    const float* target = call.attn_score + row * call.key_length;
    const float* logits = call.index_score + row * call.key_length;
    const float norm    = call.attn_l1norm[row];
    const float lse     = call.index_lse[row];
    const float scale =
        (call.loss_coeff / static_cast<float>(call.rows)) * genericGradLoss(call.grad_loss, call.grad_loss_type);
    const float eps = expf(-100.0f);
    __shared__ float partials[kGenericThreads];
    float local = 0.0f;
    for (uint64_t column = threadIdx.x; column < limit; column += kGenericThreads) {
        const float t          = target[column] / (norm + 1e-10f);
        const float effective  = t < eps ? eps : t;
        const float gate       = logits[column] - lse >= -100.0f ? 1.0f : 0.0f;
        local                 += -effective * gate * scale;
    }
    partials[threadIdx.x] = local;
    __syncthreads();
    float sum = 0.0f;
    for (unsigned thread = 0; thread < kGenericThreads; ++thread) { sum += partials[thread]; }
    __syncthreads();
    float* gradient = call.index_score + row * call.key_length;
    for (uint64_t column = threadIdx.x; column < call.key_length; column += kGenericThreads) {
        float value = 0.0f;
        if (column < limit) {
            const float log_p     = logits[column] - lse;
            const float t         = target[column] / (norm + 1e-10f);
            const float effective = t < eps ? eps : t;
            const float gate      = log_p >= -100.0f ? 1.0f : 0.0f;
            value                 = -effective * gate * scale - expf(log_p) * sum;
        }
        gradient[column] = value;
    }
}
// One packed query row's segment: its place in it, and its first packed key row and how many follow. An
// inconsistent prefix leaves the row with no keys.
struct GenericRowMeta final {
    uint64_t sequence = 0;
    uint64_t position = 0;
    uint64_t base     = 0;
    uint64_t keys     = 0;
};

__device__ __forceinline__ GenericRowMeta genericIndexerBwdRowMeta(const GenericCall& call, uint64_t row) {
    GenericRowMeta meta;
    uint64_t low = 0, high = call.sequences;
    while (low + 1 < high) {
        const uint64_t middle = low + (high - low) / 2;
        if (static_cast<uint64_t>(call.cu_seqlens_q[middle]) <= row) {
            low = middle;
        } else {
            high = middle;
        }
    }
    meta.sequence         = low;
    const int64_t begin   = call.cu_seqlens_q[low];
    const int64_t end     = call.cu_seqlens_q[low + 1];
    const int64_t first   = call.cu_seqlens_k[low];
    const int64_t last    = call.cu_seqlens_k[low + 1];
    const bool consistent = begin >= 0 && begin <= static_cast<int64_t>(row) && static_cast<int64_t>(row) < end &&
                            first >= 0 && first <= last && last <= static_cast<int64_t>(call.total_k);
    if (consistent) {
        meta.position = row - static_cast<uint64_t>(begin);
        meta.base     = static_cast<uint64_t>(first);
        meta.keys     = static_cast<uint64_t>(last - first);
    }
    return meta;
}

// A packed query row's limit: its position in its sequence, the causal offset ahead, over the ratio, and never
// past its sequence's keys nor the score row's width.
__device__ __forceinline__ uint64_t genericIndexerBwdColumnLimit(const GenericCall& call, const GenericRowMeta& meta) {
    const int64_t offset = call.causal_offsets ? call.causal_offsets[meta.sequence] : 0;
    int64_t limit        = (offset + static_cast<int64_t>(meta.position) + 1) / static_cast<int64_t>(call.ratio);
    if (limit < 0) { limit = 0; }
    if (limit > static_cast<int64_t>(meta.keys)) { limit = static_cast<int64_t>(meta.keys); }
    if (limit > static_cast<int64_t>(call.key_length)) { limit = static_cast<int64_t>(call.key_length); }
    return static_cast<uint64_t>(limit);
}
// The head's columns a lane accumulates for its wave; the narrowest wavefront's 32 lanes make 512 the limit.
constexpr unsigned kGenericHeadPerLane = 16;

// Blocks of kGenericThreads take packed query rows in strides of the grid: the row's score gradient first, then a
// wave a head over the keys under the row's limit, each lane accumulating a share of the head's columns.
template<typename TQuery, typename TWeight, typename TKey>
__global__ __launch_bounds__(kGenericThreads) void genericIndexerBwdDenseThdQueryKernel(GenericCall call) {
    const unsigned lanes = warpSize;
    const unsigned wave  = threadIdx.x / lanes;
    const unsigned lane  = threadIdx.x % lanes;
    const unsigned waves = kGenericThreads / lanes;
    for (uint64_t row = blockIdx.x; row < call.rows; row += gridDim.x) {
        const GenericRowMeta meta = genericIndexerBwdRowMeta(call, row);
        const uint64_t limit      = genericIndexerBwdColumnLimit(call, meta);
        genericIndexerBwdRowGradient(call, row, limit);
        __syncthreads();
        const float* gradient  = call.index_score + row * call.key_length;
        const TQuery* query    = static_cast<const TQuery*>(call.index_q) + row * call.heads * call.head_dim;
        const TWeight* weights = static_cast<const TWeight*>(call.weights) + row * call.heads;
        const TKey* keys       = static_cast<const TKey*>(call.index_k) + meta.base * call.head_dim;
        TQuery* dq             = static_cast<TQuery*>(call.dq) + row * call.heads * call.head_dim;
        TWeight* dw            = static_cast<TWeight*>(call.dw) + row * call.heads;
        for (uint64_t head = wave; head < call.heads; head += waves) {
            const TQuery* queries = query + head * call.head_dim;
            const float weight    = static_cast<float>(weights[head]);
            float own[kGenericHeadPerLane];
            float weight_gradient = 0.0f;
            for (uint64_t owned = 0; owned < kGenericHeadPerLane; ++owned) { own[owned] = 0.0f; }
            for (uint64_t key = 0; key < limit; ++key) {
                const float share = gradient[key];
                const TKey* row   = keys + key * call.head_dim;
                float part        = 0.0f;
                for (uint64_t d = lane; d < call.head_dim; d += lanes) {
                    part += static_cast<float>(queries[d]) * static_cast<float>(row[d]);
                }
                for (unsigned offset = lanes / 2; offset > 0; offset >>= 1) { part += __shfl_xor(part, offset); }
                const float scaled  = part * call.sm_scale;
                const float relu    = scaled < 0.0f ? 0.0f : scaled;
                const float a       = (share * call.sm_scale * weight) * (scaled > 0.0f ? 1.0f : 0.0f);
                weight_gradient    += share * relu;
                for (uint64_t d = lane, owned = 0; d < call.head_dim; d += lanes, ++owned) {
                    own[owned] += a * static_cast<float>(row[d]);
                }
            }
            for (uint64_t d = lane, owned = 0; d < call.head_dim; d += lanes, ++owned) {
                dq[head * call.head_dim + d] = genericStored<TQuery>(own[owned]);
            }
            if (lane == 0) { dw[head] = genericStored<TWeight>(weight_gradient); }
        }
    }
}

// Blocks of kGenericThreads take packed key rows in strides of the grid: every query row of the key's sequence
// whose limit covers the key adds each head's share to it, in the rows' order.
template<typename TQuery, typename TWeight, typename TKey>
__global__ __launch_bounds__(kGenericThreads) void genericIndexerBwdDenseThdKeyKernel(GenericCall call) {
    const unsigned lanes = warpSize;
    const unsigned lane  = threadIdx.x % lanes;
    for (uint64_t key = blockIdx.x; key < call.total_k; key += gridDim.x) {
        uint64_t low = 0, high = call.sequences;
        while (low + 1 < high) {
            const uint64_t middle = low + (high - low) / 2;
            if (static_cast<uint64_t>(call.cu_seqlens_k[middle]) <= key) {
                low = middle;
            } else {
                high = middle;
            }
        }
        const int64_t index  = static_cast<int64_t>(key) - call.cu_seqlens_k[low];
        const int64_t offset = call.causal_offsets ? call.causal_offsets[low] : 0;
        // A query position's limit covers the key from ratio * (index + 1) - 1 - offset on.
        int64_t first = static_cast<int64_t>(call.ratio) * (index + 1) - 1 - offset;
        if (first < 0) { first = 0; }
        const int64_t from = call.cu_seqlens_q[low] + first;
        const int64_t to   = call.cu_seqlens_q[low + 1];
        float own[kGenericHeadPerLane];
        for (uint64_t owned = 0; owned < kGenericHeadPerLane; ++owned) { own[owned] = 0.0f; }
        const TKey* key_row = static_cast<const TKey*>(call.index_k) + key * call.head_dim;
        const TQuery* base  = static_cast<const TQuery*>(call.index_q);
        const TWeight* w    = static_cast<const TWeight*>(call.weights);
        for (int64_t row = from; row < to && row < static_cast<int64_t>(call.rows); ++row) {
            if (row < 0) { continue; }
            const GenericRowMeta meta = genericIndexerBwdRowMeta(call, static_cast<uint64_t>(row));
            if (static_cast<uint64_t>(index) >= genericIndexerBwdColumnLimit(call, meta)) { continue; }
            const float share =
                call.index_score[static_cast<uint64_t>(row) * call.key_length + static_cast<uint64_t>(index)];
            const TQuery* query = base + static_cast<uint64_t>(row) * call.heads * call.head_dim;
            for (uint64_t head = 0; head < call.heads; ++head) {
                const TQuery* queries = query + head * call.head_dim;
                float part            = 0.0f;
                for (uint64_t d = lane; d < call.head_dim; d += lanes) {
                    part += static_cast<float>(queries[d]) * static_cast<float>(key_row[d]);
                }
                for (unsigned offset = lanes / 2; offset > 0; offset >>= 1) { part += __shfl_xor(part, offset); }
                const float scaled = part * call.sm_scale;
                const float a =
                    (share * call.sm_scale * static_cast<float>(w[static_cast<uint64_t>(row) * call.heads + head])) *
                    (scaled > 0.0f ? 1.0f : 0.0f);
                for (uint64_t d = lane, owned = 0; d < call.head_dim; d += lanes, ++owned) {
                    own[owned] += a * static_cast<float>(queries[d]);
                }
            }
        }
        for (uint64_t d = lane, owned = 0; d < call.head_dim; d += lanes, ++owned) {
            static_cast<TKey*>(call.dk)[key * call.head_dim + d] = genericStored<TKey>(own[owned]);
        }
    }
}

template<typename TQuery, typename TWeight, typename TKey>
void launch(const GenericCall& call, hipStream_t stream) {
    if (call.rows > 0) {
        const unsigned blocks = static_cast<unsigned>(std::min(call.rows, kGenericMaxBlocks));
        genericIndexerBwdDenseThdQueryKernel<TQuery, TWeight, TKey><<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    }
    if (call.total_k > 0) {
        const unsigned blocks = static_cast<unsigned>(std::min(call.total_k, kGenericMaxBlocks));
        genericIndexerBwdDenseThdKeyKernel<TQuery, TWeight, TKey><<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}

template<typename TQuery, typename TWeight>
void launchForIndexKs(const GenericCall& call, FTrainDataType type, hipStream_t stream) {
    switch (type) {
        case FTRAIN_DATA_TYPE_FP32: launch<TQuery, TWeight, float>(call, stream); return;
        case FTRAIN_DATA_TYPE_FP16: launch<TQuery, TWeight, __half>(call, stream); return;
        case FTRAIN_DATA_TYPE_BF16: launch<TQuery, TWeight, __hip_bfloat16>(call, stream); return;
        default:
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "DSAIndexerBwdDenseThd: GenericIndexerBwdDenseThd does not read index_k in data type %u",
                         static_cast<unsigned>(type));
    }
}

template<typename TQuery>
void launchForWeights(const GenericCall& call, FTrainDataType weights_type, FTrainDataType indexk_type,
                      hipStream_t stream) {
    switch (weights_type) {
        case FTRAIN_DATA_TYPE_FP32: launchForIndexKs<TQuery, float>(call, indexk_type, stream); return;
        case FTRAIN_DATA_TYPE_FP16: launchForIndexKs<TQuery, __half>(call, indexk_type, stream); return;
        case FTRAIN_DATA_TYPE_BF16: launchForIndexKs<TQuery, __hip_bfloat16>(call, indexk_type, stream); return;
        default:
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "DSAIndexerBwdDenseThd: GenericIndexerBwdDenseThd does not read weights in data type %u",
                         static_cast<unsigned>(weights_type));
    }
}

void launchGeneric(const GenericCall& call, FTrainDataType indexq_type, FTrainDataType weights_type,
                   FTrainDataType indexk_type, hipStream_t stream) {
    switch (indexq_type) {
        case FTRAIN_DATA_TYPE_FP32: launchForWeights<float>(call, weights_type, indexk_type, stream); return;
        case FTRAIN_DATA_TYPE_FP16: launchForWeights<__half>(call, weights_type, indexk_type, stream); return;
        case FTRAIN_DATA_TYPE_BF16: launchForWeights<__hip_bfloat16>(call, weights_type, indexk_type, stream); return;
        default:
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "DSAIndexerBwdDenseThd: GenericIndexerBwdDenseThd does not read index_q in data type %u",
                         static_cast<unsigned>(indexq_type));
    }
}
}  // namespace

bool GenericIndexerBwdDenseThd::isApplicable(const IndexerBwdDenseThdProblem& problem) {
    for (const FTrainDataType type :
         {problem.getIndexQDataType(), problem.getWeightsDataType(), problem.getIndexKDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    // grad_loss is read in BF16 or FP32; dq, dw and dk store in their inputs' dtypes; the gradient goes
    // over the logits in place, as the kernels write them; a head's columns are split among a wave's lanes.
    if (problem.getGradLossDataType() != FTRAIN_DATA_TYPE_BF16 &&
        problem.getGradLossDataType() != FTRAIN_DATA_TYPE_FP32) {
        return false;
    }
    if (problem.getDqDataType() != problem.getIndexQDataType() ||
        problem.getDwDataType() != problem.getWeightsDataType() ||
        problem.getDkDataType() != problem.getIndexKDataType()) {
        return false;
    }
    if (!problem.isInPlace()) { return false; }
    // The narrowest wavefront's lanes hold the head columns a wave accumulates.
    if (problem.getHeadDim() > 32 * kGenericHeadPerLane) { return false; }
    return true;
}

GenericIndexerBwdDenseThd::GenericIndexerBwdDenseThd(const IndexerBwdDenseThdProblem& problem)
    : index_q_(problem.getIndexQMemory()), weights_(problem.getWeightsMemory()), index_k_(problem.getIndexKMemory()),
      attn_score_(static_cast<const float*>(problem.getAttnScoreMemory())),
      attn_l1norm_(static_cast<const float*>(problem.getAttnL1NormMemory())),
      index_score_(static_cast<float*>(problem.getGradIndexScoreMemory())),
      index_lse_(static_cast<const float*>(problem.getIndexLseMemory())),
      cu_seqlens_q_(static_cast<const int*>(problem.getCuSeqLensQMemory())),
      cu_seqlens_k_(static_cast<const int*>(problem.getCuSeqLensKMemory())),
      causal_offsets_(static_cast<const int*>(problem.getCausalOffsetsMemory())), dq_(problem.getDqMemory()),
      dw_(problem.getDwMemory()), dk_(problem.getDkMemory()), grad_loss_(problem.getGradLossMemory()),
      grad_loss_type_(problem.getGradLossDataType()), sm_scale_(problem.getSmScale()),
      loss_coeff_(problem.getLossCoeff()), rows_(problem.getTotalQ()), query_length_(problem.getTotalQ()),
      key_length_(problem.getMaxSeqlenKv()), heads_(problem.getHeads()), head_dim_(problem.getHeadDim()),
      ratio_(problem.getRatio()), sequences_(problem.getNumSequences()), total_k_(problem.getTotalK()),
      indexq_type_(problem.getIndexQDataType()), weights_type_(problem.getWeightsDataType()),
      indexk_type_(problem.getIndexKDataType()) {}

void GenericIndexerBwdDenseThd::execute(void*, uint64_t, hipStream_t stream) const {
    const GenericCall call{index_q_,     weights_,    index_k_,      attn_score_,   attn_l1norm_,
                           index_score_, index_lse_,  cu_seqlens_q_, cu_seqlens_k_, causal_offsets_,
                           dq_,          dw_,         dk_,           grad_loss_,    grad_loss_type_,
                           sm_scale_,    loss_coeff_, rows_,         query_length_, key_length_,
                           heads_,       head_dim_,   ratio_,        sequences_,    total_k_};

    launchGeneric(call, indexq_type_, weights_type_, indexk_type_, stream);
}

}  // namespace dsa
}  // namespace ftrain
