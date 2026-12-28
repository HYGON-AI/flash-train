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
#include "flash_train/dsa/indexer_bwd_dense.hpp"
#include "flash_train/dsa/indexer_bwd_dense/generic_indexer_bwd_dense.hpp"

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
    void* dq;
    void* dw;
    void* dk;
    const void* grad_loss;
    FTrainDataType grad_loss_type;
    float sm_scale;
    float loss_coeff;
    uint64_t batch;
    uint64_t rows;
    uint64_t query_length;
    uint64_t key_length;
    uint64_t heads;
    uint64_t head_dim;
    uint64_t ratio;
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
// The head's columns a lane accumulates for its wave; the narrowest wavefront's 32 lanes make 512 the limit.
constexpr unsigned kGenericHeadPerLane = 16;

// Blocks of kGenericThreads take query rows in strides of the grid: the row's score gradient first, then a wave a
// head over the keys under the row's limit, each lane accumulating a share of the head's columns.
template<typename TQuery, typename TWeight, typename TKey>
__global__ __launch_bounds__(kGenericThreads) void genericIndexerBwdDenseQueryKernel(GenericCall call) {
    const unsigned lanes = warpSize;
    const unsigned wave  = threadIdx.x / lanes;
    const unsigned lane  = threadIdx.x % lanes;
    const unsigned waves = kGenericThreads / lanes;
    for (uint64_t row = blockIdx.x; row < call.rows; row += gridDim.x) {
        uint64_t limit = ((row % call.query_length) + 1) / call.ratio;
        if (limit > call.key_length) { limit = call.key_length; }
        genericIndexerBwdRowGradient(call, row, limit);
        __syncthreads();
        const float* gradient  = call.index_score + row * call.key_length;
        const TQuery* query    = static_cast<const TQuery*>(call.index_q) + row * call.heads * call.head_dim;
        const TWeight* weights = static_cast<const TWeight*>(call.weights) + row * call.heads;
        const TKey* keys =
            static_cast<const TKey*>(call.index_k) + (row / call.query_length) * call.key_length * call.head_dim;
        TQuery* dq  = static_cast<TQuery*>(call.dq) + row * call.heads * call.head_dim;
        TWeight* dw = static_cast<TWeight*>(call.dw) + row * call.heads;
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

// Blocks of kGenericThreads take key rows in strides of the grid: every query row whose limit covers the key adds
// each head's share to it, in the rows' order, so no two blocks write one row.
template<typename TQuery, typename TWeight, typename TKey>
__global__ __launch_bounds__(kGenericThreads) void genericIndexerBwdDenseKeyKernel(GenericCall call) {
    const unsigned lanes = warpSize;
    const unsigned lane  = threadIdx.x % lanes;
    const uint64_t keys  = call.batch * call.key_length;
    for (uint64_t key_index = blockIdx.x; key_index < keys; key_index += gridDim.x) {
        const uint64_t batch = key_index / call.key_length;
        const uint64_t index = key_index % call.key_length;
        // A query position's limit covers the key from ratio * (index + 1) - 1 on.
        uint64_t first = call.ratio * (index + 1) - 1;
        if (first > call.query_length) { first = call.query_length; }
        const TKey* keys = static_cast<const TKey*>(call.index_k) + batch * call.key_length * call.head_dim;
        float own[kGenericHeadPerLane];
        for (uint64_t owned = 0; owned < kGenericHeadPerLane; ++owned) { own[owned] = 0.0f; }
        const TKey* key    = keys + index * call.head_dim;
        const TQuery* base = static_cast<const TQuery*>(call.index_q);
        const TWeight* w   = static_cast<const TWeight*>(call.weights);
        for (uint64_t position = first; position < call.query_length; ++position) {
            const uint64_t row    = batch * call.query_length + position;
            const float* gradient = call.index_score + row * call.key_length;
            const float share     = gradient[index];
            const TQuery* query   = base + row * call.heads * call.head_dim;
            for (uint64_t head = 0; head < call.heads; ++head) {
                const TQuery* queries = query + head * call.head_dim;
                float part            = 0.0f;
                for (uint64_t d = lane; d < call.head_dim; d += lanes) {
                    part += static_cast<float>(queries[d]) * static_cast<float>(key[d]);
                }
                for (unsigned offset = lanes / 2; offset > 0; offset >>= 1) { part += __shfl_xor(part, offset); }
                const float scaled = part * call.sm_scale;
                const float a      = (share * call.sm_scale * static_cast<float>(w[row * call.heads + head])) *
                                (scaled > 0.0f ? 1.0f : 0.0f);
                for (uint64_t d = lane, owned = 0; d < call.head_dim; d += lanes, ++owned) {
                    own[owned] += a * static_cast<float>(queries[d]);
                }
            }
        }
        for (uint64_t d = lane, owned = 0; d < call.head_dim; d += lanes, ++owned) {
            static_cast<TKey*>(call.dk)[key_index * call.head_dim + d] = genericStored<TKey>(own[owned]);
        }
    }
}

template<typename TQuery, typename TWeight, typename TKey>
void launch(const GenericCall& call, hipStream_t stream) {
    if (call.rows > 0) {
        const unsigned blocks = static_cast<unsigned>(std::min(call.rows, kGenericMaxBlocks));
        genericIndexerBwdDenseQueryKernel<TQuery, TWeight, TKey><<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    }
    if (call.batch * call.key_length > 0) {
        const unsigned blocks = static_cast<unsigned>(std::min(call.batch * call.key_length, kGenericMaxBlocks));
        genericIndexerBwdDenseKeyKernel<TQuery, TWeight, TKey><<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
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
                         "DSAIndexerBwdDense: GenericIndexerBwdDense does not read index_k in data type %u",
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
                         "DSAIndexerBwdDense: GenericIndexerBwdDense does not read weights in data type %u",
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
                         "DSAIndexerBwdDense: GenericIndexerBwdDense does not read index_q in data type %u",
                         static_cast<unsigned>(indexq_type));
    }
}
}  // namespace

bool GenericIndexerBwdDense::isApplicable(const IndexerBwdDenseProblem& problem) {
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

GenericIndexerBwdDense::GenericIndexerBwdDense(const IndexerBwdDenseProblem& problem)
    : index_q_(problem.getIndexQMemory()), weights_(problem.getWeightsMemory()), index_k_(problem.getIndexKMemory()),
      attn_score_(static_cast<const float*>(problem.getAttnScoreMemory())),
      attn_l1norm_(static_cast<const float*>(problem.getAttnL1NormMemory())),
      index_score_(static_cast<float*>(problem.getGradIndexScoreMemory())),
      index_lse_(static_cast<const float*>(problem.getIndexLseMemory())), dq_(problem.getDqMemory()),
      dw_(problem.getDwMemory()), dk_(problem.getDkMemory()), grad_loss_(problem.getGradLossMemory()),
      grad_loss_type_(problem.getGradLossDataType()), sm_scale_(problem.getSmScale()),
      loss_coeff_(problem.getLossCoeff()), batch_(problem.getBatch()),
      rows_(uint64_t(problem.getBatch()) * problem.getQueryLength()), query_length_(problem.getQueryLength()),
      key_length_(problem.getKeyLength()), heads_(problem.getHeads()), head_dim_(problem.getHeadDim()),
      ratio_(problem.getRatio()), indexq_type_(problem.getIndexQDataType()),
      weights_type_(problem.getWeightsDataType()), indexk_type_(problem.getIndexKDataType()) {}

void GenericIndexerBwdDense::execute(void*, uint64_t, hipStream_t stream) const {
    const GenericCall call{index_q_, weights_, index_k_,      attn_score_, attn_l1norm_,    index_score_, index_lse_,
                           dq_,      dw_,      dk_,           grad_loss_,  grad_loss_type_, sm_scale_,    loss_coeff_,
                           batch_,   rows_,    query_length_, key_length_, heads_,          head_dim_,    ratio_};

    launchGeneric(call, indexq_type_, weights_type_, indexk_type_, stream);
}

}  // namespace dsa
}  // namespace ftrain
