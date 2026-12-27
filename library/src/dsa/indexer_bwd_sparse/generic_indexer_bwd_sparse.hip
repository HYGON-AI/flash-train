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
#include "flash_train/dsa/indexer_bwd_sparse.hpp"
#include "flash_train/dsa/indexer_bwd_sparse/generic_indexer_bwd_sparse.hpp"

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
    float* target;
    const float* predict;
    const int* topk_indices;
    void* dq;
    void* dw;
    void* dk;
    const void* grad_loss;
    FTrainDataType grad_loss_type;
    float sm_scale;
    float loss_coeff;
    bool topk_indices_global;
    uint64_t batch;
    uint64_t rows;
    uint64_t query_length;
    uint64_t key_length;
    uint64_t heads;
    uint64_t head_dim;
    uint64_t selection_width;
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
// The head's columns a lane accumulates for its wave; the narrowest wavefront's 32 lanes make 512 the limit.
constexpr unsigned kGenericHeadPerLane = 16;
// The threads that sum a query row's terms, as develop's kernels do: each its share of the row's entries, their
// shares added in ascending order.
constexpr unsigned kGenericSumThreads = 128;
// The key rows a wave of the keys kernel gathers, so the rows a block of the narrowest wavefronts takes.
constexpr unsigned kGenericKeysPerWave = 4;
// One query row's score gradient, in place over the row's selected entries, every one of them whatever key it
// names: under each entry the target floored at exp(-100) and gated by the forward's probability, negated and scaled
// by the loss's scale, is the row's sum; an entry's gradient is its own negated term less its probability times that
// sum. Every entry is read before any is written.
__device__ __forceinline__ void genericIndexerBwdSparseScoreGradient(const GenericCall& call, uint64_t row) {
    float* target        = call.target + row * call.selection_width;
    const float* predict = call.predict + row * call.selection_width;
    const float c =
        (call.loss_coeff / static_cast<float>(call.rows)) * genericGradLoss(call.grad_loss, call.grad_loss_type);
    const float eps = expf(-100.0f);
    __shared__ float red[kGenericSumThreads];
    if (threadIdx.x < kGenericSumThreads) {
        float local = 0.0f;
        for (uint64_t pos = threadIdx.x; pos < call.selection_width; pos += kGenericSumThreads) {
            const float effective  = target[pos] < eps ? eps : target[pos];
            const float pp         = predict[pos];
            const float gate       = pp >= eps ? 1.0f : 0.0f;
            local                 += -effective * gate * c;
        }
        red[threadIdx.x] = local;
    }
    __syncthreads();
    // Every thread adds the shares in the same order, so all write the same sum into every entry.
    float sum = 0.0f;
    for (unsigned thread = 0; thread < kGenericSumThreads; ++thread) { sum += red[thread]; }
    __syncthreads();
    for (uint64_t pos = threadIdx.x; pos < call.selection_width; pos += kGenericThreads) {
        const float effective = target[pos] < eps ? eps : target[pos];
        const float pp        = predict[pos];
        const float gate      = pp >= eps ? 1.0f : 0.0f;
        target[pos]           = -effective * gate * c - pp * sum;
    }
    __syncthreads();
}

// Blocks of kGenericThreads take query rows in strides of the grid: the row's score gradient first, then a wave a
// head over the row's selected entries, each lane accumulating a share of the head's columns.
template<typename TQuery, typename TWeight, typename TKey>
__global__ __launch_bounds__(kGenericThreads) void genericIndexerBwdSparseQueryKernel(GenericCall call) {
    const unsigned lanes = warpSize;
    const unsigned wave  = threadIdx.x / lanes;
    const unsigned lane  = threadIdx.x % lanes;
    const unsigned waves = kGenericThreads / lanes;
    // The keys an entry may name: those of the row's batch entry, or of the whole batch.
    const uint64_t keys = call.topk_indices_global ? call.batch * call.key_length : call.key_length;
    for (uint64_t row = blockIdx.x; row < call.rows; row += gridDim.x) {
        genericIndexerBwdSparseScoreGradient(call, row);
        const int* entries = call.topk_indices + row * call.selection_width;
        // The gradient the row's kernel wrote in place over the targets.
        const float* gradient  = call.target + row * call.selection_width;
        const TQuery* query    = static_cast<const TQuery*>(call.index_q) + row * call.heads * call.head_dim;
        const TWeight* weights = static_cast<const TWeight*>(call.weights) + row * call.heads;
        const TKey* key_base =
            static_cast<const TKey*>(call.index_k) +
            (call.topk_indices_global ? 0 : (row / call.query_length) * call.key_length * call.head_dim);
        TQuery* dq  = static_cast<TQuery*>(call.dq) + row * call.heads * call.head_dim;
        TWeight* dw = static_cast<TWeight*>(call.dw) + row * call.heads;
        for (uint64_t head = wave; head < call.heads; head += waves) {
            const TQuery* queries = query + head * call.head_dim;
            const float weight    = static_cast<float>(weights[head]);
            float own[kGenericHeadPerLane];
            float weight_gradient = 0.0f;
            for (uint64_t owned = 0; owned < kGenericHeadPerLane; ++owned) { own[owned] = 0.0f; }
            for (uint64_t pos = 0; pos < call.selection_width; ++pos) {
                // An entry naming no key of the range stages a zero key, as develop's kernels do: nothing to add.
                if (static_cast<uint64_t>(entries[pos]) >= keys) { continue; }
                const float share = gradient[pos];
                const TKey* key   = key_base + static_cast<uint64_t>(entries[pos]) * call.head_dim;
                float part        = 0.0f;
                for (uint64_t d = lane; d < call.head_dim; d += lanes) {
                    part += static_cast<float>(queries[d]) * static_cast<float>(key[d]);
                }
                for (unsigned offset = lanes / 2; offset > 0; offset >>= 1) { part += __shfl_xor(part, offset); }
                const float scaled  = part * call.sm_scale;
                const float relu    = scaled < 0.0f ? 0.0f : scaled;
                const float a       = share * weight * (scaled > 0.0f ? 1.0f : 0.0f);
                weight_gradient    += share * relu;
                for (uint64_t d = lane, owned = 0; d < call.head_dim; d += lanes, ++owned) {
                    own[owned] += a * static_cast<float>(key[d]);
                }
            }
            for (uint64_t d = lane, owned = 0; d < call.head_dim; d += lanes, ++owned) {
                dq[head * call.head_dim + d] = genericStored<TQuery>(call.sm_scale * own[owned]);
            }
            dw[head] = genericStored<TWeight>(weight_gradient);
        }
    }
}

// Waves take spans of key rows in strides of the grid, kGenericKeysPerWave of them, and walk the rows in order: those
// of the key's batch entry, or every row when the selection names keys of the whole batch. Of every wavefront of
// entries a wave asks which names its key, and takes them in selection order: a hit's dot comes back as in the query
// kernel, for every head in turn, and the entry's gradient, scaled, goes with the query to the key's row. A key's
// gradient is one wave's own, gathered in one order.
template<typename TQuery, typename TWeight, typename TKey>
__global__ __launch_bounds__(kGenericThreads) void genericIndexerBwdSparseKeysKernel(GenericCall call) {
    const unsigned lanes = warpSize;
    const unsigned wave  = threadIdx.x / lanes;
    const unsigned lane  = threadIdx.x % lanes;
    const uint64_t keys  = call.batch * call.key_length;
    const uint64_t span  = uint64_t(kGenericThreads / lanes) * kGenericKeysPerWave;
    const TQuery* q      = static_cast<const TQuery*>(call.index_q);
    const TWeight* w     = static_cast<const TWeight*>(call.weights);
    auto* dk             = static_cast<TKey*>(call.dk);

    for (uint64_t base = blockIdx.x * span; base < keys; base += gridDim.x * span) {
        float own[kGenericKeysPerWave][kGenericHeadPerLane];
        for (auto& key : own) {
            for (float& value : key) { value = 0.0f; }
        }
        for (unsigned r = 0; r < kGenericKeysPerWave; ++r) {
            const uint64_t at = base + wave * kGenericKeysPerWave + r;
            if (at >= keys) { break; }
            const uint64_t first = call.topk_indices_global ? 0 : (at / call.key_length) * call.query_length;
            const uint64_t last  = call.topk_indices_global ? call.rows : first + call.query_length;
            // What an entry naming this key holds: its number in the whole batch, or in its batch entry.
            const uint64_t named = call.topk_indices_global ? at : at - (at / call.key_length) * call.key_length;
            const TKey* key      = static_cast<const TKey*>(call.index_k) + at * call.head_dim;
            for (uint64_t row = first; row < last; ++row) {
                const int* entries = call.topk_indices + row * call.selection_width;
                for (uint64_t slot = 0; slot < call.selection_width; slot += lanes) {
                    const uint64_t entry = slot + lane;
                    const uint64_t taken =
                        __ballot(entry < call.selection_width && static_cast<uint64_t>(entries[entry]) == named);
                    // The set bits from the first, each an entry naming the key.
                    for (uint64_t rest = taken; rest != 0; rest &= rest - 1) {
                        const uint64_t pos =
                            slot + static_cast<uint64_t>(__ffsll(static_cast<unsigned long long>(rest))) - 1;
                        // The gradient the query kernel wrote in place over the target.
                        const float share      = call.target[row * call.selection_width + pos];
                        const TQuery* query    = q + row * call.heads * call.head_dim;
                        const TWeight* weights = w + row * call.heads;
                        for (uint64_t head = 0; head < call.heads; ++head) {
                            const TQuery* queries = query + head * call.head_dim;
                            float part            = 0.0f;
                            for (uint64_t d = lane; d < call.head_dim; d += lanes) {
                                part += static_cast<float>(queries[d]) * static_cast<float>(key[d]);
                            }
                            for (unsigned offset = lanes / 2; offset > 0; offset >>= 1) {
                                part += __shfl_xor(part, offset);
                            }
                            const float scaled = part * call.sm_scale;
                            const float a = share * static_cast<float>(weights[head]) * (scaled > 0.0f ? 1.0f : 0.0f);
                            for (uint64_t d = lane, owned = 0; d < call.head_dim; d += lanes, ++owned) {
                                own[r][owned] += a * static_cast<float>(queries[d]);
                            }
                        }
                    }
                }
            }
        }
        for (unsigned r = 0; r < kGenericKeysPerWave; ++r) {
            const uint64_t at = base + wave * kGenericKeysPerWave + r;
            if (at >= keys) { break; }
            TKey* target = dk + at * call.head_dim;
            for (uint64_t d = lane, owned = 0; d < call.head_dim; d += lanes, ++owned) {
                target[d] = genericStored<TKey>(call.sm_scale * own[r][owned]);
            }
        }
    }
}

template<typename TQuery, typename TWeight, typename TKey>
void launch(const GenericCall& call, hipStream_t stream) {
    // A launch of no blocks fails.
    if (call.rows > 0) {
        const unsigned blocks = static_cast<unsigned>(std::min(call.rows, kGenericMaxBlocks));
        genericIndexerBwdSparseQueryKernel<TQuery, TWeight, TKey><<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    }
    const uint64_t keys = call.batch * call.key_length;
    if (keys > 0) {
        const uint64_t span   = uint64_t(kGenericThreads / 32) * kGenericKeysPerWave;
        const unsigned blocks = static_cast<unsigned>(std::min((keys + span - 1) / span, kGenericMaxBlocks));
        genericIndexerBwdSparseKeysKernel<TQuery, TWeight, TKey><<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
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
                         "DSAIndexerBwdSparse: GenericIndexerBwdSparse does not read index_k in data type %u",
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
                         "DSAIndexerBwdSparse: GenericIndexerBwdSparse does not read weights in data type %u",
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
                         "DSAIndexerBwdSparse: GenericIndexerBwdSparse does not read index_q in data type %u",
                         static_cast<unsigned>(indexq_type));
    }
}
}  // namespace

bool GenericIndexerBwdSparse::isApplicable(const IndexerBwdSparseProblem& problem) {
    for (const FTrainDataType type :
         {problem.getIndexQDataType(), problem.getWeightsDataType(), problem.getIndexKDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    // grad_loss is read in BF16 or FP32; dq, dw and dk store in their inputs' dtypes; the gradient goes
    // over the targets in place, as the kernels write them; a head's columns are split among a wave's lanes.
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

GenericIndexerBwdSparse::GenericIndexerBwdSparse(const IndexerBwdSparseProblem& problem)
    : index_q_(problem.getIndexQMemory()), weights_(problem.getWeightsMemory()), index_k_(problem.getIndexKMemory()),
      target_(static_cast<float*>(problem.getAttnScoreMemory())),
      predict_(static_cast<const float*>(problem.getIndexScoreMemory())),
      topk_indices_(static_cast<const int*>(problem.getTopkIndicesMemory())), dq_(problem.getDqMemory()),
      dw_(problem.getDwMemory()), dk_(problem.getDkMemory()), grad_loss_(problem.getGradLossMemory()),
      grad_loss_type_(problem.getGradLossDataType()), sm_scale_(problem.getSmScale()),
      loss_coeff_(problem.getLossCoeff()), topk_indices_global_(problem.getTopkIndicesGlobal()),
      batch_(problem.getBatch()), rows_(static_cast<uint64_t>(problem.getBatch()) * problem.getQueryLength()),
      query_length_(problem.getQueryLength()), key_length_(problem.getKeyLength()), heads_(problem.getHeads()),
      head_dim_(problem.getHeadDim()), selection_width_(problem.getSelectionWidth()),
      indexq_type_(problem.getIndexQDataType()), weights_type_(problem.getWeightsDataType()),
      indexk_type_(problem.getIndexKDataType()) {}

void GenericIndexerBwdSparse::execute(void*, uint64_t, hipStream_t stream) const {
    const GenericCall call{
        index_q_, weights_, index_k_,      target_,         predict_,  topk_indices_, dq_,
        dw_,      dk_,      grad_loss_,    grad_loss_type_, sm_scale_, loss_coeff_,   topk_indices_global_,
        batch_,   rows_,    query_length_, key_length_,     heads_,    head_dim_,     selection_width_};

    launchGeneric(call, indexq_type_, weights_type_, indexk_type_, stream);
}

}  // namespace dsa
}  // namespace ftrain
