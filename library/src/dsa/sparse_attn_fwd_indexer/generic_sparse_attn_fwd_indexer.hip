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
#include "flash_train/dsa/sparse_attn_fwd_indexer.hpp"
#include "flash_train/dsa/sparse_attn_fwd_indexer/generic_sparse_attn_fwd_indexer.hpp"

namespace ftrain {
namespace dsa {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* q;
    const void* kv;
    const float* attn_sink;
    const int* topk_indices;
    const int* topk_length;
    void* out;
    float* lse;
    float* max_logits;
    float* lse_indexer;
    uint64_t rows;
    uint64_t tokens;
    uint64_t heads;
    uint64_t head_dim;
    uint64_t value_dim;
    uint64_t kv_tokens;
    uint64_t selection_width;
    uint64_t indexer_topk;
    float scale;
};

// The value columns one lane accumulates for its wave; the narrowest wavefront's lanes make the limit the
// applicability check reads.
constexpr uint64_t kGenericValuePerLane = 32;

// A value in the output's storage.
template<typename TOut>
__device__ __forceinline__ TOut genericStored(float value) {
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

// Blocks of kGenericThreads take (token, head) pairs in strides of the grid, one wave per pair. A wave walks the
// token's selected entries with an online softmax over the valid ones, each lane accumulating its share of the
// value columns; the sink joins only when the values are normalized, and lse stays the entries' own. The lanes
// share the head dimension and the value dimension.
template<typename TQuery, typename TKv, typename TOut>
__global__ __launch_bounds__(kGenericThreads) void genericSparseAttnFwdIndexerKernel(GenericCall call) {
    const auto* __restrict__ q  = static_cast<const TQuery*>(call.q);
    const auto* __restrict__ kv = static_cast<const TKv*>(call.kv);
    auto* __restrict__ out      = static_cast<TOut*>(call.out);
    const unsigned lanes        = warpSize;
    const unsigned wave         = threadIdx.x / lanes;
    const unsigned lane         = threadIdx.x % lanes;

    for (uint64_t pair  = blockIdx.x * (kGenericThreads / lanes) + wave; pair < call.rows;
         pair          += gridDim.x * (kGenericThreads / lanes)) {
        const uint64_t token = pair / call.heads;
        const uint64_t head  = pair - token * call.heads;
        const TQuery* query  = q + pair * call.head_dim;
        const int* entries   = call.topk_indices + token * call.selection_width;
        // The entries the token's length keeps, when it has one: all of them, or its first topk_length ones.
        uint64_t valid = call.selection_width;
        if (call.topk_length != nullptr) {
            const int64_t length = call.topk_length[token];
            if (length < static_cast<int64_t>(valid)) { valid = length > 0 ? static_cast<uint64_t>(length) : 0; }
        }

        float accumulator[kGenericValuePerLane];
        for (float& value : accumulator) { value = 0.0f; }
        float maximum         = -INFINITY;
        float sum             = 0.0f;
        float indexer_maximum = -INFINITY;
        float indexer_sum     = 0.0f;
        const float sink      = call.attn_sink[head];

        for (uint64_t entry = 0; entry < valid; ++entry) {
            const int index = entries[entry];
            if (index < 0 || static_cast<uint64_t>(index) >= call.kv_tokens) { continue; }
            const TKv* key = kv + static_cast<uint64_t>(index) * call.head_dim;
            float part     = 0.0f;
            for (uint64_t d = lane; d < call.head_dim; d += lanes) {
                part += static_cast<float>(query[d]) * static_cast<float>(key[d]);
            }
            for (unsigned offset = lanes / 2; offset > 0; offset >>= 1) { part += __shfl_xor(part, offset); }
            const float score = part * call.scale;
            // A greater maximum rescales what the smaller one accumulated.
            const float next = fmaxf(maximum, score);
            if (next > maximum) {
                const float correction  = expf(maximum - next);
                sum                    *= correction;
                for (float& value : accumulator) { value *= correction; }
                maximum = next;
            }
            const float weight  = expf(score - maximum);
            sum                += weight;
            // An entry's values are the leading value_dim elements of its key row.
            for (uint64_t column = lane; column < call.value_dim; column += lanes) {
                accumulator[column / lanes] += weight * static_cast<float>(key[column]);
            }
            // The indexer region keeps statistics of its own.
            if (call.lse_indexer != nullptr && entry < call.indexer_topk) {
                const float indexer_next = fmaxf(indexer_maximum, score);
                if (indexer_next > indexer_maximum) {
                    indexer_sum     *= expf(indexer_maximum - indexer_next);
                    indexer_maximum  = indexer_next;
                }
                indexer_sum += expf(score - indexer_maximum);
            }
        }

        // The sink joins the softmax here and nowhere else: lse stays the entries' own.
        float scale = 0.0f;
        if (sink != sink || sum != sum) {
            scale = NAN;
        } else if (isinf(sink) && sink > 0.0f) {
            scale = 0.0f;
        } else if (sum > 0.0f) {
            const float merged_maximum = fmaxf(maximum, sink);
            const float entries_part   = expf(maximum - merged_maximum);
            const float sink_part      = sink > -INFINITY ? expf(sink - merged_maximum) : 0.0f;
            scale                      = entries_part / (sum * entries_part + sink_part + 1e-30f);
        }
        for (uint64_t column = lane; column < call.value_dim; column += lanes) {
            out[pair * call.value_dim + column] = genericStored<TOut>(accumulator[column / lanes] * scale);
        }
        if (lane == 0) {
            call.lse[pair] = sum > 0.0f ? maximum + logf(sum) : (sum != sum ? NAN : -INFINITY);
            if (call.max_logits != nullptr) { call.max_logits[pair] = maximum; }
            if (call.lse_indexer != nullptr) {
                const float indexer_merged = fmaxf(indexer_maximum, sink);
                const float indexer_mass =
                    expf(indexer_maximum - indexer_merged) * indexer_sum + expf(sink - indexer_merged);
                call.lse_indexer[pair] = indexer_mass > 0.0f ? indexer_merged + logf(indexer_mass + 1e-30f) : -INFINITY;
            }
        }
    }
}

template<typename TQuery, typename TKv, typename TOut>
void launch(const GenericCall& call, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(std::min(call.rows, kGenericMaxBlocks));
    genericSparseAttnFwdIndexerKernel<TQuery, TKv, TOut><<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    FTRAIN_CHECK_HIP(hipGetLastError);
}

template<typename TQuery, typename TKv>
void launchForOuts(const GenericCall& call, FTrainDataType type, hipStream_t stream) {
    switch (type) {
        case FTRAIN_DATA_TYPE_FP32: launch<TQuery, TKv, float>(call, stream); return;
        case FTRAIN_DATA_TYPE_FP16: launch<TQuery, TKv, __half>(call, stream); return;
        case FTRAIN_DATA_TYPE_BF16: launch<TQuery, TKv, __hip_bfloat16>(call, stream); return;
        default:
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "DSASparseAttnFwdIndexer: GenericSparseAttnFwdIndexer does not read out in data type %u",
                         static_cast<unsigned>(type));
    }
}

template<typename TQuery>
void launchForKvs(const GenericCall& call, FTrainDataType kv_type, FTrainDataType out_type, hipStream_t stream) {
    switch (kv_type) {
        case FTRAIN_DATA_TYPE_FP32: launchForOuts<TQuery, float>(call, out_type, stream); return;
        case FTRAIN_DATA_TYPE_FP16: launchForOuts<TQuery, __half>(call, out_type, stream); return;
        case FTRAIN_DATA_TYPE_BF16: launchForOuts<TQuery, __hip_bfloat16>(call, out_type, stream); return;
        default:
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "DSASparseAttnFwdIndexer: GenericSparseAttnFwdIndexer does not read kv in data type %u",
                         static_cast<unsigned>(kv_type));
    }
}

void launchGeneric(const GenericCall& call, FTrainDataType query_type, FTrainDataType kv_type, FTrainDataType out_type,
                   hipStream_t stream) {
    switch (query_type) {
        case FTRAIN_DATA_TYPE_FP32: launchForKvs<float>(call, kv_type, out_type, stream); return;
        case FTRAIN_DATA_TYPE_FP16: launchForKvs<__half>(call, kv_type, out_type, stream); return;
        case FTRAIN_DATA_TYPE_BF16: launchForKvs<__hip_bfloat16>(call, kv_type, out_type, stream); return;
        default:
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "DSASparseAttnFwdIndexer: GenericSparseAttnFwdIndexer does not read q in data type %u",
                         static_cast<unsigned>(query_type));
    }
}
}  // namespace

bool GenericSparseAttnFwdIndexer::isApplicable(const SparseAttnFwdIndexerProblem& problem) {
    for (const FTrainDataType type : {problem.getQueryDataType(), problem.getKvDataType(), problem.getOutDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    // The narrowest wavefront's lanes hold the value columns a wave accumulates.
    if (problem.getValueDim() > kGenericValuePerLane * 32) { return false; }
    return true;
}

GenericSparseAttnFwdIndexer::GenericSparseAttnFwdIndexer(const SparseAttnFwdIndexerProblem& problem)
    : q_(problem.getQueryMemory()), kv_(problem.getKvMemory()),
      attn_sink_(static_cast<const float*>(problem.getAttnSinkMemory())),
      topk_indices_(static_cast<const int*>(problem.getTopkIndicesMemory())),
      topk_length_(static_cast<const int*>(problem.getTopkLengthMemory())), out_(problem.getOutMemory()),
      lse_(static_cast<float*>(problem.getLseMemory())), max_logits_(static_cast<float*>(problem.getMaxLogitsMemory())),
      lse_indexer_(static_cast<float*>(problem.getLseIndexerMemory())), tokens_(problem.getTokens()),
      heads_(problem.getHeads()), head_dim_(problem.getHeadDim()), value_dim_(problem.getValueDim()),
      kv_tokens_(problem.getKvTokens()), selection_width_(problem.getSelectionWidth()),
      indexer_topk_(static_cast<uint64_t>(problem.getIndexerTopk())), scale_(problem.getSoftmaxScale()),
      query_type_(problem.getQueryDataType()), kv_type_(problem.getKvDataType()), out_type_(problem.getOutDataType()),
      rows_(static_cast<uint64_t>(problem.getTokens()) * problem.getHeads()) {}

void GenericSparseAttnFwdIndexer::execute(void*, uint64_t, hipStream_t stream) const {
    // A launch of no blocks fails.
    if (rows_ == 0) { return; }
    const GenericCall call{q_,
                           kv_,
                           attn_sink_,
                           topk_indices_,
                           topk_length_,
                           out_,
                           lse_,
                           max_logits_,
                           lse_indexer_,
                           rows_,
                           tokens_,
                           heads_,
                           head_dim_,
                           value_dim_,
                           kv_tokens_,
                           selection_width_,
                           indexer_topk_,
                           scale_};
    launchGeneric(call, query_type_, kv_type_, out_type_, stream);
}

}  // namespace dsa
}  // namespace ftrain
