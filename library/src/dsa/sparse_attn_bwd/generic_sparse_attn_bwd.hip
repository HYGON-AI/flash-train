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
#include "flash_train/dsa/sparse_attn_bwd.hpp"
#include "flash_train/dsa/sparse_attn_bwd/generic_sparse_attn_bwd.hpp"

namespace ftrain {
namespace dsa {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* q;
    const void* kv;
    const void* dout;
    const float* lse;
    const float* attn_sink;
    const int* topk_indices;
    const int* topk_length;
    void* dq;
    void* dkv;
    float* dsink;
    float* mean;
    uint64_t tokens;
    uint64_t heads;
    uint64_t head_dim;
    uint64_t value_dim;
    uint64_t kv_tokens;
    uint64_t selection_width;
    uint64_t pairs;
    float scale;
};

// The head columns one lane accumulates for its wave; the narrowest wavefront's lanes make the limit the
// applicability check reads.
constexpr uint64_t kGenericHeadPerLane = 32;
// The kv rows a wave of the values kernel gathers, so the rows a block of the narrowest wavefronts takes.
constexpr unsigned kGenericRowsPerWave = 4;
// The boundary the workspace's means start at.
constexpr std::uintptr_t kGenericWorkspaceAlign = 16;

// A value in an output's storage.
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

// An entry's score, and its values' dot product with the pair's dout: each lane sums its share of the columns, the
// wave adds the shares, so every lane has both.
template<typename TQuery, typename TKv>
__device__ __forceinline__ void genericSparseAttnBwdMeasure(const GenericCall& call, const TQuery* query,
                                                            const TQuery* gradient, const TKv* key, unsigned lane,
                                                            unsigned lanes, float& score, float& dot) {
    float part = 0.0f, product = 0.0f;
    for (uint64_t d = lane; d < call.head_dim; d += lanes) {
        part += static_cast<float>(query[d]) * static_cast<float>(key[d]);
        if (d < call.value_dim) { product += static_cast<float>(gradient[d]) * static_cast<float>(key[d]); }
    }
    for (unsigned offset = lanes / 2; offset > 0; offset >>= 1) {
        part    += __shfl_xor(part, offset);
        product += __shfl_xor(product, offset);
    }
    score = part * call.scale;
    dot   = product;
}

// The entries of a token its length keeps, when it has one: all of them, or its first topk_length ones.
__device__ __forceinline__ uint64_t genericSparseAttnBwdValid(const GenericCall& call, uint64_t token) {
    if (call.topk_length == nullptr) { return call.selection_width; }
    const int64_t length = call.topk_length[token];
    if (length >= static_cast<int64_t>(call.selection_width)) { return call.selection_width; }
    return length > 0 ? static_cast<uint64_t>(length) : 0;
}

// Waves take (token, head) pairs in strides of the grid, one wave per pair. A wave walks the token's selected
// entries twice. First every valid entry's weight, from its score, the forward's lse and the sink, times its dot
// product with dout sums into the head's gradient under the softmax, which the workspace holds for the values
// kernel. Then each entry's score gradient, its weight times its dot product less that mean, goes with its key,
// scaled, to dq, which the lanes own by columns.
template<typename TQuery, typename TKv>
__global__ __launch_bounds__(kGenericThreads) void genericSparseAttnBwdQueryKernel(GenericCall call) {
    const auto* __restrict__ q    = static_cast<const TQuery*>(call.q);
    const auto* __restrict__ kv   = static_cast<const TKv*>(call.kv);
    const auto* __restrict__ dout = static_cast<const TQuery*>(call.dout);
    auto* __restrict__ dq         = static_cast<TQuery*>(call.dq);
    const unsigned lanes          = warpSize;
    const unsigned wave           = threadIdx.x / lanes;
    const unsigned lane           = threadIdx.x % lanes;

    for (uint64_t pair  = blockIdx.x * (kGenericThreads / lanes) + wave; pair < call.pairs;
         pair          += gridDim.x * (kGenericThreads / lanes)) {
        const uint64_t token   = pair / call.heads;
        const uint64_t head    = pair - token * call.heads;
        const TQuery* query    = q + pair * call.head_dim;
        const TQuery* gradient = dout + pair * call.value_dim;
        const int* entries     = call.topk_indices + token * call.selection_width;
        const uint64_t valid   = genericSparseAttnBwdValid(call, token);
        TQuery* row            = dq + pair * call.head_dim;
        for (uint64_t d = lane; d < call.head_dim; d += lanes) { row[d] = genericStored<TQuery>(0.0f); }
        // A head that attended to nothing has no gradient.
        const float lse = call.lse[pair];
        if (lse == -INFINITY) {
            call.mean[pair] = 0.0f;
            continue;
        }
        // The sink's weight beside the entries', whose weights sum to one by lse: the softmax shares them.
        const float sink_weight   = expf(call.attn_sink[head] - lse);
        const float entries_share = 1.0f / (1.0f + sink_weight);
        float mean                = 0.0f;
        for (uint64_t entry = 0; entry < valid; ++entry) {
            const int index = entries[entry];
            if (index < 0 || static_cast<uint64_t>(index) >= call.kv_tokens) { continue; }
            float score = 0.0f, dot = 0.0f;
            genericSparseAttnBwdMeasure(
                call, query, gradient, kv + static_cast<uint64_t>(index) * call.head_dim, lane, lanes, score, dot);
            mean += expf(score - lse) * entries_share * dot;
        }
        call.mean[pair] = mean;
        float own[kGenericHeadPerLane];
        for (float& value : own) { value = 0.0f; }
        for (uint64_t entry = 0; entry < valid; ++entry) {
            const int index = entries[entry];
            if (index < 0 || static_cast<uint64_t>(index) >= call.kv_tokens) { continue; }
            const TKv* key = kv + static_cast<uint64_t>(index) * call.head_dim;
            float score = 0.0f, dot = 0.0f;
            genericSparseAttnBwdMeasure(call, query, gradient, key, lane, lanes, score, dot);
            const float scaled = expf(score - lse) * entries_share * (dot - mean) * call.scale;
            for (uint64_t d = lane, owned = 0; d < call.head_dim; d += lanes, ++owned) {
                own[owned] += scaled * static_cast<float>(key[d]);
            }
        }
        for (uint64_t d = lane, owned = 0; d < call.head_dim; d += lanes, ++owned) {
            row[d] = genericStored<TQuery>(own[owned]);
        }
    }
}

// Waves take heads in strides of the grid, one wave per head, and walk the tokens in order: the sink's share of
// the softmax, which is the whole of it at an infinite sink, times each pair's gradient, negated, is dsink.
__global__ __launch_bounds__(kGenericThreads) void genericSparseAttnBwdSinkKernel(GenericCall call) {
    const unsigned lanes = warpSize;
    const unsigned wave  = threadIdx.x / lanes;
    if (threadIdx.x % lanes != 0) { return; }
    for (uint64_t head  = blockIdx.x * (kGenericThreads / lanes) + wave; head < call.heads;
         head          += gridDim.x * (kGenericThreads / lanes)) {
        const float sink = call.attn_sink[head];
        float sum        = 0.0f;
        for (uint64_t token = 0; token < call.tokens; ++token) {
            const uint64_t pair = token * call.heads + head;
            const float lse     = call.lse[pair];
            // A head that attended to nothing has no gradient.
            if (lse == -INFINITY) { continue; }
            const float weight  = expf(sink - lse);
            sum                -= (isinf(weight) ? 1.0f : weight / (1.0f + weight)) * call.mean[pair];
        }
        call.dsink[head] = sum;
    }
}

// Blocks take spans of kv rows in strides of the grid, a wave kGenericRowsPerWave of them, and walk the tokens in
// order, each token's selected entries row by row: of every wavefront of entries a wave asks which name its row and
// takes them in selection order. A hit's score and dot product come back as in the query kernel, for every head in
// turn; its score gradient, scaled, goes with the query to the row, and its weight with dout to the row's value
// columns. A row's gradient is one wave's own, gathered in one order.
template<typename TQuery, typename TKv>
__global__ __launch_bounds__(kGenericThreads) void genericSparseAttnBwdValuesKernel(GenericCall call) {
    const auto* __restrict__ q    = static_cast<const TQuery*>(call.q);
    const auto* __restrict__ kv   = static_cast<const TKv*>(call.kv);
    const auto* __restrict__ dout = static_cast<const TQuery*>(call.dout);
    auto* __restrict__ dkv        = static_cast<TKv*>(call.dkv);
    const unsigned lanes          = warpSize;
    const unsigned wave           = threadIdx.x / lanes;
    const unsigned lane           = threadIdx.x % lanes;
    const uint64_t span           = uint64_t(kGenericThreads / lanes) * kGenericRowsPerWave;

    for (uint64_t base = blockIdx.x * span; base < call.kv_tokens; base += gridDim.x * span) {
        float own[kGenericRowsPerWave][kGenericHeadPerLane];
        for (auto& row : own) {
            for (float& value : row) { value = 0.0f; }
        }
        for (uint64_t token = 0; token < call.tokens; ++token) {
            const int* entries   = call.topk_indices + token * call.selection_width;
            const uint64_t valid = genericSparseAttnBwdValid(call, token);
            for (unsigned r = 0; r < kGenericRowsPerWave; ++r) {
                const uint64_t at = base + wave * kGenericRowsPerWave + r;
                if (at >= call.kv_tokens) { break; }
                const TKv* key = kv + at * call.head_dim;
                for (uint64_t slot = 0; slot < valid; slot += lanes) {
                    const uint64_t entry = slot + lane;
                    const uint64_t taken = __ballot(entry < valid && static_cast<uint64_t>(entries[entry]) == at);
                    // The set bits from the first, each an entry naming the row.
                    for (uint64_t rest = taken; rest != 0; rest &= rest - 1) {
                        for (uint64_t head = 0; head < call.heads; ++head) {
                            const uint64_t pair    = token * call.heads + head;
                            const TQuery* query    = q + pair * call.head_dim;
                            const TQuery* gradient = dout + pair * call.value_dim;
                            float score = 0.0f, dot = 0.0f;
                            genericSparseAttnBwdMeasure(call, query, gradient, key, lane, lanes, score, dot);
                            const float lse = call.lse[pair];
                            // A head that attended to nothing adds nothing.
                            if (lse == -INFINITY) { continue; }
                            const float weight = expf(score - lse) / (1.0f + expf(call.attn_sink[head] - lse));
                            const float scaled = weight * (dot - call.mean[pair]) * call.scale;
                            for (uint64_t d = lane, owned = 0; d < call.head_dim; d += lanes, ++owned) {
                                float value = scaled * static_cast<float>(query[d]);
                                if (d < call.value_dim) { value += weight * static_cast<float>(gradient[d]); }
                                own[r][owned] += value;
                            }
                        }
                    }
                }
            }
        }
        for (unsigned r = 0; r < kGenericRowsPerWave; ++r) {
            const uint64_t at = base + wave * kGenericRowsPerWave + r;
            if (at >= call.kv_tokens) { break; }
            TKv* target = dkv + at * call.head_dim;
            for (uint64_t d = lane, owned = 0; d < call.head_dim; d += lanes, ++owned) {
                target[d] = genericStored<TKv>(own[r][owned]);
            }
        }
    }
}

template<typename TQuery, typename TKv, typename TOut>
void launch(const GenericCall& call, hipStream_t stream) {
    // A launch of no blocks fails.
    if (call.pairs > 0) {
        const unsigned blocks = static_cast<unsigned>(std::min(call.pairs, kGenericMaxBlocks));
        genericSparseAttnBwdQueryKernel<TQuery, TKv><<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    }
    if (call.heads > 0) {
        const unsigned waves  = kGenericThreads / 32;
        const unsigned blocks = static_cast<unsigned>(std::min((call.heads + waves - 1) / waves, kGenericMaxBlocks));
        genericSparseAttnBwdSinkKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    }
    if (call.kv_tokens > 0) {
        const unsigned span   = (kGenericThreads / 32) * kGenericRowsPerWave;
        const unsigned blocks = static_cast<unsigned>(std::min((call.kv_tokens + span - 1) / span, kGenericMaxBlocks));
        genericSparseAttnBwdValuesKernel<TQuery, TKv><<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    }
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
                         "DSASparseAttnBwd: GenericSparseAttnBwd does not read dout in data type %u",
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
                         "DSASparseAttnBwd: GenericSparseAttnBwd does not read kv in data type %u",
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
                         "DSASparseAttnBwd: GenericSparseAttnBwd does not read q in data type %u",
                         static_cast<unsigned>(query_type));
    }
}
}  // namespace

bool GenericSparseAttnBwd::isApplicable(const SparseAttnBwdProblem& problem) {
    for (const FTrainDataType type : {problem.getQueryDataType(), problem.getKvDataType(), problem.getOutDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    // dq is q's, dkv kv's and dout out's: each is written or read in that operand's own type.
    if (problem.getDqDataType() != problem.getQueryDataType() || problem.getDkvDataType() != problem.getKvDataType() ||
        problem.getDoutDataType() != problem.getOutDataType()) {
        return false;
    }
    // The narrowest wavefront's lanes hold the head columns a lane accumulates.
    if (problem.getHeadDim() > kGenericHeadPerLane * 32) { return false; }
    return true;
}

GenericSparseAttnBwd::GenericSparseAttnBwd(const SparseAttnBwdProblem& problem)
    : q_(problem.getQueryMemory()), kv_(problem.getKvMemory()), dout_(problem.getDoutMemory()),
      lse_(static_cast<const float*>(problem.getLseMemory())),
      attn_sink_(static_cast<const float*>(problem.getAttnSinkMemory())),
      topk_indices_(static_cast<const int*>(problem.getTopkIndicesMemory())),
      topk_length_(static_cast<const int*>(problem.getTopkLengthMemory())), dq_(problem.getDqMemory()),
      dkv_(problem.getDkvMemory()), dsink_(static_cast<float*>(problem.getDsinkMemory())), tokens_(problem.getTokens()),
      heads_(problem.getHeads()), head_dim_(problem.getHeadDim()), value_dim_(problem.getValueDim()),
      kv_tokens_(problem.getKvTokens()), selection_width_(problem.getSelectionWidth()),
      pairs_(static_cast<uint64_t>(problem.getTokens()) * problem.getHeads()), scale_(problem.getSoftmaxScale()),
      query_type_(problem.getQueryDataType()), kv_type_(problem.getKvDataType()), out_type_(problem.getOutDataType()),
      workspace_bytes_(pairs_ * sizeof(float) + kGenericWorkspaceAlign) {}

uint64_t GenericSparseAttnBwd::getRequiredWorkspaceBytes() const { return workspace_bytes_; }

void GenericSparseAttnBwd::execute(void* workspace, uint64_t, hipStream_t stream) const {
    // The workspace is aligned only as far as its allocator: the means start at its first 16-byte boundary.
    float* const mean =
        reinterpret_cast<float*>((reinterpret_cast<std::uintptr_t>(workspace) + kGenericWorkspaceAlign - 1) &
                                 ~std::uintptr_t{kGenericWorkspaceAlign - 1});
    const GenericCall call{q_,
                           kv_,
                           dout_,
                           lse_,
                           attn_sink_,
                           topk_indices_,
                           topk_length_,
                           dq_,
                           dkv_,
                           dsink_,
                           mean,
                           tokens_,
                           heads_,
                           head_dim_,
                           value_dim_,
                           kv_tokens_,
                           selection_width_,
                           pairs_,
                           scale_};
    launchGeneric(call, query_type_, kv_type_, out_type_, stream);
}

}  // namespace dsa
}  // namespace ftrain
