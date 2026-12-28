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
#include "flash_train/dsa/indexer_fwd.hpp"
#include "flash_train/dsa/indexer_fwd/generic_indexer_fwd.hpp"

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
    float* scores;
    uint64_t rows;
    uint64_t query_length;
    uint64_t key_length;
    uint64_t heads;
    uint64_t head_dim;
    uint64_t ratio;
    float scale;
};

// Blocks of kGenericThreads take (batch, query) rows in strides of the grid, and a row gets one wave
// per key inside its ratio-causal range: the lanes share the head dimension and add their parts up.
template<typename TQuery, typename TKey, typename TWeight>
__global__ __launch_bounds__(kGenericThreads) void genericIndexerFwdKernel(GenericCall call) {
    const auto* __restrict__ q = static_cast<const TQuery*>(call.q);
    const auto* __restrict__ k = static_cast<const TKey*>(call.k);
    const auto* __restrict__ w = static_cast<const TWeight*>(call.w);
    auto* __restrict__ scores  = call.scores;

    for (uint64_t row = blockIdx.x; row < call.rows; row += gridDim.x) {
        const uint64_t batch    = row / call.query_length;
        const uint64_t position = row - batch * call.query_length;
        uint64_t limit          = (position + 1) / call.ratio;
        if (limit > call.key_length) { limit = call.key_length; }

        const unsigned lanes = warpSize;
        const unsigned wave  = threadIdx.x / lanes;
        const unsigned lane  = threadIdx.x % lanes;
        for (uint64_t key = wave; key < limit; key += kGenericThreads / lanes) {
            const TKey* keys = k + (batch * call.key_length + key) * call.head_dim;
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
            if (lane == 0) { scores[row * call.key_length + key] = score; }
        }
        // Past the range a key is masked out.
        for (uint64_t key = limit + threadIdx.x; key < call.key_length; key += kGenericThreads) {
            scores[row * call.key_length + key] = -INFINITY;
        }
    }
}

template<typename TQuery, typename TKey, typename TWeight>
void launch(const GenericCall& call, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(std::min(call.rows, kGenericMaxBlocks));
    genericIndexerFwdKernel<TQuery, TKey, TWeight><<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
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
                         "DSAIndexerFwd: GenericIndexerFwd does not read w in data type %u",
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
                         "DSAIndexerFwd: GenericIndexerFwd does not read k in data type %u",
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
                         "DSAIndexerFwd: GenericIndexerFwd does not read q in data type %u",
                         static_cast<unsigned>(query_type));
    }
}
}  // namespace

bool GenericIndexerFwd::isApplicable(const IndexerFwdProblem& problem) {
    for (const FTrainDataType type :
         {problem.getQueryDataType(), problem.getKeyDataType(), problem.getWeightsDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    return true;
}

GenericIndexerFwd::GenericIndexerFwd(const IndexerFwdProblem& problem)
    : q_(problem.getQueryMemory()), k_(problem.getKeyMemory()), w_(problem.getWeightsMemory()),
      scores_(static_cast<float*>(problem.getScoresMemory())), query_length_(problem.getQueryLength()),
      key_length_(problem.getKeyLength()), heads_(problem.getQueryHeads()), head_dim_(problem.getHeadDim()),
      ratio_(static_cast<uint64_t>(problem.getRatio())), scale_(problem.getSmScale()),
      query_type_(problem.getQueryDataType()), key_type_(problem.getKeyDataType()),
      weights_type_(problem.getWeightsDataType()),
      rows_(static_cast<uint64_t>(problem.getBatch()) * problem.getQueryLength()) {}

void GenericIndexerFwd::execute(void*, uint64_t, hipStream_t stream) const {
    // A launch of no blocks fails.
    if (rows_ == 0) { return; }
    const GenericCall call{q_, k_, w_, scores_, rows_, query_length_, key_length_, heads_, head_dim_, ratio_, scale_};
    launchGeneric(call, query_type_, key_type_, weights_type_, stream);
}

}  // namespace dsa
}  // namespace ftrain
