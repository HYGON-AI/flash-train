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
#include "flash_train/dsa/dense_attn_score.hpp"
#include "flash_train/dsa/dense_attn_score/generic_dense_attn_score.hpp"

namespace ftrain {
namespace dsa {

namespace {

constexpr unsigned kGenericThreads   = 256;
constexpr uint64_t kGenericMaxBlocks = 65535;

// What the generic kernels read of one call.
struct GenericCall final {
    const void* q;
    const void* k;
    const float* lse;
    float* out;
    float* denom;
    uint64_t rows;
    uint64_t query_length;
    uint64_t key_length;
    uint64_t heads;
    uint64_t head_dim;
    uint64_t ratio;
    float scale;
};

// Blocks of kGenericThreads take (batch, query) rows in strides of the grid, and a row gets one wave
// per key inside its ratio-causal range: the lanes share the head dimension. A key past the range is
// masked out.
template<typename TQuery, typename TKey>
__global__ __launch_bounds__(kGenericThreads) void genericDenseAttnScoreKernel(GenericCall call) {
    const auto* __restrict__ q = static_cast<const TQuery*>(call.q);
    const auto* __restrict__ k = static_cast<const TKey*>(call.k);
    auto* __restrict__ out     = call.out;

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
                score += expf(part * call.scale - call.lse[row * call.heads + head]);
            }
            if (lane == 0) { out[row * call.key_length + key] = score; }
        }
        // Past the range a key is masked out.
        for (uint64_t key = limit + threadIdx.x; key < call.key_length; key += kGenericThreads) {
            out[row * call.key_length + key] = -INFINITY;
        }
    }
}

// Blocks of kGenericThreads take rows in strides of the grid: a block sums a row's scores into its denominator.
__global__ __launch_bounds__(kGenericThreads) void genericDenseAttnScoreRowSumKernel(GenericCall call) {
    __shared__ float reduction[kGenericThreads];
    for (uint64_t row = blockIdx.x; row < call.rows; row += gridDim.x) {
        const uint64_t batch    = row / call.query_length;
        const uint64_t position = row - batch * call.query_length;
        uint64_t limit          = (position + 1) / call.ratio;
        if (limit > call.key_length) { limit = call.key_length; }
        const float* scores = call.out + row * call.key_length;

        float sum = 0.0f;
        for (uint64_t key = threadIdx.x; key < limit; key += kGenericThreads) { sum += scores[key]; }
        reduction[threadIdx.x] = sum;
        __syncthreads();
        for (unsigned stride = kGenericThreads / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) { reduction[threadIdx.x] += reduction[threadIdx.x + stride]; }
            __syncthreads();
        }
        if (threadIdx.x == 0) { call.denom[row] = reduction[0]; }
        // No thread starts the next row's sum while one still reads this one's.
        __syncthreads();
    }
}

template<typename TQuery, typename TKey>
void launch(const GenericCall& call, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(std::min(call.rows, kGenericMaxBlocks));
    genericDenseAttnScoreKernel<TQuery, TKey><<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    genericDenseAttnScoreRowSumKernel<<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
    FTRAIN_CHECK_HIP(hipGetLastError);
}

template<typename TQuery>
void launchForKeys(const GenericCall& call, FTrainDataType type, hipStream_t stream) {
    switch (type) {
        case FTRAIN_DATA_TYPE_FP32: launch<TQuery, float>(call, stream); return;
        case FTRAIN_DATA_TYPE_FP16: launch<TQuery, __half>(call, stream); return;
        case FTRAIN_DATA_TYPE_BF16: launch<TQuery, __hip_bfloat16>(call, stream); return;
        default:
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "DSADenseAttnScore: GenericDenseAttnScore does not read k in data type %u",
                         static_cast<unsigned>(type));
    }
}

void launchGeneric(const GenericCall& call, FTrainDataType query_type, FTrainDataType key_type, hipStream_t stream) {
    switch (query_type) {
        case FTRAIN_DATA_TYPE_FP32: launchForKeys<float>(call, key_type, stream); return;
        case FTRAIN_DATA_TYPE_FP16: launchForKeys<__half>(call, key_type, stream); return;
        case FTRAIN_DATA_TYPE_BF16: launchForKeys<__hip_bfloat16>(call, key_type, stream); return;
        default:
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                         "DSADenseAttnScore: GenericDenseAttnScore does not read q in data type %u",
                         static_cast<unsigned>(query_type));
    }
}
}  // namespace

bool GenericDenseAttnScore::isApplicable(const DenseAttnScoreProblem& problem) {
    for (const FTrainDataType type : {problem.getQueryDataType(), problem.getKeyDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    return true;
}

GenericDenseAttnScore::GenericDenseAttnScore(const DenseAttnScoreProblem& problem)
    : q_(problem.getQueryMemory()), k_(problem.getKeyMemory()), lse_(static_cast<const float*>(problem.getLseMemory())),
      out_(static_cast<float*>(problem.getOutMemory())), denom_(static_cast<float*>(problem.getDenomMemory())),
      query_length_(problem.getQueryLength()), key_length_(problem.getKeyLength()), heads_(problem.getQueryHeads()),
      head_dim_(problem.getHeadDim()), ratio_(static_cast<uint64_t>(problem.getRatio())),
      scale_(problem.getSoftmaxScale()), query_type_(problem.getQueryDataType()), key_type_(problem.getKeyDataType()),
      rows_(static_cast<uint64_t>(problem.getBatch()) * problem.getQueryLength()) {}

void GenericDenseAttnScore::execute(void*, uint64_t, hipStream_t stream) const {
    // A launch of no blocks fails.
    if (rows_ == 0) { return; }
    const GenericCall call{
        q_, k_, lse_, out_, denom_, rows_, query_length_, key_length_, heads_, head_dim_, ratio_, scale_};
    launchGeneric(call, query_type_, key_type_, stream);
}

}  // namespace dsa
}  // namespace ftrain
