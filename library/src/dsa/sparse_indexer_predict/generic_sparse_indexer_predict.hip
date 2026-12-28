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
#include "flash_train/dsa/sparse_indexer_predict.hpp"
#include "flash_train/dsa/sparse_indexer_predict/generic_sparse_indexer_predict.hpp"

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
    const int* topk_indices;
    float* scores;
    uint64_t rows;
    uint64_t batch;
    uint64_t query_length;
    uint64_t key_length;
    uint64_t heads;
    uint64_t head_dim;
    uint64_t selection_width;
    float scale;
    bool topk_indices_global;
};

// Blocks of kGenericThreads take (batch, query) rows in strides of the grid, and a row gets one wave per selected
// entry: the lanes share the head dimension. The wave writes its entry's score into the row's scores, -INFINITY for an
// entry out of range; once every wave is through, the block turns the row into the softmax over its raw scores, a row
// of nothing but out-of-range entries into zeros.
template<typename TQuery, typename TKey, typename TWeight>
__global__ __launch_bounds__(kGenericThreads) void genericSparseIndexerPredictKernel(GenericCall call) {
    const auto* __restrict__ q = static_cast<const TQuery*>(call.q);
    const auto* __restrict__ k = static_cast<const TKey*>(call.k);
    const auto* __restrict__ w = static_cast<const TWeight*>(call.w);
    __shared__ float reduction[kGenericThreads];
    // An entry indexes the keys of the row's batch entry, or of the whole batch.
    const uint64_t keys  = call.topk_indices_global ? call.batch * call.key_length : call.key_length;
    const unsigned lanes = warpSize;
    const unsigned wave  = threadIdx.x / lanes;
    const unsigned lane  = threadIdx.x % lanes;

    for (uint64_t row = blockIdx.x; row < call.rows; row += gridDim.x) {
        const uint64_t batch  = row / call.query_length;
        const TQuery* queries = q + row * call.heads * call.head_dim;
        float* scores         = call.scores + row * call.selection_width;
        for (uint64_t entry = wave; entry < call.selection_width; entry += kGenericThreads / lanes) {
            const int index = call.topk_indices[row * call.selection_width + entry];
            float score     = -INFINITY;
            if (index >= 0 && static_cast<uint64_t>(index) < keys) {
                // An entry in range scores from zero; the heads' parts add to it.
                score = 0.0f;
                // The entry's key: of the whole batch, or of the row's batch entry.
                const TKey* key =
                    k + (call.topk_indices_global ? static_cast<uint64_t>(index) : batch * call.key_length + index) *
                            call.head_dim;
                for (uint64_t head = 0; head < call.heads; ++head) {
                    const TQuery* query = queries + head * call.head_dim;
                    float part          = 0.0f;
                    for (uint64_t d = lane; d < call.head_dim; d += lanes) {
                        part += static_cast<float>(query[d]) * static_cast<float>(key[d]);
                    }
                    for (unsigned offset = lanes / 2; offset > 0; offset >>= 1) { part += __shfl_xor(part, offset); }
                    // ReLU as torch spells it, NaN staying NaN.
                    const float logits  = part * call.scale;
                    score              += (logits > 0.0f ? logits : (logits != logits ? logits : 0.0f)) *
                             static_cast<float>(w[row * call.heads + head]);
                }
            }
            if (lane == 0) { scores[entry] = score; }
        }
        // Every wave's score is written before the block reads any.
        __syncthreads();

        float maximum = -INFINITY;
        for (uint64_t entry = threadIdx.x; entry < call.selection_width; entry += kGenericThreads) {
            maximum = fmaxf(maximum, scores[entry]);
        }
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
        for (uint64_t entry = threadIdx.x; entry < call.selection_width; entry += kGenericThreads) {
            const float weight  = maximum == -INFINITY ? 0.0f : expf(scores[entry] - maximum);
            scores[entry]       = weight;
            sum                += weight;
        }
        reduction[threadIdx.x] = sum;
        __syncthreads();
        for (unsigned stride = kGenericThreads / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) { reduction[threadIdx.x] += reduction[threadIdx.x + stride]; }
            __syncthreads();
        }
        const float inverse = 1.0f / (reduction[0] + 1e-30f);
        for (uint64_t entry = threadIdx.x; entry < call.selection_width; entry += kGenericThreads) {
            scores[entry] *= inverse;
        }
        // No thread starts the next row while one still reads this one's sum.
        __syncthreads();
    }
}

template<typename TQuery, typename TKey, typename TWeight>
void launch(const GenericCall& call, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(std::min(call.rows, kGenericMaxBlocks));
    genericSparseIndexerPredictKernel<TQuery, TKey, TWeight><<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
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
                         "DSASparseIndexerPredict: GenericSparseIndexerPredict does not read w in data type %u",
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
                         "DSASparseIndexerPredict: GenericSparseIndexerPredict does not read k in data type %u",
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
                         "DSASparseIndexerPredict: GenericSparseIndexerPredict does not read q in data type %u",
                         static_cast<unsigned>(query_type));
    }
}
}  // namespace

bool GenericSparseIndexerPredict::isApplicable(const SparseIndexerPredictProblem& problem) {
    for (const FTrainDataType type :
         {problem.getQueryDataType(), problem.getKeyDataType(), problem.getWeightsDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    return true;
}

GenericSparseIndexerPredict::GenericSparseIndexerPredict(const SparseIndexerPredictProblem& problem)
    : q_(problem.getQueryMemory()), k_(problem.getKeyMemory()), w_(problem.getWeightsMemory()),
      topk_indices_(static_cast<const int*>(problem.getTopkIndicesMemory())),
      predict_(static_cast<float*>(problem.getPredictMemory())), batch_(problem.getBatch()),
      query_length_(problem.getQueryLength()), key_length_(problem.getKeyLength()), heads_(problem.getQueryHeads()),
      head_dim_(problem.getHeadDim()), selection_width_(problem.getSelectionWidth()), scale_(problem.getSmScale()),
      topk_indices_global_(problem.getTopkIndicesGlobal()), query_type_(problem.getQueryDataType()),
      key_type_(problem.getKeyDataType()), weights_type_(problem.getWeightsDataType()),
      rows_(static_cast<uint64_t>(problem.getBatch()) * problem.getQueryLength()) {}

void GenericSparseIndexerPredict::execute(void*, uint64_t, hipStream_t stream) const {
    // A launch of no blocks fails.
    if (rows_ == 0) { return; }
    const GenericCall call{q_,
                           k_,
                           w_,
                           topk_indices_,
                           predict_,
                           rows_,
                           batch_,
                           query_length_,
                           key_length_,
                           heads_,
                           head_dim_,
                           selection_width_,
                           scale_,
                           topk_indices_global_};
    launchGeneric(call, query_type_, key_type_, weights_type_, stream);
}

}  // namespace dsa
}  // namespace ftrain
