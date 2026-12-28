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
#include "flash_train/dsa/sparse_attn_target.hpp"
#include "flash_train/dsa/sparse_attn_target/generic_sparse_attn_target.hpp"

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

// Blocks of kGenericThreads take (batch, query) rows in strides of the grid, and a row gets one wave per
// selected entry: the lanes share the head dimension. The wave writes its entry's score into the row's scores,
// 0.0f for an entry out of range; once every wave is through, the block divides the row by its sum.
template<typename TQuery, typename TKey>
__global__ __launch_bounds__(kGenericThreads) void genericSparseAttnTargetKernel(GenericCall call) {
    const auto* __restrict__ q = static_cast<const TQuery*>(call.q);
    const auto* __restrict__ k = static_cast<const TKey*>(call.k);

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
            float score     = 0.0f;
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
                    score += expf(part * call.scale - call.lse[row * call.heads + head]);
                }
            }
            if (lane == 0) { scores[entry] = score; }
        }
        // Every wave's score is written before the block reads any.
        __syncthreads();

        float sum = 0.0f;
        for (uint64_t entry = threadIdx.x; entry < call.selection_width; entry += kGenericThreads) {
            sum += scores[entry];
        }
        reduction[threadIdx.x] = sum;
        __syncthreads();
        for (unsigned stride = kGenericThreads / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) { reduction[threadIdx.x] += reduction[threadIdx.x + stride]; }
            __syncthreads();
        }
        const float denominator = isnan(reduction[0]) ? reduction[0] : fmaxf(reduction[0], 1e-12f);
        const float inverse     = 1.0f / denominator;
        for (uint64_t entry = threadIdx.x; entry < call.selection_width; entry += kGenericThreads) {
            scores[entry] *= inverse;
        }
        // No thread starts the next row while one still reads this one's sum.
        __syncthreads();
    }
}

template<typename TQuery, typename TKey>
void launch(const GenericCall& call, hipStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(std::min(call.rows, kGenericMaxBlocks));
    genericSparseAttnTargetKernel<TQuery, TKey><<<dim3(blocks), kGenericThreads, 0, stream>>>(call);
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
                         "DSASparseAttnTarget: GenericSparseAttnTarget does not read k in data type %u",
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
                         "DSASparseAttnTarget: GenericSparseAttnTarget does not read q in data type %u",
                         static_cast<unsigned>(query_type));
    }
}
}  // namespace

bool GenericSparseAttnTarget::isApplicable(const SparseAttnTargetProblem& problem) {
    for (const FTrainDataType type : {problem.getQueryDataType(), problem.getKeyDataType()}) {
        if (type != FTRAIN_DATA_TYPE_FP32 && type != FTRAIN_DATA_TYPE_FP16 && type != FTRAIN_DATA_TYPE_BF16) {
            return false;
        }
    }
    return true;
}

GenericSparseAttnTarget::GenericSparseAttnTarget(const SparseAttnTargetProblem& problem)
    : q_(problem.getQueryMemory()), k_(problem.getKeyMemory()), lse_(static_cast<const float*>(problem.getLseMemory())),
      topk_indices_(static_cast<const int*>(problem.getTopkIndicesMemory())),
      target_(static_cast<float*>(problem.getTargetMemory())), batch_(problem.getBatch()),
      query_length_(problem.getQueryLength()), key_length_(problem.getKeyLength()), heads_(problem.getQueryHeads()),
      head_dim_(problem.getHeadDim()), selection_width_(problem.getSelectionWidth()), scale_(problem.getSoftmaxScale()),
      topk_indices_global_(problem.getTopkIndicesGlobal()), query_type_(problem.getQueryDataType()),
      key_type_(problem.getKeyDataType()), rows_(static_cast<uint64_t>(problem.getBatch()) * problem.getQueryLength()) {
}

void GenericSparseAttnTarget::execute(void*, uint64_t, hipStream_t stream) const {
    // A launch of no blocks fails.
    if (rows_ == 0) { return; }
    const GenericCall call{q_,
                           k_,
                           lse_,
                           topk_indices_,
                           target_,
                           rows_,
                           batch_,
                           query_length_,
                           key_length_,
                           heads_,
                           head_dim_,
                           selection_width_,
                           scale_,
                           topk_indices_global_};
    launchGeneric(call, query_type_, key_type_, stream);
}

}  // namespace dsa
}  // namespace ftrain
