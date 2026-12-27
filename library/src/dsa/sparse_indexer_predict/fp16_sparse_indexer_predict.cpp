// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/sparse_indexer_predict/fp16_sparse_indexer_predict.hpp"

// Device capability and shape applicability belong to host-side configuration.
// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace dsa {
namespace {

static inline int dsa_shared_memory_limit() { return static_cast<int>(ftrain::currentDevice().shared_memory); }

static inline int sparse_mmac_max_lds() {
    const int max_lds = dsa_shared_memory_limit();
    return max_lds;
}

static inline bool sparse_mmac_shm_fits(int Hq, int D, int topk) {
    const int max_lds = sparse_mmac_max_lds();
    const int Hq_pad  = (Hq + 15) & ~15;
    size_t shm_lds    = (size_t)Hq_pad * (D + 8) * 2 + (16) * (D + 8) * 2 + (size_t)(256) * 8;
    if (Hq <= 64 && shm_lds + 2048 <= (size_t)max_lds) return true;
    const int dk = D / 16;
    size_t shm_g = (size_t)(16) * (D + 8) * 2 + (size_t)(256) * 8;
    return Hq > 0 && Hq <= 128 && shm_g + 2048 <= (size_t)max_lds &&
           (dk == 4 || dk == 8 || dk == 16 || dk == 28 || dk == 32 || dk == 36);
}
}  // namespace

bool fp16SparseIndexerPredictSparseMmacShmFits(int query_heads, int head_dim, int selection_width) {
    return sparse_mmac_shm_fits(query_heads, head_dim, selection_width);
}
}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {
namespace {
static inline bool sparse_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }
}  // namespace

bool fp16SparseIndexerPredictSparseMmacSupported() { return sparse_mmac_supported(); }

namespace {

// The head-dimension bound the indexer predict kernel's tile covers.
constexpr std::uint64_t kMaxHeadDim = 128;

}  // namespace

bool Fp16SparseIndexerPredict::isApplicable(const SparseIndexerPredictProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if (problem.getRestrictions().force_deterministic) { return false; }
    // dsa_copy_as stages complete vectors, not just individual elements.
    if (((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKeyMemory())) &
         15) != 0) {
        return false;
    }

    if (problem.getBatch() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP16) { return false; }
    if (problem.getQueryDataType() != FTRAIN_DATA_TYPE_FP16 || problem.getKeyDataType() != FTRAIN_DATA_TYPE_FP16 ||
        problem.getWeightsDataType() != FTRAIN_DATA_TYPE_FP16) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKeyMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getPredictMemory()) % alignof(float) != 0) {
        return false;
    }
    if (problem.getKeyLength() == 0 || problem.getQueryLength() == 0) { return false; }
    if (problem.getHeadDim() == 0 || problem.getHeadDim() > kMaxHeadDim || problem.getHeadDim() % 16 != 0) {
        return false;
    }
    if (problem.getQueryHeads() == 0 || problem.getQueryHeads() > 128) { return false; }
    if (!fp16SparseIndexerPredictSparseMmacSupported() ||
        !fp16SparseIndexerPredictSparseMmacShmFits(static_cast<int>(problem.getQueryHeads()),
                                                   static_cast<int>(problem.getHeadDim()),
                                                   static_cast<int>(problem.getSelectionWidth()))) {
        return false;
    }
    return true;
}

std::uint64_t Fp16SparseIndexerPredict::getRequiredWorkspaceBytes() const noexcept { return workspace_bytes_; }

Fp16SparseIndexerPredict::Fp16SparseIndexerPredict(const SparseIndexerPredictProblem& problem) {
    q_                   = problem.getQueryMemory();
    k_                   = problem.getKeyMemory();
    w_                   = problem.getWeightsMemory();
    topk_indices_        = static_cast<const int*>(problem.getTopkIndicesMemory());
    predict_             = static_cast<float*>(problem.getPredictMemory());
    batch_               = static_cast<int>(problem.getBatch());
    query_length_        = static_cast<int>(problem.getQueryLength());
    key_length_          = static_cast<int>(problem.getKeyLength());
    query_heads_         = static_cast<int>(problem.getQueryHeads());
    head_dim_            = static_cast<int>(problem.getHeadDim());
    selection_width_     = static_cast<int>(problem.getSelectionWidth());
    sm_scale_            = problem.getSmScale();
    topk_indices_global_ = problem.getTopkIndicesGlobal();
    workspace_bytes_     = 0;
    row_count_offset_    = workspace_bytes_;
    workspace_bytes_ += static_cast<std::uint64_t>(batch_) * static_cast<std::uint64_t>(query_length_) * sizeof(int);
}

void Fp16SparseIndexerPredict::execute(void* workspace, uint64_t, hipStream_t stream) const {
    int* const row_count = reinterpret_cast<int*>(static_cast<unsigned char*>(workspace) + row_count_offset_);
    fp16SparseIndexerPredictZeroWorkspace(
        stream,
        row_count,
        static_cast<std::uint64_t>(batch_) * static_cast<std::uint64_t>(query_length_) * sizeof(int));
    const bool launched = launchFp16SparseIndexerPredict(stream,
                                                         q_,
                                                         k_,
                                                         w_,
                                                         topk_indices_,
                                                         predict_,
                                                         row_count,
                                                         batch_,
                                                         query_length_,
                                                         key_length_,
                                                         query_heads_,
                                                         head_dim_,
                                                         selection_width_,
                                                         sm_scale_,
                                                         topk_indices_global_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "SparseIndexerPredict kernel rejected a shape its applicability check accepted");
    }
}

}  // namespace dsa
}  // namespace ftrain
