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
#include "flash_train/dsa/sparse_indexer_predict/bf16_sparse_indexer_predict.hpp"

// Device capability and shape applicability belong to host-side configuration.
// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace dsa {
namespace {
static inline int dsa_shared_memory_limit();
static inline int sparse_mmac_max_lds();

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

bool bf16SparseIndexerPredictSparseMmacShmFits(int query_heads, int head_dim, int selection_width) {
    return sparse_mmac_shm_fits(query_heads, head_dim, selection_width);
}
}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {
namespace {
static inline int dsa_shared_memory_limit() { return static_cast<int>(ftrain::currentDevice().shared_memory); }

static inline bool sparse_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }

static inline int sparse_mmac_max_lds() {
    const int max_lds = dsa_shared_memory_limit();
    return max_lds;
}
}  // namespace

bool bf16SparseIndexerPredictSparseMmacSupported() { return sparse_mmac_supported(); }

template<class Implementation>
bool bf16SparseIndexerPredictAlgorithmFits(int heads, int width) {
    const auto limit = static_cast<std::size_t>(sparse_mmac_max_lds());
    const auto d     = static_cast<std::size_t>(width + 8);
    if ((Implementation::kGlobalQ)) {
        const int dk = width / 16;
        return heads <= 128 && (dk == 4 || dk == 8 || dk == 16 || dk == 28 || dk == 32 || dk == 36) &&
               (16) * d * 2 + (256) * 8 + 2048 <= limit;
    }
    if ((Implementation::kLdsQ)) {
        return heads <= 64 &&
               static_cast<std::size_t>((heads + 15) & ~15) * d * 2 + (16) * d * 2 + (256) * 8 + 2048 <= limit;
    }
    return false;
}

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, int HEADS>
Bf16SparseIndexerPredictLaunch bindWidth(int width) {
    if constexpr (Implementation::kGlobalQ) {
        switch (width) {
            case 64: return &launchBf16SparseIndexerPredict<Implementation, 64, HEADS>;
            case 128: return &launchBf16SparseIndexerPredict<Implementation, 128, HEADS>;
            case 256: return &launchBf16SparseIndexerPredict<Implementation, 256, HEADS>;
            case 448: return &launchBf16SparseIndexerPredict<Implementation, 448, HEADS>;
            case 512: return &launchBf16SparseIndexerPredict<Implementation, 512, HEADS>;
            case 576: return &launchBf16SparseIndexerPredict<Implementation, 576, HEADS>;
            default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured gather width is not instantiated");
        }
    } else {
        return &launchBf16SparseIndexerPredict<Implementation, 128, HEADS>;
    }
}

template<class Implementation>
Bf16SparseIndexerPredictLaunch bindBf16SparseIndexerPredict(int width, int heads) {
    if constexpr (Implementation::kWideGlobalShared) {
        if (width == 128 && heads == 64) return bindWidth<Implementation, 64>(width);
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured shared wide global sparse predict shape is unsupported");
    } else if constexpr (Implementation::kWideGlobal) {
        if (width == 128 && heads == 32) return bindWidth<Implementation, 32>(width);
        if (width == 128 && heads == 64) return bindWidth<Implementation, 64>(width);
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured wide global sparse predict shape is unsupported");
    } else if constexpr (Implementation::kSingle || Implementation::kShared || Implementation::kSharedNormCache) {
        if (width != 128) {
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured sparse predict fast path requires D=128");
        }
        switch (heads) {
            case 16: return bindWidth<Implementation, 16>(width);
            case 32: return bindWidth<Implementation, 32>(width);
            case 64: return bindWidth<Implementation, 64>(width);
            default:
                FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured sparse predict fast path has unsupported heads");
        }
    } else {
        switch (heads) {
            case 8: return bindWidth<Implementation, 8>(width);
            case 16: return bindWidth<Implementation, 16>(width);
            case 32: return bindWidth<Implementation, 32>(width);
            case 64: return bindWidth<Implementation, 64>(width);
            case 128: return bindWidth<Implementation, 128>(width);
            default: return bindWidth<Implementation, 0>(width);
        }
    }
}

// The head-dimension bound the indexer predict kernel's tile covers.
constexpr std::uint64_t kMaxHeadDim = 128;

}  // namespace

template<class Implementation>
bool Bf16SparseIndexerPredictBase<Implementation>::isApplicable(const SparseIndexerPredictProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if ((Implementation::kLdsQ || Implementation::kGlobalQ) && problem.getRestrictions().force_deterministic) {
        return false;
    }
    if constexpr (Implementation::kMmacReduce) {
        if (problem.getHeadDim() > 256 || !supportsArchitecture(problem.getDevice().arch)) { return false; }
    }
    if constexpr (Implementation::kWideGlobal) {
        if (!problem.isWideGlobalPool() || (Implementation::kWideGlobalShared && problem.getQueryHeads() != 64) ||
            !(problem.getDevice().arch == "gfx936" || problem.getDevice().arch == "gfx938")) {
            return false;
        }
    }
    // These kernels stage/cast vectors; element alignment alone is insufficient.
    if (((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKeyMemory())) &
         7) != 0) {
        return false;
    }

    if ((Implementation::kSingle || Implementation::kShared || Implementation::kSharedNormCache) &&
        !supportsArchitecture(problem.getDevice().arch)) {
        return false;
    }

    if ((Implementation::kSingle || Implementation::kShared || Implementation::kSharedNormCache ||
         Implementation::kWideGlobal) &&
        ((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKeyMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesMemory())) &
         15) != 0) {
        return false;
    }
    if (!(Implementation::kWideGlobal ||
          ((problem.getHeadDim() == 128 &&
            (problem.getQueryHeads() == 16 || problem.getQueryHeads() == 32 || problem.getQueryHeads() == 64) &&
            !problem.getTopkIndicesGlobal()) &&
           (Implementation::kSingle || Implementation::kShared ||
            (Implementation::kSharedNormCache && problem.getQueryHeads() == 32 &&
             problem.getSelectionWidth() == 2048))) ||
          (bf16SparseIndexerPredictAlgorithmFits<Implementation>(static_cast<int>(problem.getQueryHeads()),
                                                                 static_cast<int>(problem.getHeadDim()))))) {
        return false;
    }

    if (problem.getBatch() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getQueryDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getKeyDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getWeightsDataType() != FTRAIN_DATA_TYPE_BF16) {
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
    if (problem.getHeadDim() == 0 || problem.getHeadDim() > (Implementation::kMmacReduce ? 256 : kMaxHeadDim) ||
        problem.getHeadDim() % 16 != 0) {
        return false;
    }
    if (problem.getQueryHeads() == 0 || problem.getQueryHeads() > 128) { return false; }
    if (!bf16SparseIndexerPredictSparseMmacSupported() ||
        !bf16SparseIndexerPredictSparseMmacShmFits(static_cast<int>(problem.getQueryHeads()),
                                                   static_cast<int>(problem.getHeadDim()),
                                                   static_cast<int>(problem.getSelectionWidth()))) {
        return false;
    }

    // The batch is the grid's second dimension, which stops at 65535.
    if ((Implementation::kWideGlobalShared || Implementation::kSingle || Implementation::kShared ||
         Implementation::kSharedNormCache) &&
        problem.getBatch() > 65535) {
        return false;
    }

    return true;
}

template<class Implementation>
std::uint64_t Bf16SparseIndexerPredictBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Bf16SparseIndexerPredictBase<Implementation>::Bf16SparseIndexerPredictBase(const SparseIndexerPredictProblem& problem) {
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
    launch_              = bindBf16SparseIndexerPredict<Implementation>(head_dim_, query_heads_);
    topk_indices_global_ = problem.getTopkIndicesGlobal();
    workspace_bytes_     = 0;
    row_count_offset_    = workspace_bytes_;
    if constexpr (!Implementation::kWideGlobal || Implementation::kWideGlobalShared) {
        workspace_bytes_ = static_cast<std::uint64_t>(batch_) * static_cast<std::uint64_t>(query_length_) * sizeof(int);
    }
}

template<class Implementation>
void Bf16SparseIndexerPredictBase<Implementation>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    int* row_count = nullptr;
    if (workspace_bytes_ != 0) {
        row_count = reinterpret_cast<int*>(static_cast<unsigned char*>(workspace) + row_count_offset_);
    }
    if (Implementation::kLdsQ || Implementation::kGlobalQ)
        bf16SparseIndexerPredictZeroWorkspace(
            stream,
            row_count,
            static_cast<std::uint64_t>(batch_) * static_cast<std::uint64_t>(query_length_) * sizeof(int));
    const bool launched = launch_(stream,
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

template class Bf16SparseIndexerPredictBase<Bf16SparseIndexerPredictWideGlobal>;
template class Bf16SparseIndexerPredictBase<Bf16SparseIndexerPredictWideGlobalShared>;
template class Bf16SparseIndexerPredictBase<Bf16SparseIndexerPredictSingle>;
template class Bf16SparseIndexerPredictBase<Bf16SparseIndexerPredictShared>;
template class Bf16SparseIndexerPredictBase<Bf16SparseIndexerPredictSharedNormCache>;
template class Bf16SparseIndexerPredictBase<Bf16SparseIndexerPredict>;
template class Bf16SparseIndexerPredictBase<Bf16SparseIndexerPredictGlobalQ>;
template class Bf16SparseIndexerPredictBase<Bf16SparseIndexerPredictGlobalQMmacReduce>;
}  // namespace dsa
}  // namespace ftrain
