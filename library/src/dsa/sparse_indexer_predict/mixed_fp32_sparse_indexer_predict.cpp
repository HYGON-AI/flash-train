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
#include "flash_train/dsa/sparse_indexer_predict/mixed_fp32_sparse_indexer_predict.hpp"

// Device capability and shape applicability belong to host-side configuration.
// Device capability and shape applicability belong to host-side configuration.
// Select the storage-conversion launch on the host.
namespace ftrain {
namespace dsa {
void castMixedFp32SparseIndexerPredict(const void* source, void* destination, FTrainDataType source_type,
                                       FTrainDataType destination_type, std::uint64_t elements, hipStream_t stream) {
    if (elements == 0) { return; }
    if (source_type == FTRAIN_DATA_TYPE_BF16 && destination_type == FTRAIN_DATA_TYPE_FP32) {
        launchMixedFp32SparseIndexerPredictCastBf16ToFp32(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP16 && destination_type == FTRAIN_DATA_TYPE_FP32) {
        launchMixedFp32SparseIndexerPredictCastFp16ToFp32(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP32 && destination_type == FTRAIN_DATA_TYPE_BF16) {
        launchMixedFp32SparseIndexerPredictCastFp32ToBf16(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP32 && destination_type == FTRAIN_DATA_TYPE_FP16) {
        launchMixedFp32SparseIndexerPredictCastFp32ToFp16(source, destination, elements, stream);
    } else {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "unsupported mixed-storage conversion");
    }
}
}  // namespace dsa
}  // namespace ftrain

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

bool mixedFp32SparseIndexerPredictSparseMmacShmFits(int query_heads, int head_dim, int selection_width) {
    return sparse_mmac_shm_fits(query_heads, head_dim, selection_width);
}
}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {
namespace {
static inline bool sparse_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }
}  // namespace

bool mixedFp32SparseIndexerPredictSparseMmacSupported() { return sparse_mmac_supported(); }

namespace {

// The head-dimension bound the indexer predict kernel's tile covers.
constexpr std::uint64_t kMaxHeadDim = 128;

}  // namespace

bool MixedFp32SparseIndexerPredict::isApplicable(const SparseIndexerPredictProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if (problem.getRestrictions().force_deterministic) { return false; }
    if (problem.getBatch() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (problem.getKeyDataType() == problem.getQueryDataType() &&
        problem.getWeightsDataType() == problem.getQueryDataType()) {
        return false;
    }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    if ((problem.getQueryDataType() != FTRAIN_DATA_TYPE_FP32 && problem.getQueryDataType() != FTRAIN_DATA_TYPE_FP16 &&
         problem.getQueryDataType() != FTRAIN_DATA_TYPE_BF16) ||
        (problem.getKeyDataType() != FTRAIN_DATA_TYPE_FP32 && problem.getKeyDataType() != FTRAIN_DATA_TYPE_FP16 &&
         problem.getKeyDataType() != FTRAIN_DATA_TYPE_BF16) ||
        (problem.getWeightsDataType() != FTRAIN_DATA_TYPE_FP32 &&
         problem.getWeightsDataType() != FTRAIN_DATA_TYPE_FP16 &&
         problem.getWeightsDataType() != FTRAIN_DATA_TYPE_BF16)) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) %
                (problem.getQueryDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKeyMemory()) %
                (problem.getKeyDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory()) %
                (problem.getWeightsDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getPredictMemory()) % alignof(float) != 0) {
        return false;
    }
    if (problem.getKeyLength() == 0 || problem.getQueryLength() == 0) { return false; }
    if (problem.getHeadDim() == 0 || problem.getHeadDim() > kMaxHeadDim || problem.getHeadDim() % 16 != 0) {
        return false;
    }
    if (problem.getQueryHeads() == 0 || problem.getQueryHeads() > 128) { return false; }
    if (!mixedFp32SparseIndexerPredictSparseMmacSupported() ||
        !mixedFp32SparseIndexerPredictSparseMmacShmFits(static_cast<int>(problem.getQueryHeads()),
                                                        static_cast<int>(problem.getHeadDim()),
                                                        static_cast<int>(problem.getSelectionWidth()))) {
        return false;
    }

    // The q and k that stay FP32 go to the kernel's vector reads as they are.
    const std::uintptr_t vectors =
        (problem.getQueryDataType() == FTRAIN_DATA_TYPE_FP32
             ? reinterpret_cast<std::uintptr_t>(problem.getQueryMemory())
             : 0) |
        (problem.getKeyDataType() == FTRAIN_DATA_TYPE_FP32 ? reinterpret_cast<std::uintptr_t>(problem.getKeyMemory())
                                                           : 0);
    if (vectors % kDenseScoreVectorBytes != 0) { return false; }

    return true;
}

std::uint64_t MixedFp32SparseIndexerPredict::getRequiredWorkspaceBytes() const noexcept { return workspace_bytes_; }

MixedFp32SparseIndexerPredict::MixedFp32SparseIndexerPredict(const SparseIndexerPredictProblem& problem) {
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

    // Conversion buffers follow this implementation's FP32 kernel scratch.
    q_type_     = problem.getQueryDataType();
    q_elements_ = problem.getBatch() * problem.getQueryLength() * problem.getQueryHeads() * problem.getHeadDim();
    if (q_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    q_conversion_offset_ = workspace_bytes_;
    if (q_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += q_elements_ * sizeof(float); }
    k_type_     = problem.getKeyDataType();
    k_elements_ = problem.getBatch() * problem.getKeyLength() * problem.getHeadDim();
    if (k_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    k_conversion_offset_ = workspace_bytes_;
    if (k_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += k_elements_ * sizeof(float); }
    w_type_     = problem.getWeightsDataType();
    w_elements_ = problem.getBatch() * problem.getQueryLength() * problem.getQueryHeads();
    if (w_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    w_conversion_offset_ = workspace_bytes_;
    if (w_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += w_elements_ * sizeof(float); }
    // The kernel reads the converted tensors in 16-byte vectors, and the caller's workspace is aligned only
    // as far as its allocator: a vector's worth of slack lines the first one up.
    workspace_bytes_ += kDenseScoreVectorBytes;
}

void MixedFp32SparseIndexerPredict::execute(void* workspace, uint64_t, hipStream_t stream) const {
    // The converted tensors start at the workspace's next 16-byte boundary.
    unsigned char* const base = reinterpret_cast<unsigned char*>(
        (reinterpret_cast<std::uintptr_t>(workspace) + kDenseScoreVectorBytes - 1) & ~(kDenseScoreVectorBytes - 1));
    const void* q_compute = q_;
    if (q_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + q_conversion_offset_;
        castMixedFp32SparseIndexerPredict(q_, converted, q_type_, FTRAIN_DATA_TYPE_FP32, q_elements_, stream);
        q_compute = converted;
    }
    const void* k_compute = k_;
    if (k_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + k_conversion_offset_;
        castMixedFp32SparseIndexerPredict(k_, converted, k_type_, FTRAIN_DATA_TYPE_FP32, k_elements_, stream);
        k_compute = converted;
    }
    const void* w_compute = w_;
    if (w_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + w_conversion_offset_;
        castMixedFp32SparseIndexerPredict(w_, converted, w_type_, FTRAIN_DATA_TYPE_FP32, w_elements_, stream);
        w_compute = converted;
    }

    int* const row_count = reinterpret_cast<int*>(base + row_count_offset_);
    mixedFp32SparseIndexerPredictZeroWorkspace(
        stream,
        row_count,
        static_cast<std::uint64_t>(batch_) * static_cast<std::uint64_t>(query_length_) * sizeof(int));
    const bool launched = launchMixedFp32SparseIndexerPredict(stream,
                                                              q_compute,
                                                              k_compute,
                                                              w_compute,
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
