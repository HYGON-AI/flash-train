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
#include "flash_train/dsa/indexer_bwd_sparse/mixed_fp32_indexer_bwd_sparse.hpp"

// Device capability and shape applicability belong to host-side configuration.
// Select the storage-conversion launch on the host.
namespace ftrain {
namespace dsa {
void castMixedFp32IndexerBwdSparse(const void* source, void* destination, FTrainDataType source_type,
                                   FTrainDataType destination_type, std::uint64_t elements, hipStream_t stream) {
    if (elements == 0) { return; }
    if (source_type == FTRAIN_DATA_TYPE_BF16 && destination_type == FTRAIN_DATA_TYPE_FP32) {
        launchMixedFp32IndexerBwdSparseCastBf16ToFp32(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP16 && destination_type == FTRAIN_DATA_TYPE_FP32) {
        launchMixedFp32IndexerBwdSparseCastFp16ToFp32(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP32 && destination_type == FTRAIN_DATA_TYPE_BF16) {
        launchMixedFp32IndexerBwdSparseCastFp32ToBf16(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP32 && destination_type == FTRAIN_DATA_TYPE_FP16) {
        launchMixedFp32IndexerBwdSparseCastFp32ToFp16(source, destination, elements, stream);
    } else {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "unsupported mixed-storage conversion");
    }
}
}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {
namespace {
static inline std::size_t dsa_shared_memory_limit() { return ftrain::currentDevice().shared_memory; }

static inline bool dsa_shared_memory_fits(size_t bytes) { return bytes <= dsa_shared_memory_limit(); }

static inline bool dense_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }
}  // namespace

bool mixedFp32IndexerBwdSparseLaunchFits(int heads, int width, int columns, int queries) {
    if (columns <= 0 || columns > 2048) return false;
    (void)heads;
    (void)queries;
    const std::size_t bytes = (16ULL * (width + 10) + 5 * 1024) * 4 + static_cast<std::size_t>(columns) * 8 + 256 * 4;
    return dsa_shared_memory_fits(bytes);
}

bool mixedFp32IndexerBwdSparseDenseMmacSupported() { return dense_mmac_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
MixedFp32IndexerBwdSparseLaunch bindMixedFp32IndexerBwdSparse(int width) {
    switch (width) {
        case 16: return &launchMixedFp32IndexerBwdSparse<16>;
        case 32: return &launchMixedFp32IndexerBwdSparse<32>;
        case 48: return &launchMixedFp32IndexerBwdSparse<48>;
        case 64: return &launchMixedFp32IndexerBwdSparse<64>;
        case 80: return &launchMixedFp32IndexerBwdSparse<80>;
        case 96: return &launchMixedFp32IndexerBwdSparse<96>;
        case 112: return &launchMixedFp32IndexerBwdSparse<112>;
        case 128: return &launchMixedFp32IndexerBwdSparse<128>;
        default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured indexer width is not instantiated");
    }
}

// One completion counter guards the dk cast.
constexpr std::uint64_t kCounterCount = 1;

}  // namespace

bool MixedFp32IndexerBwdSparse::isApplicable(const IndexerBwdSparseProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if (problem.getRestrictions().force_deterministic) { return false; }
    // The index_k that stays FP32 goes to the kernel's vector reads as they are.
    const std::uintptr_t vectors = problem.getIndexKDataType() == FTRAIN_DATA_TYPE_FP32
                                       ? reinterpret_cast<std::uintptr_t>(problem.getIndexKMemory())
                                       : 0;
    if (vectors % kDenseScoreVectorBytes != 0) { return false; }
    return validateOperands(problem);
}

bool MixedFp32IndexerBwdSparse::validateOperands(const IndexerBwdSparseProblem& problem, bool ordered_storage) {
    if (problem.getBatch() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (problem.getWeightsDataType() == problem.getIndexQDataType() &&
        problem.getIndexKDataType() == problem.getIndexQDataType()) {
        return false;
    }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    if ((problem.getIndexQDataType() != FTRAIN_DATA_TYPE_FP32 && problem.getIndexQDataType() != FTRAIN_DATA_TYPE_FP16 &&
         problem.getIndexQDataType() != FTRAIN_DATA_TYPE_BF16) ||
        (problem.getWeightsDataType() != FTRAIN_DATA_TYPE_FP32 &&
         problem.getWeightsDataType() != FTRAIN_DATA_TYPE_FP16 &&
         problem.getWeightsDataType() != FTRAIN_DATA_TYPE_BF16) ||
        (problem.getIndexKDataType() != FTRAIN_DATA_TYPE_FP32 && problem.getIndexKDataType() != FTRAIN_DATA_TYPE_FP16 &&
         problem.getIndexKDataType() != FTRAIN_DATA_TYPE_BF16) ||
        problem.getDqDataType() != problem.getIndexQDataType() ||
        problem.getDwDataType() != problem.getWeightsDataType() ||
        problem.getDkDataType() != problem.getIndexKDataType() ||
        problem.getGradLossDataType() != FTRAIN_DATA_TYPE_FP32) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getIndexQMemory()) %
                (problem.getIndexQDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory()) %
                (problem.getWeightsDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexKMemory()) %
                (problem.getIndexKDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnScoreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradAttnScoreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexScoreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDqMemory()) %
                (problem.getDqDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDwMemory()) %
                (problem.getDwDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDkMemory()) %
                (problem.getDkDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradLossMemory()) % alignof(float) != 0) {
        return false;
    }
    if (!ordered_storage) { return false; }
    if (!problem.isInPlace()) { return false; }
    if (problem.getKeyLength() == 0 || problem.getQueryLength() == 0) { return false; }
    if (problem.getHeadDim() == 0 || problem.getHeadDim() > 128 || problem.getHeadDim() % 16 != 0) { return false; }
    if (problem.getHeads() == 0 || problem.getHeads() > 64) { return false; }
    if (!mixedFp32IndexerBwdSparseDenseMmacSupported()) { return false; }
    const int columns           = static_cast<int>(problem.getSelectionWidth());
    const int validated_columns = ordered_storage ? std::min(columns, 2048) : columns;
    if (!mixedFp32IndexerBwdSparseLaunchFits(static_cast<int>(problem.getHeads()),
                                             static_cast<int>(problem.getHeadDim()),
                                             validated_columns,
                                             static_cast<int>(problem.getQueryLength()))) {
        return false;
    }
    return true;
}

std::uint64_t MixedFp32IndexerBwdSparse::getRequiredWorkspaceBytes() const noexcept { return workspace_bytes_; }

MixedFp32IndexerBwdSparse::MixedFp32IndexerBwdSparse(const IndexerBwdSparseProblem& problem) {
    index_q_      = problem.getIndexQMemory();
    weights_      = problem.getWeightsMemory();
    index_k_      = problem.getIndexKMemory();
    index_score_  = problem.getIndexScoreMemory();
    topk_indices_ = static_cast<const int*>(problem.getTopkIndicesMemory());
    // The kernel reads the target and writes its gradient through one buffer,
    // which the Problem guarantees to be the same address.
    score_gradient_      = static_cast<float*>(problem.getGradAttnScoreMemory());
    dq_                  = problem.getDqMemory();
    dw_                  = problem.getDwMemory();
    dk_                  = problem.getDkMemory();
    batch_               = static_cast<int>(problem.getBatch());
    query_length_        = static_cast<int>(problem.getQueryLength());
    key_length_          = static_cast<int>(problem.getKeyLength());
    heads_               = static_cast<int>(problem.getHeads());
    head_dim_            = static_cast<int>(problem.getHeadDim());
    launch_              = bindMixedFp32IndexerBwdSparse(head_dim_);
    selection_width_     = static_cast<int>(problem.getSelectionWidth());
    sm_scale_            = problem.getSmScale();
    loss_coeff_          = problem.getLossCoeff();
    grad_loss_           = 0.0F;
    topk_indices_global_ = problem.getTopkIndicesGlobal();

    workspace_bytes_  = 0;
    dk_float_offset_  = workspace_bytes_;
    workspace_bytes_ += static_cast<std::uint64_t>(problem.getBatch()) * static_cast<std::uint64_t>(key_length_) *
                        static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    done_count_offset_  = workspace_bytes_;
    workspace_bytes_   += kCounterCount * sizeof(int);

    // Conversion buffers follow this implementation's FP32 kernel scratch.
    index_q_type_     = problem.getIndexQDataType();
    index_q_elements_ = problem.getBatch() * problem.getQueryLength() * problem.getHeads() * problem.getHeadDim();
    if (index_q_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    index_q_conversion_offset_ = workspace_bytes_;
    if (index_q_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += index_q_elements_ * sizeof(float); }
    weights_type_     = problem.getWeightsDataType();
    weights_elements_ = problem.getBatch() * problem.getQueryLength() * problem.getHeads();
    if (weights_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    weights_conversion_offset_ = workspace_bytes_;
    if (weights_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += weights_elements_ * sizeof(float); }
    index_k_type_     = problem.getIndexKDataType();
    index_k_elements_ = problem.getBatch() * problem.getKeyLength() * problem.getHeadDim();
    if (index_k_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    index_k_conversion_offset_ = workspace_bytes_;
    if (index_k_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += index_k_elements_ * sizeof(float); }
    dq_type_     = problem.getDqDataType();
    dq_elements_ = problem.getBatch() * problem.getQueryLength() * problem.getHeads() * problem.getHeadDim();
    if (dq_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    dq_conversion_offset_ = workspace_bytes_;
    if (dq_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += dq_elements_ * sizeof(float); }
    dw_type_     = problem.getDwDataType();
    dw_elements_ = problem.getBatch() * problem.getQueryLength() * problem.getHeads();
    if (dw_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    dw_conversion_offset_ = workspace_bytes_;
    if (dw_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += dw_elements_ * sizeof(float); }
    dk_type_     = problem.getDkDataType();
    dk_elements_ = problem.getBatch() * problem.getKeyLength() * problem.getHeadDim();
    if (dk_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    dk_conversion_offset_ = workspace_bytes_;
    if (dk_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += dk_elements_ * sizeof(float); }
    // The kernel reads the converted tensors in 16-byte vectors, and the caller's workspace is aligned only
    // as far as its allocator: a vector's worth of slack lines the first one up.
    workspace_bytes_ += kDenseScoreVectorBytes;
}

void MixedFp32IndexerBwdSparse::execute(void* workspace, uint64_t, hipStream_t stream) const {
    // The converted tensors start at the workspace's next 16-byte boundary.
    unsigned char* const base = reinterpret_cast<unsigned char*>(
        (reinterpret_cast<std::uintptr_t>(workspace) + kDenseScoreVectorBytes - 1) & ~(kDenseScoreVectorBytes - 1));
    const void* index_q_compute = index_q_;
    if (index_q_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + index_q_conversion_offset_;
        castMixedFp32IndexerBwdSparse(
            index_q_, converted, index_q_type_, FTRAIN_DATA_TYPE_FP32, index_q_elements_, stream);
        index_q_compute = converted;
    }
    const void* weights_compute = weights_;
    if (weights_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + weights_conversion_offset_;
        castMixedFp32IndexerBwdSparse(
            weights_, converted, weights_type_, FTRAIN_DATA_TYPE_FP32, weights_elements_, stream);
        weights_compute = converted;
    }
    const void* index_k_compute = index_k_;
    if (index_k_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + index_k_conversion_offset_;
        castMixedFp32IndexerBwdSparse(
            index_k_, converted, index_k_type_, FTRAIN_DATA_TYPE_FP32, index_k_elements_, stream);
        index_k_compute = converted;
    }
    void* dq_compute = dq_;
    if (dq_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + dq_conversion_offset_;
        dq_compute      = converted;
    }
    void* dw_compute = dw_;
    if (dw_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + dw_conversion_offset_;
        dw_compute      = converted;
    }
    void* dk_compute = dk_;
    if (dk_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + dk_conversion_offset_;
        dk_compute      = converted;
    }

    float* const dk_float              = reinterpret_cast<float*>(base + dk_float_offset_);
    int* const done_count              = reinterpret_cast<int*>(base + done_count_offset_);
    const std::uint64_t dk_float_bytes = static_cast<std::uint64_t>(batch_) * static_cast<std::uint64_t>(key_length_) *
                                         static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    mixedFp32IndexerBwdSparseZeroWorkspace(stream, dk_float, dk_float_bytes);
    mixedFp32IndexerBwdSparseZeroWorkspace(stream, done_count, kCounterCount * sizeof(int));

    const bool launched = launch_(stream,
                                  index_q_compute,
                                  weights_compute,
                                  index_k_compute,
                                  score_gradient_,
                                  static_cast<const float*>(index_score_),
                                  topk_indices_,
                                  dq_compute,
                                  dw_compute,
                                  dk_compute,
                                  dk_float,
                                  done_count,
                                  batch_,
                                  query_length_,
                                  key_length_,
                                  heads_,
                                  head_dim_,
                                  selection_width_,
                                  sm_scale_,
                                  loss_coeff_,
                                  grad_loss_,
                                  topk_indices_global_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "IndexerBwdSparse kernel rejected a shape its applicability check accepted");
    }

    if (dq_type_ != FTRAIN_DATA_TYPE_FP32) {
        castMixedFp32IndexerBwdSparse(dq_compute, dq_, FTRAIN_DATA_TYPE_FP32, dq_type_, dq_elements_, stream);
    }
    if (dw_type_ != FTRAIN_DATA_TYPE_FP32) {
        castMixedFp32IndexerBwdSparse(dw_compute, dw_, FTRAIN_DATA_TYPE_FP32, dw_type_, dw_elements_, stream);
    }
    if (dk_type_ != FTRAIN_DATA_TYPE_FP32) {
        castMixedFp32IndexerBwdSparse(dk_compute, dk_, FTRAIN_DATA_TYPE_FP32, dk_type_, dk_elements_, stream);
    }
}

}  // namespace dsa
}  // namespace ftrain
