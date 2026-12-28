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
#include "flash_train/dsa/indexer_bwd_dense_thd/mixed_fp32_indexer_bwd_dense_thd.hpp"

// Device capability and shape applicability belong to host-side configuration.
// Select the storage-conversion launch on the host.
namespace ftrain {
namespace dsa {
void castMixedFp32IndexerBwdDenseThd(const void* source, void* destination, FTrainDataType source_type,
                                     FTrainDataType destination_type, std::uint64_t elements, hipStream_t stream) {
    if (elements == 0) { return; }
    if (source_type == FTRAIN_DATA_TYPE_BF16 && destination_type == FTRAIN_DATA_TYPE_FP32) {
        launchMixedFp32IndexerBwdDenseThdCastBf16ToFp32(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP16 && destination_type == FTRAIN_DATA_TYPE_FP32) {
        launchMixedFp32IndexerBwdDenseThdCastFp16ToFp32(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP32 && destination_type == FTRAIN_DATA_TYPE_BF16) {
        launchMixedFp32IndexerBwdDenseThdCastFp32ToBf16(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP32 && destination_type == FTRAIN_DATA_TYPE_FP16) {
        launchMixedFp32IndexerBwdDenseThdCastFp32ToFp16(source, destination, elements, stream);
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

bool mixedFp32IndexerBwdDenseThdLaunchFits(int heads, int width, int columns, int queries) {
    (void)heads;
    (void)queries;
    const std::size_t bytes = (16ULL * (width + 10) + 5 * 1024) * 4 + static_cast<std::size_t>(columns) * 8 + 256 * 4;
    return dsa_shared_memory_fits(bytes);
}

bool mixedFp32IndexerBwdDenseThdDenseMmacSupported() { return dense_mmac_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
MixedFp32IndexerBwdDenseThdLaunch bindMixedFp32IndexerBwdDenseThd(int width) {
    switch (width) {
        case 16: return &launchMixedFp32IndexerBwdDenseThd<16>;
        case 32: return &launchMixedFp32IndexerBwdDenseThd<32>;
        case 48: return &launchMixedFp32IndexerBwdDenseThd<48>;
        case 64: return &launchMixedFp32IndexerBwdDenseThd<64>;
        case 80: return &launchMixedFp32IndexerBwdDenseThd<80>;
        case 96: return &launchMixedFp32IndexerBwdDenseThd<96>;
        case 112: return &launchMixedFp32IndexerBwdDenseThd<112>;
        case 128: return &launchMixedFp32IndexerBwdDenseThd<128>;
        default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured indexer width is not instantiated");
    }
}

constexpr std::uint64_t kCounterCount = 1;

}  // namespace

bool MixedFp32IndexerBwdDenseThd::isApplicable(const IndexerBwdDenseThdProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if (problem.getRestrictions().force_deterministic) { return false; }
    if (!false /* grad_loss is device memory by the C API's contract */) { return false; }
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
        reinterpret_cast<std::uintptr_t>(problem.getAttnL1NormMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexScoreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradIndexScoreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexLseMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getCuSeqLensQMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getCuSeqLensKMemory()) % alignof(std::int32_t) != 0 ||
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
    // nullptr selects zero causal offsets; only supplied offsets need address validation.
    if (problem.getCausalOffsetsMemory() != nullptr &&
        reinterpret_cast<std::uintptr_t>(problem.getCausalOffsetsMemory()) % alignof(std::int32_t) != 0) {
        return false;
    }
    if (!problem.isInPlace()) { return false; }
    if (problem.getTotalK() == 0 || problem.getTotalQ() == 0) { return false; }
    if (problem.getHeadDim() == 0 || problem.getHeadDim() > 128 || problem.getHeadDim() % 16 != 0) { return false; }
    if (problem.getHeads() == 0 || problem.getHeads() > 64) { return false; }
    if (!mixedFp32IndexerBwdDenseThdDenseMmacSupported()) { return false; }
    if (!mixedFp32IndexerBwdDenseThdLaunchFits(static_cast<int>(problem.getHeads()),
                                               static_cast<int>(problem.getHeadDim()),
                                               static_cast<int>(problem.getMaxSeqlenKv()),
                                               0)) {
        return false;
    }

    // The index_k that stays FP32 goes to the kernel's vector reads as they are.
    const std::uintptr_t vectors = problem.getIndexKDataType() == FTRAIN_DATA_TYPE_FP32
                                       ? reinterpret_cast<std::uintptr_t>(problem.getIndexKMemory())
                                       : 0;
    if (vectors % kDenseScoreVectorBytes != 0) { return false; }

    return true;
}

std::uint64_t MixedFp32IndexerBwdDenseThd::getRequiredWorkspaceBytes() const noexcept { return workspace_bytes_; }

MixedFp32IndexerBwdDenseThd::MixedFp32IndexerBwdDenseThd(const IndexerBwdDenseThdProblem& problem) {
    index_q_        = problem.getIndexQMemory();
    weights_        = problem.getWeightsMemory();
    index_k_        = problem.getIndexKMemory();
    attn_score_     = static_cast<const float*>(problem.getAttnScoreMemory());
    attn_l1norm_    = static_cast<const float*>(problem.getAttnL1NormMemory());
    index_lse_      = static_cast<const float*>(problem.getIndexLseMemory());
    cu_seqlens_q_   = static_cast<const int*>(problem.getCuSeqLensQMemory());
    cu_seqlens_k_   = static_cast<const int*>(problem.getCuSeqLensKMemory());
    causal_offsets_ = problem.getCausalOffsetsMemory() == nullptr
                          ? nullptr
                          : static_cast<const int*>(problem.getCausalOffsetsMemory());
    // The kernel reads the predictions and writes their gradient through one
    // buffer, which the Problem guarantees to be the same address.
    score_gradient_ = static_cast<float*>(problem.getGradIndexScoreMemory());
    dq_             = problem.getDqMemory();
    dw_             = problem.getDwMemory();
    dk_             = problem.getDkMemory();
    total_q_        = static_cast<int>(problem.getTotalQ());
    total_k_        = static_cast<int>(problem.getTotalK());
    max_seqlen_kv_  = static_cast<int>(problem.getMaxSeqlenKv());
    heads_          = static_cast<int>(problem.getHeads());
    head_dim_       = static_cast<int>(problem.getHeadDim());
    launch_         = bindMixedFp32IndexerBwdDenseThd(head_dim_);
    num_sequences_  = static_cast<int>(problem.getNumSequences());
    ratio_          = static_cast<int>(problem.getRatio());
    sm_scale_       = problem.getSmScale();
    loss_coeff_     = problem.getLossCoeff();
    grad_loss_      = 0.0F;

    workspace_bytes_    = 0;
    dk_float_offset_    = workspace_bytes_;
    workspace_bytes_   += static_cast<std::uint64_t>(total_k_) * static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    done_count_offset_  = workspace_bytes_;
    workspace_bytes_   += kCounterCount * sizeof(int);

    // Conversion buffers follow this implementation's FP32 kernel scratch.
    index_q_type_     = problem.getIndexQDataType();
    index_q_elements_ = problem.getTotalQ() * problem.getHeads() * problem.getHeadDim();
    if (index_q_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    index_q_conversion_offset_ = workspace_bytes_;
    if (index_q_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += index_q_elements_ * sizeof(float); }
    weights_type_     = problem.getWeightsDataType();
    weights_elements_ = problem.getTotalQ() * problem.getHeads();
    if (weights_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    weights_conversion_offset_ = workspace_bytes_;
    if (weights_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += weights_elements_ * sizeof(float); }
    index_k_type_     = problem.getIndexKDataType();
    index_k_elements_ = problem.getTotalK() * problem.getHeadDim();
    if (index_k_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    index_k_conversion_offset_ = workspace_bytes_;
    if (index_k_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += index_k_elements_ * sizeof(float); }
    dq_type_     = problem.getDqDataType();
    dq_elements_ = problem.getTotalQ() * problem.getHeads() * problem.getHeadDim();
    if (dq_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    dq_conversion_offset_ = workspace_bytes_;
    if (dq_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += dq_elements_ * sizeof(float); }
    dw_type_     = problem.getDwDataType();
    dw_elements_ = problem.getTotalQ() * problem.getHeads();
    if (dw_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    dw_conversion_offset_ = workspace_bytes_;
    if (dw_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += dw_elements_ * sizeof(float); }
    dk_type_     = problem.getDkDataType();
    dk_elements_ = problem.getTotalK() * problem.getHeadDim();
    if (dk_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    dk_conversion_offset_ = workspace_bytes_;
    if (dk_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += dk_elements_ * sizeof(float); }
    // The kernel reads the converted tensors in 16-byte vectors, and the caller's workspace is aligned only
    // as far as its allocator: a vector's worth of slack lines the first one up.
    workspace_bytes_ += kDenseScoreVectorBytes;
}

void MixedFp32IndexerBwdDenseThd::execute(void* workspace, uint64_t, hipStream_t stream) const {
    // The converted tensors start at the workspace's next 16-byte boundary.
    unsigned char* const base = reinterpret_cast<unsigned char*>(
        (reinterpret_cast<std::uintptr_t>(workspace) + kDenseScoreVectorBytes - 1) & ~(kDenseScoreVectorBytes - 1));
    const void* index_q_compute = index_q_;
    if (index_q_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + index_q_conversion_offset_;
        castMixedFp32IndexerBwdDenseThd(
            index_q_, converted, index_q_type_, FTRAIN_DATA_TYPE_FP32, index_q_elements_, stream);
        index_q_compute = converted;
    }
    const void* weights_compute = weights_;
    if (weights_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + weights_conversion_offset_;
        castMixedFp32IndexerBwdDenseThd(
            weights_, converted, weights_type_, FTRAIN_DATA_TYPE_FP32, weights_elements_, stream);
        weights_compute = converted;
    }
    const void* index_k_compute = index_k_;
    if (index_k_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + index_k_conversion_offset_;
        castMixedFp32IndexerBwdDenseThd(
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

    float* const dk_float = reinterpret_cast<float*>(base + dk_float_offset_);
    int* const done_count = reinterpret_cast<int*>(base + done_count_offset_);
    const std::uint64_t dk_float_bytes =
        static_cast<std::uint64_t>(total_k_) * static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    mixedFp32IndexerBwdDenseThdZeroWorkspace(stream, dk_float, dk_float_bytes);
    mixedFp32IndexerBwdDenseThdZeroWorkspace(stream, done_count, kCounterCount * sizeof(int));

    const bool launched = launch_(stream,
                                  index_q_compute,
                                  weights_compute,
                                  index_k_compute,
                                  attn_score_,
                                  attn_l1norm_,
                                  score_gradient_,
                                  index_lse_,
                                  dq_compute,
                                  dw_compute,
                                  dk_compute,
                                  dk_float,
                                  done_count,
                                  cu_seqlens_q_,
                                  cu_seqlens_k_,
                                  causal_offsets_,
                                  total_q_,
                                  total_k_,
                                  max_seqlen_kv_,
                                  heads_,
                                  head_dim_,
                                  num_sequences_,
                                  ratio_,
                                  sm_scale_,
                                  loss_coeff_,
                                  grad_loss_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "IndexerBwdDenseThd kernel rejected a shape its applicability check accepted");
    }

    if (dq_type_ != FTRAIN_DATA_TYPE_FP32) {
        castMixedFp32IndexerBwdDenseThd(dq_compute, dq_, FTRAIN_DATA_TYPE_FP32, dq_type_, dq_elements_, stream);
    }
    if (dw_type_ != FTRAIN_DATA_TYPE_FP32) {
        castMixedFp32IndexerBwdDenseThd(dw_compute, dw_, FTRAIN_DATA_TYPE_FP32, dw_type_, dw_elements_, stream);
    }
    if (dk_type_ != FTRAIN_DATA_TYPE_FP32) {
        castMixedFp32IndexerBwdDenseThd(dk_compute, dk_, FTRAIN_DATA_TYPE_FP32, dk_type_, dk_elements_, stream);
    }
}

}  // namespace dsa
}  // namespace ftrain
