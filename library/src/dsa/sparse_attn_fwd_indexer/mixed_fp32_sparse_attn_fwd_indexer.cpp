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
#include "flash_train/dsa/sparse_attn_fwd_indexer/mixed_fp32_sparse_attn_fwd_indexer.hpp"

// Device capability and shape applicability belong to host-side configuration.
// Select the storage-conversion launch on the host.
namespace ftrain {
namespace dsa {
void castMixedFp32SparseAttnFwdIndexer(const void* source, void* destination, FTrainDataType source_type,
                                       FTrainDataType destination_type, std::uint64_t elements, hipStream_t stream) {
    if (elements == 0) { return; }
    if (source_type == FTRAIN_DATA_TYPE_BF16 && destination_type == FTRAIN_DATA_TYPE_FP32) {
        launchMixedFp32SparseAttnFwdIndexerCastBf16ToFp32(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP16 && destination_type == FTRAIN_DATA_TYPE_FP32) {
        launchMixedFp32SparseAttnFwdIndexerCastFp16ToFp32(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP32 && destination_type == FTRAIN_DATA_TYPE_BF16) {
        launchMixedFp32SparseAttnFwdIndexerCastFp32ToBf16(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP32 && destination_type == FTRAIN_DATA_TYPE_FP16) {
        launchMixedFp32SparseAttnFwdIndexerCastFp32ToFp16(source, destination, elements, stream);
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

static inline bool sparse_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }

static inline bool sparse_attn_fused_supported() { return sparse_mmac_supported(); }
}  // namespace

bool mixedFp32SparseAttnFwdIndexerLaunchFits(int width, int columns) {
    if (width != 512 && width != 576) return false;
    return dsa_shared_memory_fits((16ULL * (width + 10) + 1024) * 4 + static_cast<std::size_t>(columns) * 4);
}

bool mixedFp32SparseAttnFwdIndexerSparseAttnFusedSupported() { return sparse_attn_fused_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
MixedFp32SparseAttnFwdIndexerLaunch bindMixedFp32SparseAttnFwdIndexer(int width) {
    if (width == 576) return &launchMixedFp32SparseAttnFwdIndexer<576>;
    return &launchMixedFp32SparseAttnFwdIndexer<512>;
}

bool supportsValueWidth(const SparseAttnFwdIndexerProblem& problem) noexcept { return problem.getValueDim() == 512; }

constexpr std::uint64_t kMaxHeadDim = 576;
constexpr std::uint64_t kValueDim   = 512;

}  // namespace

bool MixedFp32SparseAttnFwdIndexer::isApplicable(const SparseAttnFwdIndexerProblem& problem) {
    if (problem.getHeads() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (problem.getKvDataType() == problem.getQueryDataType()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP32) { return false; }
    if ((problem.getQueryDataType() != FTRAIN_DATA_TYPE_FP32 && problem.getQueryDataType() != FTRAIN_DATA_TYPE_FP16 &&
         problem.getQueryDataType() != FTRAIN_DATA_TYPE_BF16) ||
        (problem.getKvDataType() != FTRAIN_DATA_TYPE_FP32 && problem.getKvDataType() != FTRAIN_DATA_TYPE_FP16 &&
         problem.getKvDataType() != FTRAIN_DATA_TYPE_BF16) ||
        problem.getOutDataType() != problem.getQueryDataType()) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) %
                (problem.getQueryDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKvMemory()) %
                (problem.getKvDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnSinkMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getOutMemory()) %
                (problem.getOutDataType() == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getMaxLogitsMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getLseMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getLseIndexerMemory()) % alignof(float) != 0) {
        return false;
    }
    // nullptr selects the full top-k extent; only supplied lengths need address validation.
    if (problem.getTopkLengthMemory() != nullptr &&
        reinterpret_cast<std::uintptr_t>(problem.getTopkLengthMemory()) % alignof(std::int32_t) != 0) {
        return false;
    }
    if (!problem.hasNonEmptyInputs()) { return false; }
    if (!problem.hasSingleKvHead()) { return false; }
    if (problem.getHeadDim() < kValueDim || problem.getHeadDim() > kMaxHeadDim || problem.getHeadDim() % 16 != 0) {
        return false;
    }
    if (!supportsValueWidth(problem)) { return false; }
    if (!problem.hasValidSelection()) { return false; }
    if (!mixedFp32SparseAttnFwdIndexerSparseAttnFusedSupported()) { return false; }
    if (!mixedFp32SparseAttnFwdIndexerLaunchFits(static_cast<int>(problem.getHeadDim()),
                                                 static_cast<int>(problem.getSelectionWidth()))) {
        return false;
    }

    // The kv that stays FP32 goes to the kernel's vector reads as they are.
    const std::uintptr_t vectors =
        problem.getKvDataType() == FTRAIN_DATA_TYPE_FP32 ? reinterpret_cast<std::uintptr_t>(problem.getKvMemory()) : 0;
    if (vectors % kDenseScoreVectorBytes != 0) { return false; }

    return true;
}

std::uint64_t MixedFp32SparseAttnFwdIndexer::getRequiredWorkspaceBytes() const noexcept { return workspace_bytes_; }

MixedFp32SparseAttnFwdIndexer::MixedFp32SparseAttnFwdIndexer(const SparseAttnFwdIndexerProblem& problem) {
    q_               = problem.getQueryMemory();
    kv_              = problem.getKvMemory();
    attn_sink_       = static_cast<const float*>(problem.getAttnSinkMemory());
    topk_indices_    = static_cast<const int*>(problem.getTopkIndicesMemory());
    topk_length_     = static_cast<const int*>(problem.getTopkLengthMemory());
    out_             = problem.getOutMemory();
    max_logits_      = static_cast<float*>(problem.getMaxLogitsMemory());
    lse_             = static_cast<float*>(problem.getLseMemory());
    lse_indexer_     = static_cast<float*>(problem.getLseIndexerMemory());
    indexer_topk_    = static_cast<int>(problem.getIndexerTopk());
    tokens_          = static_cast<int>(problem.getTokens());
    heads_           = static_cast<int>(problem.getHeads());
    head_dim_        = static_cast<int>(problem.getHeadDim());
    value_dim_       = static_cast<int>(problem.getValueDim());
    kv_tokens_       = static_cast<int>(problem.getKvTokens());
    selection_width_ = static_cast<int>(problem.getSelectionWidth());
    softmax_scale_   = problem.getSoftmaxScale();
    launch_          = bindMixedFp32SparseAttnFwdIndexer(head_dim_);

    // Conversion buffers follow this implementation's FP32 kernel scratch.
    workspace_bytes_     = 0;
    q_type_              = problem.getQueryDataType();
    q_elements_          = problem.getTokens() * problem.getHeads() * problem.getHeadDim();
    q_conversion_offset_ = workspace_bytes_;
    if (q_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += q_elements_ * sizeof(float); }
    kv_type_              = problem.getKvDataType();
    kv_elements_          = problem.getKvTokens() * problem.getHeadDim();
    kv_conversion_offset_ = workspace_bytes_;
    if (kv_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += kv_elements_ * sizeof(float); }
    out_type_              = problem.getOutDataType();
    out_elements_          = problem.getTokens() * problem.getHeads() * problem.getValueDim();
    out_conversion_offset_ = workspace_bytes_;
    if (out_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += out_elements_ * sizeof(float); }
    // The kernel reads the converted tensors in 16-byte vectors, and the caller's workspace is aligned only
    // as far as its allocator: a vector's worth of slack lines the first one up.
    workspace_bytes_ += kDenseScoreVectorBytes;
}

void MixedFp32SparseAttnFwdIndexer::execute(void* workspace, uint64_t, hipStream_t stream) const {
    // The converted tensors start at the workspace's next 16-byte boundary.
    unsigned char* const base = reinterpret_cast<unsigned char*>(
        (reinterpret_cast<std::uintptr_t>(workspace) + kDenseScoreVectorBytes - 1) & ~(kDenseScoreVectorBytes - 1));
    const void* q_compute = q_;
    if (q_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + q_conversion_offset_;
        castMixedFp32SparseAttnFwdIndexer(q_, converted, q_type_, FTRAIN_DATA_TYPE_FP32, q_elements_, stream);
        q_compute = converted;
    }
    const void* kv_compute = kv_;
    if (kv_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + kv_conversion_offset_;
        castMixedFp32SparseAttnFwdIndexer(kv_, converted, kv_type_, FTRAIN_DATA_TYPE_FP32, kv_elements_, stream);
        kv_compute = converted;
    }
    void* out_compute = out_;
    if (out_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + out_conversion_offset_;
        out_compute     = converted;
    }

    const bool launched = launch_(stream,
                                  q_compute,
                                  kv_compute,
                                  attn_sink_,
                                  topk_indices_,
                                  out_compute,
                                  max_logits_,
                                  lse_,
                                  lse_indexer_,
                                  topk_length_,
                                  indexer_topk_,
                                  tokens_,
                                  heads_,
                                  head_dim_,
                                  value_dim_,
                                  kv_tokens_,
                                  selection_width_,
                                  softmax_scale_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "SparseAttnFwdIndexer kernel rejected a shape its applicability check accepted");
    }

    if (out_type_ != FTRAIN_DATA_TYPE_FP32) {
        castMixedFp32SparseAttnFwdIndexer(out_compute, out_, FTRAIN_DATA_TYPE_FP32, out_type_, out_elements_, stream);
    }
}

}  // namespace dsa
}  // namespace ftrain
