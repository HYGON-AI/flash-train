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
#include "flash_train/dsa/dense_indexer_score/fp32_dense_indexer_score.hpp"
#include "flash_train/dsa/indexer_fwd_thd/mixed_fp32_indexer_fwd_thd.hpp"

// Device capability and shape applicability belong to host-side configuration.
// Select the storage-conversion launch on the host.
namespace ftrain {
namespace dsa {
void castMixedFp32IndexerFwdThd(const void* source, void* destination, FTrainDataType source_type,
                                FTrainDataType destination_type, std::uint64_t elements, hipStream_t stream) {
    if (elements == 0) { return; }
    if (source_type == FTRAIN_DATA_TYPE_BF16 && destination_type == FTRAIN_DATA_TYPE_FP32) {
        launchMixedFp32IndexerFwdThdCastBf16ToFp32(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP16 && destination_type == FTRAIN_DATA_TYPE_FP32) {
        launchMixedFp32IndexerFwdThdCastFp16ToFp32(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP32 && destination_type == FTRAIN_DATA_TYPE_BF16) {
        launchMixedFp32IndexerFwdThdCastFp32ToBf16(source, destination, elements, stream);
    } else if (source_type == FTRAIN_DATA_TYPE_FP32 && destination_type == FTRAIN_DATA_TYPE_FP16) {
        launchMixedFp32IndexerFwdThdCastFp32ToFp16(source, destination, elements, stream);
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

static size_t dense_mmac_shm(int Hq, int D, int Sk, bool bwd) {
    int Hq_pad  = (Hq + 15) & ~15;
    int dd      = bwd ? D : (D < (128) ? D : (128));
    size_t sz   = (size_t)(32) * (dd + 8) * 2;  // k_lds
    sz         += (size_t)Sk * 4;               // score
    if (bwd) {
        // K, score-gradient, reduction and BF16 dS tiles; Q stays in registers.
        sz += (256) * 4;                        // red
        sz += (size_t)Hq_pad * ((32) + 2) * 2;  // a_lds (ALDS = 34)
    } else {
        sz += (size_t)Hq_pad * (dd + 8) * 2;  // q_lds (forward kernels)
        sz += (256) * 4;                      // red (denom)
    }
    return sz;
}

static inline bool dense_mmac_shm_fits(int Hq, int D, int Sk, bool bwd) {
    const int max_lds = dsa_shared_memory_limit();
    if (!bwd) return dense_mmac_shm(Hq, D, Sk, false) <= (size_t)max_lds;
    int Hq_pad = (Hq + 15) & ~15;
    return dense_mmac_shm(Hq, D, Sk, true) <= (size_t)max_lds;
}

template<typename C>
static inline size_t dense_mmac_dtype_shm(int score_stride) {
    constexpr int dchunk = (sizeof(C) == 4 ? 64 : 128);
    constexpr int pad    = sizeof(C) == 4 ? 10 : 2;
    constexpr int ld     = dchunk + pad;
    return (size_t)(64 + (32)) * ld * sizeof(C) + (size_t)score_stride * sizeof(float) + (size_t)(256) * sizeof(float);
}

static inline bool dense_mmac_storage_fits(int heads, int width, int keys, bool packed) {
    if (heads <= 0 || heads > 128 || width <= 0 || width > 576 || width % 16 || keys <= 0) return false;
    if (dense_mmac_supported()) {
        return denseTypedScoreTileColumns(FTRAIN_DATA_TYPE_FP32, keys, dsa_shared_memory_limit()) != 0;
    }
    if (!dense_mmac_shm_fits(heads, width, keys, false)) return false;
    { return dsa_shared_memory_fits(dense_mmac_dtype_shm<float>(keys)); }
}
}  // namespace

bool mixedFp32IndexerFwdThdLaunchFits(int heads, int width, int keys) {
    return dense_mmac_storage_fits(heads, width, keys, true);
}

bool mixedFp32IndexerFwdThdDenseMmacSupported() { return dense_mmac_supported(); }

namespace {

constexpr std::uint64_t kMaxHeadDim       = 576;
constexpr std::uint64_t kHeadDimAlignment = 16;

}  // namespace

// Whether the call takes the native path, whose kernel adds no atomics: Q/K enter the BF16 MMAC directly, in the
// one shape the transposed kernel takes as it is.
bool nativeKpool(const IndexerFwdThdProblem& problem) {
    return problem.getQueryDataType() == FTRAIN_DATA_TYPE_BF16 && problem.getKeyDataType() == FTRAIN_DATA_TYPE_BF16 &&
           problem.getWeightsDataType() == FTRAIN_DATA_TYPE_FP32 && problem.getQueryHeads() == 32 &&
           problem.getHeadDim() == 128 && problem.getRatio() == 4 && problem.getTotalQ() >= 512 &&
           problem.getMaxSeqlenKv() >= 512 &&
           ((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
             reinterpret_cast<std::uintptr_t>(problem.getKeyMemory())) &
            15) == 0 &&
           problem.getDevice().arch == "gfx938";
}

bool MixedFp32IndexerFwdThd::isApplicable(const IndexerFwdThdProblem& problem) {
    // The widening path's kernel adds its partial scores by atomics: under FTRAIN_FORCE_DETERMINISTIC only
    // the native path is an option.
    if (problem.getRestrictions().force_deterministic && !nativeKpool(problem)) { return false; }
    if (problem.getQueryHeads() == 0) { return false; }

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
        reinterpret_cast<std::uintptr_t>(problem.getCuSeqLensQMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getCuSeqLensKvMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getScoresMemory()) % alignof(float) != 0) {
        return false;
    }
    // nullptr selects zero causal offsets; only supplied offsets need address validation.
    if (problem.getCausalOffsetsMemory() != nullptr &&
        reinterpret_cast<std::uintptr_t>(problem.getCausalOffsetsMemory()) % alignof(std::int32_t) != 0) {
        return false;
    }
    if (problem.getTotalK() == 0 || problem.getTotalQ() == 0) { return false; }
    if (problem.getHeadDim() == 0 || problem.getHeadDim() > kMaxHeadDim ||
        problem.getHeadDim() % kHeadDimAlignment != 0) {
        return false;
    }
    if (!mixedFp32IndexerFwdThdDenseMmacSupported()) { return false; }
    if (!mixedFp32IndexerFwdThdLaunchFits(static_cast<int>(problem.getQueryHeads()),
                                          static_cast<int>(problem.getHeadDim()),
                                          static_cast<int>(problem.getMaxSeqlenKv()))) {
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

std::uint64_t MixedFp32IndexerFwdThd::getRequiredWorkspaceBytes() const noexcept { return workspace_bytes_; }

MixedFp32IndexerFwdThd::MixedFp32IndexerFwdThd(const IndexerFwdThdProblem& problem) {
    q_              = problem.getQueryMemory();
    k_              = problem.getKeyMemory();
    w_              = problem.getWeightsMemory();
    cu_seqlens_q_   = static_cast<const int*>(problem.getCuSeqLensQMemory());
    cu_seqlens_kv_  = static_cast<const int*>(problem.getCuSeqLensKvMemory());
    causal_offsets_ = problem.getCausalOffsetsMemory() == nullptr
                          ? nullptr
                          : static_cast<const int*>(problem.getCausalOffsetsMemory());
    scores_         = static_cast<float*>(problem.getScoresMemory());
    total_q_        = static_cast<int>(problem.getTotalQ());
    total_k_        = static_cast<int>(problem.getTotalK());
    max_seqlen_kv_  = static_cast<int>(problem.getMaxSeqlenKv());
    query_heads_    = static_cast<int>(problem.getQueryHeads());
    head_dim_       = static_cast<int>(problem.getHeadDim());
    num_sequences_  = static_cast<int>(problem.getNumSequences());
    ratio_          = static_cast<int>(problem.getRatio());
    sm_scale_       = problem.getSmScale();

    // BF16 Q/K operands are exact in FP32, while the KPool weights must stay FP32.
    const bool native_kpool = nativeKpool(problem);

    workspace_bytes_ = 0;
    if (native_kpool) return;

    q_type_              = problem.getQueryDataType();
    q_elements_          = problem.getTotalQ() * problem.getQueryHeads() * problem.getHeadDim();
    q_conversion_offset_ = workspace_bytes_;
    if (q_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += q_elements_ * sizeof(float); }
    k_type_              = problem.getKeyDataType();
    k_elements_          = problem.getTotalK() * problem.getHeadDim();
    k_conversion_offset_ = workspace_bytes_;
    if (k_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += k_elements_ * sizeof(float); }
    w_type_              = problem.getWeightsDataType();
    w_elements_          = problem.getTotalQ() * problem.getQueryHeads();
    w_conversion_offset_ = workspace_bytes_;
    if (w_type_ != FTRAIN_DATA_TYPE_FP32) { workspace_bytes_ += w_elements_ * sizeof(float); }
    // The kernel reads the converted tensors in 16-byte vectors, and the caller's workspace is aligned only
    // as far as its allocator: a vector's worth of slack lines the first one up.
    workspace_bytes_ += kDenseScoreVectorBytes;
}

void MixedFp32IndexerFwdThd::execute(void* workspace, uint64_t, hipStream_t stream) const {
    // The converted tensors start at the workspace's next 16-byte boundary.
    unsigned char* const base = reinterpret_cast<unsigned char*>(
        (reinterpret_cast<std::uintptr_t>(workspace) + kDenseScoreVectorBytes - 1) & ~(kDenseScoreVectorBytes - 1));
    // Mixed storage always needs conversion workspace on the generic path.
    if (workspace_bytes_ == 0) {
        launchBf16QkFp32WeightIndexerFwdThd(stream,
                                            q_,
                                            k_,
                                            w_,
                                            scores_,
                                            cu_seqlens_q_,
                                            cu_seqlens_kv_,
                                            causal_offsets_,
                                            total_q_,
                                            total_k_,
                                            max_seqlen_kv_,
                                            num_sequences_,
                                            sm_scale_);
        return;
    }

    const void* q_compute = q_;
    if (q_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + q_conversion_offset_;
        castMixedFp32IndexerFwdThd(q_, converted, q_type_, FTRAIN_DATA_TYPE_FP32, q_elements_, stream);
        q_compute = converted;
    }
    const void* k_compute = k_;
    if (k_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + k_conversion_offset_;
        castMixedFp32IndexerFwdThd(k_, converted, k_type_, FTRAIN_DATA_TYPE_FP32, k_elements_, stream);
        k_compute = converted;
    }
    const void* w_compute = w_;
    if (w_type_ != FTRAIN_DATA_TYPE_FP32) {
        void* converted = base + w_conversion_offset_;
        castMixedFp32IndexerFwdThd(w_, converted, w_type_, FTRAIN_DATA_TYPE_FP32, w_elements_, stream);
        w_compute = converted;
    }

    const bool launched = launchMixedFp32IndexerFwdThd(stream,
                                                       q_compute,
                                                       k_compute,
                                                       w_compute,
                                                       scores_,
                                                       cu_seqlens_q_,
                                                       cu_seqlens_kv_,
                                                       causal_offsets_,
                                                       total_q_,
                                                       total_k_,
                                                       max_seqlen_kv_,
                                                       query_heads_,
                                                       /*kv_heads=*/1,
                                                       head_dim_,
                                                       num_sequences_,
                                                       ratio_,
                                                       sm_scale_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "IndexerFwdThd kernel rejected a shape its applicability check accepted");
    }
}

}  // namespace dsa
}  // namespace ftrain
