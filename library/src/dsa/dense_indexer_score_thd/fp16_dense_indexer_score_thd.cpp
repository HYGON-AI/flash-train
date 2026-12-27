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
#include "flash_train/dsa/dense_indexer_score_thd/fp16_dense_indexer_score_thd.hpp"

// Device capability and shape applicability belong to host-side configuration.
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
        return denseTypedScoreTileColumns(FTRAIN_DATA_TYPE_FP16, keys, dsa_shared_memory_limit()) != 0;
    }
    if (!dense_mmac_shm_fits(heads, width, keys, false)) return false;

    { return dsa_shared_memory_fits(dense_mmac_dtype_shm<std::uint16_t>(keys)); }
}
}  // namespace

bool fp16DenseIndexerScoreThdLaunchFits(int heads, int width, int keys) {
    return dense_mmac_storage_fits(heads, width, keys, true);
}

bool fp16DenseIndexerScoreThdDenseMmacSupported() { return dense_mmac_supported(); }

namespace {

constexpr std::uint64_t kMaxHeadDim       = 576;
constexpr std::uint64_t kHeadDimAlignment = 16;

}  // namespace

bool Fp16DenseIndexerScoreThd::isApplicable(const DenseIndexerScoreThdProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if (problem.getRestrictions().force_deterministic) { return false; }
    // dsa_copy_as stages complete vectors, not just individual elements.
    if (((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKeyMemory())) &
         15) != 0) {
        return false;
    }

    if (problem.getQueryHeads() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_FP16) { return false; }
    if (problem.getQueryDataType() != FTRAIN_DATA_TYPE_FP16 || problem.getKeyDataType() != FTRAIN_DATA_TYPE_FP16 ||
        problem.getWeightsDataType() != FTRAIN_DATA_TYPE_FP16) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKeyMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getCuSeqLensQMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getCuSeqLensKvMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getOutMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDenomMemory()) % alignof(float) != 0) {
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
    if (!fp16DenseIndexerScoreThdDenseMmacSupported()) { return false; }
    if (!fp16DenseIndexerScoreThdLaunchFits(static_cast<int>(problem.getQueryHeads()),
                                            static_cast<int>(problem.getHeadDim()),
                                            static_cast<int>(problem.getMaxSeqlenKv()))) {
        return false;
    }
    return true;
}

std::uint64_t Fp16DenseIndexerScoreThd::getRequiredWorkspaceBytes() const noexcept { return 0; }

Fp16DenseIndexerScoreThd::Fp16DenseIndexerScoreThd(const DenseIndexerScoreThdProblem& problem) {
    q_              = problem.getQueryMemory();
    k_              = problem.getKeyMemory();
    w_              = problem.getWeightsMemory();
    cu_seqlens_q_   = static_cast<const int*>(problem.getCuSeqLensQMemory());
    cu_seqlens_kv_  = static_cast<const int*>(problem.getCuSeqLensKvMemory());
    causal_offsets_ = problem.getCausalOffsetsMemory() == nullptr
                          ? nullptr
                          : static_cast<const int*>(problem.getCausalOffsetsMemory());
    out_            = static_cast<float*>(problem.getOutMemory());
    denom_          = static_cast<float*>(problem.getDenomMemory());
    total_q_        = static_cast<int>(problem.getTotalQ());
    total_k_        = static_cast<int>(problem.getTotalK());
    max_seqlen_kv_  = static_cast<int>(problem.getMaxSeqlenKv());
    query_heads_    = static_cast<int>(problem.getQueryHeads());
    head_dim_       = static_cast<int>(problem.getHeadDim());
    num_sequences_  = static_cast<int>(problem.getNumSequences());
    ratio_          = static_cast<int>(problem.getRatio());
    sm_scale_       = problem.getSmScale();
}

void Fp16DenseIndexerScoreThd::execute(void*, uint64_t, hipStream_t stream) const {
    const bool launched = launchFp16DenseIndexerScoreThd(stream,
                                                         q_,
                                                         k_,
                                                         w_,
                                                         out_,
                                                         denom_,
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
                     "DenseIndexerScoreThd kernel rejected a shape its applicability check accepted");
    }
}

}  // namespace dsa
}  // namespace ftrain
