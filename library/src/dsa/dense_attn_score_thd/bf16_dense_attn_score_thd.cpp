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
#include "flash_train/dsa/dense_attn_score_thd/bf16_dense_attn_score_thd.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace dsa {
namespace {
static inline std::size_t dsa_shared_memory_limit() { return ftrain::currentDevice().shared_memory; }

static inline bool dsa_shared_memory_fits(size_t bytes) { return bytes <= dsa_shared_memory_limit(); }

static inline bool dense_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }

static size_t dense_mmac_shm_largeD_tpl(int Hq, int D, int Sk) {
    int Hq_pad  = (Hq + 15) & ~15;
    int dd      = (D < (128) ? D : (128)) + 8;
    int qk_rows = (Hq_pad > 2 * (32)) ? Hq_pad : 2 * (32);
    return (size_t)Sk * 4 + (size_t)(256) * 4 + (size_t)qk_rows * dd * 2;
}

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

static inline bool dense_mmac_storage_fits(int heads, int width, int keys, bool packed) {
    if (heads <= 0 || heads > 128 || width <= 0 || width > 576 || width % 16 || keys <= 0) return false;
    if (!dense_mmac_shm_fits(heads, width, keys, false)) return false;

    if (width > 128 && width != 256 && width != 448 && width != 512 && width != 576) return false;
    return packed || (width <= 128 && heads <= 64) ||
           dsa_shared_memory_fits(dense_mmac_shm_largeD_tpl(heads, width, keys));
}
}  // namespace

template<class Implementation>
bool bf16DenseAttnScoreThdLaunchFits(int heads, int width, int keys) {
    if (heads <= 0 || heads > 128 || width <= 0 || width > 576 || width % 16 || keys <= 0) return false;
    if (width > 128 && width != 256 && width != 448 && width != 512 && width != 576) return false;
    // Fixed-tile algorithms do not allocate a score row in LDS. Check the
    // selected implementation's footprint, not the historical launch heuristic.
    if constexpr (Implementation::kRingTeacher) {
        return dsa_shared_memory_fits(4 * 2048 * sizeof(std::uint16_t));
    } else if constexpr (Implementation::kStaged) {
        if (dense_mmac_storage_fits(heads, width, keys, true)) return true;
        return dense_mmac_supported() && dense_mmac_shm_fits(heads, width, kDenseScoreTileColumns, false);
    }
    return false;
}

bool bf16DenseAttnScoreThdDenseMmacSupported() { return dense_mmac_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, int HEADS>
Bf16DenseAttnScoreThdLaunch bindWidth(int width) {
    switch (width) {
        case 16: return &launchBf16DenseAttnScoreThd<Implementation, 16, HEADS>;
        case 32: return &launchBf16DenseAttnScoreThd<Implementation, 32, HEADS>;
        case 48: return &launchBf16DenseAttnScoreThd<Implementation, 48, HEADS>;
        case 64: return &launchBf16DenseAttnScoreThd<Implementation, 64, HEADS>;
        case 80: return &launchBf16DenseAttnScoreThd<Implementation, 80, HEADS>;
        case 96: return &launchBf16DenseAttnScoreThd<Implementation, 96, HEADS>;
        case 112: return &launchBf16DenseAttnScoreThd<Implementation, 112, HEADS>;
        case 128: return &launchBf16DenseAttnScoreThd<Implementation, 128, HEADS>;
        case 256: return &launchBf16DenseAttnScoreThd<Implementation, 256, HEADS>;
        case 448: return &launchBf16DenseAttnScoreThd<Implementation, 448, HEADS>;
        case 512: return &launchBf16DenseAttnScoreThd<Implementation, 512, HEADS>;
        case 576: return &launchBf16DenseAttnScoreThd<Implementation, 576, HEADS>;
        default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured THD width has no symbol");
    }
}

template<class Implementation>
Bf16DenseAttnScoreThdLaunch bindBf16DenseAttnScoreThd(int width, int heads) {
    if constexpr (Implementation::kRingTeacher) {
        switch (heads) {
            case 16: return bindWidth<Implementation, 16>(width);
            case 32: return bindWidth<Implementation, 32>(width);
            case 64: return bindWidth<Implementation, 64>(width);
            case 128: return bindWidth<Implementation, 128>(width);
            default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured ring teacher has unsupported heads");
        }
    } else {
        return bindWidth<Implementation, 0>(width);
    }
}

constexpr std::uint64_t kMaxHeadDim       = 576;
constexpr std::uint64_t kHeadDimAlignment = 16;

}  // namespace

template<class Implementation>
bool Bf16DenseAttnScoreThdBase<Implementation>::isApplicable(const DenseAttnScoreThdProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if ((Implementation::kStaged) && problem.getRestrictions().force_deterministic) { return false; }
    if constexpr (Implementation::kBpermuteReduce) {
        if (problem.getQueryHeads() != 64 || problem.getHeadDim() != 512) { return false; }
    }

    // These kernels stage/cast vectors; element alignment alone is insufficient.
    if (((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKeyMemory())) &
         7) != 0) {
        return false;
    }

    if ((Implementation::kRingTeacher) && !supportsArchitecture(problem.getDevice().arch)) { return false; }

    if ((Implementation::kRingTeacher) && ((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
                                            reinterpret_cast<std::uintptr_t>(problem.getKeyMemory())) &
                                           15) != 0) {
        return false;
    }
    if (!(Implementation::kStaged ||
          ((Implementation::kRingTeacher && ((problem.getHeadDim() == 512 || problem.getHeadDim() == 576) &&
                                             (problem.getQueryHeads() == 16 || problem.getQueryHeads() == 32 ||
                                              problem.getQueryHeads() == 64 || problem.getQueryHeads() == 128)))))) {
        return false;
    }

    if (problem.getQueryHeads() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getQueryDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getKeyDataType() != FTRAIN_DATA_TYPE_BF16) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKeyMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getLseMemory()) % alignof(float) != 0 ||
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
    if (!bf16DenseAttnScoreThdDenseMmacSupported()) { return false; }
    if (!bf16DenseAttnScoreThdLaunchFits<Implementation>(static_cast<int>(problem.getQueryHeads()),
                                                         static_cast<int>(problem.getHeadDim()),
                                                         static_cast<int>(problem.getMaxSeqlenKv()))) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t Bf16DenseAttnScoreThdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return 0;
}

template<class Implementation>
Bf16DenseAttnScoreThdBase<Implementation>::Bf16DenseAttnScoreThdBase(const DenseAttnScoreThdProblem& problem) {
    q_              = problem.getQueryMemory();
    k_              = problem.getKeyMemory();
    lse_            = static_cast<const float*>(problem.getLseMemory());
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
    softmax_scale_  = problem.getSoftmaxScale();
    launch_         = bindBf16DenseAttnScoreThd<Implementation>(head_dim_, query_heads_);
}

template<class Implementation>
void Bf16DenseAttnScoreThdBase<Implementation>::execute(void*, uint64_t, hipStream_t stream) const {
    const bool launched = launch_(stream,
                                  q_,
                                  k_,
                                  lse_,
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
                                  softmax_scale_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "DenseAttnScoreThd kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16DenseAttnScoreThdBase<Bf16DenseAttnScoreThd>;
template class Bf16DenseAttnScoreThdBase<Bf16DenseAttnScoreThdRingTeacher>;
template class Bf16DenseAttnScoreThdBase<Bf16DenseAttnScoreThdRingTeacherBpermute>;
}  // namespace dsa
}  // namespace ftrain
