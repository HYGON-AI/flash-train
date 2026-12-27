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
#include "flash_train/dsa/dense_attn_score/bf16_dense_attn_score.hpp"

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

static inline size_t dense_mmac_shm_v2(int D, int Sk) {
    return (size_t)(32) * (D + 8) * 2 + (size_t)Sk * 4 + (256) * 4;
}
}  // namespace

template<class Implementation>
bool bf16DenseAttnScoreLaunchFits(int heads, int width, int keys) {
    if (heads <= 0 || heads > 128 || width <= 0 || width > 576 || width % 16 || keys <= 0) return false;
    if (width > 128 && width != 256 && width != 448 && width != 512 && width != 576) return false;
    // Fixed-tile algorithms do not allocate a score row in LDS. Check the
    // selected implementation's footprint, not the historical launch heuristic.
    if constexpr (Implementation::kRingTeacher) {
        return dsa_shared_memory_fits(4 * 2048 * sizeof(std::uint16_t));
    } else if constexpr (Implementation::kLargeD) {
        const auto lds_budget = dsa_shared_memory_limit();
        return dense_mmac_shm_largeD_tpl(heads, width, keys) <= static_cast<std::size_t>(lds_budget) ||
               (dense_mmac_supported() && denseTypedScoreTileColumns(FTRAIN_DATA_TYPE_BF16, keys, lds_budget) != 0);
    } else if constexpr (Implementation::kStaged) {
        const auto lds_budget = dsa_shared_memory_limit();
        return dense_mmac_shm(heads, width, keys, false) <= static_cast<std::size_t>(lds_budget) ||
               (dense_mmac_supported() && denseTypedScoreTileColumns(FTRAIN_DATA_TYPE_BF16, keys, lds_budget) != 0);
    } else if constexpr (Implementation::kHoisted) {
        return dsa_shared_memory_fits(dense_mmac_shm_v2(width, keys));
    }
    return false;
}

bool bf16DenseAttnScoreDenseMmacSupported() { return dense_mmac_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, int HEADS>
Bf16DenseAttnScoreLaunch bindWidth(int width) {
    if constexpr (Implementation::kRingTeacher) {
        if (width == 576) return &launchBf16DenseAttnScore<Implementation, 576, HEADS>;
        return &launchBf16DenseAttnScore<Implementation, 512, HEADS>;
    } else if constexpr (Implementation::kHoisted) {
        if (width == 128) return &launchBf16DenseAttnScore<Implementation, 128, HEADS>;
        return &launchBf16DenseAttnScore<Implementation, 64, HEADS>;
    } else if constexpr (Implementation::kLargeD) {
        switch (width) {
            case 16: return &launchBf16DenseAttnScore<Implementation, 16, HEADS>;
            case 32: return &launchBf16DenseAttnScore<Implementation, 32, HEADS>;
            case 48: return &launchBf16DenseAttnScore<Implementation, 48, HEADS>;
            case 64: return &launchBf16DenseAttnScore<Implementation, 64, HEADS>;
            case 80: return &launchBf16DenseAttnScore<Implementation, 80, HEADS>;
            case 96: return &launchBf16DenseAttnScore<Implementation, 96, HEADS>;
            case 112: return &launchBf16DenseAttnScore<Implementation, 112, HEADS>;
            case 128: return &launchBf16DenseAttnScore<Implementation, 128, HEADS>;
            case 256: return &launchBf16DenseAttnScore<Implementation, 256, HEADS>;
            case 448: return &launchBf16DenseAttnScore<Implementation, 448, HEADS>;
            case 512: return &launchBf16DenseAttnScore<Implementation, 512, HEADS>;
            case 576: return &launchBf16DenseAttnScore<Implementation, 576, HEADS>;
            default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured dense width is not instantiated");
        }
    } else {
        return &launchBf16DenseAttnScore<Implementation, 0, HEADS>;
    }
}

template<class Implementation>
Bf16DenseAttnScoreLaunch bindBf16DenseAttnScore(int width, int heads) {
    if constexpr (Implementation::kRingTeacher) {
        if (width != 512 && width != 576) {
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured ring teacher requires D=512 or D=576");
        }
        switch (heads) {
            case 16: return bindWidth<Implementation, 16>(width);
            case 32: return bindWidth<Implementation, 32>(width);
            case 64: return bindWidth<Implementation, 64>(width);
            case 128: return bindWidth<Implementation, 128>(width);
            default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured ring teacher has unsupported heads");
        }
    } else if constexpr (Implementation::kHoisted) {
        switch (heads) {
            case 16: return bindWidth<Implementation, 16>(width);
            case 32: return bindWidth<Implementation, 32>(width);
            case 64: return bindWidth<Implementation, 64>(width);
            case 128: return bindWidth<Implementation, 128>(width);
            default: return bindWidth<Implementation, 0>(width);
        }
    } else {
        return bindWidth<Implementation, 0>(width);
    }
}

constexpr std::uint64_t kMaxHeadDim       = 576;
constexpr std::uint64_t kHeadDimAlignment = 16;

}  // namespace

template<class Implementation>
bool Bf16DenseAttnScoreBase<Implementation>::isApplicable(const DenseAttnScoreProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if ((Implementation::kStaged || Implementation::kLargeD || Implementation::kHoisted) &&
        problem.getRestrictions().force_deterministic) {
        return false;
    }
    if constexpr (Implementation::kPadding) {
        if (problem.getQueryHeads() != 64 || problem.getHeadDim() != 576 || problem.getRatio() != 1 ||
            problem.getQueryLength() < 512 || problem.getKeyLength() < 512 ||
            problem.getBatch() > 2147483647ULL / problem.getQueryLength() ||
            problem.getKeyLength() > 2147483647ULL / (576 * 2)) {
            return false;
        }
        if (((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
              reinterpret_cast<std::uintptr_t>(problem.getKeyMemory())) &
             15) != 0) {
            return false;
        }
    }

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
    if (!(((Implementation::kRingTeacher && ((problem.getHeadDim() == 512 || problem.getHeadDim() == 576) &&
                                             (problem.getQueryHeads() == 16 || problem.getQueryHeads() == 32 ||
                                              problem.getQueryHeads() == 64 || problem.getQueryHeads() == 128)))) ||
          ((Implementation::kStaged && (problem.getQueryHeads() <= 64 && problem.getHeadDim() <= 128)) ||
           (Implementation::kLargeD) ||
           (Implementation::kHoisted && (problem.getQueryHeads() <= 64 && problem.getQueryHeads() % 16 == 0 &&
                                         (problem.getHeadDim() == 64 || problem.getHeadDim() == 128)))))) {
        return false;
    }

    if (problem.getBatch() == 0 || problem.getQueryHeads() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getQueryDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getKeyDataType() != FTRAIN_DATA_TYPE_BF16) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKeyMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getLseMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getOutMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDenomMemory()) % alignof(float) != 0) {
        return false;
    }
    if (problem.getKeyLength() == 0 || problem.getQueryLength() == 0) { return false; }
    if (problem.getHeadDim() == 0 || problem.getHeadDim() > kMaxHeadDim ||
        problem.getHeadDim() % kHeadDimAlignment != 0) {
        return false;
    }
    if (!bf16DenseAttnScoreDenseMmacSupported()) { return false; }
    if constexpr (Implementation::kStaged || Implementation::kLargeD) {
        const int heads     = static_cast<int>(problem.getQueryHeads());
        const int dim       = static_cast<int>(problem.getHeadDim());
        const int keys      = static_cast<int>(problem.getKeyLength());
        const auto bytes    = Implementation::kLargeD ? dense_mmac_shm_largeD_tpl(heads, dim, keys)
                                                      : dense_mmac_shm(heads, dim, keys, false);
        const auto operands = reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
                              reinterpret_cast<std::uintptr_t>(problem.getKeyMemory());
        if ((operands & 15) != 0 && !dsa_shared_memory_fits(bytes)) { return false; }
    }
    if (!bf16DenseAttnScoreLaunchFits<Implementation>(static_cast<int>(problem.getQueryHeads()),
                                                      static_cast<int>(problem.getHeadDim()),
                                                      static_cast<int>(problem.getKeyLength()))) {
        return false;
    }

    // The batch is the grid's second dimension, which stops at 65535.
    if (((Implementation::kRingTeacher && (problem.getQueryHeads() == 16 || problem.getQueryHeads() == 32)) ||
         Implementation::kPadding) &&
        problem.getBatch() > 65535) {
        return false;
    }

    return true;
}

template<class Implementation>
std::uint64_t Bf16DenseAttnScoreBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Bf16DenseAttnScoreBase<Implementation>::Bf16DenseAttnScoreBase(const DenseAttnScoreProblem& problem) {
    if constexpr (Implementation::kPadding) {
        groups_          = static_cast<int>((problem.getBatch() * problem.getQueryLength() + 15) / 16);
        workspace_bytes_ = (static_cast<std::uint64_t>(groups_) + 1) * sizeof(int);
    }

    q_             = problem.getQueryMemory();
    k_             = problem.getKeyMemory();
    lse_           = static_cast<const float*>(problem.getLseMemory());
    out_           = static_cast<float*>(problem.getOutMemory());
    denom_         = static_cast<float*>(problem.getDenomMemory());
    batch_         = static_cast<int>(problem.getBatch());
    query_length_  = static_cast<int>(problem.getQueryLength());
    key_length_    = static_cast<int>(problem.getKeyLength());
    query_heads_   = static_cast<int>(problem.getQueryHeads());
    head_dim_      = static_cast<int>(problem.getHeadDim());
    ratio_         = static_cast<int>(problem.getRatio());
    softmax_scale_ = problem.getSoftmaxScale();
    if constexpr (!Implementation::kPadding) {
        launch_ = bindBf16DenseAttnScore<Implementation>(head_dim_, query_heads_);
    }
}

template<class Implementation>
void Bf16DenseAttnScoreBase<Implementation>::execute([[maybe_unused]] void* workspace, uint64_t,
                                                     hipStream_t stream) const {
    bool launched;
    if constexpr (Implementation::kPadding) {
        launched = launchBf16DenseAttnScorePadding(stream,
                                                   q_,
                                                   k_,
                                                   lse_,
                                                   out_,
                                                   denom_,
                                                   batch_,
                                                   query_length_,
                                                   key_length_,
                                                   softmax_scale_,
                                                   static_cast<int*>(workspace),
                                                   groups_);
    } else {
        launched = launch_(stream,
                           q_,
                           k_,
                           lse_,
                           out_,
                           denom_,
                           batch_,
                           query_length_,
                           key_length_,
                           query_heads_,
                           1,
                           head_dim_,
                           ratio_,
                           softmax_scale_);
    }
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "DenseAttnScore kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16DenseAttnScoreBase<Bf16DenseAttnScoreRingTeacher>;
template class Bf16DenseAttnScoreBase<Bf16DenseAttnScorePadding>;
template class Bf16DenseAttnScoreBase<Bf16DenseAttnScoreRingTeacherBpermute>;
template class Bf16DenseAttnScoreBase<Bf16DenseAttnScore>;
template class Bf16DenseAttnScoreBase<Bf16DenseAttnScoreLargeD>;
template class Bf16DenseAttnScoreBase<Bf16DenseAttnScoreHoisted>;
}  // namespace dsa
}  // namespace ftrain
