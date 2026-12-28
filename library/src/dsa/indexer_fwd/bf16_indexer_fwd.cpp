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
#include "flash_train/dsa/indexer_fwd/bf16_indexer_fwd.hpp"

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
bool bf16IndexerFwdLaunchFits(int heads, int width, int keys) {
    if (heads <= 0 || heads > 128 || width <= 0 || width > 576 || width % 16 || keys <= 0) return false;
    if (width > 128 && width != 256 && width != 448 && width != 512 && width != 576) return false;
    // Fixed-tile algorithms do not allocate a score row in LDS. Check the
    // selected implementation's footprint, not the historical launch heuristic.
    if constexpr (Implementation::kMultiQuery || Implementation::kTransposed) {
        return dsa_shared_memory_fits(4 * 2048 * sizeof(std::uint16_t));
    } else if constexpr (Implementation::kLargeD) {
        const auto lds_budget = dsa_shared_memory_limit();
        return dense_mmac_shm_largeD_tpl(heads, width, keys) <= static_cast<std::size_t>(lds_budget) ||
               (dense_mmac_supported() && denseTypedScoreTileColumns(FTRAIN_DATA_TYPE_BF16, keys, lds_budget) != 0);
    } else if constexpr (Implementation::kStaged) {
        const auto lds_budget = dsa_shared_memory_limit();
        return dense_mmac_shm(heads, width, keys, false) <= static_cast<std::size_t>(lds_budget) ||
               (dense_mmac_supported() && denseTypedScoreTileColumns(FTRAIN_DATA_TYPE_BF16, keys, lds_budget) != 0);
    } else if constexpr (Implementation::kHoisted || Implementation::kPrefetch) {
        return dsa_shared_memory_fits(dense_mmac_shm_v2(width, keys));
    } else if constexpr (Implementation::kScoreRing) {
        return dsa_shared_memory_fits((32) * (width + 8) * sizeof(std::uint16_t) + 5 * (32) * sizeof(float));
    }
    return false;
}

bool bf16IndexerFwdDenseMmacSupported() { return dense_mmac_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, int HEADS>
Bf16IndexerFwdLaunch bindWidth(int width) {
    if constexpr (Implementation::kMultiQuery || Implementation::kTransposed) {
        return &launchBf16IndexerFwd<Implementation, 128, HEADS>;
    } else if constexpr (Implementation::kHoisted || Implementation::kPrefetch || Implementation::kScoreRing) {
        if (width == 128) return &launchBf16IndexerFwd<Implementation, 128, HEADS>;
        return &launchBf16IndexerFwd<Implementation, 64, HEADS>;
    } else if constexpr (Implementation::kLargeD) {
        switch (width) {
            case 16: return &launchBf16IndexerFwd<Implementation, 16, HEADS>;
            case 32: return &launchBf16IndexerFwd<Implementation, 32, HEADS>;
            case 48: return &launchBf16IndexerFwd<Implementation, 48, HEADS>;
            case 64: return &launchBf16IndexerFwd<Implementation, 64, HEADS>;
            case 80: return &launchBf16IndexerFwd<Implementation, 80, HEADS>;
            case 96: return &launchBf16IndexerFwd<Implementation, 96, HEADS>;
            case 112: return &launchBf16IndexerFwd<Implementation, 112, HEADS>;
            case 128: return &launchBf16IndexerFwd<Implementation, 128, HEADS>;
            case 256: return &launchBf16IndexerFwd<Implementation, 256, HEADS>;
            case 448: return &launchBf16IndexerFwd<Implementation, 448, HEADS>;
            case 512: return &launchBf16IndexerFwd<Implementation, 512, HEADS>;
            case 576: return &launchBf16IndexerFwd<Implementation, 576, HEADS>;
            default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured dense width is not instantiated");
        }
    } else {
        return &launchBf16IndexerFwd<Implementation, 0, HEADS>;
    }
}

template<class Implementation>
Bf16IndexerFwdLaunch bindBf16IndexerFwd(int width, int heads) {
    if constexpr (Implementation::kMultiQuery || Implementation::kTransposed) {
        if (width != 128) { FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured index fast path requires D=128"); }
        switch (heads) {
            case 16:
                if constexpr (Implementation::kMultiQuery) { return &launchBf16IndexerFwd<Implementation, 128, 16>; }
                break;
            case 32: return &launchBf16IndexerFwd<Implementation, 128, 32>;
            case 64: return &launchBf16IndexerFwd<Implementation, 128, 64>;
        }
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured index fast path has unsupported heads");
    } else if constexpr (Implementation::kHoisted || Implementation::kPrefetch || Implementation::kScoreRing) {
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

// The kernel's score tile is MQA and reads whole 16-element head fragments.
constexpr std::uint64_t kMaxHeadDim      = 512;
constexpr std::uint64_t kHeadDimMultiple = 16;

}  // namespace

// The support checklist, one IndexerFwdProblem getter group at a time:
// compute and element types, layouts, addresses, and shape. Memory placement
// and the port-shape relations are constructor-guaranteed.
template<class Implementation>
bool Bf16IndexerFwdBase<Implementation>::isApplicable(const IndexerFwdProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if ((Implementation::kStaged || Implementation::kLargeD || Implementation::kHoisted || Implementation::kPrefetch) &&
        problem.getRestrictions().force_deterministic) {
        return false;
    }
    // These kernels stage/cast vectors; element alignment alone is insufficient.
    if (((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKeyMemory())) &
         7) != 0) {
        return false;
    }
    if ((Implementation::kPrefetch || Implementation::kScoreRing) &&
        (reinterpret_cast<std::uintptr_t>(problem.getKeyMemory()) & 15) != 0) {
        return false;
    }

    if ((Implementation::kMultiQuery || Implementation::kTransposed) &&
        !supportsArchitecture(problem.getDevice().arch)) {
        return false;
    }

    if ((Implementation::kMultiQuery || Implementation::kTransposed) &&
        ((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKeyMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory())) &
         15) != 0) {
        return false;
    }
    if (!((((Implementation::kMultiQuery &&
             (problem.getHeadDim() == 128 &&
              (problem.getQueryHeads() == 16 || problem.getQueryHeads() == 32 || problem.getQueryHeads() == 64))) ||
            (Implementation::kTransposed && problem.getHeadDim() == 128 &&
             (problem.getQueryHeads() == 32 || problem.getQueryHeads() == 64)))) ||
          ((Implementation::kStaged && (problem.getQueryHeads() <= 64 && problem.getHeadDim() <= 128)) ||
           (Implementation::kLargeD) ||
           (Implementation::kHoisted && (problem.getQueryHeads() <= 64 && problem.getQueryHeads() % 16 == 0 &&
                                         (problem.getHeadDim() == 64 || problem.getHeadDim() == 128))) ||
           (Implementation::kPrefetch && (problem.getQueryHeads() <= 64 && problem.getQueryHeads() % 16 == 0 &&
                                          (problem.getHeadDim() == 64 || problem.getHeadDim() == 128))) ||
           (Implementation::kScoreRing && (problem.getQueryHeads() == 64 && problem.getHeadDim() == 128))))) {
        return false;
    }

    if (problem.getBatch() == 0 || problem.getQueryHeads() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getQueryDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getKeyDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getWeightsDataType() != FTRAIN_DATA_TYPE_BF16) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKeyMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getScoresMemory()) % alignof(float) != 0) {
        return false;
    }
    if (problem.getKeyLength() == 0 || problem.getQueryLength() == 0) { return false; }
    if (problem.getHeadDim() == 0 || problem.getHeadDim() > kMaxHeadDim ||
        problem.getHeadDim() % kHeadDimMultiple != 0) {
        return false;
    }
    if (!bf16IndexerFwdDenseMmacSupported()) { return false; }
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
    if (!bf16IndexerFwdLaunchFits<Implementation>(static_cast<int>(problem.getQueryHeads()),
                                                  static_cast<int>(problem.getHeadDim()),
                                                  static_cast<int>(problem.getKeyLength()))) {
        return false;
    }

    // The batch is the grid's second dimension, which stops at 65535.
    if ((Implementation::kMultiQuery || Implementation::kTransposed) && problem.getBatch() > 65535) { return false; }

    return true;
}

template<class Implementation>
std::uint64_t Bf16IndexerFwdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return 0;
}

template<class Implementation>
Bf16IndexerFwdBase<Implementation>::Bf16IndexerFwdBase(const IndexerFwdProblem& problem) {
    q_            = problem.getQueryMemory();
    k_            = problem.getKeyMemory();
    w_            = problem.getWeightsMemory();
    scores_       = static_cast<float*>(problem.getScoresMemory());
    batch_        = static_cast<int>(problem.getBatch());
    query_length_ = static_cast<int>(problem.getQueryLength());
    key_length_   = static_cast<int>(problem.getKeyLength());
    query_heads_  = static_cast<int>(problem.getQueryHeads());
    head_dim_     = static_cast<int>(problem.getHeadDim());
    ratio_        = static_cast<int>(problem.getRatio());
    sm_scale_     = problem.getSmScale();
    launch_       = bindBf16IndexerFwd<Implementation>(head_dim_, query_heads_);
}

template<class Implementation>
void Bf16IndexerFwdBase<Implementation>::execute(void*, uint64_t, hipStream_t stream) const {
    const bool launched = launch_(stream,
                                  q_,
                                  k_,
                                  w_,
                                  scores_,
                                  batch_,
                                  query_length_,
                                  key_length_,
                                  query_heads_,
                                  /*kv_heads=*/1,
                                  head_dim_,
                                  ratio_,
                                  sm_scale_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "IndexerFwd kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16IndexerFwdBase<Bf16IndexerFwdMultiQuery>;
template class Bf16IndexerFwdBase<Bf16IndexerFwdTransposed>;
template class Bf16IndexerFwdBase<Bf16IndexerFwd>;
template class Bf16IndexerFwdBase<Bf16IndexerFwdLargeD>;
template class Bf16IndexerFwdBase<Bf16IndexerFwdHoisted>;
template class Bf16IndexerFwdBase<Bf16IndexerFwdPrefetch>;
template class Bf16IndexerFwdBase<Bf16IndexerFwdScoreRing>;
}  // namespace dsa
}  // namespace ftrain
