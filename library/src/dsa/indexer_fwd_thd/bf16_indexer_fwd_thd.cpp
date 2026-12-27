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
#include "flash_train/dsa/indexer_fwd_thd/bf16_indexer_fwd_thd.hpp"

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
bool bf16IndexerFwdThdLaunchFits(int heads, int width, int keys) {
    if (heads <= 0 || heads > 128 || width <= 0 || width > 576 || width % 16 || keys <= 0) return false;
    if (width > 128 && width != 256 && width != 448 && width != 512 && width != 576) return false;
    // Fixed-tile algorithms do not allocate a score row in LDS. Check the
    // selected implementation's footprint, not the historical launch heuristic.
    if constexpr (Implementation::kMultiQuery || Implementation::kTransposed) {
        return dsa_shared_memory_fits(4 * 2048 * sizeof(std::uint16_t));
    } else if constexpr (Implementation::kTiled) {
        // The original staging primitive owns rows that fit in LDS.
        return keys > kBf16IndexerFwdThdTileColumns && !dense_mmac_storage_fits(heads, width, keys, true) &&
               dense_mmac_storage_fits(heads, width, kBf16IndexerFwdThdTileColumns, true);
    } else if constexpr (Implementation::kStaged) {
        return dense_mmac_storage_fits(heads, width, keys, true);
    }
    return false;
}

bool bf16IndexerFwdThdDenseMmacSupported() { return dense_mmac_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, int HEADS>
Bf16IndexerFwdThdLaunch bindWidth(int width) {
    switch (width) {
        case 16: return &launchBf16IndexerFwdThd<Implementation, 16, HEADS>;
        case 32: return &launchBf16IndexerFwdThd<Implementation, 32, HEADS>;
        case 48: return &launchBf16IndexerFwdThd<Implementation, 48, HEADS>;
        case 64: return &launchBf16IndexerFwdThd<Implementation, 64, HEADS>;
        case 80: return &launchBf16IndexerFwdThd<Implementation, 80, HEADS>;
        case 96: return &launchBf16IndexerFwdThd<Implementation, 96, HEADS>;
        case 112: return &launchBf16IndexerFwdThd<Implementation, 112, HEADS>;
        case 128: return &launchBf16IndexerFwdThd<Implementation, 128, HEADS>;
        case 256: return &launchBf16IndexerFwdThd<Implementation, 256, HEADS>;
        case 448: return &launchBf16IndexerFwdThd<Implementation, 448, HEADS>;
        case 512: return &launchBf16IndexerFwdThd<Implementation, 512, HEADS>;
        case 576: return &launchBf16IndexerFwdThd<Implementation, 576, HEADS>;
        default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured THD width has no symbol");
    }
}

template<class Implementation>
Bf16IndexerFwdThdLaunch bindBf16IndexerFwdThd(int width, int heads) {
    if constexpr (Implementation::kMultiQuery || Implementation::kTransposed) {
        if (width != 128) { FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured index fast path requires D=128"); }
        switch (heads) {
            case 16:
                if constexpr (Implementation::kMultiQuery) { return &launchBf16IndexerFwdThd<Implementation, 128, 16>; }
                break;
            case 32: return &launchBf16IndexerFwdThd<Implementation, 128, 32>;
            case 64: return &launchBf16IndexerFwdThd<Implementation, 128, 64>;
        }
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured index fast path has unsupported heads");
    } else {
        return bindWidth<Implementation, 0>(width);
    }
}

constexpr std::uint64_t kMaxHeadDim       = 576;
constexpr std::uint64_t kHeadDimAlignment = 16;

}  // namespace

template<class Implementation>
bool Bf16IndexerFwdThdBase<Implementation>::isApplicable(const IndexerFwdThdProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if ((Implementation::kStaged) && problem.getRestrictions().force_deterministic) { return false; }
    // These kernels stage/cast vectors; element alignment alone is insufficient.
    if (((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getKeyMemory())) &
         7) != 0) {
        return false;
    }

    if ((!Implementation::kStaged) && !supportsArchitecture(problem.getDevice().arch)) { return false; }

    if ((!Implementation::kStaged) && ((reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) |
                                        reinterpret_cast<std::uintptr_t>(problem.getKeyMemory()) |
                                        reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory())) &
                                       15) != 0) {
        return false;
    }
    if (!(Implementation::kStaged ||
          (((Implementation::kMultiQuery &&
             (problem.getHeadDim() == 128 &&
              (problem.getQueryHeads() == 16 || problem.getQueryHeads() == 32 || problem.getQueryHeads() == 64))) ||
            (Implementation::kTransposed && problem.getHeadDim() == 128 &&
             (problem.getQueryHeads() == 32 || problem.getQueryHeads() == 64)))))) {
        return false;
    }

    if (problem.getQueryHeads() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getQueryDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getKeyDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getWeightsDataType() != FTRAIN_DATA_TYPE_BF16) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getQueryMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getKeyMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory()) % alignof(std::uint16_t) != 0 ||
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
    if (!bf16IndexerFwdThdDenseMmacSupported()) { return false; }
    if (!bf16IndexerFwdThdLaunchFits<Implementation>(static_cast<int>(problem.getQueryHeads()),
                                                     static_cast<int>(problem.getHeadDim()),
                                                     static_cast<int>(problem.getMaxSeqlenKv()))) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t Bf16IndexerFwdThdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return 0;
}

template<class Implementation>
Bf16IndexerFwdThdBase<Implementation>::Bf16IndexerFwdThdBase(const IndexerFwdThdProblem& problem) {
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
    launch_         = bindBf16IndexerFwdThd<Implementation>(head_dim_, query_heads_);
}

template<class Implementation>
void Bf16IndexerFwdThdBase<Implementation>::execute(void*, uint64_t, hipStream_t stream) const {
    const bool launched = launch_(stream,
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

// Unit tests call these specializations from a separate translation unit.
template bool bf16IndexerFwdThdLaunchFits<Bf16IndexerFwdThd>(int, int, int);
template bool bf16IndexerFwdThdLaunchFits<Bf16IndexerFwdThdTiled>(int, int, int);
template bool bf16IndexerFwdThdLaunchFits<Bf16IndexerFwdThdMultiQuery>(int, int, int);
template bool bf16IndexerFwdThdLaunchFits<Bf16IndexerFwdThdTransposed>(int, int, int);

template class Bf16IndexerFwdThdBase<Bf16IndexerFwdThd>;
template class Bf16IndexerFwdThdBase<Bf16IndexerFwdThdTiled>;
template class Bf16IndexerFwdThdBase<Bf16IndexerFwdThdMultiQuery>;
template class Bf16IndexerFwdThdBase<Bf16IndexerFwdThdTransposed>;
}  // namespace dsa
}  // namespace ftrain
