// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/indexer_bwd_dense_thd/bf16_indexer_bwd_dense_thd.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace dsa {
namespace {
static inline std::size_t dsa_shared_memory_limit() { return ftrain::currentDevice().shared_memory; }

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
}  // namespace

bool bf16IndexerBwdDenseThdLaunchFits(int heads, int width, int columns, int queries) {
    (void)queries;
    return dense_mmac_shm_fits(heads, width, columns, true);
}

bool bf16IndexerBwdDenseThdDenseMmacSupported() { return dense_mmac_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, bool PAIR, bool PROOF>
Bf16IndexerBwdDenseThdLaunch bindWidth(int width) {
    if constexpr (Implementation::kTwoWave || Implementation::kOrdered) {
        return &launchBf16IndexerBwdDenseThd<Implementation, 128, PAIR, PROOF>;
    } else {
        switch (width) {
            case 16: return &launchBf16IndexerBwdDenseThd<Implementation, 16, PAIR, PROOF>;
            case 32: return &launchBf16IndexerBwdDenseThd<Implementation, 32, PAIR, PROOF>;
            case 48: return &launchBf16IndexerBwdDenseThd<Implementation, 48, PAIR, PROOF>;
            case 64: return &launchBf16IndexerBwdDenseThd<Implementation, 64, PAIR, PROOF>;
            case 80: return &launchBf16IndexerBwdDenseThd<Implementation, 80, PAIR, PROOF>;
            case 96: return &launchBf16IndexerBwdDenseThd<Implementation, 96, PAIR, PROOF>;
            case 112: return &launchBf16IndexerBwdDenseThd<Implementation, 112, PAIR, PROOF>;
            case 128: return &launchBf16IndexerBwdDenseThd<Implementation, 128, PAIR, PROOF>;
            default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured dense indexer width is not instantiated");
        }
    }
}

template<class Implementation>
Bf16IndexerBwdDenseThdLaunch bindBf16IndexerBwdDenseThd(int width) {
    return bindWidth<Implementation, Implementation::kPair, Implementation::kProof>(width);
}

constexpr std::uint64_t kCounterCount = 1;

}  // namespace

template<class Implementation>
bool Bf16IndexerBwdDenseThdBase<Implementation>::isApplicable(const IndexerBwdDenseThdProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if ((!Implementation::kOrdered) && problem.getRestrictions().force_deterministic) { return false; }
    if constexpr (Implementation::kTwoWave) {
        const bool paired = problem.getRatio() > 1 && problem.getRatio() % 2 == 0 && problem.getNumSequences() == 1;
        if (Implementation::kPair != paired) { return false; }
    }
    if constexpr (Implementation::kOrdered) {
        const float scale = problem.getSmScale();
        const auto rows   = problem.getTotalQ();
        const auto keys   = problem.getTotalK();
        const auto width  = problem.getMaxSeqlenKv();
        if constexpr (Implementation::kShortWide) {
            constexpr std::uint64_t ordinary_workspace_limit = std::uint64_t{512} << 20;
            const bool ordinary_striped =
                problem.canStripeShortWide() && rows * width * 64 * sizeof(std::uint16_t) <= ordinary_workspace_limit;
            const auto alignment = reinterpret_cast<std::uintptr_t>(problem.getIndexQMemory()) |
                                   reinterpret_cast<std::uintptr_t>(problem.getIndexKMemory()) |
                                   reinterpret_cast<std::uintptr_t>(problem.getDqMemory());
            if (!problem.isShortWideGeometry() || !supportsArchitecture(problem.getDevice().arch) ||
                (!problem.usesOrderedBackward() && !ordinary_striped) || !std::isfinite(scale) ||
                (alignment & 15) != 0) {
                return false;
            }
        } else {
            const bool row_partials = problem.getHeads() <= 32 && problem.getNumSequences() == 1 && rows > 0 &&
                                      rows <= 1024 && keys > 0 && keys <= 1024 && width > 0 && width <= 1024 &&
                                      rows * width <= (1 << 19);
            const bool packed_gradients = problem.getHeads() == 64 && rows > 0 && rows <= 16384 && keys > 0 &&
                                          keys <= 16384 && width > 0 && width <= 4096 && rows * width <= (1 << 24);
            if (!problem.usesOrderedBackward() || !supportsArchitecture(problem.getDevice().arch) ||
                (!row_partials && !packed_gradients) || problem.getHeadDim() != 128 || !std::isfinite(scale) ||
                (reinterpret_cast<std::uintptr_t>(problem.getDqMemory()) & 15) != 0) {
                return false;
            }
        }
    }
    // These kernels stage/cast vectors; element alignment alone is insufficient.
    if (((reinterpret_cast<std::uintptr_t>(problem.getIndexQMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getIndexKMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getDkMemory())) &
         7) != 0) {
        return false;
    }

    if ((Implementation::kTwoWave) && !supportsArchitecture(problem.getDevice().arch)) { return false; }

    if ((Implementation::kTwoWave) && ((reinterpret_cast<std::uintptr_t>(problem.getIndexQMemory()) |
                                        reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory()) |
                                        reinterpret_cast<std::uintptr_t>(problem.getIndexKMemory()) |
                                        reinterpret_cast<std::uintptr_t>(problem.getDqMemory()) |
                                        reinterpret_cast<std::uintptr_t>(problem.getDwMemory()) |
                                        reinterpret_cast<std::uintptr_t>(problem.getDkMemory())) &
                                       15) != 0) {
        return false;
    }
    if (!(Implementation::kFused ||
          (problem.getHeads() == 64 && problem.getHeadDim() == 128 && problem.getRatio() > 0))) {
        return false;
    }

    if (!problem.hasInt32Indexing()) { return false; }

    if (computeType(problem) != FTRAIN_DATA_TYPE_BF16) { return false; }
    if (problem.getIndexQDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getWeightsDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getIndexKDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getDqDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getDwDataType() != FTRAIN_DATA_TYPE_BF16 || problem.getDkDataType() != FTRAIN_DATA_TYPE_BF16 ||
        problem.getGradLossDataType() != FTRAIN_DATA_TYPE_FP32) {
        return false;
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getIndexQMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexKMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnScoreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnL1NormMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexScoreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradIndexScoreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexLseMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getCuSeqLensQMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getCuSeqLensKMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDqMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDwMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDkMemory()) % alignof(std::uint16_t) != 0 ||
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
    if (!bf16IndexerBwdDenseThdDenseMmacSupported()) { return false; }
    if constexpr (!Implementation::kShortWide) {
        const bool fixed_lds = Implementation::kTwoWave && !problem.usesOrderedBackward() &&
                               problem.isShortWideGeometry() && (problem.getDevice().arch == "gfx938");
        if (!fixed_lds && !bf16IndexerBwdDenseThdLaunchFits(static_cast<int>(problem.getHeads()),
                                                            static_cast<int>(problem.getHeadDim()),
                                                            static_cast<int>(problem.getMaxSeqlenKv()),
                                                            0)) {
            return false;
        }
    }
    return true;
}

template<class Implementation>
std::uint64_t Bf16IndexerBwdDenseThdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Bf16IndexerBwdDenseThdBase<Implementation>::Bf16IndexerBwdDenseThdBase(const IndexerBwdDenseThdProblem& problem) {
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
    score_gradient_    = static_cast<float*>(problem.getGradIndexScoreMemory());
    dq_                = problem.getDqMemory();
    dw_                = problem.getDwMemory();
    dk_                = problem.getDkMemory();
    total_q_           = static_cast<int>(problem.getTotalQ());
    total_k_           = static_cast<int>(problem.getTotalK());
    max_seqlen_kv_     = static_cast<int>(problem.getMaxSeqlenKv());
    heads_             = static_cast<int>(problem.getHeads());
    head_dim_          = static_cast<int>(problem.getHeadDim());
    num_sequences_     = static_cast<int>(problem.getNumSequences());
    ratio_             = static_cast<int>(problem.getRatio());
    sm_scale_          = problem.getSmScale();
    loss_coeff_        = problem.getLossCoeff();
    const auto* signal = static_cast<const float*>(problem.getGradLossMemory());
    grad_loss_         = DenseIndexerGradLoss{signal, 0.0f};
    launch_            = bindBf16IndexerBwdDenseThd<Implementation>(head_dim_);

    if constexpr (Implementation::kOrdered) {
        const auto rows = total_q_;
        const auto groups =
            (rows + kBf16IndexerBwdDenseThdOrderedQueryChunk - 1) / kBf16IndexerBwdDenseThdOrderedQueryChunk;
        dk_float_offset_   = 0;
        done_count_offset_ = heads_ <= 32 ? rows * std::uint64_t(max_seqlen_kv_) * 128 * sizeof(float)
                                          : rows * (std::uint64_t(max_seqlen_kv_) * 64 * sizeof(std::uint16_t) +
                                                    8 * 4 * 64 * sizeof(std::uint64_t) + sizeof(int));
        workspace_bytes_   = done_count_offset_ + groups * std::uint64_t(total_k_) * 128 * sizeof(float);
        if constexpr (Implementation::kShortWide) workspace_bytes_ += 15;
        return;
    }
    workspace_bytes_    = 0;
    dk_float_offset_    = workspace_bytes_;
    workspace_bytes_   += static_cast<std::uint64_t>(total_k_) * static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    done_count_offset_  = workspace_bytes_;
    workspace_bytes_   += kCounterCount * sizeof(int);
}

template<class Implementation>
void Bf16IndexerBwdDenseThdBase<Implementation>::execute([[maybe_unused]] void* workspace, uint64_t,
                                                         hipStream_t stream) const {
    unsigned char* base = static_cast<unsigned char*>(workspace);
    if constexpr (Implementation::kShortWide) {
        const auto addr  = reinterpret_cast<std::uintptr_t>(base);
        base            += (16 - (addr & 15)) & 15;
    }
    float* const dk_float = reinterpret_cast<float*>(base + dk_float_offset_);
    int* const done_count = reinterpret_cast<int*>(base + done_count_offset_);
    if constexpr (!Implementation::kOrdered) {
        const std::uint64_t dk_float_bytes =
            static_cast<std::uint64_t>(total_k_) * static_cast<std::uint64_t>(head_dim_) * sizeof(float);
        bf16IndexerBwdDenseThdZeroWorkspace(stream, dk_float, dk_float_bytes);
        bf16IndexerBwdDenseThdZeroWorkspace(stream, done_count, kCounterCount * sizeof(int));
    }

    const bool launched = launch_(stream,
                                  index_q_,
                                  weights_,
                                  index_k_,
                                  attn_score_,
                                  attn_l1norm_,
                                  score_gradient_,
                                  index_lse_,
                                  dq_,
                                  dw_,
                                  dk_,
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
}

template class Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThd>;
template class Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThdOrdered>;
template class Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThdShortWide>;
template class Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThdTwoWave>;
template class Bf16IndexerBwdDenseThdBase<Bf16IndexerBwdDenseThdTwoWavePair>;

}  // namespace dsa
}  // namespace ftrain
