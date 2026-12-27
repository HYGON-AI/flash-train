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
#include "flash_train/dsa/indexer_bwd_dense/mixed_fp32_indexer_bwd_dense.hpp"
#include "flash_train/dsa/indexer_bwd_dense/bf16_indexer_bwd_dense.hpp"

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

bool bf16IndexerBwdDenseLaunchFits(int heads, int width, int columns, int queries) {
    (void)queries;
    return dense_mmac_shm_fits(heads, width, columns, true);
}

bool bf16IndexerBwdDenseDenseMmacSupported() { return dense_mmac_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, bool PAIR, bool PROOF>
Bf16IndexerBwdDenseLaunch bindWidth(int width) {
    if constexpr (Implementation::kTwoWave || Implementation::kOrdered) {
        return &launchBf16IndexerBwdDense<Implementation, 128, PAIR, PROOF>;
    } else {
        switch (width) {
            case 16: return &launchBf16IndexerBwdDense<Implementation, 16, PAIR, PROOF>;
            case 32: return &launchBf16IndexerBwdDense<Implementation, 32, PAIR, PROOF>;
            case 48: return &launchBf16IndexerBwdDense<Implementation, 48, PAIR, PROOF>;
            case 64: return &launchBf16IndexerBwdDense<Implementation, 64, PAIR, PROOF>;
            case 80: return &launchBf16IndexerBwdDense<Implementation, 80, PAIR, PROOF>;
            case 96: return &launchBf16IndexerBwdDense<Implementation, 96, PAIR, PROOF>;
            case 112: return &launchBf16IndexerBwdDense<Implementation, 112, PAIR, PROOF>;
            case 128: return &launchBf16IndexerBwdDense<Implementation, 128, PAIR, PROOF>;
            default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured dense indexer width is not instantiated");
        }
    }
}

template<class Implementation>
Bf16IndexerBwdDenseLaunch bindBf16IndexerBwdDense(int width) {
    return bindWidth<Implementation, Implementation::kPair, Implementation::kProof>(width);
}

constexpr std::uint64_t kCounterCount = 1;

}  // namespace

template<class Implementation>
bool Bf16IndexerBwdDenseBase<Implementation>::isApplicable(const IndexerBwdDenseProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if ((!Implementation::kOrdered) && problem.getRestrictions().force_deterministic) { return false; }
    if constexpr (Implementation::kTwoWave) {
        const bool paired = problem.getRatio() > 1 && problem.getRatio() % 2 == 0;
        if (Implementation::kPair != paired) { return false; }
        if constexpr (Implementation::kProof) {
            if (!(problem.getRatio() == 1 && problem.getKeyLength() >= 2048 && problem.hasUnitSmScale() &&
                  problem.getBatch() * problem.getKeyLength() * 128ULL * 2 >=
                      (problem.getBatch() * problem.getQueryLength() + 16) * sizeof(int))) {
                return false;
            }
        }
    }
    if constexpr (Implementation::kOrdered) {
        const float scale = problem.getSmScale();
        const auto rows   = problem.getBatch() * problem.getQueryLength();
        const auto keys   = problem.getBatch() * problem.getKeyLength();
        const auto width  = problem.getKeyLength();
        // The fused row-partial schedule keeps its temporary dK below 256 MiB.
        const bool fused_rows = problem.getBatch() == 1 && problem.getHeads() > 0 && problem.getHeads() <= 32 &&
                                rows <= 1024 && width <= 1024 && rows * width <= (1u << 19);
        if (!problem.usesOrderedBackward() || !supportsArchitecture(problem.getDevice().arch) ||
            (problem.getHeads() != 64 && !fused_rows) || problem.getHeadDim() != 128 || !std::isfinite(scale) ||
            rows <= 0 || rows > 16384 || keys <= 0 || keys > 16384 || width <= 0 || width > 4096 ||
            rows * width > 16 * 1024 * 1024 || (reinterpret_cast<std::uintptr_t>(problem.getDqMemory()) & 15) != 0) {
            return false;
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

    if (problem.getBatch() == 0) { return false; }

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
        reinterpret_cast<std::uintptr_t>(problem.getDqMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDwMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDkMemory()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradLossMemory()) % alignof(float) != 0) {
        return false;
    }
    if (!problem.isInPlace()) { return false; }
    if (problem.getKeyLength() == 0 || problem.getQueryLength() == 0) { return false; }
    if (problem.getHeadDim() == 0 || problem.getHeadDim() > 128 || problem.getHeadDim() % 16 != 0) { return false; }
    if (problem.getHeads() == 0 || problem.getHeads() > 64) { return false; }
    if (!bf16IndexerBwdDenseDenseMmacSupported()) { return false; }
    if (!bf16IndexerBwdDenseLaunchFits(static_cast<int>(problem.getHeads()),
                                       static_cast<int>(problem.getHeadDim()),
                                       static_cast<int>(problem.getKeyLength()),
                                       static_cast<int>(problem.getQueryLength()))) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t Bf16IndexerBwdDenseBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Bf16IndexerBwdDenseBase<Implementation>::Bf16IndexerBwdDenseBase(const IndexerBwdDenseProblem& problem) {
    index_q_     = problem.getIndexQMemory();
    weights_     = problem.getWeightsMemory();
    index_k_     = problem.getIndexKMemory();
    attn_score_  = static_cast<const float*>(problem.getAttnScoreMemory());
    attn_l1norm_ = static_cast<const float*>(problem.getAttnL1NormMemory());
    index_lse_   = static_cast<const float*>(problem.getIndexLseMemory());
    // The kernel reads the predictions and writes their gradient through one
    // buffer, which the Problem guarantees to be the same address.
    score_gradient_    = static_cast<float*>(problem.getGradIndexScoreMemory());
    dq_                = problem.getDqMemory();
    dw_                = problem.getDwMemory();
    dk_                = problem.getDkMemory();
    batch_             = static_cast<int>(problem.getBatch());
    query_length_      = static_cast<int>(problem.getQueryLength());
    key_length_        = static_cast<int>(problem.getKeyLength());
    heads_             = static_cast<int>(problem.getHeads());
    head_dim_          = static_cast<int>(problem.getHeadDim());
    ratio_             = static_cast<int>(problem.getRatio());
    sm_scale_          = problem.getSmScale();
    loss_coeff_        = problem.getLossCoeff();
    const auto* signal = static_cast<const float*>(problem.getGradLossMemory());
    grad_loss_         = DenseIndexerGradLoss{signal, 0.0f};
    launch_            = bindBf16IndexerBwdDense<Implementation>(head_dim_);

    if constexpr (Implementation::kOrdered) {
        const auto rows   = std::uint64_t(batch_) * query_length_;
        const auto groups = (rows + kBf16IndexerBwdDenseOrderedQueryChunk - 1) / kBf16IndexerBwdDenseOrderedQueryChunk;
        dk_float_offset_  = 0;
        if (heads_ <= 32) {
            done_count_offset_ = rows * std::uint64_t(key_length_) * 128 * sizeof(float);
        } else {
            done_count_offset_ = rows * (std::uint64_t(key_length_) * 64 * sizeof(std::uint16_t) +
                                         8 * 4 * 64 * sizeof(std::uint64_t) + sizeof(int));
        }
        workspace_bytes_ = done_count_offset_ + groups * std::uint64_t(batch_) * key_length_ * 128 * sizeof(float);
        return;
    }
    workspace_bytes_  = 0;
    dk_float_offset_  = workspace_bytes_;
    workspace_bytes_ += static_cast<std::uint64_t>(batch_) * static_cast<std::uint64_t>(key_length_) *
                        static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    done_count_offset_  = workspace_bytes_;
    workspace_bytes_   += kCounterCount * sizeof(int);
}

template<class Implementation>
void Bf16IndexerBwdDenseBase<Implementation>::execute([[maybe_unused]] void* workspace, uint64_t,
                                                      hipStream_t stream) const {
    float* const dk_float = reinterpret_cast<float*>(static_cast<unsigned char*>(workspace) + dk_float_offset_);
    int* const done_count = reinterpret_cast<int*>(static_cast<unsigned char*>(workspace) + done_count_offset_);
    if constexpr (!Implementation::kOrdered) {
        const std::uint64_t dk_float_bytes = static_cast<std::uint64_t>(batch_) *
                                             static_cast<std::uint64_t>(key_length_) *
                                             static_cast<std::uint64_t>(head_dim_) * sizeof(float);
        bf16IndexerBwdDenseZeroWorkspace(stream, dk_float, dk_float_bytes);
        bf16IndexerBwdDenseZeroWorkspace(stream, done_count, kCounterCount * sizeof(int));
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
                                  batch_,
                                  query_length_,
                                  key_length_,
                                  heads_,
                                  head_dim_,
                                  ratio_,
                                  sm_scale_,
                                  loss_coeff_,
                                  grad_loss_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "IndexerBwdDense kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16IndexerBwdDenseBase<Bf16IndexerBwdDense>;
template class Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseOrdered>;
template class Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWave>;
template class Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWavePair>;
template class Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWaveProof>;

}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {
namespace {

std::size_t typedSharedBytes(FTrainDataType dtype, int dim, int columns) {
    const bool fp32 = dtype == FTRAIN_DATA_TYPE_FP32;
    const int pad   = fp32 ? 10 : 8;
    return std::size_t(16 * (dim + pad) + 5 * 1024) * (fp32 ? 4 : 2) +
           std::size_t(columns) * (sizeof(int) + sizeof(float)) + 256 * sizeof(float);
}

// The vectors the wide kernels cast their operands in.
constexpr std::size_t kWideVectorBytes = 16;

// An operand's address aligned as its kernel needs it; its dtype against the one the kernel reads.
bool validPort(const void* address, FTrainDataType dtype, FTrainDataType expected, std::uintptr_t alignment) {
    return dtype == expected && address != nullptr && reinterpret_cast<std::uintptr_t>(address) % alignment == 0;
}

bool supportedType(FTrainDataType dtype) {
    return dtype == FTRAIN_DATA_TYPE_BF16 || dtype == FTRAIN_DATA_TYPE_FP16 || dtype == FTRAIN_DATA_TYPE_FP32;
}

std::uintptr_t nativeAlignment(FTrainDataType dtype) {
    return dtype == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t);
}

template<class Problem>
bool mixedInputs(const Problem& p) {
    return p.getIndexQDataType() != p.getWeightsDataType() || p.getIndexQDataType() != p.getIndexKDataType();
}

template<class Problem>
bool validPorts(const Problem& p) {
    const auto dtype  = computeType(p);
    const auto q_type = p.getIndexQDataType();
    const auto w_type = p.getWeightsDataType();
    const auto k_type = p.getIndexKDataType();
    const bool mixed  = mixedInputs(p);
    if ((mixed && (dtype != FTRAIN_DATA_TYPE_FP32 || !supportedType(q_type) || !supportedType(w_type) ||
                   !supportedType(k_type))) ||
        (!mixed && (!supportedType(dtype) || dtype != q_type))) {
        return false;
    }
    // The kernels stage q and k in 16-byte vectors when they are the compute type's own storage; the rest an
    // operand takes at its element's alignment. Every Tensor is present and continuous by the C API's contract.
    const bool numeric_storage =
        validPort(p.getIndexQMemory(),
                  p.getIndexQDataType(),
                  q_type,
                  !mixed || q_type == dtype ? 16 : nativeAlignment(q_type)) &&
        validPort(p.getIndexKMemory(),
                  p.getIndexKDataType(),
                  k_type,
                  !mixed || k_type == dtype ? 16 : nativeAlignment(k_type)) &&
        validPort(p.getWeightsMemory(), p.getWeightsDataType(), w_type, nativeAlignment(w_type)) &&
        validPort(p.getDqMemory(), p.getDqDataType(), q_type, nativeAlignment(q_type)) &&
        validPort(p.getDwMemory(), p.getDwDataType(), w_type, nativeAlignment(w_type)) &&
        validPort(p.getDkMemory(), p.getDkDataType(), k_type, nativeAlignment(k_type));
    // The attention's scores and norm, the indexer's scores and lse and the in-place gradient are FP32 by the
    // constructor's rule; the loss's gradient is a device scalar the kernels read in FP32.
    const bool fp32_scores =
        validPort(p.getGradLossMemory(), p.getGradLossDataType(), FTRAIN_DATA_TYPE_FP32, alignof(float));
    // The dense Problem's element counts fit an int32 by its own check; the THD constructor bounds every extent.
    if constexpr (!std::is_same_v<Problem, IndexerBwdDenseThdProblem>) {
        if (!p.hasInt32Indexing()) { return false; }
    }
    return numeric_storage && fp32_scores && p.isInPlace();
}

template<class Problem>
std::uint64_t scoreWidth(const Problem& p) {
    if constexpr (std::is_same_v<Problem, IndexerBwdDenseThdProblem>) {
        return p.getMaxSeqlenKv();
    } else {
        return p.getKeyLength();
    }
}

template<class Problem>
bool nonempty(const Problem& p) {
    if constexpr (std::is_same_v<Problem, IndexerBwdDenseThdProblem>) {
        return p.getNumSequences() > 0 && p.getTotalQ() > 0 && p.getTotalK() > 0;
    } else {
        return p.getBatch() > 0 && p.getQueryLength() > 0 && p.getKeyLength() > 0;
    }
}

}  // namespace

template<class Problem, bool Ordered>
bool IndexerBwdDenseWideBase<Problem, Ordered>::isApplicable(const Problem& p, FTrainDataType compute, bool mixed) {
    if (p.getRestrictions().force_deterministic != Ordered || computeType(p) != compute || mixedInputs(p) != mixed ||
        !validPorts(p)) {
        return false;
    }
    if (!nonempty(p) || scoreWidth(p) == 0 || p.getHeads() == 0 || p.getHeads() > 64 || p.getHeadDim() < 16 ||
        p.getHeadDim() > 128 || p.getHeadDim() % 16 != 0 || p.getRatio() <= 0 ||
        p.getRatio() > std::numeric_limits<int>::max()) {
        return false;
    }

    if (!supportsArchitecture(p.getDevice().arch)) { return false; }

    const int dim         = static_cast<int>(p.getHeadDim());
    const int width       = static_cast<int>(scoreWidth(p));
    const auto tile_bytes = typedSharedBytes(computeType(p), dim, 0);
    const bool fused_bf16 = !Ordered && computeType(p) == FTRAIN_DATA_TYPE_BF16;
    // The ordinary BF16 branch tests its fused kernel's 32-key and padded-head arena.
    const auto full_bytes = fused_bf16
                                ? std::size_t(32 * (dim + 8) * 2 + 256 * sizeof(float)) +
                                      std::size_t(width) * sizeof(float) + ((p.getHeads() + 15) & ~15ULL) * 34 * 2
                                : typedSharedBytes(computeType(p), dim, width);
    const auto full_limit = fused_bf16 ? p.getDevice().shared_memory_per_processor : p.getDevice().shared_memory;
    if (tile_bytes > std::size_t(p.getDevice().shared_memory)) { return false; }
    if constexpr (!Ordered) {
        if (fused_bf16 && full_bytes <= std::size_t(full_limit)) { return false; }
    }
    return true;
}

template<class Problem, bool Ordered>
std::uint64_t IndexerBwdDenseWideBase<Problem, Ordered>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Problem, bool Ordered>
IndexerBwdDenseWideBase<Problem, Ordered>::IndexerBwdDenseWideBase(const Problem& p, FTrainDataType compute, bool mixed)
    : compute_(compute), mixed_(mixed) {
    args_.q            = p.getIndexQMemory();
    args_.weights      = p.getWeightsMemory();
    args_.k            = p.getIndexKMemory();
    args_.target       = static_cast<const float*>(p.getAttnScoreMemory());
    args_.norm         = static_cast<const float*>(p.getAttnL1NormMemory());
    args_.lse          = static_cast<const float*>(p.getIndexLseMemory());
    args_.signal       = static_cast<float*>(p.getGradIndexScoreMemory());
    args_.dq           = p.getDqMemory();
    args_.dw           = p.getDwMemory();
    args_.dk           = p.getDkMemory();
    args_.width        = static_cast<int>(scoreWidth(p));
    args_.heads        = static_cast<int>(p.getHeads());
    args_.ratio        = static_cast<int>(p.getRatio());
    args_.scale        = p.getSmScale();
    args_.loss         = p.getLossCoeff();
    const auto* signal = static_cast<const float*>(p.getGradLossMemory());
    args_.grad         = DenseIndexerGradLoss{signal, 0.0f};
    if constexpr (std::is_same_v<Problem, IndexerBwdDenseThdProblem>) {
        args_.rows      = static_cast<int>(p.getTotalQ());
        args_.keys      = static_cast<int>(p.getTotalK());
        args_.sq        = 1;
        args_.sequences = static_cast<int>(p.getNumSequences());
        args_.cuq       = static_cast<const int*>(p.getCuSeqLensQMemory());
        args_.cuk       = static_cast<const int*>(p.getCuSeqLensKMemory());
        args_.offsets   = static_cast<const int*>(p.getCausalOffsetsMemory());
    } else {
        args_.sq   = static_cast<int>(p.getQueryLength());
        args_.rows = static_cast<int>(p.getBatch() * p.getQueryLength());
        args_.keys = static_cast<int>(p.getBatch() * p.getKeyLength());
    }

    const int dim    = static_cast<int>(p.getHeadDim());
    launch_          = bindDenseIndexerWide(computeType(p), dim, Ordered);
    shared_bytes_    = typedSharedBytes(computeType(p), dim, 0);
    workspace_bytes_ = std::uint64_t(args_.keys) * dim * sizeof(float);
    batch_rows_      = args_.rows;
    if constexpr (Ordered) {
        constexpr std::uint64_t budget = std::uint64_t(256) << 20;
        const auto row_bytes           = std::uint64_t(args_.width) * dim * sizeof(float);
        batch_rows_ =
            static_cast<int>(std::min<std::uint64_t>(args_.rows, std::max<std::uint64_t>(1, budget / row_bytes)));
        workspace_bytes_ += std::uint64_t(batch_rows_) * row_bytes;
        if (args_.cuq) workspace_bytes_ += sizeof(float);
    }
    if (mixed_) {
        casts_ = {
            {{p.getIndexQDataType(), std::uint64_t(args_.rows) * args_.heads * dim},
             {p.getWeightsDataType(), std::uint64_t(args_.rows) * args_.heads},
             {p.getIndexKDataType(), std::uint64_t(args_.keys) * dim}}
        };
        for (auto& cast : casts_) {
            if (cast.type == FTRAIN_DATA_TYPE_FP32) continue;
            const auto bytes  = cast.elements * sizeof(float);
            workspace_bytes_  = (workspace_bytes_ + 15) & ~std::uint64_t{15};
            cast.in_offset    = workspace_bytes_;
            workspace_bytes_ += bytes;
            cast.out_offset   = workspace_bytes_;
            workspace_bytes_ += bytes;
        }
    }
    workspace_bytes_ += kWideVectorBytes;
}

template<class Problem, bool Ordered>
void IndexerBwdDenseWideBase<Problem, Ordered>::execute(void* workspace, uint64_t, hipStream_t stream) const {
    // The converted tensors start at the workspace's next 16-byte boundary.
    unsigned char* const base = reinterpret_cast<unsigned char*>(
        (reinterpret_cast<std::uintptr_t>(workspace) + kWideVectorBytes - 1) & ~(kWideVectorBytes - 1));
    if (!mixed_) {
        launch_(stream, args_, base, batch_rows_, shared_bytes_);
        return;
    }

    auto args                                = args_;
    const std::array<const void**, 3> inputs = {&args.q, &args.weights, &args.k};
    const std::array<void**, 3> outputs      = {&args.dq, &args.dw, &args.dk};
    const std::array<void*, 3> original      = {args.dq, args.dw, args.dk};
    for (std::size_t i = 0; i < casts_.size(); ++i) {
        const auto& cast = casts_[i];
        if (cast.type == FTRAIN_DATA_TYPE_FP32) continue;
        const auto convert = cast.type == FTRAIN_DATA_TYPE_BF16 ? launchMixedFp32IndexerBwdDenseCastBf16ToFp32
                                                                : launchMixedFp32IndexerBwdDenseCastFp16ToFp32;
        convert(*inputs[i], base + cast.in_offset, cast.elements, stream);
        *inputs[i]  = base + cast.in_offset;
        *outputs[i] = base + cast.out_offset;
    }
    launch_(stream, args, base, batch_rows_, shared_bytes_);
    for (std::size_t i = 0; i < casts_.size(); ++i) {
        const auto& cast = casts_[i];
        if (cast.type == FTRAIN_DATA_TYPE_FP32) continue;
        const auto convert = cast.type == FTRAIN_DATA_TYPE_BF16 ? launchMixedFp32IndexerBwdDenseCastFp32ToBf16
                                                                : launchMixedFp32IndexerBwdDenseCastFp32ToFp16;
        convert(*outputs[i], original[i], cast.elements, stream);
    }
}

template class IndexerBwdDenseWideBase<IndexerBwdDenseProblem, false>;
template class IndexerBwdDenseWideBase<IndexerBwdDenseProblem, true>;
template class IndexerBwdDenseWideBase<IndexerBwdDenseThdProblem, false>;
template class IndexerBwdDenseWideBase<IndexerBwdDenseThdProblem, true>;

}  // namespace dsa
}  // namespace ftrain
