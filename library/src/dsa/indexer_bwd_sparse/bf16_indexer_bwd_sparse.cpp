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
#include "flash_train/dsa/indexer_bwd_sparse/fp16_indexer_bwd_sparse.hpp"
#include "flash_train/dsa/indexer_bwd_sparse/fp32_indexer_bwd_sparse.hpp"
#include "flash_train/dsa/indexer_bwd_sparse/mixed_fp32_indexer_bwd_sparse.hpp"
#include "flash_train/dsa/indexer_bwd_sparse/bf16_indexer_bwd_sparse.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace dsa {
namespace {
static inline std::size_t dsa_shared_memory_limit() { return ftrain::currentDevice().shared_memory; }

static inline bool dsa_shared_memory_fits(size_t bytes) { return bytes <= dsa_shared_memory_limit(); }

static inline bool dense_mmac_supported() { return supportsArchitecture(ftrain::currentDevice().arch); }
}  // namespace

template<class Implementation>
bool bf16IndexerBwdSparseAlgorithmFits(int heads, int width, int columns) {
    if (columns <= 0 || columns > 2048) { return false; }
    std::size_t bytes =
        16ULL * (width + 8) * 2 + static_cast<std::size_t>(columns) * 8 + 256 * 4 + 4 * 320 * 2 + heads * 4;
    if ((Implementation::kCachedScores || Implementation::kCachedScoresCast) ||
        (Implementation::kTwoWave || Implementation::kTwoWaveCast || Implementation::kOrdered)) {
        bytes -= columns * 8;
    }
    return dsa_shared_memory_fits(bytes);
}

bool bf16IndexerBwdSparseDenseMmacSupported() { return dense_mmac_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation, int NW, bool DEVICE_SCALE>
Bf16IndexerBwdSparseLaunch bindWidth(int width) {
    if constexpr (Implementation::kGeneric || Implementation::kGenericCast) {
        switch (width) {
            case 16: return &launchBf16IndexerBwdSparse<Implementation, 16, NW, DEVICE_SCALE>;
            case 32: return &launchBf16IndexerBwdSparse<Implementation, 32, NW, DEVICE_SCALE>;
            case 48: return &launchBf16IndexerBwdSparse<Implementation, 48, NW, DEVICE_SCALE>;
            case 64: return &launchBf16IndexerBwdSparse<Implementation, 64, NW, DEVICE_SCALE>;
            case 80: return &launchBf16IndexerBwdSparse<Implementation, 80, NW, DEVICE_SCALE>;
            case 96: return &launchBf16IndexerBwdSparse<Implementation, 96, NW, DEVICE_SCALE>;
            case 112: return &launchBf16IndexerBwdSparse<Implementation, 112, NW, DEVICE_SCALE>;
            case 128: return &launchBf16IndexerBwdSparse<Implementation, 128, NW, DEVICE_SCALE>;
            default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured sparse indexer width is not instantiated");
        }
    } else {
        return &launchBf16IndexerBwdSparse<Implementation, 128, NW, DEVICE_SCALE>;
    }
}

template<class Implementation, bool DEVICE_SCALE>
Bf16IndexerBwdSparseLaunch bindHeads(int width, int heads) {
    if constexpr (Implementation::kOrderedCsr) {
        return heads == 32 ? bindWidth<Implementation, 2, DEVICE_SCALE>(width)
                           : bindWidth<Implementation, 4, DEVICE_SCALE>(width);
    } else {
        switch ((heads + 15) / 16) {
            case 1: return bindWidth<Implementation, 1, DEVICE_SCALE>(width);
            case 2: return bindWidth<Implementation, 2, DEVICE_SCALE>(width);
            case 3: return bindWidth<Implementation, 3, DEVICE_SCALE>(width);
            case 4: return bindWidth<Implementation, 4, DEVICE_SCALE>(width);
            default: FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "configured sparse indexer heads are not instantiated");
        }
    }
}

template<class Implementation>
Bf16IndexerBwdSparseLaunch bindBf16IndexerBwdSparse(int width, int heads, bool device_scale) {
    return device_scale ? bindHeads<Implementation, true>(width, heads)
                        : bindHeads<Implementation, false>(width, heads);
}

// One completion counter guards the dk cast.
constexpr std::uint64_t kCounterCount = 1;

}  // namespace

template<class Implementation>
bool Bf16IndexerBwdSparseBase<Implementation>::isApplicable(const IndexerBwdSparseProblem& problem) {
    // A kernel that adds by atomics, in whatever order the warps finish, is not an option under
    // FTRAIN_FORCE_DETERMINISTIC.
    if ((!Implementation::kOrdered && !Implementation::kOrderedCsr) && problem.getRestrictions().force_deterministic) {
        return false;
    }
    return validateOperands(problem);
}

template<class Implementation>
bool Bf16IndexerBwdSparseBase<Implementation>::validateOperands(const IndexerBwdSparseProblem& problem,
                                                                bool ordered_storage) {
    // These kernels stage/cast vectors; element alignment alone is insufficient.
    if (((reinterpret_cast<std::uintptr_t>(problem.getIndexQMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getIndexKMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getDkMemory())) &
         7) != 0) {
        return false;
    }
    if (!(Implementation::kGeneric || Implementation::kGenericCast) &&
        (reinterpret_cast<std::uintptr_t>(problem.getIndexKMemory()) & 15) != 0) {
        return false;
    }

    if ((Implementation::kPaddedBufferCast || Implementation::kPaddedFlatCast) &&
        ((reinterpret_cast<std::uintptr_t>(problem.getIndexQMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getWeightsMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getIndexKMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getDqMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getDwMemory()) |
          reinterpret_cast<std::uintptr_t>(problem.getDkMemory())) &
         15) != 0) {
        return false;
    }
    const bool is_gfx938 = problem.getDevice().arch == "gfx938";
    if (!(Implementation::kGeneric || Implementation::kGenericCast) &&
        !supportsArchitecture(problem.getDevice().arch)) {
        return false;
    }

    const bool alignedShape =
        problem.getHeadDim() == 128 && problem.getHeads() == 64 && problem.getSelectionWidth() % 16 == 0;
    const bool cachedShape =
        problem.getHeadDim() == 128 &&
        (problem.getHeads() == 32 || (is_gfx938 && (problem.getHeads() == 16 || problem.getHeads() == 8))) &&
        problem.getSelectionWidth() == 2048 && problem.getQueryLength() == 4096 && problem.getKeyLength() == 4096;
    const bool twoWaveShape =
        problem.getHeadDim() == 128 && problem.getHeads() == 64 &&
        ((problem.getSelectionWidth() == 1024 && problem.getQueryLength() >= 2048) ||
         (problem.getSelectionWidth() == 2048 && problem.getQueryLength() == 4096 && problem.getKeyLength() == 4096));
    const bool paddedShape = problem.getHeadDim() == 128 && problem.getHeads() == 64 &&
                             problem.getSelectionWidth() == 2048 && problem.getQueryLength() == 4096 &&
                             problem.getKeyLength() == 4096 && !problem.getTopkIndicesGlobal();
    const bool paddedFits =
        paddedShape && (Implementation::kPaddedFlatCast ||
                        (Implementation::kPaddedBufferCast &&
                         problem.getBatch() * problem.getKeyLength() * 128 * sizeof(float) <= 2147483647ULL));
    const float scale_for_ordered = problem.getSmScale();
    const bool orderedFits =
        Implementation::kOrdered && problem.usesOrderedBackward() && alignedShape && !problem.getTopkIndicesGlobal() &&
        problem.getSelectionWidth() > 0 && problem.getSelectionWidth() <= 2048 && problem.getQueryLength() <= 4096 &&
        problem.getKeyLength() <= 4096 && problem.getBatch() <= 4 && std::isfinite(scale_for_ordered) &&
        (reinterpret_cast<std::uintptr_t>(problem.getDqMemory()) & 15) == 0;
    const bool csrFits = Implementation::kOrderedCsr && problem.usesWideOrderedCsr(!is_gfx938) &&
                         std::isfinite(scale_for_ordered) &&
                         (reinterpret_cast<std::uintptr_t>(problem.getDqMemory()) & 15) == 0;
    if (!((Implementation::kGeneric || Implementation::kGenericCast) ||
          ((Implementation::kAligned || Implementation::kAlignedCast) && alignedShape) ||
          ((Implementation::kCachedScores || Implementation::kCachedScoresCast) && cachedShape) ||
          ((Implementation::kTwoWave || Implementation::kTwoWaveCast) && twoWaveShape) || paddedFits || orderedFits ||
          csrFits)) {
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
        reinterpret_cast<std::uintptr_t>(problem.getGradAttnScoreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexScoreMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesMemory()) % alignof(std::int32_t) != 0 ||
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
    if (!bf16IndexerBwdSparseDenseMmacSupported()) { return false; }
    const int columns           = static_cast<int>(problem.getSelectionWidth());
    const int validated_columns = ordered_storage ? std::min(columns, 2048) : columns;
    if (!bf16IndexerBwdSparseAlgorithmFits<Implementation>(
            static_cast<int>(problem.getHeads()), static_cast<int>(problem.getHeadDim()), validated_columns)) {
        return false;
    }
    return true;
}

template<class Implementation>
std::uint64_t Bf16IndexerBwdSparseBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
Bf16IndexerBwdSparseBase<Implementation>::Bf16IndexerBwdSparseBase(const IndexerBwdSparseProblem& problem) {
    index_q_      = problem.getIndexQMemory();
    weights_      = problem.getWeightsMemory();
    index_k_      = problem.getIndexKMemory();
    index_score_  = problem.getIndexScoreMemory();
    topk_indices_ = static_cast<const int*>(problem.getTopkIndicesMemory());
    // The kernel reads the target and writes its gradient through one buffer,
    // which the Problem guarantees to be the same address.
    score_gradient_      = static_cast<float*>(problem.getGradAttnScoreMemory());
    dq_                  = problem.getDqMemory();
    dw_                  = problem.getDwMemory();
    dk_                  = problem.getDkMemory();
    batch_               = static_cast<int>(problem.getBatch());
    query_length_        = static_cast<int>(problem.getQueryLength());
    key_length_          = static_cast<int>(problem.getKeyLength());
    heads_               = static_cast<int>(problem.getHeads());
    head_dim_            = static_cast<int>(problem.getHeadDim());
    selection_width_     = static_cast<int>(problem.getSelectionWidth());
    sm_scale_            = problem.getSmScale();
    loss_coeff_          = problem.getLossCoeff();
    grad_loss_device_    = static_cast<const float*>(problem.getGradLossMemory());
    launch_              = bindBf16IndexerBwdSparse<Implementation>(head_dim_, heads_, grad_loss_device_ != nullptr);
    grad_loss_           = 0.0F;
    topk_indices_global_ = problem.getTopkIndicesGlobal();

    if constexpr (Implementation::kOrderedCsr) {
        workspace_bytes_ = bf16IndexerBwdSparseCsrWorkspaceBytes(query_length_, key_length_);
        return;
    } else if constexpr (Implementation::kOrdered) {
        const auto rows = std::uint64_t(batch_) * query_length_;
        const int groups =
            (query_length_ + kIndexerBwdSparseOrderedQueryChunk - 1) / kIndexerBwdSparseOrderedQueryChunk;
        dk_float_offset_ = 0;
        // BF16 dS and packed Q, then inverse heads, duplicate links, and FP32 dK groups.
        done_count_offset_ = rows * (std::uint64_t(selection_width_) * 64 * sizeof(std::uint16_t) +
                                     8 * 4 * 64 * sizeof(std::uint64_t) + sizeof(int));
        workspace_bytes_   = done_count_offset_ + (rows * (key_length_ + selection_width_ + 2) + 1) * sizeof(int) +
                           std::uint64_t(groups) * batch_ * key_length_ * head_dim_ * sizeof(float);
        if (bf16IndexerBwdSparseUsesQueryTiles(batch_, query_length_, key_length_, selection_width_) ||
            bf16IndexerBwdSparseUsesGfx936QueryTiles(batch_, query_length_, key_length_, selection_width_)) {
            const auto words  = (rows + 31) / 32;
            workspace_bytes_ += (1 + rows * (key_length_ == 4096 ? 2 : 1) + (key_length_ / 64) * words) * sizeof(int);
        }
        return;
    }
    workspace_bytes_  = 0;
    dk_float_offset_  = workspace_bytes_;
    workspace_bytes_ += static_cast<std::uint64_t>(problem.getBatch()) * static_cast<std::uint64_t>(key_length_) *
                        static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    done_count_offset_  = workspace_bytes_;
    workspace_bytes_   += ((Implementation::kPaddedBufferCast || Implementation::kPaddedFlatCast)
                               ? static_cast<std::uint64_t>(batch_) * query_length_ + 2
                               : kCounterCount) *
                        sizeof(int);
}

template<class Implementation>
void Bf16IndexerBwdSparseBase<Implementation>::execute([[maybe_unused]] void* workspace, uint64_t,
                                                       hipStream_t stream) const {
    float* const dk_float = reinterpret_cast<float*>(static_cast<unsigned char*>(workspace) + dk_float_offset_);
    int* const done_count = reinterpret_cast<int*>(static_cast<unsigned char*>(workspace) + done_count_offset_);
    if constexpr (!Implementation::kOrdered && !Implementation::kOrderedCsr) {
        const auto dk_float_bytes = std::uint64_t(batch_) * key_length_ * head_dim_ * sizeof(float);
        bf16IndexerBwdSparseZeroWorkspace(stream, dk_float, dk_float_bytes);
        bf16IndexerBwdSparseZeroWorkspace(
            stream,
            done_count,
            ((Implementation::kPaddedBufferCast || Implementation::kPaddedFlatCast) ? 2 : kCounterCount) * sizeof(int));
    }

    const bool launched = launch_(stream,
                                  index_q_,
                                  weights_,
                                  index_k_,
                                  score_gradient_,
                                  static_cast<const float*>(index_score_),
                                  topk_indices_,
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
                                  selection_width_,
                                  sm_scale_,
                                  loss_coeff_,
                                  grad_loss_,
                                  topk_indices_global_,
                                  grad_loss_device_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "IndexerBwdSparse kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseOrdered>;
template class Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseOrderedCsr>;
template class Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparsePaddedBufferCast>;
template class Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparsePaddedFlatCast>;
template class Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparse>;
template class Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseGenericCast>;
template class Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseAligned>;
template class Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseAlignedCast>;
template class Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseCachedScores>;
template class Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseCachedScoresCast>;
template class Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseTwoWave>;
template class Bf16IndexerBwdSparseBase<Bf16IndexerBwdSparseTwoWaveCast>;
}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {
namespace {

std::size_t producerSharedBytes(FTrainDataType dtype, std::uint64_t dim, std::uint64_t columns) {
    const bool fp32 = dtype == FTRAIN_DATA_TYPE_FP32;
    return std::size_t(16 * (dim + (fp32 ? 10 : 8)) + 5 * 1024) * (fp32 ? 4 : 2) +
           std::size_t(columns) * (sizeof(int) + sizeof(float)) + 256 * sizeof(float);
}

bool mixedInputs(const IndexerBwdSparseProblem& p) {
    return p.getIndexQDataType() != p.getIndexKDataType() || p.getIndexQDataType() != p.getWeightsDataType();
}

}  // namespace

// The vectors the mixed ordered kernels cast their operands in.
constexpr std::size_t kWideVectorBytes = 16;

bool IndexerBwdSparseOrderedBase::isApplicable(const IndexerBwdSparseProblem& p, FTrainDataType compute, bool mixed,
                                               bool sorted) {
    constexpr std::uint64_t hash_key_limit = (1u << 20) - 1;
    if (!p.getRestrictions().force_deterministic || computeType(p) != compute || mixedInputs(p) != mixed ||
        p.getBatch() == 0 || p.getKeyLength() == 0 || p.getSelectionWidth() == 0) {
        return false;
    }
    const bool hash_geometry = p.getSelectionWidth() <= 2048 && p.getBatch() <= (hash_key_limit - 1) / p.getKeyLength();
    if (sorted == hash_geometry) { return false; }
    if (producerSharedBytes(compute, p.getHeadDim(), p.getSelectionWidth()) > p.getDevice().shared_memory) {
        return false;
    }
    switch (computeType(p)) {
        case FTRAIN_DATA_TYPE_BF16: return Bf16IndexerBwdSparse::validateOperands(p, true);
        case FTRAIN_DATA_TYPE_FP16: return Fp16IndexerBwdSparse::validateOperands(p, true);
        case FTRAIN_DATA_TYPE_FP32:
            if (mixedInputs(p)) return MixedFp32IndexerBwdSparse::validateOperands(p, true);
            return Fp32IndexerBwdSparse::validateOperands(p, true);
        default: return false;
    }
}

std::uint64_t IndexerBwdSparseOrderedBase::getRequiredWorkspaceBytes() const noexcept { return bytes_; }

IndexerBwdSparseOrderedBase::IndexerBwdSparseOrderedBase(const IndexerBwdSparseProblem& p, FTrainDataType compute,
                                                         bool mixed, bool sorted)
    : compute_(compute), mixed_(mixed), sorted_(sorted) {
    args_.q                 = p.getIndexQMemory();
    args_.w                 = p.getWeightsMemory();
    args_.k                 = p.getIndexKMemory();
    args_.signal            = static_cast<float*>(p.getGradAttnScoreMemory());
    args_.probabilities     = static_cast<const float*>(p.getIndexScoreMemory());
    args_.indices           = static_cast<const int*>(p.getTopkIndicesMemory());
    args_.dq                = p.getDqMemory();
    args_.dw                = p.getDwMemory();
    args_.dk                = p.getDkMemory();
    args_.batches           = static_cast<int>(p.getBatch());
    args_.queries_per_batch = static_cast<int>(p.getQueryLength());
    args_.keys_per_batch    = static_cast<int>(p.getKeyLength());
    args_.rows              = args_.batches * args_.queries_per_batch;
    args_.keys              = args_.batches * args_.keys_per_batch;
    args_.heads             = static_cast<int>(p.getHeads());
    args_.dim               = static_cast<int>(p.getHeadDim());
    args_.width             = static_cast<int>(p.getSelectionWidth());
    args_.scale             = p.getSmScale();
    args_.loss              = p.getLossCoeff();
    args_.global            = p.getTopkIndicesGlobal();
    args_.grad_device       = static_cast<const float*>(p.getGradLossMemory());

    layout_.shared_bytes     = producerSharedBytes(compute_, args_.dim, args_.width);
    layout_.sorted           = sorted_;
    layout_.slots            = std::uint64_t(args_.rows) * args_.width;
    layout_.partial_elements = layout_.slots * args_.dim;
    if (sorted_) {
        layout_.sort_bytes = sparseIndexerSortWorkspace(static_cast<int>(layout_.slots), args_.keys);
    } else {
        layout_.row_words = 32;
        while (layout_.row_words < 2 * args_.width) layout_.row_words *= 2;
        layout_.hash_elements   = std::uint64_t(args_.rows) * layout_.row_words;
        layout_.bitmap_elements = std::uint64_t(args_.keys) * ((std::uint64_t(args_.rows) + 31) / 32);
    }
    const auto key_elements              = std::uint64_t(args_.keys) * args_.dim;
    constexpr std::uint64_t group_budget = 32u << 20;
    layout_.groups                       = std::min<std::uint64_t>((std::uint64_t(args_.rows) + 127) / 128,
                                             std::max<std::uint64_t>(1, group_budget / (key_elements * sizeof(float))));
    layout_.compact_partial              = useCompactSparseIndexerWorkspace(args_, compute_, layout_);
    if (layout_.compact_partial) {
        // The compact producer writes BF16 dS followed by the packed BF16 Q.
        const auto ds_elements   = layout_.slots * args_.heads;
        const auto q_elements    = std::uint64_t(args_.rows) * args_.heads * args_.dim;
        layout_.partial_elements = (ds_elements + q_elements) * sizeof(std::uint16_t) / sizeof(float);
    }
    bytes_ = (layout_.partial_elements + (layout_.groups > 1 ? layout_.groups * key_elements : 0)) * sizeof(float);
    if (layout_.compact_partial) bytes_ += SparseIndexerHashWorkspace::compact_alignment - 1;
    if (sorted_) {
        bytes_ += (4 * layout_.slots + args_.keys + 1) * sizeof(unsigned) + layout_.sort_bytes + 255;
    } else {
        bytes_ += (layout_.slots + layout_.hash_elements + layout_.bitmap_elements) * sizeof(unsigned);
    }

    if (mixed_) {
        conversions_ = {
            {{p.getIndexQDataType(), std::uint64_t(args_.rows) * args_.heads * args_.dim},
             {p.getWeightsDataType(), std::uint64_t(args_.rows) * args_.heads},
             {p.getIndexKDataType(), key_elements}}
        };
        for (auto& item : conversions_) {
            if (item.type == FTRAIN_DATA_TYPE_FP32) continue;
            bytes_       = (bytes_ + 15) & ~std::uint64_t(15);
            item.input   = bytes_;
            bytes_      += item.elements * sizeof(float);
            item.output  = bytes_;
            bytes_      += item.elements * sizeof(float);
        }
    }
    bytes_ += kWideVectorBytes;
}

void IndexerBwdSparseOrderedBase::execute(void* workspace, uint64_t, hipStream_t stream) const {
    // The converted tensors start at the workspace's next 16-byte boundary.
    unsigned char* const base = reinterpret_cast<unsigned char*>(
        (reinterpret_cast<std::uintptr_t>(workspace) + kWideVectorBytes - 1) & ~(kWideVectorBytes - 1));
    if (!mixed_) {
        launchSparseIndexerOrderedHash(stream, args_, compute_, layout_, base);
        return;
    }
    auto a = args_;
    const std::array<const void**, 3> in{&a.q, &a.w, &a.k};
    const std::array<void**, 3> out{&a.dq, &a.dw, &a.dk};
    const std::array<void*, 3> original{a.dq, a.dw, a.dk};
    for (std::size_t i = 0; i < conversions_.size(); ++i) {
        const auto& item = conversions_[i];
        if (item.type == FTRAIN_DATA_TYPE_FP32) continue;
        const auto cast = item.type == FTRAIN_DATA_TYPE_BF16 ? launchMixedFp32IndexerBwdSparseCastBf16ToFp32
                                                             : launchMixedFp32IndexerBwdSparseCastFp16ToFp32;
        cast(*in[i], base + item.input, item.elements, stream);
        *in[i]  = base + item.input;
        *out[i] = base + item.output;
    }
    launchSparseIndexerOrderedHash(stream, a, compute_, layout_, base);
    for (std::size_t i = 0; i < conversions_.size(); ++i) {
        const auto& item = conversions_[i];
        if (item.type == FTRAIN_DATA_TYPE_FP32) continue;
        const auto cast = item.type == FTRAIN_DATA_TYPE_BF16 ? launchMixedFp32IndexerBwdSparseCastFp32ToBf16
                                                             : launchMixedFp32IndexerBwdSparseCastFp32ToFp16;
        cast(*out[i], original[i], item.elements, stream);
    }
}

}  // namespace dsa
}  // namespace ftrain
