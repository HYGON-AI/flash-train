// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/constraints.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>

#include <hip/hip_runtime_api.h>

#include "flash_train/error.hpp"
#include "flash_train/primitive/hygon/indexer_bwd_sparse/bf16_indexer_bwd_sparse.hpp"
#include "flash_train/primitive/hygon/indexer_bwd_sparse/fp16_indexer_bwd_sparse.hpp"
#include "flash_train/primitive/hygon/indexer_bwd_sparse/fp32_indexer_bwd_sparse.hpp"
#include "flash_train/primitive/hygon/indexer_bwd_sparse/mixed_fp32_indexer_bwd_sparse.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace indexer_bwd_sparse {
namespace {

std::string_view architectureName(std::string_view name) noexcept {
    return name.substr(0, name.find(':'));
}

}  // namespace

bool supportsArchitecture(const char* name) noexcept {
    const std::string_view arch = architectureName(name);
    return arch == "gfx92a" || arch == "gfx936" || arch == "gfx938" || arch == "gfx946" || arch == "gfx948";
}

bool supportsDevice(FTrainDeviceId device) noexcept {
    hipDeviceProp_t properties{};
    return hipGetDeviceProperties(&properties, static_cast<int>(device)) == hipSuccess &&
           supportsArchitecture(properties.gcnArchName);
}

bool isDeviceArch(FTrainDeviceId device, std::initializer_list<std::string_view> targets) noexcept {
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, static_cast<int>(device)) != hipSuccess) { return false; }
    const auto arch = architectureName(properties.gcnArchName);
    for (auto target : targets) {
        if (arch == target) { return true; }
    }
    return false;
}

}  // namespace indexer_bwd_sparse
namespace {
static inline int dsa_shared_memory_limit() {
    int device = 0, limit = 0;
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(&limit, hipDeviceAttributeMaxSharedMemoryPerBlock, device) != hipSuccess)
        return 0;
    return limit;
}

static inline bool dsa_shared_memory_fits(size_t bytes) {
    return bytes <= static_cast<size_t>(dsa_shared_memory_limit());
}

static inline bool dense_mmac_supported() {
    int dev = 0;
    hipDeviceProp_t_v2 prop{};
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties_v2(&prop, dev) != hipSuccess) return false;
    return indexer_bwd_sparse::supportsArchitecture(prop.gcnArchName);
}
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
            default:
                throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "configured sparse indexer width is not instantiated");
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
            default: throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "configured sparse indexer heads are not instantiated");
        }
    }
}

template<class Implementation>
Bf16IndexerBwdSparseLaunch bindBf16IndexerBwdSparse(int width, int heads, bool device_scale) {
    return device_scale ? bindHeads<Implementation, true>(width, heads)
                        : bindHeads<Implementation, false>(width, heads);
}

bool isDsaSupportedDevice(FTrainDeviceId device, bool& is_gfx938) {
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, static_cast<int>(device)) != hipSuccess) { return false; }
    is_gfx938 = std::strncmp(props.gcnArchName, "gfx938", 6) == 0;
    return indexer_bwd_sparse::supportsArchitecture(props.gcnArchName);
}

bool hasInt32Indexing(const IndexerBwdSparseProblem& problem) noexcept {
    for (const auto* dims :
         {&problem.getIndexQDims(), &problem.getWeightsDims(), &problem.getIndexKDims(), &problem.getAttnScoreDims(),
          &problem.getIndexScoreDims(), &problem.getTopkIndicesDims(), &problem.getGradAttnScoreDims(),
          &problem.getDqDims(), &problem.getDwDims(), &problem.getDkDims(), &problem.getSmScaleDims(),
          &problem.getLossCoeffDims(), &problem.getGradLossDims(), &problem.getTopkIndicesGlobalDims()}) {
        std::uint64_t count = 1;
        for (const std::int64_t dim : *dims) {
            if (dim > std::numeric_limits<std::int32_t>::max()) { return false; }
            if (dim != 0 && count > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) /
                                        static_cast<std::uint64_t>(dim)) {
                return false;
            }
            count *= static_cast<std::uint64_t>(dim);
        }
    }
    return true;
}

// One completion counter guards the dk cast.
constexpr std::uint64_t kCounterCount = 1;

}  // namespace

template<class Implementation>
const char* Bf16IndexerBwdSparseBase<Implementation>::getName() const noexcept {
    return Implementation::kName;
}

template<class Implementation>
std::unique_ptr<PrimitiveBase> Bf16IndexerBwdSparseBase<Implementation>::clone() const {
    return std::make_unique<Implementation>(static_cast<const Implementation&>(*this));
}

template<class Implementation>
Result Bf16IndexerBwdSparseBase<Implementation>::isApplicable(const IndexerBwdSparseProblem& problem,
                                                              const Constraints& constraints) const {
    return validateOperands(problem, constraints);
}

template<class Implementation>
Result Bf16IndexerBwdSparseBase<Implementation>::validateOperands(const IndexerBwdSparseProblem& problem,
                                                                   const Constraints& constraints,
                                                                   bool ordered_storage) const {
    // These kernels stage/cast vectors; element alignment alone is insufficient.
    if (((reinterpret_cast<std::uintptr_t>(problem.getIndexQAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getIndexKAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getDkAddress())) &
         7) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "MMAC vector operands require 8-byte alignment");
    }
    if (!(Implementation::kGeneric || Implementation::kGenericCast) &&
        (reinterpret_cast<std::uintptr_t>(problem.getIndexKAddress()) & 15) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "prefetched K vectors require 16-byte alignment");
    }

    if ((Implementation::kPaddedBufferCast || Implementation::kPaddedFlatCast) &&
        ((reinterpret_cast<std::uintptr_t>(problem.getIndexQAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getWeightsAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getIndexKAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getDqAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getDwAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getDkAddress())) &
         15) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "padded bundle requires aligned vector operands");
    }
    bool is_gfx938 = false;
    if (!(Implementation::kGeneric || Implementation::kGenericCast) &&
        !isDsaSupportedDevice(constraints.getDeviceId(), is_gfx938)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "algorithm requires a supported DSA architecture");
    }

    const bool alignedShape =
        problem.getHeadDim() == 128 && problem.getHeads() == 64 && problem.getSelectionWidth() % 16 == 0;
    const bool cachedShape = problem.getHeadDim() == 128 &&
                             (problem.getHeads() == 32 ||
                              (is_gfx938 && (problem.getHeads() == 16 || problem.getHeads() == 8))) &&
                             problem.getSelectionWidth() == 2048 && problem.getQueryLength() == 4096 &&
                             problem.getKeyLength() == 4096;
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
    float scale_for_ordered = 0.f;
    if constexpr (Implementation::kOrdered || Implementation::kOrderedCsr) {
        if (problem.getSmScaleNumericType() == FTRAIN_NUMERIC_TYPE_FP32 && problem.getSmScaleAddress()) {
            std::memcpy(&scale_for_ordered, problem.getSmScaleAddress(), sizeof(scale_for_ordered));
        }
    }
    const bool orderedFits = Implementation::kOrdered && problem.usesOrderedBackward() && alignedShape &&
                             !problem.getTopkIndicesGlobal() && problem.getSelectionWidth() > 0 &&
                             problem.getSelectionWidth() <= 2048 && problem.getQueryLength() <= 4096 &&
                             problem.getKeyLength() <= 4096 && problem.getBatch() <= 4 &&
                             std::isfinite(scale_for_ordered) &&
                             (reinterpret_cast<std::uintptr_t>(problem.getDqAddress()) & 15) == 0;
    const bool csrFits = Implementation::kOrderedCsr &&
                         problem.usesWideOrderedCsr(!is_gfx938) &&
                         std::isfinite(scale_for_ordered) &&
                         (reinterpret_cast<std::uintptr_t>(problem.getDqAddress()) & 15) == 0;
    if (!((Implementation::kGeneric || Implementation::kGenericCast) ||
          ((Implementation::kAligned || Implementation::kAlignedCast) && alignedShape) ||
          ((Implementation::kCachedScores || Implementation::kCachedScoresCast) && cachedShape) ||
          ((Implementation::kTwoWave || Implementation::kTwoWaveCast) && twoWaveShape) || paddedFits || orderedFits ||
          csrFits)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "algorithm does not support this problem");
    }

    if (problem.getBatch() == 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "this implementation requires nonempty launch dimensions");
    }

    if (!hasInt32Indexing(problem)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "kernel requires signed 32-bit indexing");
    }

    // Validate type, layout and alignment even when the output aliases its input.
    if (problem.getGradAttnScoreNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getGradAttnScoreIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "in-place score gradient requires continuous FP32 storage");
    }

    if (problem.getComputeType() != FTRAIN_NUMERIC_TYPE_BF16) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "compute type does not match this implementation");
    }
    if (problem.getIndexQNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getWeightsNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getIndexKNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getAttnScoreNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getIndexScoreNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getTopkIndicesNumericType() != FTRAIN_NUMERIC_TYPE_INT32 ||
        problem.getDqNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getDwNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getDkNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getSmScaleNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getLossCoeffNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getGradLossNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getTopkIndicesGlobalNumericType() != FTRAIN_NUMERIC_TYPE_UINT8) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand has an unsupported numeric type");
    }
    if (problem.getIndexQIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getWeightsIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getIndexKIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getAttnScoreIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getIndexScoreIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getTopkIndicesIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getDqIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getDwIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getDkIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getSmScaleIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getLossCoeffIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getGradLossIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getTopkIndicesGlobalIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand is not continuously indexed");
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getIndexQAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightsAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexKAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnScoreAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradAttnScoreAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexScoreAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesAddress()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDqAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDwAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDkAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getSmScaleAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getLossCoeffAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradLossAddress()) % alignof(float) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand address is not aligned for its element type");
    }
    // Check required scalar addresses here as well as in StorageView validation.
    if (problem.getIndexQAddress() == nullptr || problem.getWeightsAddress() == nullptr ||
        problem.getIndexKAddress() == nullptr || problem.getAttnScoreAddress() == nullptr ||
        problem.getIndexScoreAddress() == nullptr || problem.getTopkIndicesAddress() == nullptr ||
        problem.getDqAddress() == nullptr || problem.getDwAddress() == nullptr || problem.getDkAddress() == nullptr ||
        problem.getSmScaleAddress() == nullptr || problem.getLossCoeffAddress() == nullptr ||
        problem.getGradLossAddress() == nullptr || problem.getGradAttnScoreAddress() == nullptr ||
        problem.getTopkIndicesGlobalAddress() == nullptr) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "a required operand address is null");
    }
    if (!problem.isInPlace()) { return Result(FTRAIN_STATUS_UNSUPPORTED, "grad_attn_score must alias attn_score"); }
    if (problem.getKeyLength() == 0 || problem.getQueryLength() == 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an empty query or key length has no kernel work");
    }
    if (problem.getHeadDim() == 0 || problem.getHeadDim() > 128 || problem.getHeadDim() % 16 != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "head dimension is outside the kernel's MMAC tile coverage");
    }
    if (problem.getHeads() == 0 || problem.getHeads() > 64) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "the head count is outside the kernel's tile coverage");
    }
    if (!bf16IndexerBwdSparseDenseMmacSupported()) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "the device does not expose the MMAC path this kernel needs");
    }
    const int columns = static_cast<int>(problem.getSelectionWidth());
    const int validated_columns = ordered_storage ? std::min(columns, 2048) : columns;
    if (!bf16IndexerBwdSparseAlgorithmFits<Implementation>(static_cast<int>(problem.getHeads()),
                                                           static_cast<int>(problem.getHeadDim()),
                                                           validated_columns)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "shape exceeds the instantiated kernel or shared-memory coverage");
    }
    return Result{};
}

template<class Implementation>
std::uint64_t Bf16IndexerBwdSparseBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
void Bf16IndexerBwdSparseBase<Implementation>::configure(const IndexerBwdSparseProblem& problem) {
    index_q_      = problem.getIndexQAddress();
    weights_      = problem.getWeightsAddress();
    index_k_      = problem.getIndexKAddress();
    index_score_  = problem.getIndexScoreAddress();
    topk_indices_ = static_cast<const int*>(problem.getTopkIndicesAddress());
    // The kernel reads the target and writes its gradient through one buffer,
    // which the Problem guarantees to be the same address.
    score_gradient_  = static_cast<float*>(problem.getGradAttnScoreAddress());
    dq_              = problem.getDqAddress();
    dw_              = problem.getDwAddress();
    dk_              = problem.getDkAddress();
    batch_           = static_cast<int>(problem.getBatch());
    query_length_    = static_cast<int>(problem.getQueryLength());
    key_length_      = static_cast<int>(problem.getKeyLength());
    heads_           = static_cast<int>(problem.getHeads());
    head_dim_        = static_cast<int>(problem.getHeadDim());
    selection_width_ = static_cast<int>(problem.getSelectionWidth());
    sm_scale_        = *static_cast<const float*>(problem.getSmScaleAddress());
    loss_coeff_      = *static_cast<const float*>(problem.getLossCoeffAddress());
    grad_loss_device_ =
        problem.isGradLossHostMemory() ? nullptr : static_cast<const float*>(problem.getGradLossAddress());
    launch_              = bindBf16IndexerBwdSparse<Implementation>(head_dim_, heads_, grad_loss_device_ != nullptr);
    grad_loss_ = problem.isGradLossHostMemory() ? *static_cast<const float*>(problem.getGradLossAddress()) : 1.0F;
    topk_indices_global_ = *static_cast<const std::uint8_t*>(problem.getTopkIndicesGlobalAddress());

    if constexpr (Implementation::kOrderedCsr) {
        workspace_bytes_ = bf16IndexerBwdSparseCsrWorkspaceBytes(query_length_, key_length_);
        return;
    } else if constexpr (Implementation::kOrdered) {
        const auto rows = std::uint64_t(batch_) * query_length_;
        const int groups = (query_length_ + kIndexerBwdSparseOrderedQueryChunk - 1) /
                           kIndexerBwdSparseOrderedQueryChunk;
        dk_float_offset_ = 0;
        // BF16 dS and packed Q, then inverse heads, duplicate links, and FP32 dK groups.
        done_count_offset_ = rows * (std::uint64_t(selection_width_) * 64 * sizeof(std::uint16_t) +
                                     8 * 4 * 64 * sizeof(std::uint64_t) + sizeof(int));
        workspace_bytes_ = done_count_offset_ + (rows * (key_length_ + selection_width_ + 2) + 1) * sizeof(int) +
                           std::uint64_t(groups) * batch_ * key_length_ * head_dim_ * sizeof(float);
        if (bf16IndexerBwdSparseUsesQueryTiles(batch_, query_length_, key_length_, selection_width_) ||
            bf16IndexerBwdSparseUsesGfx936QueryTiles(batch_, query_length_, key_length_, selection_width_)) {
            const auto words = (rows + 31) / 32;
            workspace_bytes_ += (1 + rows * (key_length_ == 4096 ? 2 : 1) + (key_length_ / 64) * words) * sizeof(int);
        }
        return;
    }
    workspace_bytes_    = 0;
    dk_float_offset_    = workspace_bytes_;
    workspace_bytes_   += static_cast<std::uint64_t>(problem.getBatch()) * static_cast<std::uint64_t>(key_length_) *
                          static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    done_count_offset_  = workspace_bytes_;
    workspace_bytes_   += ((Implementation::kPaddedBufferCast || Implementation::kPaddedFlatCast)
                               ? static_cast<std::uint64_t>(batch_) * query_length_ + 2
                               : kCounterCount) *
                          sizeof(int);
}

template<class Implementation>
void Bf16IndexerBwdSparseBase<Implementation>::executeImpl(const Resources& resources) {
    float* const dk_float =
        reinterpret_cast<float*>(static_cast<unsigned char*>(resources.getWorkspace()) + dk_float_offset_);
    int* const done_count =
        reinterpret_cast<int*>(static_cast<unsigned char*>(resources.getWorkspace()) + done_count_offset_);
    if constexpr (!Implementation::kOrdered && !Implementation::kOrderedCsr) {
        const auto dk_float_bytes = std::uint64_t(batch_) * key_length_ * head_dim_ * sizeof(float);
        bf16IndexerBwdSparseZeroWorkspace(resources.getStream(), dk_float, dk_float_bytes);
        bf16IndexerBwdSparseZeroWorkspace(
            resources.getStream(), done_count,
            ((Implementation::kPaddedBufferCast || Implementation::kPaddedFlatCast) ? 2 : kCounterCount) * sizeof(int));
    }

    const bool launched = launch_(resources.getStream(), index_q_, weights_, index_k_, score_gradient_,
                                  static_cast<const float*>(index_score_), topk_indices_, dq_, dw_, dk_, dk_float,
                                  done_count, batch_, query_length_, key_length_, heads_, head_dim_, selection_width_,
                                  sm_scale_, loss_coeff_, grad_loss_, topk_indices_global_, grad_loss_device_);
    if (!launched) {
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR,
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
}  // namespace ftrain

namespace ftrain {
namespace {

std::size_t producerSharedBytes(FTrainNumericType dtype, std::uint64_t dim, std::uint64_t columns) {
    const bool fp32 = dtype == FTRAIN_NUMERIC_TYPE_FP32;
    return std::size_t(16 * (dim + (fp32 ? 10 : 8)) + 5 * 1024) * (fp32 ? 4 : 2) +
           std::size_t(columns) * (sizeof(int) + sizeof(float)) + 256 * sizeof(float);
}

bool mixedInputs(const IndexerBwdSparseProblem& p) {
    return p.getIndexQNumericType() != p.getIndexKNumericType() || p.getIndexQNumericType() != p.getWeightsNumericType();
}

}  // namespace

Result IndexerBwdSparseOrderedBase::isApplicable(const IndexerBwdSparseProblem& p,
                                                     const Constraints& c) const {
    constexpr std::uint64_t hash_key_limit = (1u << 20) - 1;
    if (!p.usesOrderedBackward() || p.getComputeType() != compute_ || mixedInputs(p) != mixed_ ||
        p.getBatch() == 0 || p.getKeyLength() == 0 || p.getSelectionWidth() == 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "ordered sparse indexer requires a nonempty compatible problem");
    }
    const bool hash_geometry = p.getSelectionWidth() <= 2048 &&
        p.getBatch() <= (hash_key_limit - 1) / p.getKeyLength();
    if (sorted_ == hash_geometry) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "shape requires the other ordered sparse key layout");
    }
    int device = 0, lds_limit = 0;
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(&lds_limit, hipDeviceAttributeMaxSharedMemoryPerBlock, device) != hipSuccess ||
        producerSharedBytes(compute_, p.getHeadDim(), p.getSelectionWidth()) > std::size_t(lds_limit)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "ordered sparse producer exceeds device shared memory");
    }
    switch (p.getComputeType()) {
        case FTRAIN_NUMERIC_TYPE_BF16: return Bf16IndexerBwdSparse().validateOperands(p, c, true);
        case FTRAIN_NUMERIC_TYPE_FP16: return Fp16IndexerBwdSparse().validateOperands(p, true);
        case FTRAIN_NUMERIC_TYPE_FP32:
            if (mixedInputs(p)) return MixedFp32IndexerBwdSparse().validateOperands(p, true);
            return Fp32IndexerBwdSparse().validateOperands(p, true);
        default: return Result(FTRAIN_STATUS_UNSUPPORTED, "ordered sparse hash requires MMAC operands");
    }
}

std::uint64_t IndexerBwdSparseOrderedBase::getRequiredWorkspaceBytes() const noexcept { return bytes_; }

void IndexerBwdSparseOrderedBase::configure(const IndexerBwdSparseProblem& p) {
    args_.q = p.getIndexQAddress();
    args_.w = p.getWeightsAddress();
    args_.k = p.getIndexKAddress();
    args_.signal = static_cast<float*>(p.getGradAttnScoreAddress());
    args_.probabilities = static_cast<const float*>(p.getIndexScoreAddress());
    args_.indices = static_cast<const int*>(p.getTopkIndicesAddress());
    args_.dq = p.getDqAddress();
    args_.dw = p.getDwAddress();
    args_.dk = p.getDkAddress();
    args_.batches = static_cast<int>(p.getBatch());
    args_.queries_per_batch = static_cast<int>(p.getQueryLength());
    args_.keys_per_batch = static_cast<int>(p.getKeyLength());
    args_.rows = args_.batches * args_.queries_per_batch;
    args_.keys = args_.batches * args_.keys_per_batch;
    args_.heads = static_cast<int>(p.getHeads());
    args_.dim = static_cast<int>(p.getHeadDim());
    args_.width = static_cast<int>(p.getSelectionWidth());
    args_.scale = *static_cast<const float*>(p.getSmScaleAddress());
    args_.loss = *static_cast<const float*>(p.getLossCoeffAddress());
    args_.global = p.getTopkIndicesGlobal();
    if (p.isGradLossHostMemory()) args_.grad = *static_cast<const float*>(p.getGradLossAddress());
    else args_.grad_device = static_cast<const float*>(p.getGradLossAddress());

    layout_.shared_bytes = producerSharedBytes(compute_, args_.dim, args_.width);
    layout_.sorted = sorted_;
    layout_.slots = std::uint64_t(args_.rows) * args_.width;
    layout_.partial_elements = layout_.slots * args_.dim;
    if (sorted_) {
        layout_.sort_bytes = sparseIndexerSortWorkspace(static_cast<int>(layout_.slots), args_.keys);
    } else {
        layout_.row_words = 32;
        while (layout_.row_words < 2 * args_.width) layout_.row_words *= 2;
        layout_.hash_elements = std::uint64_t(args_.rows) * layout_.row_words;
        layout_.bitmap_elements = std::uint64_t(args_.keys) * ((std::uint64_t(args_.rows) + 31) / 32);
    }
    const auto key_elements = std::uint64_t(args_.keys) * args_.dim;
    constexpr std::uint64_t group_budget = 32u << 20;
    layout_.groups = std::min<std::uint64_t>((std::uint64_t(args_.rows) + 127) / 128,
                                             std::max<std::uint64_t>(1, group_budget / (key_elements * sizeof(float))));
    layout_.compact_partial = useCompactSparseIndexerWorkspace(args_, compute_, layout_);
    if (layout_.compact_partial) {
        // The compact producer writes BF16 dS followed by the packed BF16 Q.
        const auto ds_elements = layout_.slots * args_.heads;
        const auto q_elements = std::uint64_t(args_.rows) * args_.heads * args_.dim;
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
        conversions_ = {{{p.getIndexQNumericType(), std::uint64_t(args_.rows) * args_.heads * args_.dim},
                         {p.getWeightsNumericType(), std::uint64_t(args_.rows) * args_.heads},
                         {p.getIndexKNumericType(), key_elements}}};
        for (auto& item : conversions_) {
            if (item.type == FTRAIN_NUMERIC_TYPE_FP32) continue;
            bytes_ = (bytes_ + 15) & ~std::uint64_t(15);
            item.input = bytes_;
            bytes_ += item.elements * sizeof(float);
            item.output = bytes_;
            bytes_ += item.elements * sizeof(float);
        }
    }
}

void IndexerBwdSparseOrderedBase::executeImpl(const Resources& resources) {
    const auto stream = resources.getStream();
    auto* workspace = static_cast<unsigned char*>(resources.getWorkspace());
    if (!mixed_) {
        launchSparseIndexerOrderedHash(stream, args_, compute_, layout_, workspace);
        return;
    }
    auto a = args_;
    const std::array<const void**, 3> in{&a.q, &a.w, &a.k};
    const std::array<void**, 3> out{&a.dq, &a.dw, &a.dk};
    const std::array<void*, 3> original{a.dq, a.dw, a.dk};
    for (std::size_t i = 0; i < conversions_.size(); ++i) {
        const auto& item = conversions_[i];
        if (item.type == FTRAIN_NUMERIC_TYPE_FP32) continue;
        const auto cast = item.type == FTRAIN_NUMERIC_TYPE_BF16 ? launchMixedFp32IndexerBwdSparseCastBf16ToFp32
                                                                 : launchMixedFp32IndexerBwdSparseCastFp16ToFp32;
        cast(*in[i], workspace + item.input, item.elements, stream);
        *in[i] = workspace + item.input;
        *out[i] = workspace + item.output;
    }
    launchSparseIndexerOrderedHash(stream, a, compute_, layout_, workspace);
    for (std::size_t i = 0; i < conversions_.size(); ++i) {
        const auto& item = conversions_[i];
        if (item.type == FTRAIN_NUMERIC_TYPE_FP32) continue;
        const auto cast = item.type == FTRAIN_NUMERIC_TYPE_BF16 ? launchMixedFp32IndexerBwdSparseCastFp32ToBf16
                                                                 : launchMixedFp32IndexerBwdSparseCastFp32ToFp16;
        cast(*out[i], original[i], item.elements, stream);
    }
}

}  // namespace ftrain
