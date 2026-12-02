// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/constraints.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>

#include <hip/hip_runtime_api.h>

#include "flash_train/error.hpp"
#include "flash_train/primitive/hygon/indexer_bwd_sparse/mixed_fp32_indexer_bwd_sparse.hpp"

// Device capability and shape applicability belong to host-side configuration.
// Select the storage-conversion launch on the host.
namespace ftrain {
void castMixedFp32IndexerBwdSparse(const void* source, void* destination, FTrainNumericType source_type,
                                   FTrainNumericType destination_type, std::uint64_t elements, FTrainStream stream) {
    if (elements == 0) { return; }
    if (source_type == FTRAIN_NUMERIC_TYPE_BF16 && destination_type == FTRAIN_NUMERIC_TYPE_FP32) {
        launchMixedFp32IndexerBwdSparseCastBf16ToFp32(source, destination, elements, stream);
    } else if (source_type == FTRAIN_NUMERIC_TYPE_FP16 && destination_type == FTRAIN_NUMERIC_TYPE_FP32) {
        launchMixedFp32IndexerBwdSparseCastFp16ToFp32(source, destination, elements, stream);
    } else if (source_type == FTRAIN_NUMERIC_TYPE_FP32 && destination_type == FTRAIN_NUMERIC_TYPE_BF16) {
        launchMixedFp32IndexerBwdSparseCastFp32ToBf16(source, destination, elements, stream);
    } else if (source_type == FTRAIN_NUMERIC_TYPE_FP32 && destination_type == FTRAIN_NUMERIC_TYPE_FP16) {
        launchMixedFp32IndexerBwdSparseCastFp32ToFp16(source, destination, elements, stream);
    } else {
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "unsupported mixed-storage conversion");
    }
}
}  // namespace ftrain

namespace ftrain {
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

bool mixedFp32IndexerBwdSparseLaunchFits(int heads, int width, int columns, int queries) {
    if (columns <= 0 || columns > 2048) return false;
    (void)heads;
    (void)queries;
    const std::size_t bytes = (16ULL * (width + 10) + 5 * 1024) * 4 + static_cast<std::size_t>(columns) * 8 + 256 * 4;
    return dsa_shared_memory_fits(bytes);
}

bool mixedFp32IndexerBwdSparseDenseMmacSupported() { return dense_mmac_supported(); }

namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
MixedFp32IndexerBwdSparseLaunch bindMixedFp32IndexerBwdSparse(int width) {
    switch (width) {
        case 16: return &launchMixedFp32IndexerBwdSparse<16>;
        case 32: return &launchMixedFp32IndexerBwdSparse<32>;
        case 48: return &launchMixedFp32IndexerBwdSparse<48>;
        case 64: return &launchMixedFp32IndexerBwdSparse<64>;
        case 80: return &launchMixedFp32IndexerBwdSparse<80>;
        case 96: return &launchMixedFp32IndexerBwdSparse<96>;
        case 112: return &launchMixedFp32IndexerBwdSparse<112>;
        case 128: return &launchMixedFp32IndexerBwdSparse<128>;
        default: throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "configured indexer width is not instantiated");
    }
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

const char* MixedFp32IndexerBwdSparse::getName() const noexcept { return "MixedFp32IndexerBwdSparse"; }

std::unique_ptr<PrimitiveBase> MixedFp32IndexerBwdSparse::clone() const {
    return std::make_unique<MixedFp32IndexerBwdSparse>(*this);
}

Result MixedFp32IndexerBwdSparse::isApplicable(const IndexerBwdSparseProblem& problem, const Constraints&) const {
    return validateOperands(problem);
}

Result MixedFp32IndexerBwdSparse::validateOperands(const IndexerBwdSparseProblem& problem, bool ordered_storage) const {
    if (problem.getBatch() == 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "this implementation requires nonempty launch dimensions");
    }

    if (!hasInt32Indexing(problem)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "kernel requires signed 32-bit indexing");
    }

    if (problem.getWeightsNumericType() == problem.getIndexQNumericType() &&
        problem.getIndexKNumericType() == problem.getIndexQNumericType()) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "this implementation requires mixed input storage types");
    }

    // Validate type, layout and alignment even when the output aliases its input.
    if (problem.getGradAttnScoreNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getGradAttnScoreIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "in-place score gradient requires continuous FP32 storage");
    }

    if (problem.getComputeType() != FTRAIN_NUMERIC_TYPE_FP32) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "compute type does not match this implementation");
    }
    if ((problem.getIndexQNumericType() != FTRAIN_NUMERIC_TYPE_FP32 &&
         problem.getIndexQNumericType() != FTRAIN_NUMERIC_TYPE_FP16 &&
         problem.getIndexQNumericType() != FTRAIN_NUMERIC_TYPE_BF16) ||
        (problem.getWeightsNumericType() != FTRAIN_NUMERIC_TYPE_FP32 &&
         problem.getWeightsNumericType() != FTRAIN_NUMERIC_TYPE_FP16 &&
         problem.getWeightsNumericType() != FTRAIN_NUMERIC_TYPE_BF16) ||
        (problem.getIndexKNumericType() != FTRAIN_NUMERIC_TYPE_FP32 &&
         problem.getIndexKNumericType() != FTRAIN_NUMERIC_TYPE_FP16 &&
         problem.getIndexKNumericType() != FTRAIN_NUMERIC_TYPE_BF16) ||
        problem.getAttnScoreNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getIndexScoreNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getTopkIndicesNumericType() != FTRAIN_NUMERIC_TYPE_INT32 ||
        problem.getDqNumericType() != problem.getIndexQNumericType() ||
        problem.getDwNumericType() != problem.getWeightsNumericType() ||
        problem.getDkNumericType() != problem.getIndexKNumericType() ||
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
    if (reinterpret_cast<std::uintptr_t>(problem.getIndexQAddress()) %
                (problem.getIndexQNumericType() == FTRAIN_NUMERIC_TYPE_FP32 ? alignof(float)
                                                                            : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightsAddress()) %
                (problem.getWeightsNumericType() == FTRAIN_NUMERIC_TYPE_FP32 ? alignof(float)
                                                                             : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexKAddress()) %
                (problem.getIndexKNumericType() == FTRAIN_NUMERIC_TYPE_FP32 ? alignof(float)
                                                                            : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnScoreAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradAttnScoreAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexScoreAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkIndicesAddress()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDqAddress()) %
                (problem.getDqNumericType() == FTRAIN_NUMERIC_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDwAddress()) %
                (problem.getDwNumericType() == FTRAIN_NUMERIC_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDkAddress()) %
                (problem.getDkNumericType() == FTRAIN_NUMERIC_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t)) !=
            0 ||
        reinterpret_cast<std::uintptr_t>(problem.getSmScaleAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getLossCoeffAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradLossAddress()) % alignof(float) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand address is not aligned for its element type");
    }
    if (problem.getIndexQAddress() == nullptr || problem.getWeightsAddress() == nullptr ||
        problem.getIndexKAddress() == nullptr || problem.getAttnScoreAddress() == nullptr ||
        problem.getIndexScoreAddress() == nullptr || problem.getTopkIndicesAddress() == nullptr ||
        problem.getDqAddress() == nullptr || problem.getDwAddress() == nullptr || problem.getDkAddress() == nullptr ||
        problem.getSmScaleAddress() == nullptr || problem.getLossCoeffAddress() == nullptr ||
        problem.getGradLossAddress() == nullptr || problem.getGradAttnScoreAddress() == nullptr ||
        problem.getTopkIndicesGlobalAddress() == nullptr) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "a required operand address is null");
    }
    if (!ordered_storage && !problem.isGradLossHostMemory()) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "this implementation requires grad_loss in host memory");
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
    if (!mixedFp32IndexerBwdSparseDenseMmacSupported()) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "the device does not expose the MMAC path this kernel needs");
    }
    const int columns = static_cast<int>(problem.getSelectionWidth());
    const int validated_columns = ordered_storage ? std::min(columns, 2048) : columns;
    if (!mixedFp32IndexerBwdSparseLaunchFits(
            static_cast<int>(problem.getHeads()), static_cast<int>(problem.getHeadDim()),
            validated_columns, static_cast<int>(problem.getQueryLength()))) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "shape exceeds the instantiated kernel or shared-memory coverage");
    }
    return Result{};
}

std::uint64_t MixedFp32IndexerBwdSparse::getRequiredWorkspaceBytes() const noexcept { return workspace_bytes_; }

void MixedFp32IndexerBwdSparse::configure(const IndexerBwdSparseProblem& problem) {
    index_q_      = problem.getIndexQAddress();
    weights_      = problem.getWeightsAddress();
    index_k_      = problem.getIndexKAddress();
    index_score_  = problem.getIndexScoreAddress();
    topk_indices_ = static_cast<const int*>(problem.getTopkIndicesAddress());
    // The kernel reads the target and writes its gradient through one buffer,
    // which the Problem guarantees to be the same address.
    score_gradient_      = static_cast<float*>(problem.getGradAttnScoreAddress());
    dq_                  = problem.getDqAddress();
    dw_                  = problem.getDwAddress();
    dk_                  = problem.getDkAddress();
    batch_               = static_cast<int>(problem.getBatch());
    query_length_        = static_cast<int>(problem.getQueryLength());
    key_length_          = static_cast<int>(problem.getKeyLength());
    heads_               = static_cast<int>(problem.getHeads());
    head_dim_            = static_cast<int>(problem.getHeadDim());
    launch_              = bindMixedFp32IndexerBwdSparse(head_dim_);
    selection_width_     = static_cast<int>(problem.getSelectionWidth());
    sm_scale_            = *static_cast<const float*>(problem.getSmScaleAddress());
    loss_coeff_          = *static_cast<const float*>(problem.getLossCoeffAddress());
    grad_loss_           = *static_cast<const float*>(problem.getGradLossAddress());
    topk_indices_global_ = *static_cast<const std::uint8_t*>(problem.getTopkIndicesGlobalAddress());

    workspace_bytes_    = 0;
    dk_float_offset_    = workspace_bytes_;
    workspace_bytes_   += static_cast<std::uint64_t>(problem.getBatch()) * static_cast<std::uint64_t>(key_length_) *
                          static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    done_count_offset_  = workspace_bytes_;
    workspace_bytes_   += kCounterCount * sizeof(int);

    // Conversion buffers follow this implementation's FP32 kernel scratch.
    index_q_type_     = problem.getIndexQNumericType();
    index_q_elements_ = 1;
    for (const auto dim : problem.getIndexQDims()) { index_q_elements_ *= static_cast<std::uint64_t>(dim); }
    if (index_q_type_ != FTRAIN_NUMERIC_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    index_q_conversion_offset_ = workspace_bytes_;
    if (index_q_type_ != FTRAIN_NUMERIC_TYPE_FP32) { workspace_bytes_ += index_q_elements_ * sizeof(float); }
    weights_type_     = problem.getWeightsNumericType();
    weights_elements_ = 1;
    for (const auto dim : problem.getWeightsDims()) { weights_elements_ *= static_cast<std::uint64_t>(dim); }
    if (weights_type_ != FTRAIN_NUMERIC_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    weights_conversion_offset_ = workspace_bytes_;
    if (weights_type_ != FTRAIN_NUMERIC_TYPE_FP32) { workspace_bytes_ += weights_elements_ * sizeof(float); }
    index_k_type_     = problem.getIndexKNumericType();
    index_k_elements_ = 1;
    for (const auto dim : problem.getIndexKDims()) { index_k_elements_ *= static_cast<std::uint64_t>(dim); }
    if (index_k_type_ != FTRAIN_NUMERIC_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    index_k_conversion_offset_ = workspace_bytes_;
    if (index_k_type_ != FTRAIN_NUMERIC_TYPE_FP32) { workspace_bytes_ += index_k_elements_ * sizeof(float); }
    dq_type_     = problem.getDqNumericType();
    dq_elements_ = 1;
    for (const auto dim : problem.getDqDims()) { dq_elements_ *= static_cast<std::uint64_t>(dim); }
    if (dq_type_ != FTRAIN_NUMERIC_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    dq_conversion_offset_ = workspace_bytes_;
    if (dq_type_ != FTRAIN_NUMERIC_TYPE_FP32) { workspace_bytes_ += dq_elements_ * sizeof(float); }
    dw_type_     = problem.getDwNumericType();
    dw_elements_ = 1;
    for (const auto dim : problem.getDwDims()) { dw_elements_ *= static_cast<std::uint64_t>(dim); }
    if (dw_type_ != FTRAIN_NUMERIC_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    dw_conversion_offset_ = workspace_bytes_;
    if (dw_type_ != FTRAIN_NUMERIC_TYPE_FP32) { workspace_bytes_ += dw_elements_ * sizeof(float); }
    dk_type_     = problem.getDkNumericType();
    dk_elements_ = 1;
    for (const auto dim : problem.getDkDims()) { dk_elements_ *= static_cast<std::uint64_t>(dim); }
    if (dk_type_ != FTRAIN_NUMERIC_TYPE_FP32) { workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15}; }
    dk_conversion_offset_ = workspace_bytes_;
    if (dk_type_ != FTRAIN_NUMERIC_TYPE_FP32) { workspace_bytes_ += dk_elements_ * sizeof(float); }
}

void MixedFp32IndexerBwdSparse::executeImpl(const Resources& resources) {
    const void* index_q_compute = index_q_;
    if (index_q_type_ != FTRAIN_NUMERIC_TYPE_FP32) {
        void* converted = static_cast<unsigned char*>(resources.getWorkspace()) + index_q_conversion_offset_;
        castMixedFp32IndexerBwdSparse(index_q_, converted, index_q_type_, FTRAIN_NUMERIC_TYPE_FP32, index_q_elements_,
                                      resources.getStream());
        index_q_compute = converted;
    }
    const void* weights_compute = weights_;
    if (weights_type_ != FTRAIN_NUMERIC_TYPE_FP32) {
        void* converted = static_cast<unsigned char*>(resources.getWorkspace()) + weights_conversion_offset_;
        castMixedFp32IndexerBwdSparse(weights_, converted, weights_type_, FTRAIN_NUMERIC_TYPE_FP32, weights_elements_,
                                      resources.getStream());
        weights_compute = converted;
    }
    const void* index_k_compute = index_k_;
    if (index_k_type_ != FTRAIN_NUMERIC_TYPE_FP32) {
        void* converted = static_cast<unsigned char*>(resources.getWorkspace()) + index_k_conversion_offset_;
        castMixedFp32IndexerBwdSparse(index_k_, converted, index_k_type_, FTRAIN_NUMERIC_TYPE_FP32, index_k_elements_,
                                      resources.getStream());
        index_k_compute = converted;
    }
    void* dq_compute = dq_;
    if (dq_type_ != FTRAIN_NUMERIC_TYPE_FP32) {
        void* converted = static_cast<unsigned char*>(resources.getWorkspace()) + dq_conversion_offset_;
        dq_compute      = converted;
    }
    void* dw_compute = dw_;
    if (dw_type_ != FTRAIN_NUMERIC_TYPE_FP32) {
        void* converted = static_cast<unsigned char*>(resources.getWorkspace()) + dw_conversion_offset_;
        dw_compute      = converted;
    }
    void* dk_compute = dk_;
    if (dk_type_ != FTRAIN_NUMERIC_TYPE_FP32) {
        void* converted = static_cast<unsigned char*>(resources.getWorkspace()) + dk_conversion_offset_;
        dk_compute      = converted;
    }

    float* const dk_float =
        reinterpret_cast<float*>(static_cast<unsigned char*>(resources.getWorkspace()) + dk_float_offset_);
    int* const done_count =
        reinterpret_cast<int*>(static_cast<unsigned char*>(resources.getWorkspace()) + done_count_offset_);
    const std::uint64_t dk_float_bytes = static_cast<std::uint64_t>(batch_) * static_cast<std::uint64_t>(key_length_) *
                                         static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    mixedFp32IndexerBwdSparseZeroWorkspace(resources.getStream(), dk_float, dk_float_bytes);
    mixedFp32IndexerBwdSparseZeroWorkspace(resources.getStream(), done_count, kCounterCount * sizeof(int));

    const bool launched =
        launch_(resources.getStream(), index_q_compute, weights_compute, index_k_compute, score_gradient_,
                static_cast<const float*>(index_score_), topk_indices_, dq_compute, dw_compute, dk_compute, dk_float,
                done_count, batch_, query_length_, key_length_, heads_, head_dim_, selection_width_, sm_scale_,
                loss_coeff_, grad_loss_, topk_indices_global_);
    if (!launched) {
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR,
                        "IndexerBwdSparse kernel rejected a shape its applicability check accepted");
    }

    if (dq_type_ != FTRAIN_NUMERIC_TYPE_FP32) {
        castMixedFp32IndexerBwdSparse(dq_compute, dq_, FTRAIN_NUMERIC_TYPE_FP32, dq_type_, dq_elements_,
                                      resources.getStream());
    }
    if (dw_type_ != FTRAIN_NUMERIC_TYPE_FP32) {
        castMixedFp32IndexerBwdSparse(dw_compute, dw_, FTRAIN_NUMERIC_TYPE_FP32, dw_type_, dw_elements_,
                                      resources.getStream());
    }
    if (dk_type_ != FTRAIN_NUMERIC_TYPE_FP32) {
        castMixedFp32IndexerBwdSparse(dk_compute, dk_, FTRAIN_NUMERIC_TYPE_FP32, dk_type_, dk_elements_,
                                      resources.getStream());
    }
}

}  // namespace ftrain
