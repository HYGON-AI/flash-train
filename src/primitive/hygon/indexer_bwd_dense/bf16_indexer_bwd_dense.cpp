// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/constraints.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>

#include <hip/hip_runtime_api.h>

#include "flash_train/error.hpp"
#include "flash_train/primitive/hygon/indexer_bwd_dense/bf16_indexer_bwd_dense.hpp"
#include "flash_train/primitive/hygon/indexer_bwd_dense/mixed_fp32_indexer_bwd_dense.hpp"

// Device capability and shape applicability belong to host-side configuration.
namespace ftrain {
namespace indexer_bwd_dense {
namespace {

std::string_view architectureName(std::string_view name) noexcept {
    return name.substr(0, name.find(':'));
}

}  // namespace

bool supportsArchitecture(const char* name) noexcept {
    const std::string_view arch = architectureName(name);
    return arch == "gfx92a" || arch == "gfx936" || arch == "gfx938" || arch == "gfx946" || arch == "gfx948";
}

}  // namespace indexer_bwd_dense
namespace {
static inline int dsa_shared_memory_limit() {
    int device = 0, limit = 0;
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(&limit, hipDeviceAttributeMaxSharedMemoryPerBlock, device) != hipSuccess)
        return 0;
    return limit;
}

static inline bool dense_mmac_supported() {
    int dev = 0;
    hipDeviceProp_t_v2 prop{};
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties_v2(&prop, dev) != hipSuccess) return false;
    return indexer_bwd_dense::supportsArchitecture(prop.gcnArchName);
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
            default:
                throw Exception(FTRAIN_STATUS_INTERNAL_ERROR, "configured dense indexer width is not instantiated");
        }
    }
}

template<class Implementation>
Bf16IndexerBwdDenseLaunch bindBf16IndexerBwdDense(int width) {
    return bindWidth<Implementation, Implementation::kPair, Implementation::kProof>(width);
}

bool isDsaSupportedDevice(FTrainDeviceId device) {
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, static_cast<int>(device)) != hipSuccess) { return false; }
    return indexer_bwd_dense::supportsArchitecture(props.gcnArchName);
}

bool hasInt32Indexing(const IndexerBwdDenseProblem& problem) noexcept {
    if (problem.getRatio() > std::numeric_limits<std::int32_t>::max()) { return false; }
    for (const auto* dims : {&problem.getIndexQDims(), &problem.getWeightsDims(), &problem.getIndexKDims(),
                             &problem.getAttnScoreDims(), &problem.getAttnL1normDims(), &problem.getIndexScoreDims(),
                             &problem.getIndexLseDims(), &problem.getGradIndexScoreDims(), &problem.getDqDims(),
                             &problem.getDwDims(), &problem.getDkDims(), &problem.getSmScaleDims(),
                             &problem.getLossCoeffDims(), &problem.getGradLossDims(), &problem.getRatioDims()}) {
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

constexpr std::uint64_t kCounterCount = 1;

}  // namespace

template<class Implementation>
const char* Bf16IndexerBwdDenseBase<Implementation>::getName() const noexcept {
    return Implementation::kName;
}

template<class Implementation>
std::unique_ptr<PrimitiveBase> Bf16IndexerBwdDenseBase<Implementation>::clone() const {
    return std::make_unique<Implementation>(static_cast<const Implementation&>(*this));
}

template<class Implementation>
Result Bf16IndexerBwdDenseBase<Implementation>::isApplicable(const IndexerBwdDenseProblem& problem,
                                                             const Constraints& constraints) const {
    if constexpr (Implementation::kTwoWave) {
        const bool paired = problem.getRatio() > 1 && problem.getRatio() % 2 == 0;
        if (Implementation::kPair != paired) {
            return Result(FTRAIN_STATUS_UNSUPPORTED, "two-wave schedule does not match the paired-row coverage");
        }
        if constexpr (Implementation::kProof) {
            if (!(problem.getRatio() == 1 && problem.getKeyLength() >= 2048 && problem.hasUnitSmScale() &&
                  problem.getBatch() * problem.getKeyLength() * 128ULL * 2 >=
                      (problem.getBatch() * problem.getQueryLength() + 16) * sizeof(int))) {
                return Result(FTRAIN_STATUS_UNSUPPORTED, "proof schedule requires unit scale and enough flag storage");
            }
        }
    }
    if constexpr (Implementation::kOrdered) {
        float scale = 0.f;
        if (problem.getSmScaleNumericType() == FTRAIN_NUMERIC_TYPE_FP32 && problem.getSmScaleAddress()) {
            std::memcpy(&scale, problem.getSmScaleAddress(), sizeof(scale));
        }
        const auto rows = problem.getBatch() * problem.getQueryLength();
        const auto keys = problem.getBatch() * problem.getKeyLength();
        const auto width = problem.getKeyLength();
        // The fused row-partial schedule keeps its temporary dK below 256 MiB.
        const bool fused_rows = problem.getBatch() == 1 && problem.getHeads() > 0 && problem.getHeads() <= 32 &&
                                rows <= 1024 && width <= 1024 && rows * width <= (1u << 19);
        if (!problem.usesOrderedBackward() || !isDsaSupportedDevice(constraints.getDeviceId()) ||
            (problem.getHeads() != 64 && !fused_rows) || problem.getHeadDim() != 128 || !std::isfinite(scale) ||
            rows <= 0 || rows > 16384 || keys <= 0 || keys > 16384 || width <= 0 || width > 4096 ||
            rows * width > 16 * 1024 * 1024 ||
            (reinterpret_cast<std::uintptr_t>(problem.getDqAddress()) & 15) != 0) {
            return Result(FTRAIN_STATUS_UNSUPPORTED, "ordered dense BF16 requires supported heads, D128, workspace and alignment");
        }
    }
    // These kernels stage/cast vectors; element alignment alone is insufficient.
    if (((reinterpret_cast<std::uintptr_t>(problem.getIndexQAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getIndexKAddress()) |
          reinterpret_cast<std::uintptr_t>(problem.getDkAddress())) &
         7) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "MMAC vector operands require 8-byte alignment");
    }

    if ((Implementation::kTwoWave) && !isDsaSupportedDevice(constraints.getDeviceId())) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "algorithm requires a supported DSA architecture");
    }

    if ((Implementation::kTwoWave) && ((reinterpret_cast<std::uintptr_t>(problem.getIndexQAddress()) |
                                        reinterpret_cast<std::uintptr_t>(problem.getWeightsAddress()) |
                                        reinterpret_cast<std::uintptr_t>(problem.getIndexKAddress()) |
                                        reinterpret_cast<std::uintptr_t>(problem.getDqAddress()) |
                                        reinterpret_cast<std::uintptr_t>(problem.getDwAddress()) |
                                        reinterpret_cast<std::uintptr_t>(problem.getDkAddress())) &
                                       15) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "algorithm requires 16-byte aligned vector operands");
    }
    if (!(Implementation::kFused ||
          (problem.getHeads() == 64 && problem.getHeadDim() == 128 && problem.getRatio() > 0))) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "algorithm does not support this problem");
    }

    if (problem.getBatch() == 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "this implementation requires nonempty launch dimensions");
    }

    if (!hasInt32Indexing(problem)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "kernel requires signed 32-bit indexing");
    }

    // Validate type, layout and alignment even when the output aliases its input.
    if (problem.getGradIndexScoreNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getGradIndexScoreIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "in-place score gradient requires continuous FP32 storage");
    }

    if (problem.getComputeType() != FTRAIN_NUMERIC_TYPE_BF16) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "compute type does not match this implementation");
    }
    if (problem.getIndexQNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getWeightsNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getIndexKNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getAttnScoreNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getAttnL1NormNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getIndexScoreNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getIndexLseNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getDqNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getDwNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getDkNumericType() != FTRAIN_NUMERIC_TYPE_BF16 ||
        problem.getSmScaleNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getLossCoeffNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getGradLossNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getRatioNumericType() != FTRAIN_NUMERIC_TYPE_INT64) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand has an unsupported numeric type");
    }
    if (problem.getIndexQIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getWeightsIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getIndexKIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getAttnScoreIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getAttnL1NormIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getIndexScoreIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getIndexLseIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getDqIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getDwIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getDkIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getSmScaleIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getLossCoeffIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getGradLossIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getRatioIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand is not continuously indexed");
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getIndexQAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getWeightsAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexKAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnScoreAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getAttnL1NormAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexScoreAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradIndexScoreAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getIndexLseAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDqAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDwAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getDkAddress()) % alignof(std::uint16_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getSmScaleAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getLossCoeffAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getGradLossAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getRatioAddress()) % alignof(std::int64_t) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand address is not aligned for its element type");
    }
    if (problem.getIndexQAddress() == nullptr || problem.getWeightsAddress() == nullptr ||
        problem.getIndexKAddress() == nullptr || problem.getAttnScoreAddress() == nullptr ||
        problem.getAttnL1NormAddress() == nullptr || problem.getIndexScoreAddress() == nullptr ||
        problem.getIndexLseAddress() == nullptr || problem.getDqAddress() == nullptr ||
        problem.getDwAddress() == nullptr || problem.getDkAddress() == nullptr ||
        problem.getSmScaleAddress() == nullptr || problem.getRatioAddress() == nullptr ||
        problem.getLossCoeffAddress() == nullptr || problem.getGradLossAddress() == nullptr ||
        problem.getGradIndexScoreAddress() == nullptr) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "a required operand address is null");
    }
    if (!problem.isInPlace()) { return Result(FTRAIN_STATUS_UNSUPPORTED, "grad_index_score must alias index_score"); }
    if (problem.getKeyLength() == 0 || problem.getQueryLength() == 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an empty query or key length has no kernel work");
    }
    if (problem.getHeadDim() == 0 || problem.getHeadDim() > 128 || problem.getHeadDim() % 16 != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "head dimension is outside the kernel's MMAC tile coverage");
    }
    if (problem.getHeads() == 0 || problem.getHeads() > 64) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "the head count is outside the kernel's tile coverage");
    }
    if (!bf16IndexerBwdDenseDenseMmacSupported()) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "the device does not expose the MMAC path this kernel needs");
    }
    if (!bf16IndexerBwdDenseLaunchFits(static_cast<int>(problem.getHeads()), static_cast<int>(problem.getHeadDim()),
                                       static_cast<int>(problem.getKeyLength()),
                                       static_cast<int>(problem.getQueryLength()))) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "shape exceeds the instantiated kernel or shared-memory coverage");
    }
    return Result{};
}

template<class Implementation>
std::uint64_t Bf16IndexerBwdDenseBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
void Bf16IndexerBwdDenseBase<Implementation>::configure(const IndexerBwdDenseProblem& problem) {
    index_q_     = problem.getIndexQAddress();
    weights_     = problem.getWeightsAddress();
    index_k_     = problem.getIndexKAddress();
    attn_score_  = static_cast<const float*>(problem.getAttnScoreAddress());
    attn_l1norm_ = static_cast<const float*>(problem.getAttnL1NormAddress());
    index_lse_   = static_cast<const float*>(problem.getIndexLseAddress());
    // The kernel reads the predictions and writes their gradient through one
    // buffer, which the Problem guarantees to be the same address.
    score_gradient_ = static_cast<float*>(problem.getGradIndexScoreAddress());
    dq_             = problem.getDqAddress();
    dw_             = problem.getDwAddress();
    dk_             = problem.getDkAddress();
    batch_          = static_cast<int>(problem.getBatch());
    query_length_   = static_cast<int>(problem.getQueryLength());
    key_length_     = static_cast<int>(problem.getKeyLength());
    heads_          = static_cast<int>(problem.getHeads());
    head_dim_       = static_cast<int>(problem.getHeadDim());
    ratio_          = static_cast<int>(problem.getRatio());
    sm_scale_       = *static_cast<const float*>(problem.getSmScaleAddress());
    loss_coeff_     = *static_cast<const float*>(problem.getLossCoeffAddress());
    const auto* signal = static_cast<const float*>(problem.getGradLossAddress());
    grad_loss_ = problem.isGradLossHostMemory() ? DenseIndexerGradLoss{nullptr, *signal}
                                               : DenseIndexerGradLoss{signal, 0.0f};
    launch_         = bindBf16IndexerBwdDense<Implementation>(head_dim_);

    if constexpr (Implementation::kOrdered) {
        const auto rows = std::uint64_t(batch_) * query_length_;
        const auto groups = (rows + kBf16IndexerBwdDenseOrderedQueryChunk - 1) / kBf16IndexerBwdDenseOrderedQueryChunk;
        dk_float_offset_ = 0;
        if (heads_ <= 32) {
            done_count_offset_ = rows * std::uint64_t(key_length_) * 128 * sizeof(float);
        } else {
            done_count_offset_ = rows * (std::uint64_t(key_length_) * 64 * sizeof(std::uint16_t) +
                                         8 * 4 * 64 * sizeof(std::uint64_t) + sizeof(int));
        }
        workspace_bytes_ = done_count_offset_ + groups * std::uint64_t(batch_) * key_length_ * 128 * sizeof(float);
        return;
    }
    workspace_bytes_    = 0;
    dk_float_offset_    = workspace_bytes_;
    workspace_bytes_   += static_cast<std::uint64_t>(batch_) * static_cast<std::uint64_t>(key_length_) *
                          static_cast<std::uint64_t>(head_dim_) * sizeof(float);
    done_count_offset_  = workspace_bytes_;
    workspace_bytes_   += kCounterCount * sizeof(int);
}

template<class Implementation>
void Bf16IndexerBwdDenseBase<Implementation>::executeImpl(const Resources& resources) {
    float* const dk_float =
        reinterpret_cast<float*>(static_cast<unsigned char*>(resources.getWorkspace()) + dk_float_offset_);
    int* const done_count =
        reinterpret_cast<int*>(static_cast<unsigned char*>(resources.getWorkspace()) + done_count_offset_);
    if constexpr (!Implementation::kOrdered) {
        const std::uint64_t dk_float_bytes = static_cast<std::uint64_t>(batch_) * static_cast<std::uint64_t>(key_length_) *
                                             static_cast<std::uint64_t>(head_dim_) * sizeof(float);
        bf16IndexerBwdDenseZeroWorkspace(resources.getStream(), dk_float, dk_float_bytes);
        bf16IndexerBwdDenseZeroWorkspace(resources.getStream(), done_count, kCounterCount * sizeof(int));
    }

    const bool launched =
        launch_(resources.getStream(), index_q_, weights_, index_k_, attn_score_, attn_l1norm_, score_gradient_,
                index_lse_, dq_, dw_, dk_, dk_float, done_count, batch_, query_length_, key_length_, heads_, head_dim_,
                ratio_, sm_scale_, loss_coeff_, grad_loss_);
    if (!launched) {
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR,
                        "IndexerBwdDense kernel rejected a shape its applicability check accepted");
    }
}

template class Bf16IndexerBwdDenseBase<Bf16IndexerBwdDense>;
template class Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseOrdered>;
template class Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWave>;
template class Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWavePair>;
template class Bf16IndexerBwdDenseBase<Bf16IndexerBwdDenseTwoWaveProof>;

}  // namespace ftrain

namespace ftrain {
namespace {

std::size_t typedSharedBytes(FTrainNumericType dtype, int dim, int columns) {
    const bool fp32 = dtype == FTRAIN_NUMERIC_TYPE_FP32;
    const int pad = fp32 ? 10 : 8;
    return std::size_t(16 * (dim + pad) + 5 * 1024) * (fp32 ? 4 : 2) +
           std::size_t(columns) * (sizeof(int) + sizeof(float)) + 256 * sizeof(float);
}

bool validPort(const std::vector<std::int64_t>& dims, const void* address, FTrainIndexType index_type,
               FTrainNumericType dtype, FTrainNumericType expected, std::uintptr_t alignment,
               bool optional = false) {
    if (dtype != expected || index_type != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        (!address && !optional) || reinterpret_cast<std::uintptr_t>(address) % alignment != 0) {
        return false;
    }
    constexpr auto max_index = std::uint64_t(std::numeric_limits<std::int32_t>::max());
    std::uint64_t elements = 1;
    for (auto dim : dims) {
        if (std::uint64_t(dim) > max_index || (dim != 0 && elements > max_index / std::uint64_t(dim))) {
            return false;
        }
        elements *= std::uint64_t(dim);
    }
    return true;
}

bool supportedType(FTrainNumericType dtype) {
    return dtype == FTRAIN_NUMERIC_TYPE_BF16 || dtype == FTRAIN_NUMERIC_TYPE_FP16 || dtype == FTRAIN_NUMERIC_TYPE_FP32;
}

std::uintptr_t nativeAlignment(FTrainNumericType dtype) {
    return dtype == FTRAIN_NUMERIC_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t);
}

template<class Problem>
bool mixedInputs(const Problem& p) {
    return p.getIndexQNumericType() != p.getWeightsNumericType() || p.getIndexQNumericType() != p.getIndexKNumericType();
}

template<class Problem>
bool validPorts(const Problem& p) {
    const auto dtype = p.getComputeType();
    const auto q_type = p.getIndexQNumericType();
    const auto w_type = p.getWeightsNumericType();
    const auto k_type = p.getIndexKNumericType();
    const bool mixed = mixedInputs(p);
    if ((mixed && (dtype != FTRAIN_NUMERIC_TYPE_FP32 || !supportedType(q_type) ||
                   !supportedType(w_type) || !supportedType(k_type))) ||
        (!mixed && (!supportedType(dtype) || dtype != q_type))) {
        return false;
    }
#define VALID_PORT(Name, Type, Alignment) \
    validPort(p.get##Name##Dims(), p.get##Name##Address(), p.get##Name##IndexType(), \
              p.get##Name##NumericType(), Type, Alignment)
    const bool numeric_storage =
        VALID_PORT(IndexQ, q_type, !mixed || q_type == dtype ? 16 : nativeAlignment(q_type)) &&
        VALID_PORT(IndexK, k_type, !mixed || k_type == dtype ? 16 : nativeAlignment(k_type)) &&
        VALID_PORT(Weights, w_type, nativeAlignment(w_type)) &&
        VALID_PORT(Dq, q_type, nativeAlignment(q_type)) &&
        VALID_PORT(Dw, w_type, nativeAlignment(w_type)) && VALID_PORT(Dk, k_type, nativeAlignment(k_type));
    const bool fp32_scores =
        VALID_PORT(AttnScore, FTRAIN_NUMERIC_TYPE_FP32, alignof(float)) &&
        validPort(p.getAttnL1normDims(), p.getAttnL1NormAddress(), p.getAttnL1NormIndexType(),
                  p.getAttnL1NormNumericType(), FTRAIN_NUMERIC_TYPE_FP32, alignof(float)) &&
        VALID_PORT(IndexScore, FTRAIN_NUMERIC_TYPE_FP32, alignof(float)) &&
        VALID_PORT(GradIndexScore, FTRAIN_NUMERIC_TYPE_FP32, alignof(float)) &&
        VALID_PORT(IndexLse, FTRAIN_NUMERIC_TYPE_FP32, alignof(float));
    const bool scalars =
        VALID_PORT(SmScale, FTRAIN_NUMERIC_TYPE_FP32, alignof(float)) &&
        VALID_PORT(LossCoeff, FTRAIN_NUMERIC_TYPE_FP32, alignof(float)) &&
        VALID_PORT(GradLoss, FTRAIN_NUMERIC_TYPE_FP32, alignof(float)) &&
        VALID_PORT(Ratio, FTRAIN_NUMERIC_TYPE_INT64, alignof(std::int64_t));
#undef VALID_PORT
    if constexpr (std::is_same_v<Problem, IndexerBwdDenseThdProblem>) {
        if (!validPort(p.getCuSeqlensQDims(), p.getCuSeqLensQAddress(), p.getCuSeqLensQIndexType(),
                       p.getCuSeqLensQNumericType(), FTRAIN_NUMERIC_TYPE_INT32, alignof(int)) ||
            !validPort(p.getCuSeqlensKDims(), p.getCuSeqLensKAddress(), p.getCuSeqLensKIndexType(),
                       p.getCuSeqLensKNumericType(), FTRAIN_NUMERIC_TYPE_INT32, alignof(int)) ||
            !validPort(p.getQCausalOffsetsDims(), p.getCausalOffsetsAddress(), p.getCausalOffsetsIndexType(),
                       p.getCausalOffsetsNumericType(), FTRAIN_NUMERIC_TYPE_INT32, alignof(int), true)) {
            return false;
        }
    }
    return numeric_storage && fp32_scores && scalars && p.isInPlace();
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
Result IndexerBwdDenseWideBase<Problem, Ordered>::isApplicable(const Problem& p, const Constraints&) const {
    if (p.usesOrderedBackward() != Ordered || p.getComputeType() != compute_ ||
        mixedInputs(p) != mixed_ || !validPorts(p)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "dense indexer wide requires supported continuous operands and its matching reduction mode");
    }
    if (!nonempty(p) || scoreWidth(p) == 0 || p.getHeads() == 0 || p.getHeads() > 64 ||
        p.getHeadDim() < 16 || p.getHeadDim() > 128 || p.getHeadDim() % 16 != 0 ||
        p.getRatio() <= 0 || p.getRatio() > std::numeric_limits<int>::max()) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "shape exceeds the dense indexer wide kernel coverage");
    }

    int device = 0;
    int lds_limit = 0;
    hipDeviceProp_t_v2 properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties_v2(&properties, device) != hipSuccess ||
        !indexer_bwd_dense::supportsArchitecture(properties.gcnArchName) ||
        hipDeviceGetAttribute(&lds_limit, hipDeviceAttributeMaxSharedMemoryPerBlock, device) != hipSuccess) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "device does not expose the dense indexer MMAC path");
    }

    const int dim = static_cast<int>(p.getHeadDim());
    const int width = static_cast<int>(scoreWidth(p));
    const auto tile_bytes = typedSharedBytes(p.getComputeType(), dim, 0);
    const bool fused_bf16 = !Ordered && p.getComputeType() == FTRAIN_NUMERIC_TYPE_BF16;
    // The ordinary BF16 branch tests its fused kernel's 32-key and padded-head arena.
    const auto full_bytes = fused_bf16
        ? std::size_t(32 * (dim + 8) * 2 + 256 * sizeof(float)) +
              std::size_t(width) * sizeof(float) + ((p.getHeads() + 15) & ~15ULL) * 34 * 2
        : typedSharedBytes(p.getComputeType(), dim, width);
    const auto full_limit = fused_bf16 ? properties.maxSharedMemoryPerMultiProcessor : lds_limit;
    if (tile_bytes > std::size_t(lds_limit)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "the dense indexer tile exceeds the device LDS limit");
    }
    if constexpr (!Ordered) {
        if ((fused_bf16 || p.isGradLossHostMemory()) && full_bytes <= std::size_t(full_limit)) {
            return Result(FTRAIN_STATUS_UNSUPPORTED, "wide score staging requires a score row exceeding the fused LDS arena");
        }
    }
    return Result{};
}

template<class Problem, bool Ordered>
std::uint64_t IndexerBwdDenseWideBase<Problem, Ordered>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Problem, bool Ordered>
void IndexerBwdDenseWideBase<Problem, Ordered>::configure(const Problem& p) {
    args_.q = p.getIndexQAddress();
    args_.weights = p.getWeightsAddress();
    args_.k = p.getIndexKAddress();
    args_.target = static_cast<const float*>(p.getAttnScoreAddress());
    args_.norm = static_cast<const float*>(p.getAttnL1NormAddress());
    args_.lse = static_cast<const float*>(p.getIndexLseAddress());
    args_.signal = static_cast<float*>(p.getGradIndexScoreAddress());
    args_.dq = p.getDqAddress();
    args_.dw = p.getDwAddress();
    args_.dk = p.getDkAddress();
    args_.width = static_cast<int>(scoreWidth(p));
    args_.heads = static_cast<int>(p.getHeads());
    args_.ratio = static_cast<int>(p.getRatio());
    args_.scale = *static_cast<const float*>(p.getSmScaleAddress());
    args_.loss = *static_cast<const float*>(p.getLossCoeffAddress());
    const auto* signal = static_cast<const float*>(p.getGradLossAddress());
    args_.grad = p.isGradLossHostMemory() ? DenseIndexerGradLoss{nullptr, *signal}
                                          : DenseIndexerGradLoss{signal, 0.0f};
    if constexpr (std::is_same_v<Problem, IndexerBwdDenseThdProblem>) {
        args_.rows = static_cast<int>(p.getTotalQ());
        args_.keys = static_cast<int>(p.getTotalK());
        args_.sq = 1;
        args_.sequences = static_cast<int>(p.getNumSequences());
        args_.cuq = static_cast<const int*>(p.getCuSeqLensQAddress());
        args_.cuk = static_cast<const int*>(p.getCuSeqLensKAddress());
        args_.offsets = static_cast<const int*>(p.getCausalOffsetsAddress());
    } else {
        args_.sq = static_cast<int>(p.getQueryLength());
        args_.rows = static_cast<int>(p.getBatch() * p.getQueryLength());
        args_.keys = static_cast<int>(p.getBatch() * p.getKeyLength());
    }

    const int dim = static_cast<int>(p.getHeadDim());
    launch_ = bindDenseIndexerWide(p.getComputeType(), dim, Ordered);
    shared_bytes_ = typedSharedBytes(p.getComputeType(), dim, 0);
    workspace_bytes_ = std::uint64_t(args_.keys) * dim * sizeof(float);
    batch_rows_ = args_.rows;
    if constexpr (Ordered) {
        constexpr std::uint64_t budget = std::uint64_t(256) << 20;
        const auto row_bytes = std::uint64_t(args_.width) * dim * sizeof(float);
        batch_rows_ = static_cast<int>(std::min<std::uint64_t>(args_.rows, std::max<std::uint64_t>(1, budget / row_bytes)));
        workspace_bytes_ += std::uint64_t(batch_rows_) * row_bytes;
        if (args_.cuq) workspace_bytes_ += sizeof(float);
    }
    if (mixed_) {
        casts_ = {{{p.getIndexQNumericType(), std::uint64_t(args_.rows) * args_.heads * dim},
                   {p.getWeightsNumericType(), std::uint64_t(args_.rows) * args_.heads},
                   {p.getIndexKNumericType(), std::uint64_t(args_.keys) * dim}}};
        for (auto& cast : casts_) {
            if (cast.type == FTRAIN_NUMERIC_TYPE_FP32) continue;
            const auto bytes = cast.elements * sizeof(float);
            workspace_bytes_ = (workspace_bytes_ + 15) & ~std::uint64_t{15};
            cast.in_offset = workspace_bytes_;
            workspace_bytes_ += bytes;
            cast.out_offset = workspace_bytes_;
            workspace_bytes_ += bytes;
        }
    }
}

template<class Problem, bool Ordered>
void IndexerBwdDenseWideBase<Problem, Ordered>::executeImpl(const Resources& resources) {
    const auto stream = resources.getStream();
    auto* workspace = static_cast<unsigned char*>(resources.getWorkspace());
    if (!mixed_) {
        launch_(stream, args_, workspace, batch_rows_, shared_bytes_);
        return;
    }

    auto args = args_;
    const std::array<const void**, 3> inputs = {&args.q, &args.weights, &args.k};
    const std::array<void**, 3> outputs = {&args.dq, &args.dw, &args.dk};
    const std::array<void*, 3> original = {args.dq, args.dw, args.dk};
    for (std::size_t i = 0; i < casts_.size(); ++i) {
        const auto& cast = casts_[i];
        if (cast.type == FTRAIN_NUMERIC_TYPE_FP32) continue;
        const auto convert = cast.type == FTRAIN_NUMERIC_TYPE_BF16 ? launchMixedFp32IndexerBwdDenseCastBf16ToFp32
                                                                    : launchMixedFp32IndexerBwdDenseCastFp16ToFp32;
        convert(*inputs[i], workspace + cast.in_offset, cast.elements, stream);
        *inputs[i] = workspace + cast.in_offset;
        *outputs[i] = workspace + cast.out_offset;
    }
    launch_(stream, args, workspace, batch_rows_, shared_bytes_);
    for (std::size_t i = 0; i < casts_.size(); ++i) {
        const auto& cast = casts_[i];
        if (cast.type == FTRAIN_NUMERIC_TYPE_FP32) continue;
        const auto convert = cast.type == FTRAIN_NUMERIC_TYPE_BF16 ? launchMixedFp32IndexerBwdDenseCastFp32ToBf16
                                                                    : launchMixedFp32IndexerBwdDenseCastFp32ToFp16;
        convert(*outputs[i], original[i], cast.elements, stream);
    }
}

template class IndexerBwdDenseWideBase<IndexerBwdDenseProblem, false>;
template class IndexerBwdDenseWideBase<IndexerBwdDenseProblem, true>;
template class IndexerBwdDenseWideBase<IndexerBwdDenseThdProblem, false>;
template class IndexerBwdDenseWideBase<IndexerBwdDenseThdProblem, true>;

}  // namespace ftrain
