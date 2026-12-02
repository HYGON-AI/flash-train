// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include <initializer_list>
#include <limits>
#include <memory>

#include <hip/hip_runtime_api.h>

#include "flash_train/error.hpp"
#include "flash_train/primitive/hygon/indexer_topk_thd/fp32_indexer_topk_thd.hpp"

namespace ftrain {
namespace indexer_topk_thd {
namespace {

std::string_view architectureName(std::string_view name) noexcept {
    return name.substr(0, name.find(':'));
}

}  // namespace

static bool supportsArchitecture(const char* name) noexcept {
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

}  // namespace indexer_topk_thd
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation>
Fp32IndexerTopKThdLaunch bindFp32IndexerTopKThd(bool order) {
    constexpr int size     = Implementation::kSortSize;
    constexpr int capacity = Implementation::kCapacity;
    return order ? &launchFp32IndexerTopKThd<Implementation, size, capacity, true>
                 : &launchFp32IndexerTopKThd<Implementation, size, capacity, false>;
}

bool hasInt32Indexing(const IndexerTopKThdProblem& problem) noexcept {
    if (problem.getRatio() > std::numeric_limits<std::int32_t>::max()) { return false; }
    if (problem.getTopK() > std::numeric_limits<std::int32_t>::max()) { return false; }
    for (const auto* dims :
         {&problem.getInputValuesDims(), &problem.getCuSeqlensQDims(), &problem.getCuSeqlensKvDims(),
          &problem.getQCausalOffsetsDims(), &problem.getOutIndicesDims(), &problem.getOutValuesDims(),
          &problem.getRatioDims(), &problem.getTopKDims(), &problem.getOrderValuesDims()}) {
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

constexpr std::uint64_t kMaxColumns = 16384;
constexpr std::uint64_t kMaxTopK    = 4096;

}  // namespace

template<class Implementation>
const char* Fp32IndexerTopKThdBase<Implementation>::getName() const noexcept {
    return Implementation::kName;
}

template<class Implementation>
std::unique_ptr<PrimitiveBase> Fp32IndexerTopKThdBase<Implementation>::clone() const {
    return std::make_unique<Implementation>(static_cast<const Implementation&>(*this));
}

template<class Implementation>
Result Fp32IndexerTopKThdBase<Implementation>::isApplicable(const IndexerTopKThdProblem& problem,
                                                            const Constraints& constraints) const {
    if constexpr (Implementation::kOrderedRows) {
        if (!problem.supportsOrderedRows() || !indexer_topk_thd::supportsDevice(constraints.getDeviceId())) {
            return Result(FTRAIN_STATUS_UNSUPPORTED,
                          "ordered packed Top-K requires the supported wave64 path and stable selection");
        }
    } else if constexpr (Implementation::kStable) {
        if (!problem.usesStableOrderedSelection() || !indexer_topk_thd::supportsDevice(constraints.getDeviceId())) {
            return Result(FTRAIN_STATUS_UNSUPPORTED,
                          "stable packed Top-K requires ordered values, 1024 < columns <= 16384, K <= 2048 and a supported wave64 device");
        }
    } else if constexpr (Implementation::kStreaming) {
        if (problem.getNumColumns() <= kMaxColumns || !indexer_topk_thd::supportsDevice(constraints.getDeviceId())) {
            return Result(FTRAIN_STATUS_UNSUPPORTED, "streaming packed Top-K requires columns > 16384 and a supported wave64 device");
        }
    } else if (!((Implementation::kWideRadix && problem.getNumColumns() <= 256 * Implementation::kCapacity) ||
          (Implementation::kBitonic && problem.getNumColumns() <= Implementation::kSortSize))) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "algorithm does not support this problem");
    }

    if (problem.getNumRows() == 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "this implementation requires nonempty launch dimensions");
    }

    if (!hasInt32Indexing(problem)) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "kernel requires signed 32-bit indexing");
    }

    if (problem.getInputValuesNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getCuSeqLensQNumericType() != FTRAIN_NUMERIC_TYPE_INT32 ||
        problem.getCuSeqLensKvNumericType() != FTRAIN_NUMERIC_TYPE_INT32 ||
        problem.getCausalOffsetsNumericType() != FTRAIN_NUMERIC_TYPE_INT32 ||
        problem.getOutIndicesNumericType() != FTRAIN_NUMERIC_TYPE_INT32 ||
        problem.getOutValuesNumericType() != FTRAIN_NUMERIC_TYPE_FP32 ||
        problem.getRatioNumericType() != FTRAIN_NUMERIC_TYPE_INT64 ||
        problem.getTopKNumericType() != FTRAIN_NUMERIC_TYPE_INT64 ||
        problem.getOrderValuesNumericType() != FTRAIN_NUMERIC_TYPE_UINT8) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand has an unsupported numeric type");
    }
    if (problem.getInputValuesIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getCuSeqLensQIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getCuSeqLensKvIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getCausalOffsetsIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getOutIndicesIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getOutValuesIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getRatioIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getTopKIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS ||
        problem.getOrderValuesIndexType() != FTRAIN_INDEX_TYPE_CONTINUOUS) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand is not continuously indexed");
    }
    if (reinterpret_cast<std::uintptr_t>(problem.getInputValuesAddress()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getCuSeqLensQAddress()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getCuSeqLensKvAddress()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getOutIndicesAddress()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getRatioAddress()) % alignof(std::int64_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopKAddress()) % alignof(std::int64_t) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an operand address is not aligned for its element type");
    }
    // nullptr omits output values when order_values is false; otherwise it is rejected below.
    if (problem.getOutValuesAddress() != nullptr &&
        reinterpret_cast<std::uintptr_t>(problem.getOutValuesAddress()) % alignof(float) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an optional operand address is not aligned for its element type");
    }
    // nullptr selects zero causal offsets; only supplied offsets need address validation.
    if (problem.getCausalOffsetsAddress() != nullptr &&
        reinterpret_cast<std::uintptr_t>(problem.getCausalOffsetsAddress()) % alignof(std::int32_t) != 0) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "an optional operand address is not aligned for its element type");
    }
    if (problem.getInputValuesAddress() == nullptr || problem.getCuSeqLensQAddress() == nullptr ||
        problem.getCuSeqLensKvAddress() == nullptr || problem.getOutIndicesAddress() == nullptr ||
        problem.getRatioAddress() == nullptr || problem.getTopKAddress() == nullptr) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "a required operand address is null");
    }
    if (problem.getOrderValues() && problem.getOutValuesAddress() == nullptr) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "order_values asks for out_values but its address is null");
    }
    if (!Implementation::kStreaming && problem.getNumColumns() > kMaxColumns) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "the score matrix has more columns than the kernel covers");
    }
    if (static_cast<std::uint64_t>(problem.getTopK()) > kMaxTopK) {
        return Result(FTRAIN_STATUS_UNSUPPORTED, "top_k exceeds the kernel's selection bound");
    }
    return Result{};
}

template<class Implementation>
std::uint64_t Fp32IndexerTopKThdBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return workspace_bytes_;
}

template<class Implementation>
void Fp32IndexerTopKThdBase<Implementation>::configure(const IndexerTopKThdProblem& problem) {
    input_values_   = static_cast<const float*>(problem.getInputValuesAddress());
    cu_seqlens_q_   = static_cast<const int*>(problem.getCuSeqLensQAddress());
    cu_seqlens_kv_  = static_cast<const int*>(problem.getCuSeqLensKvAddress());
    causal_offsets_ = problem.getCausalOffsetsAddress() == nullptr
                          ? nullptr
                          : static_cast<const int*>(problem.getCausalOffsetsAddress());
    out_indices_    = static_cast<int*>(problem.getOutIndicesAddress());
    out_values_     = static_cast<float*>(problem.getOutValuesAddress());
    num_rows_       = static_cast<int>(problem.getNumRows());
    num_columns_    = static_cast<int>(problem.getNumColumns());
    top_k_          = static_cast<int>(problem.getTopK());
    num_sequences_  = static_cast<int>(problem.getNumSequences());
    ratio_          = static_cast<int>(problem.getRatio());
    order_values_   = problem.getOrderValues();
    if constexpr (Implementation::kStreaming) {
        workspace_bytes_ = 0;
        if (num_rows_ <= 128 && num_columns_ >= 65536 && top_k_ == 512) {
            const int stripes = num_columns_ < 131072 ? 2 : 4;
            workspace_bytes_ = static_cast<std::uint64_t>(num_rows_) * stripes * top_k_ * sizeof(int);
        }
    } else if constexpr (!Implementation::kOrderedRows) {
        launch_ = bindFp32IndexerTopKThd<Implementation>(order_values_);
    }
}

template<class Implementation>
void Fp32IndexerTopKThdBase<Implementation>::executeImpl(const Resources& resources) {
    if constexpr (Implementation::kOrderedRows) {
        launchOrderedIndexerTopKThd(resources.getStream(), input_values_, cu_seqlens_q_, cu_seqlens_kv_,
                                    causal_offsets_, out_indices_, order_values_ ? out_values_ : nullptr,
                                    num_rows_, num_columns_, top_k_,
                                    num_sequences_, ratio_);
        return;
    } else if constexpr (Implementation::kStreaming) {
        auto* workspace = static_cast<int*>(resources.getWorkspace());
        int* candidates = workspace_bytes_ && reinterpret_cast<std::uintptr_t>(workspace) % alignof(int) == 0
            ? workspace : nullptr;
        launchStreamingIndexerTopKThd(resources.getStream(), input_values_, cu_seqlens_q_, cu_seqlens_kv_,
                                      causal_offsets_, out_indices_, order_values_ ? out_values_ : nullptr,
                                      num_rows_, num_columns_, top_k_, num_sequences_, ratio_, candidates);
        return;
    }
    const bool launched = launch_(resources.getStream(), input_values_, cu_seqlens_q_, cu_seqlens_kv_, causal_offsets_,
                                  out_indices_, order_values_ ? out_values_ : nullptr, num_rows_, num_columns_, top_k_,
                                  num_sequences_, ratio_, order_values_);
    if (!launched) {
        throw Exception(FTRAIN_STATUS_INTERNAL_ERROR,
                        "IndexerTopKThd kernel rejected a shape its applicability check accepted");
    }
}

template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThd>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdStreaming>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdStable>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdOrderedRows>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdWideRadix>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdSize4>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdSize8>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdSize16>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdSize32>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdSize64>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdSize128>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdSize256>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdSize512>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdWideRadixCapacity16>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdWideRadixCapacity32>;
template class Fp32IndexerTopKThdBase<Fp32IndexerTopKThdWideRadixCapacity64>;

}  // namespace ftrain
