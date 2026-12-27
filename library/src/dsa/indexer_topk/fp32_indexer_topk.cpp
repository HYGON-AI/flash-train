// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/mmac_device.hpp"
#include "flash_train/dsa/indexer_topk/fp32_indexer_topk.hpp"

namespace ftrain {
namespace dsa {
namespace {

// Resolve fixed launch symbols only while configuring the selected primitive.
template<class Implementation>
Fp32IndexerTopKLaunch bindFp32IndexerTopK(bool order) {
    constexpr int size     = Implementation::kSortSize;
    constexpr int capacity = Implementation::kCapacity;
    return order ? &launchFp32IndexerTopK<Implementation, size, capacity, true>
                 : &launchFp32IndexerTopK<Implementation, size, capacity, false>;
}

// The resource-bound the parallel kernel was built for; there is no serial
// fallback upstream, so a larger shape is simply unsupported.
constexpr std::uint64_t kMaxColumns = 16384;
constexpr std::uint64_t kMaxTopK    = 4096;

}  // namespace

template<class Implementation>
bool Fp32IndexerTopKBase<Implementation>::isApplicable(const IndexerTopKProblem& problem) {
    if constexpr (Implementation::kOrderedRows) {
        if (!problem.supportsOrderedRows() || !supportsArchitecture(problem.getDevice().arch)) { return false; }
    } else if constexpr (Implementation::kStreaming) {
        if (problem.getNumColumns() <= kMaxColumns || !supportsArchitecture(problem.getDevice().arch)) { return false; }
    } else if (!((Implementation::kWideRadix && problem.getNumColumns() <= 256 * Implementation::kCapacity) ||
                 (Implementation::kOrderedUInt && problem.getOrderValues() &&
                  ((problem.getNumColumns() == 4096 && problem.getTopK() > 1024 && problem.getTopK() <= 2048) ||
                   ((problem.getNumColumns() == 1024 || problem.getNumColumns() == 2048) &&
                    problem.getTopK() == 512))) ||
                 (Implementation::kGroupedAll && !problem.getOrderValues() && problem.getOutValuesMemory() == nullptr &&
                  problem.getNumColumns() >= 1024 &&
                  problem.getTopK() >= static_cast<std::int64_t>(problem.getNumColumns()) &&
                  problem.getTopK() % 4 == 0 &&
                  reinterpret_cast<std::uintptr_t>(problem.getOutIndicesMemory()) % 16 == 0) ||
                 (Implementation::kGroupedRadix && !problem.getOrderValues() && problem.getNumColumns() == 4096 &&
                  problem.getTopK() == 2048 && problem.getNextN() == 1) ||
                 ((Implementation::kBitonic || Implementation::kRadix1024) &&
                  problem.getNumColumns() <= Implementation::kSortSize &&
                  (!Implementation::kRadix1024 || problem.getNumColumns() > 512)))) {
        return false;
    }

    // Under the switch a selection whose order of equal scores is the atomics' is no option.
    if constexpr (Implementation::kWideRadix || Implementation::kRadix1024) {
        if (problem.usesDeterministicSelection()) { return false; }
    }
    if (problem.getNumRows() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }
    if (reinterpret_cast<std::uintptr_t>(problem.getInputValuesMemory()) % alignof(float) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getSeqLensMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getOutIndicesMemory()) % alignof(std::int32_t) != 0) {
        return false;
    }
    // nullptr omits output values when order_values is false; otherwise it is rejected below.
    if (problem.getOutValuesMemory() != nullptr &&
        reinterpret_cast<std::uintptr_t>(problem.getOutValuesMemory()) % alignof(float) != 0) {
        return false;
    }
    if (problem.getOrderValues() && problem.getOutValuesMemory() == nullptr) { return false; }
    if (!Implementation::kStreaming && problem.getNumColumns() > kMaxColumns) { return false; }
    if (static_cast<std::uint64_t>(problem.getTopK()) > kMaxTopK) { return false; }
    return true;
}

template<class Implementation>
std::uint64_t Fp32IndexerTopKBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return 0;
}

template<class Implementation>
Fp32IndexerTopKBase<Implementation>::Fp32IndexerTopKBase(const IndexerTopKProblem& problem) {
    input_values_  = static_cast<const float*>(problem.getInputValuesMemory());
    seq_lens_      = static_cast<const int*>(problem.getSeqLensMemory());
    out_indices_   = static_cast<int*>(problem.getOutIndicesMemory());
    out_values_    = static_cast<float*>(problem.getOutValuesMemory());
    num_rows_      = static_cast<int>(problem.getNumRows());
    num_columns_   = static_cast<int>(problem.getNumColumns());
    top_k_         = static_cast<int>(problem.getTopK());
    num_sequences_ = static_cast<int>(problem.getNumSequences());
    next_n_        = static_cast<int>(problem.getNextN());
    order_values_  = problem.getOrderValues();
    if constexpr (!Implementation::kOrderedRows) {
        launch_        = bindFp32IndexerTopK<Implementation>(order_values_);
        deterministic_ = problem.usesDeterministicSelection();
    }
}

template<class Implementation>
void Fp32IndexerTopKBase<Implementation>::execute([[maybe_unused]] void* workspace, uint64_t workspace_bytes,
                                                  hipStream_t stream) const {
    if constexpr (Implementation::kOrderedRows) {
        launchOrderedIndexerTopKBshd(stream,
                                     input_values_,
                                     seq_lens_,
                                     out_indices_,
                                     order_values_ ? out_values_ : nullptr,
                                     num_rows_,
                                     num_columns_,
                                     top_k_,
                                     num_sequences_,
                                     next_n_);
        return;
    }
    const bool launched = launch_(stream,
                                  input_values_,
                                  seq_lens_,
                                  out_indices_,
                                  order_values_ ? out_values_ : nullptr,
                                  num_rows_,
                                  num_columns_,
                                  top_k_,
                                  num_sequences_,
                                  next_n_,
                                  order_values_,
                                  workspace,
                                  workspace_bytes,
                                  deterministic_);
    if (!launched) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR,
                     "IndexerTopK kernel rejected a shape its applicability check accepted");
    }
}

template class Fp32IndexerTopKBase<Fp32IndexerTopKStreaming>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKOrderedRows>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKOrderedUInt>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKGroupedAll>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKGroupedRadix>;
template class Fp32IndexerTopKBase<Fp32IndexerTopK>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKWideRadix>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKRadix1024>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKSize4>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKSize8>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKSize16>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKSize32>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKSize64>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKSize128>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKSize256>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKSize512>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKWideRadixCapacity16>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKWideRadixCapacity32>;
template class Fp32IndexerTopKBase<Fp32IndexerTopKWideRadixCapacity64>;

}  // namespace dsa
}  // namespace ftrain
