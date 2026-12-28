// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/compactify/int32_compactify.hpp"

namespace ftrain {
namespace dsa {

template<class Implementation>
bool Int32CompactifyBase<Implementation>::isApplicable(const CompactifyProblem& problem) {
    if (!(Implementation::kLarge || problem.getSelectionWidth() <= 256)) { return false; }

    if (problem.getNumRows() == 0 || problem.getSelectionWidth() == 0) { return false; }

    if (!problem.hasInt32Indexing()) { return false; }
    if (reinterpret_cast<std::uintptr_t>(problem.getIndicesMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getOutputMemory()) % alignof(std::int32_t) != 0 ||
        reinterpret_cast<std::uintptr_t>(problem.getTopkLengthMemory()) % alignof(std::int32_t) != 0) {
        return false;
    }
    // Scatter can overwrite indices still being read by another wave; the length
    // write can also clobber either data buffer. The original Torch binding owns
    // separate allocations, whereas C callers can supply overlapping subviews.
    if (problem.hasOverlappingBuffers()) { return false; }
    return true;
}

template<class Implementation>
std::uint64_t Int32CompactifyBase<Implementation>::getRequiredWorkspaceBytes() const noexcept {
    return 0;
}

template<class Implementation>
Int32CompactifyBase<Implementation>::Int32CompactifyBase(const CompactifyProblem& problem) {
    indices_         = static_cast<const int*>(problem.getIndicesMemory());
    output_          = static_cast<int*>(problem.getOutputMemory());
    topk_length_     = static_cast<int*>(problem.getTopkLengthMemory());
    num_rows_        = static_cast<int>(problem.getNumRows());
    selection_width_ = static_cast<int>(problem.getSelectionWidth());
}

template<class Implementation>
void Int32CompactifyBase<Implementation>::execute(void*, uint64_t, hipStream_t stream) const {
    launchInt32Compactify<Implementation>(stream, indices_, output_, topk_length_, num_rows_, selection_width_);
}

}  // namespace dsa
}  // namespace ftrain

namespace ftrain {
namespace dsa {
template class Int32CompactifyBase<Int32Compactify>;
template class Int32CompactifyBase<Int32CompactifyLarge>;
}  // namespace dsa
}  // namespace ftrain
