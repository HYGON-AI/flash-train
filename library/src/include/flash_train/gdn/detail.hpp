// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_GDN_DETAIL_HPP_
#define FTRAIN_GDN_DETAIL_HPP_

#include <cstdint>
#include <limits>

#include "flash_train/gdn/problem.hpp"

namespace ftrain {
namespace gdn {
namespace detail {

// The workspace aligned to 16 bytes: the GDN and GDN2 entries carve their buffers out of a 16-byte aligned
// base, and the Primitives ask for 16 spare bytes so that a workspace at any address serves.
inline void* alignTo16(void* workspace) noexcept {
    return reinterpret_cast<void*>((reinterpret_cast<std::uintptr_t>(workspace) + 15) & ~std::uintptr_t(15));
}

// The bytes to ask for: the entry's, and 16 more to align with when they are nonzero.
inline uint64_t workspaceBytes(uint64_t entry_bytes) noexcept { return entry_bytes == 0 ? 0 : entry_bytes + 16; }

// Whether the port is in the dtype named and its address a multiple of alignment bytes. The alignment is
// the elements' own for the GDN fused forwards, 16 for every other implementation.
inline bool validPort(const FTrainTensor& tensor, FTrainDataType type, std::size_t alignment) noexcept {
    return tensor.data_type == type && reinterpret_cast<std::uintptr_t>(tensor.memory) % alignment == 0;
}

// The elements' own alignment of the dtype: 4 for FP32, 2 for the 16-bit types.
inline constexpr std::size_t naturalAlignment(FTrainDataType type) noexcept {
    return type == FTRAIN_DATA_TYPE_FP32 ? alignof(float) : alignof(std::uint16_t);
}

// The shape's dimensions are positive and each fit a signed 32-bit integer.
template<Kind K>
bool int32Shape(const GdnProblem<K>& problem) noexcept {
    constexpr std::uint64_t limit = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
    return problem.getB() > 0 && problem.getB() <= limit && problem.getS() > 0 && problem.getS() <= limit &&
           problem.getH() > 0 && problem.getH() <= limit && problem.getHV() > 0 && problem.getHV() <= limit &&
           problem.getK() > 0 && problem.getK() <= limit && problem.getV() > 0 && problem.getV() <= limit;
}

}  // namespace detail
}  // namespace gdn
}  // namespace ftrain

#endif
