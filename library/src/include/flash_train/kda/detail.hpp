// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_KDA_DETAIL_HPP_
#define FTRAIN_KDA_DETAIL_HPP_

#include <cstdint>

namespace ftrain {
namespace kda {
namespace detail {

// The workspace aligned to 16 bytes: the generic backward carves its buffers out of a 16-byte aligned
// base, and asks for 16 spare bytes so that a workspace at any address serves.
inline void* alignTo16(void* workspace) noexcept {
    return reinterpret_cast<void*>((reinterpret_cast<std::uintptr_t>(workspace) + 15) & ~std::uintptr_t(15));
}

}  // namespace detail
}  // namespace kda
}  // namespace ftrain

#endif
