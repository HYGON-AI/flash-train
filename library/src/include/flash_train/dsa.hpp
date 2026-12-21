// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_HPP_
#define FTRAIN_DSA_HPP_

#include <memory>
#include <vector>

#include "flash_train/dsa.h"
#include "flash_train/primitive.hpp"

namespace ftrain {

// The Primitives that support one Indexer forward call, each configured for
// args: the generic one first, the optimized one after it when there is one,
// and none when no implementation supports args. The result never holds a
// null Primitive. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when
// args are inconsistent.
std::vector<std::unique_ptr<Primitive>> selectIndexerFwd(const FTrainDSAIndexerFwdArgs& args);

}  // namespace ftrain

#endif
