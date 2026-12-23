// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "flash_train/common.hpp"
#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/indexer_fwd.hpp"

FTrainDSAIndexerFwdPlanStruct::FTrainDSAIndexerFwdPlanStruct(const FTrainDSAIndexerFwdArgs& args) {
    const ftrain::dsa::IndexerFwdProblem problem{args};
    const ftrain::dsa::IndexerFwdMetaTable& table = ftrain::dsa::indexerFwdMetas();
    const std::vector<const char*> selection      = ftrain::dsa::selectIndexerFwd(problem);
    primitives.reserve(selection.size());
    names.reserve(selection.size());
    for (const char* name : selection) {
        const ftrain::dsa::IndexerFwdMeta* meta = table.find(name);
        if (meta == nullptr) {
            FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "%s: no implementation is named %s", kDSAIndexerFwd, name);
        }
        names.push_back(name);
        primitives.push_back(meta->makePrimitive(problem));
    }
}
