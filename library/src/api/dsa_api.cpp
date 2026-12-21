// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <memory>

#include "flash_train/api.hpp"
#include "flash_train/logging.hpp"
#include "flash_train/tensor.hpp"

namespace {

// The Primitive at index of a non-null Plan; throws when index is out of range.
ftrain::Primitive& primitiveAt(FTrainDSAIndexerFwdPlan plan, uint32_t index, const char* function) {
    const std::size_t count = plan->primitives.size();
    if (index >= count) {
        throw ftrain::Exception(FTRAIN_STATUS_INVALID_ARGUMENT,
                                "%s: index %u is out of range for %u primitives",
                                function,
                                index,
                                static_cast<unsigned>(count));
    }
    return *plan->primitives[index];
}

}  // namespace

extern "C" FTrainStatus ftrainDSAIndexerFwdPlanCreate(FTrainDSAIndexerFwdPlan* plan,
                                                      const FTrainDSAIndexerFwdArgs* args) {
    return ftrain::invokeApi([&] {
        if (plan == nullptr) {
            throw ftrain::Exception(FTRAIN_STATUS_INVALID_ARGUMENT,
                                    "ftrainDSAIndexerFwdPlanCreate: plan output must not be null");
        }
        if (args == nullptr) {
            throw ftrain::Exception(FTRAIN_STATUS_INVALID_ARGUMENT,
                                    "ftrainDSAIndexerFwdPlanCreate: args must not be null");
        }
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSAIndexerFwdPlanCreate: q {%s} k {%s} w {%s} scores {%s} ratio %lld sm_scale %g",
                   args->q,
                   args->k,
                   args->w,
                   args->scores,
                   static_cast<long long>(args->ratio),
                   static_cast<double>(args->sm_scale));
        auto created        = std::make_unique<FTrainDSAIndexerFwdPlanStruct>();
        created->primitives = ftrain::selectIndexerFwd(*args);
        *plan               = created.release();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdPlanDestroy(FTrainDSAIndexerFwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdPlanGetPrimsCount(FTrainDSAIndexerFwdPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        if (plan == nullptr) {
            throw ftrain::Exception(FTRAIN_STATUS_INVALID_ARGUMENT,
                                    "ftrainDSAIndexerFwdPlanGetPrimsCount: plan must not be null");
        }
        if (count == nullptr) {
            throw ftrain::Exception(FTRAIN_STATUS_INVALID_ARGUMENT,
                                    "ftrainDSAIndexerFwdPlanGetPrimsCount: count output must not be null");
        }
        *count = static_cast<uint32_t>(plan->primitives.size());
    });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdPlanGetPrimName(FTrainDSAIndexerFwdPlan plan, uint32_t index,
                                                           const char** name) {
    return ftrain::invokeApi([&] {
        if (plan == nullptr) {
            throw ftrain::Exception(FTRAIN_STATUS_INVALID_ARGUMENT,
                                    "ftrainDSAIndexerFwdPlanGetPrimName: plan must not be null");
        }
        if (name == nullptr) {
            throw ftrain::Exception(FTRAIN_STATUS_INVALID_ARGUMENT,
                                    "ftrainDSAIndexerFwdPlanGetPrimName: name output must not be null");
        }
        *name = primitiveAt(plan, index, "ftrainDSAIndexerFwdPlanGetPrimName").getName();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdPlanGetPrimWs(FTrainDSAIndexerFwdPlan plan, uint32_t index,
                                                         uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        if (plan == nullptr) {
            throw ftrain::Exception(FTRAIN_STATUS_INVALID_ARGUMENT,
                                    "ftrainDSAIndexerFwdPlanGetPrimWs: plan must not be null");
        }
        if (bytes == nullptr) {
            throw ftrain::Exception(FTRAIN_STATUS_INVALID_ARGUMENT,
                                    "ftrainDSAIndexerFwdPlanGetPrimWs: bytes output must not be null");
        }
        *bytes = primitiveAt(plan, index, "ftrainDSAIndexerFwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdPlanExecutePrim(FTrainDSAIndexerFwdPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           hipStream_t stream) {
    return ftrain::invokeApi([&] {
        if (plan == nullptr) {
            throw ftrain::Exception(FTRAIN_STATUS_INVALID_ARGUMENT,
                                    "ftrainDSAIndexerFwdPlanExecutePrim: plan must not be null");
        }
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSAIndexerFwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        if (workspace_bytes < required || (required != 0 && workspace == nullptr)) {
            throw ftrain::Exception(FTRAIN_STATUS_INVALID_ARGUMENT,
                                    "ftrainDSAIndexerFwdPlanExecutePrim: primitive %u needs %llu workspace bytes "
                                    "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                                    index, static_cast<unsigned long long>(required),
                                    static_cast<unsigned long long>(workspace_bytes), workspace);
        }
        primitive.execute(workspace, workspace_bytes, stream);
    });
}
