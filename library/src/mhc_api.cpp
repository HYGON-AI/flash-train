// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include "flash_train/logging.hpp"
#include "flash_train/common.hpp"
#include "flash_train/mhc/h_aggregate_fwd.hpp"
#include "flash_train/mhc/h_aggregate_bwd.hpp"
#include "flash_train/mhc/h_post_bda_fwd.hpp"
#include "flash_train/mhc/h_post_bda_bwd.hpp"
#include "flash_train/mhc/proj_rms_fwd.hpp"
#include "flash_train/mhc/proj_rms_bwd.hpp"
#include "flash_train/mhc/proj_rms_compute_h_fwd.hpp"
#include "flash_train/mhc/proj_rms_compute_h_bwd.hpp"
#include "flash_train/mhc/sinkhorn_fwd.hpp"
#include "flash_train/mhc/sinkhorn_bwd.hpp"

namespace {

// The Primitive at index of a non-null Plan; throws when index is out of range.
template<typename Plan>
ftrain::Primitive& primitiveAt(Plan plan, uint32_t index, const char* function) {
    const auto& primitives = plan->getPrimitives();
    FTRAIN_REQUIRE(index < primitives.size(),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index %u is out of range for %u primitives",
                   function,
                   index,
                   static_cast<unsigned>(primitives.size()));
    return *primitives[index];
}

}  // namespace

extern "C" FTrainStatus ftrainMHCHAggregateFwdPlanCreate(FTrainMHCHAggregateFwdPlan* plan,
                                                         const FTrainMHCHAggregateFwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateFwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainMHCHAggregateFwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainMHCHAggregateFwdPlanCreate: x {%s} h_pre {%s} aggregated {%s}",
                   args->x,
                   args->h_pre,
                   args->aggregated);
        *plan = std::make_unique<FTrainMHCHAggregateFwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainMHCHAggregateFwdPlanDestroy(FTrainMHCHAggregateFwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainMHCHAggregateFwdPlanGetPrimsCount(FTrainMHCHAggregateFwdPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateFwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateFwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainMHCHAggregateFwdPlanGetPrimName(FTrainMHCHAggregateFwdPlan plan, uint32_t index,
                                                              const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateFwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateFwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainMHCHAggregateFwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainMHCHAggregateFwdPlanGetPrimWs(FTrainMHCHAggregateFwdPlan plan, uint32_t index,
                                                            uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateFwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateFwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainMHCHAggregateFwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainMHCHAggregateFwdPlanExecutePrim(FTrainMHCHAggregateFwdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateFwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainMHCHAggregateFwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateFwdPlanExecutePrim: primitive %u needs %llu workspace bytes and a non-null "
                       "workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainMHCHAggregateBwdPlanCreate(FTrainMHCHAggregateBwdPlan* plan,
                                                         const FTrainMHCHAggregateBwdArgs* args) {
    return ftrain::invokeApi(
        [&] {
            FTRAIN_REQUIRE(plan != nullptr,
                           FTRAIN_STATUS_INVALID_ARGUMENT,
                           "ftrainMHCHAggregateBwdPlanCreate: plan output must not be null");
            FTRAIN_REQUIRE(args != nullptr,
                           FTRAIN_STATUS_INVALID_ARGUMENT,
                           "ftrainMHCHAggregateBwdPlanCreate: args must not be null");
            FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainMHCHAggregateBwdPlanCreate: grad_aggregated {%s} x {%s} h_pre {%s} grad_x {%s} "
                   "grad_h_pre {%s}",
                   args->grad_aggregated,
                   args->x,
                   args->h_pre,
                   args->grad_x,
                   args->grad_h_pre);
            *plan = std::make_unique<FTrainMHCHAggregateBwdPlanStruct>(*args).release();
        });
}

extern "C" FTrainStatus ftrainMHCHAggregateBwdPlanDestroy(FTrainMHCHAggregateBwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainMHCHAggregateBwdPlanGetPrimsCount(FTrainMHCHAggregateBwdPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateBwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateBwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainMHCHAggregateBwdPlanGetPrimName(FTrainMHCHAggregateBwdPlan plan, uint32_t index,
                                                              const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateBwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateBwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainMHCHAggregateBwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainMHCHAggregateBwdPlanGetPrimWs(FTrainMHCHAggregateBwdPlan plan, uint32_t index,
                                                            uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateBwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateBwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainMHCHAggregateBwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainMHCHAggregateBwdPlanExecutePrim(FTrainMHCHAggregateBwdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateBwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainMHCHAggregateBwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHAggregateBwdPlanExecutePrim: primitive %u needs %llu workspace bytes and a non-null "
                       "workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainMHCHPostBdaFwdPlanCreate(FTrainMHCHPostBdaFwdPlan* plan,
                                                       const FTrainMHCHPostBdaFwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaFwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainMHCHPostBdaFwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainMHCHPostBdaFwdPlanCreate: h_res {%s} residual {%s} h_post {%s} x {%s} bias {%s} output {%s}",
                   args->h_res,
                   args->residual,
                   args->h_post,
                   args->x,
                   args->bias != nullptr ? *args->bias : FTrainTensor{},
                   args->output);
        *plan = std::make_unique<FTrainMHCHPostBdaFwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainMHCHPostBdaFwdPlanDestroy(FTrainMHCHPostBdaFwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainMHCHPostBdaFwdPlanGetPrimsCount(FTrainMHCHPostBdaFwdPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaFwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaFwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainMHCHPostBdaFwdPlanGetPrimName(FTrainMHCHPostBdaFwdPlan plan, uint32_t index,
                                                            const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaFwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaFwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainMHCHPostBdaFwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainMHCHPostBdaFwdPlanGetPrimWs(FTrainMHCHPostBdaFwdPlan plan, uint32_t index,
                                                          uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaFwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaFwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainMHCHPostBdaFwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainMHCHPostBdaFwdPlanExecutePrim(FTrainMHCHPostBdaFwdPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaFwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainMHCHPostBdaFwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaFwdPlanExecutePrim: primitive %u needs %llu workspace bytes and a non-null "
                       "workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainMHCHPostBdaBwdPlanCreate(FTrainMHCHPostBdaBwdPlan* plan,
                                                       const FTrainMHCHPostBdaBwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaBwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainMHCHPostBdaBwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainMHCHPostBdaBwdPlanCreate: grad_output {%s} residual {%s} x {%s} bias {%s} h_res {%s} "
                   "h_post {%s} grad_residual {%s} grad_x {%s} grad_h_res {%s} grad_h_post {%s} grad_bias {%s}",
                   args->grad_output,
                   args->residual,
                   args->x,
                   args->bias != nullptr ? *args->bias : FTrainTensor{},
                   args->h_res,
                   args->h_post,
                   args->grad_residual,
                   args->grad_x,
                   args->grad_h_res,
                   args->grad_h_post,
                   args->grad_bias != nullptr ? *args->grad_bias : FTrainTensor{});
        *plan = std::make_unique<FTrainMHCHPostBdaBwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainMHCHPostBdaBwdPlanDestroy(FTrainMHCHPostBdaBwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainMHCHPostBdaBwdPlanGetPrimsCount(FTrainMHCHPostBdaBwdPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaBwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaBwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainMHCHPostBdaBwdPlanGetPrimName(FTrainMHCHPostBdaBwdPlan plan, uint32_t index,
                                                            const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaBwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaBwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainMHCHPostBdaBwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainMHCHPostBdaBwdPlanGetPrimWs(FTrainMHCHPostBdaBwdPlan plan, uint32_t index,
                                                          uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaBwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaBwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainMHCHPostBdaBwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainMHCHPostBdaBwdPlanExecutePrim(FTrainMHCHPostBdaBwdPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaBwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainMHCHPostBdaBwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCHPostBdaBwdPlanExecutePrim: primitive %u needs %llu workspace bytes and a non-null "
                       "workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsFwdPlanCreate(FTrainMHCProjRmsFwdPlan* plan,
                                                      const FTrainMHCProjRmsFwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsFwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainMHCProjRmsFwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainMHCProjRmsFwdPlanCreate: x {%s} weight {%s} proj {%s} r {%s} eps %g",
                   args->x,
                   args->weight,
                   args->proj,
                   args->r,
                   static_cast<double>(args->eps));
        *plan = std::make_unique<FTrainMHCProjRmsFwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsFwdPlanDestroy(FTrainMHCProjRmsFwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainMHCProjRmsFwdPlanGetPrimsCount(FTrainMHCProjRmsFwdPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsFwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsFwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsFwdPlanGetPrimName(FTrainMHCProjRmsFwdPlan plan, uint32_t index,
                                                           const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsFwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsFwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainMHCProjRmsFwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsFwdPlanGetPrimWs(FTrainMHCProjRmsFwdPlan plan, uint32_t index,
                                                         uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(
            plan != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainMHCProjRmsFwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsFwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainMHCProjRmsFwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsFwdPlanExecutePrim(FTrainMHCProjRmsFwdPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsFwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainMHCProjRmsFwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsFwdPlanExecutePrim: primitive %u needs %llu workspace bytes and a non-null "
                       "workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsBwdPlanCreate(FTrainMHCProjRmsBwdPlan* plan,
                                                      const FTrainMHCProjRmsBwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsBwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainMHCProjRmsBwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainMHCProjRmsBwdPlanCreate: grad_proj {%s} grad_r {%s} x {%s} weight {%s} r {%s} grad_x {%s} "
                   "grad_weight {%s} eps %g",
                   args->grad_proj,
                   args->grad_r,
                   args->x,
                   args->weight,
                   args->r,
                   args->grad_x,
                   args->grad_weight,
                   static_cast<double>(args->eps));
        *plan = std::make_unique<FTrainMHCProjRmsBwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsBwdPlanDestroy(FTrainMHCProjRmsBwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainMHCProjRmsBwdPlanGetPrimsCount(FTrainMHCProjRmsBwdPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsBwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsBwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsBwdPlanGetPrimName(FTrainMHCProjRmsBwdPlan plan, uint32_t index,
                                                           const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsBwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsBwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainMHCProjRmsBwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsBwdPlanGetPrimWs(FTrainMHCProjRmsBwdPlan plan, uint32_t index,
                                                         uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(
            plan != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainMHCProjRmsBwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsBwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainMHCProjRmsBwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsBwdPlanExecutePrim(FTrainMHCProjRmsBwdPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsBwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainMHCProjRmsBwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsBwdPlanExecutePrim: primitive %u needs %llu workspace bytes and a non-null "
                       "workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsComputeHFwdPlanCreate(FTrainMHCProjRmsComputeHFwdPlan* plan,
                                                              const FTrainMHCProjRmsComputeHFwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHFwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHFwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainMHCProjRmsComputeHFwdPlanCreate: x {%s} weight {%s} alpha_pre {%s} alpha_post {%s} "
                   "alpha_res {%s} bias {%s} h_pre {%s} h_post {%s} h_res {%s} r {%s} proj {%s} n %lld eps %g "
                   "compute_h_eps %g",
                   args->x,
                   args->weight,
                   args->alpha_pre,
                   args->alpha_post,
                   args->alpha_res,
                   args->bias,
                   args->h_pre,
                   args->h_post,
                   args->h_res,
                   args->r,
                   args->proj,
                   static_cast<long long>(args->n),
                   static_cast<double>(args->eps),
                   static_cast<double>(args->compute_h_eps));
        *plan = std::make_unique<FTrainMHCProjRmsComputeHFwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsComputeHFwdPlanDestroy(FTrainMHCProjRmsComputeHFwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainMHCProjRmsComputeHFwdPlanGetPrimsCount(FTrainMHCProjRmsComputeHFwdPlan plan,
                                                                     uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHFwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHFwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsComputeHFwdPlanGetPrimName(FTrainMHCProjRmsComputeHFwdPlan plan, uint32_t index,
                                                                   const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHFwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHFwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainMHCProjRmsComputeHFwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsComputeHFwdPlanGetPrimWs(FTrainMHCProjRmsComputeHFwdPlan plan, uint32_t index,
                                                                 uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHFwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHFwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainMHCProjRmsComputeHFwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsComputeHFwdPlanExecutePrim(FTrainMHCProjRmsComputeHFwdPlan plan, uint32_t index,
                                                                   void* workspace, uint64_t workspace_bytes,
                                                                   hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHFwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainMHCProjRmsComputeHFwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHFwdPlanExecutePrim: primitive %u needs %llu workspace bytes and a "
                       "non-null workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsComputeHBwdPlanCreate(FTrainMHCProjRmsComputeHBwdPlan* plan,
                                                              const FTrainMHCProjRmsComputeHBwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHBwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHBwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainMHCProjRmsComputeHBwdPlanCreate: grad_h_pre {%s} grad_h_post {%s} grad_h_res {%s} "
                   "grad_r {%s} h_pre {%s} h_post {%s} proj {%s} r {%s} x {%s} weight {%s} alpha_pre {%s} "
                   "alpha_post {%s} alpha_res {%s} grad_x {%s} grad_weight {%s} grad_alpha {%s} grad_bias {%s} "
                   "n %lld eps %g compute_h_eps %g",
                   args->grad_h_pre,
                   args->grad_h_post,
                   args->grad_h_res,
                   args->grad_r,
                   args->h_pre,
                   args->h_post,
                   args->proj,
                   args->r,
                   args->x,
                   args->weight,
                   args->alpha_pre,
                   args->alpha_post,
                   args->alpha_res,
                   args->grad_x,
                   args->grad_weight,
                   args->grad_alpha,
                   args->grad_bias,
                   static_cast<long long>(args->n),
                   static_cast<double>(args->eps),
                   static_cast<double>(args->compute_h_eps));
        *plan = std::make_unique<FTrainMHCProjRmsComputeHBwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsComputeHBwdPlanDestroy(FTrainMHCProjRmsComputeHBwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainMHCProjRmsComputeHBwdPlanGetPrimsCount(FTrainMHCProjRmsComputeHBwdPlan plan,
                                                                     uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHBwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHBwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsComputeHBwdPlanGetPrimName(FTrainMHCProjRmsComputeHBwdPlan plan, uint32_t index,
                                                                   const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHBwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHBwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainMHCProjRmsComputeHBwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsComputeHBwdPlanGetPrimWs(FTrainMHCProjRmsComputeHBwdPlan plan, uint32_t index,
                                                                 uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHBwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHBwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainMHCProjRmsComputeHBwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainMHCProjRmsComputeHBwdPlanExecutePrim(FTrainMHCProjRmsComputeHBwdPlan plan, uint32_t index,
                                                                   void* workspace, uint64_t workspace_bytes,
                                                                   hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHBwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainMHCProjRmsComputeHBwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCProjRmsComputeHBwdPlanExecutePrim: primitive %u needs %llu workspace bytes and a "
                       "non-null workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainMHCSinkhornFwdPlanCreate(FTrainMHCSinkhornFwdPlan* plan,
                                                       const FTrainMHCSinkhornFwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornFwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainMHCSinkhornFwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainMHCSinkhornFwdPlanCreate: logits {%s} output {%s} m_init {%s} num_iterations %lld eps %g",
                   args->logits,
                   args->output,
                   args->m_init,
                   static_cast<long long>(args->num_iterations),
                   static_cast<double>(args->eps));
        *plan = std::make_unique<FTrainMHCSinkhornFwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainMHCSinkhornFwdPlanDestroy(FTrainMHCSinkhornFwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainMHCSinkhornFwdPlanGetPrimsCount(FTrainMHCSinkhornFwdPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornFwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornFwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainMHCSinkhornFwdPlanGetPrimName(FTrainMHCSinkhornFwdPlan plan, uint32_t index,
                                                            const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornFwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornFwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainMHCSinkhornFwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainMHCSinkhornFwdPlanGetPrimWs(FTrainMHCSinkhornFwdPlan plan, uint32_t index,
                                                          uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornFwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornFwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainMHCSinkhornFwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainMHCSinkhornFwdPlanExecutePrim(FTrainMHCSinkhornFwdPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornFwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainMHCSinkhornFwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornFwdPlanExecutePrim: primitive %u needs %llu workspace bytes and a non-null "
                       "workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainMHCSinkhornBwdPlanCreate(FTrainMHCSinkhornBwdPlan* plan,
                                                       const FTrainMHCSinkhornBwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornBwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainMHCSinkhornBwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainMHCSinkhornBwdPlanCreate: grad_output {%s} m_init {%s} grad_logits {%s} "
                   "num_iterations %lld eps %g",
                   args->grad_output,
                   args->m_init,
                   args->grad_logits,
                   static_cast<long long>(args->num_iterations),
                   static_cast<double>(args->eps));
        *plan = std::make_unique<FTrainMHCSinkhornBwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainMHCSinkhornBwdPlanDestroy(FTrainMHCSinkhornBwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainMHCSinkhornBwdPlanGetPrimsCount(FTrainMHCSinkhornBwdPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornBwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornBwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainMHCSinkhornBwdPlanGetPrimName(FTrainMHCSinkhornBwdPlan plan, uint32_t index,
                                                            const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornBwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornBwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainMHCSinkhornBwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainMHCSinkhornBwdPlanGetPrimWs(FTrainMHCSinkhornBwdPlan plan, uint32_t index,
                                                          uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornBwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornBwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainMHCSinkhornBwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainMHCSinkhornBwdPlanExecutePrim(FTrainMHCSinkhornBwdPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornBwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainMHCSinkhornBwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainMHCSinkhornBwdPlanExecutePrim: primitive %u needs %llu workspace bytes and a non-null "
                       "workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}
