// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include "flash_train/logging.hpp"
#include "flash_train/common.hpp"
#include "flash_train/gdn/gdn_forward.hpp"
#include "flash_train/gdn/gdn_backward.hpp"
#include "flash_train/gdn/gdn2_forward.hpp"
#include "flash_train/gdn/gdn2_backward.hpp"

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

extern "C" FTrainStatus ftrainGDNGdnForwardPlanCreate(FTrainGDNGdnForwardPlan* plan,
                                                      const FTrainGDNGdnForwardArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnForwardPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainGDNGdnForwardPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "q {%s} k {%s} v {%s} g {%s} beta {%s} h0 {%s} out {%s} ht {%s} scale %g",
                   args->q,
                   args->k,
                   args->v,
                   args->g,
                   args->beta,
                   args->h0 != nullptr ? *args->h0 : FTrainTensor{},
                   args->out,
                   args->ht != nullptr ? *args->ht : FTrainTensor{},
                   static_cast<double>(args->scale));
        *plan = std::make_unique<FTrainGDNGdnForwardPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainGDNGdnForwardPlanDestroy(FTrainGDNGdnForwardPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainGDNGdnForwardPlanGetPrimsCount(FTrainGDNGdnForwardPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnForwardPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnForwardPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainGDNGdnForwardPlanGetPrimName(FTrainGDNGdnForwardPlan plan, uint32_t index,
                                                           const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnForwardPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnForwardPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainGDNGdnForwardPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainGDNGdnForwardPlanGetPrimWs(FTrainGDNGdnForwardPlan plan, uint32_t index,
                                                         uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(
            plan != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainGDNGdnForwardPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnForwardPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainGDNGdnForwardPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainGDNGdnForwardPlanExecutePrim(FTrainGDNGdnForwardPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnForwardPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainGDNGdnForwardPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnForwardPlanExecutePrim: primitive %u needs %llu workspace bytes and a non-null "
                       "workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainGDNGdnBackwardPlanCreate(FTrainGDNGdnBackwardPlan* plan,
                                                       const FTrainGDNGdnBackwardArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnBackwardPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainGDNGdnBackwardPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "q {%s} k {%s} v {%s} g {%s} beta {%s} grad_output {%s} h0 {%s} dht {%s} dq {%s} dk {%s} dv {%s} "
                   "dg {%s} dbeta {%s} dh0 {%s} scale %g",
                   args->q,
                   args->k,
                   args->v,
                   args->g,
                   args->beta,
                   args->grad_output,
                   args->h0 != nullptr ? *args->h0 : FTrainTensor{},
                   args->dht != nullptr ? *args->dht : FTrainTensor{},
                   args->dq,
                   args->dk,
                   args->dv,
                   args->dg,
                   args->dbeta,
                   args->dh0 != nullptr ? *args->dh0 : FTrainTensor{},
                   static_cast<double>(args->scale));
        *plan = std::make_unique<FTrainGDNGdnBackwardPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainGDNGdnBackwardPlanDestroy(FTrainGDNGdnBackwardPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainGDNGdnBackwardPlanGetPrimsCount(FTrainGDNGdnBackwardPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnBackwardPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnBackwardPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainGDNGdnBackwardPlanGetPrimName(FTrainGDNGdnBackwardPlan plan, uint32_t index,
                                                            const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnBackwardPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnBackwardPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainGDNGdnBackwardPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainGDNGdnBackwardPlanGetPrimWs(FTrainGDNGdnBackwardPlan plan, uint32_t index,
                                                          uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnBackwardPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnBackwardPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainGDNGdnBackwardPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainGDNGdnBackwardPlanExecutePrim(FTrainGDNGdnBackwardPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnBackwardPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainGDNGdnBackwardPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdnBackwardPlanExecutePrim: primitive %u needs %llu workspace bytes and a non-null "
                       "workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainGDNGdn2ForwardPlanCreate(FTrainGDNGdn2ForwardPlan* plan,
                                                       const FTrainGDNGdn2ForwardArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2ForwardPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainGDNGdn2ForwardPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "q {%s} k {%s} v {%s} g {%s} b {%s} w {%s} out {%s} scale %g",
                   args->q,
                   args->k,
                   args->v,
                   args->g,
                   args->b,
                   args->w,
                   args->out,
                   static_cast<double>(args->scale));
        *plan = std::make_unique<FTrainGDNGdn2ForwardPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainGDNGdn2ForwardPlanDestroy(FTrainGDNGdn2ForwardPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainGDNGdn2ForwardPlanGetPrimsCount(FTrainGDNGdn2ForwardPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2ForwardPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2ForwardPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainGDNGdn2ForwardPlanGetPrimName(FTrainGDNGdn2ForwardPlan plan, uint32_t index,
                                                            const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2ForwardPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2ForwardPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainGDNGdn2ForwardPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainGDNGdn2ForwardPlanGetPrimWs(FTrainGDNGdn2ForwardPlan plan, uint32_t index,
                                                          uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2ForwardPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2ForwardPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainGDNGdn2ForwardPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainGDNGdn2ForwardPlanExecutePrim(FTrainGDNGdn2ForwardPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2ForwardPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainGDNGdn2ForwardPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2ForwardPlanExecutePrim: primitive %u needs %llu workspace bytes and a non-null "
                       "workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainGDNGdn2BackwardPlanCreate(FTrainGDNGdn2BackwardPlan* plan,
                                                        const FTrainGDNGdn2BackwardArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2BackwardPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainGDNGdn2BackwardPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "q {%s} k {%s} v {%s} g {%s} b {%s} w {%s} grad_output {%s} dq {%s} dk {%s} dv {%s} dg {%s} "
                   "db {%s} dw {%s} scale %g",
                   args->q,
                   args->k,
                   args->v,
                   args->g,
                   args->b,
                   args->w,
                   args->grad_output,
                   args->dq,
                   args->dk,
                   args->dv,
                   args->dg,
                   args->db,
                   args->dw,
                   static_cast<double>(args->scale));
        *plan = std::make_unique<FTrainGDNGdn2BackwardPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainGDNGdn2BackwardPlanDestroy(FTrainGDNGdn2BackwardPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainGDNGdn2BackwardPlanGetPrimsCount(FTrainGDNGdn2BackwardPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2BackwardPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2BackwardPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainGDNGdn2BackwardPlanGetPrimName(FTrainGDNGdn2BackwardPlan plan, uint32_t index,
                                                             const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2BackwardPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2BackwardPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainGDNGdn2BackwardPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainGDNGdn2BackwardPlanGetPrimWs(FTrainGDNGdn2BackwardPlan plan, uint32_t index,
                                                           uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2BackwardPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2BackwardPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainGDNGdn2BackwardPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainGDNGdn2BackwardPlanExecutePrim(FTrainGDNGdn2BackwardPlan plan, uint32_t index,
                                                             void* workspace, uint64_t workspace_bytes,
                                                             hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2BackwardPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainGDNGdn2BackwardPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainGDNGdn2BackwardPlanExecutePrim: primitive %u needs %llu workspace bytes and a non-null "
                       "workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}
