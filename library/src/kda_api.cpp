// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include "flash_train/logging.hpp"
#include "flash_train/common.hpp"
#include "flash_train/kda/kda_forward.hpp"
#include "flash_train/kda/kda_backward.hpp"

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

extern "C" FTrainStatus ftrainKDAKdaForwardPlanCreate(FTrainKDAKdaForwardPlan* plan,
                                                      const FTrainKDAKdaForwardArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaForwardPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainKDAKdaForwardPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "q {%s} k {%s} v {%s} g {%s} beta {%s} a_log {%s} dt_bias {%s} cu_seqlens {%s} o {%s} q_rstd {%s} "
                   "k_rstd {%s} aqk {%s} akk {%s} qn {%s} kn {%s} h {%s} state {%s} initial_state {%s} "
                   "final_state {%s} scale %g lower_bound %g gate %d l2norm %d cp_phase %d",
                   args->q,
                   args->k,
                   args->v,
                   args->g,
                   args->beta,
                   args->a_log != nullptr ? *args->a_log : FTrainTensor{},
                   args->dt_bias != nullptr ? *args->dt_bias : FTrainTensor{},
                   args->cu_seqlens != nullptr ? *args->cu_seqlens : FTrainTensor{},
                   args->o,
                   args->q_rstd != nullptr ? *args->q_rstd : FTrainTensor{},
                   args->k_rstd != nullptr ? *args->k_rstd : FTrainTensor{},
                   args->aqk,
                   args->akk,
                   args->qn != nullptr ? *args->qn : FTrainTensor{},
                   args->kn != nullptr ? *args->kn : FTrainTensor{},
                   args->h != nullptr ? *args->h : FTrainTensor{},
                   args->state != nullptr ? *args->state : FTrainTensor{},
                   args->initial_state != nullptr ? *args->initial_state : FTrainTensor{},
                   args->final_state != nullptr ? *args->final_state : FTrainTensor{},
                   static_cast<double>(args->attributes.scale),
                   static_cast<double>(args->attributes.lower_bound),
                   static_cast<unsigned>(args->attributes.gate_in_kernel),
                   static_cast<unsigned>(args->attributes.l2norm_qk),
                   args->attributes.cp_phase);
        *plan = std::make_unique<FTrainKDAKdaForwardPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainKDAKdaForwardPlanDestroy(FTrainKDAKdaForwardPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainKDAKdaForwardPlanGetPrimsCount(FTrainKDAKdaForwardPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaForwardPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaForwardPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainKDAKdaForwardPlanGetPrimName(FTrainKDAKdaForwardPlan plan, uint32_t index,
                                                           const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaForwardPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaForwardPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainKDAKdaForwardPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainKDAKdaForwardPlanGetPrimWs(FTrainKDAKdaForwardPlan plan, uint32_t index,
                                                         uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(
            plan != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainKDAKdaForwardPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaForwardPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainKDAKdaForwardPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainKDAKdaForwardPlanExecutePrim(FTrainKDAKdaForwardPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaForwardPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainKDAKdaForwardPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaForwardPlanExecutePrim: primitive %u needs %llu workspace bytes and a non-null "
                       "workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainKDAKdaBackwardPlanCreate(FTrainKDAKdaBackwardPlan* plan,
                                                       const FTrainKDAKdaBackwardArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaBackwardPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainKDAKdaBackwardPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "grad_output {%s} q {%s} k {%s} v {%s} g {%s} beta {%s} a_log {%s} dt_bias {%s} cu_seqlens {%s} "
                   "q_rstd {%s} k_rstd {%s} aqk {%s} akk {%s} qn {%s} kn {%s} dq {%s} dk {%s} dv {%s} dg {%s} "
                   "dbeta {%s} da_log {%s} ddt_bias {%s} h {%s} state {%s} initial_state {%s} dht {%s} dh0 {%s} "
                   "scale %g lower_bound %g gate %d l2norm %d cp_phase %d",
                   args->grad_output,
                   args->q != nullptr ? *args->q : FTrainTensor{},
                   args->k != nullptr ? *args->k : FTrainTensor{},
                   args->v,
                   args->g,
                   args->beta,
                   args->a_log != nullptr ? *args->a_log : FTrainTensor{},
                   args->dt_bias != nullptr ? *args->dt_bias : FTrainTensor{},
                   args->cu_seqlens != nullptr ? *args->cu_seqlens : FTrainTensor{},
                   args->q_rstd != nullptr ? *args->q_rstd : FTrainTensor{},
                   args->k_rstd != nullptr ? *args->k_rstd : FTrainTensor{},
                   args->aqk,
                   args->akk,
                   args->qn != nullptr ? *args->qn : FTrainTensor{},
                   args->kn != nullptr ? *args->kn : FTrainTensor{},
                   args->dq,
                   args->dk,
                   args->dv,
                   args->dg,
                   args->dbeta,
                   args->da_log != nullptr ? *args->da_log : FTrainTensor{},
                   args->ddt_bias != nullptr ? *args->ddt_bias : FTrainTensor{},
                   args->h != nullptr ? *args->h : FTrainTensor{},
                   args->state != nullptr ? *args->state : FTrainTensor{},
                   args->initial_state != nullptr ? *args->initial_state : FTrainTensor{},
                   args->dht != nullptr ? *args->dht : FTrainTensor{},
                   args->dh0 != nullptr ? *args->dh0 : FTrainTensor{},
                   static_cast<double>(args->attributes.scale),
                   static_cast<double>(args->attributes.lower_bound),
                   static_cast<unsigned>(args->attributes.gate_in_kernel),
                   static_cast<unsigned>(args->attributes.l2norm_qk),
                   args->attributes.cp_phase);
        *plan = std::make_unique<FTrainKDAKdaBackwardPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainKDAKdaBackwardPlanDestroy(FTrainKDAKdaBackwardPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainKDAKdaBackwardPlanGetPrimsCount(FTrainKDAKdaBackwardPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaBackwardPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaBackwardPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainKDAKdaBackwardPlanGetPrimName(FTrainKDAKdaBackwardPlan plan, uint32_t index,
                                                            const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaBackwardPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaBackwardPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainKDAKdaBackwardPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainKDAKdaBackwardPlanGetPrimWs(FTrainKDAKdaBackwardPlan plan, uint32_t index,
                                                          uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaBackwardPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaBackwardPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainKDAKdaBackwardPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainKDAKdaBackwardPlanExecutePrim(FTrainKDAKdaBackwardPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaBackwardPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainKDAKdaBackwardPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainKDAKdaBackwardPlanExecutePrim: primitive %u needs %llu workspace bytes and a non-null "
                       "workspace when that is nonzero, got %llu bytes at %p",
                       index,
                       static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes),
                       workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}
