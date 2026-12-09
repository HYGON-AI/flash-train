// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/api.hpp"
#include "flash_train/trace.hpp"
#include "flash_train/flash_train.h"

namespace ftrain {
namespace {
struct ProjRmsFwdEntry {
    FTrainOps ops{nullptr};
    FTrainTensorId x{};
    FTrainTensorId weight{};
    FTrainTensorId proj{};
    FTrainTensorId r{};
    FTrainTensorId eps{};
    FTrainProjRmsFwdOpId proj_rms_fwd{};
    Result result{};
};

const ProjRmsFwdEntry& projRmsFwdEntry() {
    static const ProjRmsFwdEntry entry = [] {
        ProjRmsFwdEntry entry;
        FTrainPattern pattern = nullptr;
        FTrainStatus status   = ftrainPatternCreate(&pattern);
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.x); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.weight); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.proj); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.r); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.eps); }
        if (status == FTRAIN_STATUS_SUCCESS) {
            status = ftrainPatternAddProjRmsFwd(pattern, &entry.proj_rms_fwd, entry.x, entry.weight, entry.proj,
                                                entry.r, entry.eps);
        }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainOpsCreate(&entry.ops, pattern); }
        const Result failure = status != FTRAIN_STATUS_SUCCESS ? getLastResult() : Result{};
        if (pattern != nullptr) { ftrainPatternDestroy(pattern); }
        entry.result = failure;
        return entry;
    }();
    return entry;
}
}  // namespace
}  // namespace ftrain

extern "C" FTrainStatus ftrainProjRmsFwd(FTrainStorageView x, FTrainStorageView weight, FTrainStorageView proj,
                                         FTrainStorageView r, FTrainStorageView eps, FTrainNumericType compute_type,
                                         void* workspace, uint64_t workspace_bytes, FTrainStream stream) {
    ftrain::ScopedTraceRange trace_range{"ftrainProjRmsFwd"};
    const ftrain::ProjRmsFwdEntry& entry = ftrain::projRmsFwdEntry();
    if (!entry.result.isSuccess()) {
        ftrain::setLastResult(entry.result.getStatus(), entry.result.getMessage());
        return entry.result.getStatus();
    }
    FTrainArgs args     = nullptr;
    FTrainPlan plan     = nullptr;
    FTrainStatus status = ftrainArgsCreate(&args, entry.ops);
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.x, x); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.weight, weight); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.proj, proj); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.r, r); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.eps, eps); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetProjRmsFwd(args, entry.proj_rms_fwd, compute_type); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPlanCreate(&plan, args); }
    uint64_t primitive = 0;
    uint64_t required_workspace_bytes = 0;
    const uint64_t budget = workspace != nullptr ? workspace_bytes : 0;
    if (status == FTRAIN_STATUS_SUCCESS) {
        status = ftrainPlanGetPrimitiveRequiredWorkspaceBytes(plan, primitive, &required_workspace_bytes);
    }
    if (status == FTRAIN_STATUS_SUCCESS && required_workspace_bytes > budget) {
        // Keep the Finder order and skip candidates that exceed the caller's workspace budget.
        uint64_t count = 0;
        status = ftrainPlanGetNumPrimitives(plan, &count);
        for (uint64_t i = 1; status == FTRAIN_STATUS_SUCCESS && i < count; ++i) {
            status = ftrainPlanGetPrimitiveRequiredWorkspaceBytes(plan, i, &required_workspace_bytes);
            if (status == FTRAIN_STATUS_SUCCESS && required_workspace_bytes <= budget) {
                primitive = i;
                break;
            }
        }
    }
    if (status == FTRAIN_STATUS_SUCCESS) {
        status = ftrainPlanExecutePrimitive(plan, primitive, workspace, workspace_bytes, stream);
    }
    const ftrain::Result failure = status != FTRAIN_STATUS_SUCCESS ? ftrain::getLastResult() : ftrain::Result{};
    if (plan != nullptr) { ftrainPlanDestroy(plan); }
    if (args != nullptr) { ftrainArgsDestroy(args); }
    if (status != FTRAIN_STATUS_SUCCESS) { ftrain::setLastResult(failure.getStatus(), failure.getMessage()); }
    return status;
}
