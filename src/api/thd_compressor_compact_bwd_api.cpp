// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/api.hpp"
#include "flash_train/trace.hpp"
#include "flash_train/flash_train.h"

namespace ftrain {
namespace {
struct ThdCompressorCompactBwdEntry {
    FTrainOps ops = nullptr;
    FTrainTensorId grad_compact{};
    FTrainTensorId cu_seqlens{};
    FTrainTensorId grad_hidden{};
    FTrainTensorId grad_halo{};
    FTrainTensorId global_start{};
    FTrainTensorId ratio{};
    FTrainTensorId compressor_halo{};
    FTrainThdCompressorCompactBwdOpId operation{};
    Result result{};
};

const ThdCompressorCompactBwdEntry& thdCompressorCompactBwdEntry() {
    static const ThdCompressorCompactBwdEntry entry = [] {
        ThdCompressorCompactBwdEntry entry;
        FTrainPattern pattern = nullptr;
        auto status           = ftrainPatternCreate(&pattern);
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.grad_compact); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.cu_seqlens); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.grad_hidden); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.grad_halo); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.global_start); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.ratio); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.compressor_halo); }
        if (status == FTRAIN_STATUS_SUCCESS) {
            status = ftrainPatternAddThdCompressorCompactBwd(pattern, &entry.operation, entry.grad_compact,
                                                             entry.cu_seqlens, entry.grad_hidden, entry.grad_halo,
                                                             entry.global_start, entry.ratio, entry.compressor_halo);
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

extern "C" FTrainStatus ftrainThdCompressorCompactBwd(FTrainStorageView grad_compact, FTrainStorageView cu_seqlens,
                                                      FTrainStorageView grad_hidden, FTrainStorageView grad_halo,
                                                      FTrainStorageView global_start, FTrainStorageView ratio,
                                                      FTrainStorageView compressor_halo, FTrainStream stream) {
    ftrain::ScopedTraceRange trace_range{"ftrainThdCompressorCompactBwd"};
    const auto& entry = ftrain::thdCompressorCompactBwdEntry();
    if (!entry.result.isSuccess()) {
        ftrain::setLastResult(entry.result.getStatus(), entry.result.getMessage());
        return entry.result.getStatus();
    }
    FTrainArgs args = nullptr;
    FTrainPlan plan = nullptr;
    auto status     = ftrainArgsCreate(&args, entry.ops);
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.grad_compact, grad_compact); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.cu_seqlens, cu_seqlens); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.grad_hidden, grad_hidden); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.grad_halo, grad_halo); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.global_start, global_start); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.ratio, ratio); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.compressor_halo, compressor_halo); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetThdCompressorCompactBwd(args, entry.operation); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPlanCreate(&plan, args); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPlanExecutePrimitive(plan, 0, nullptr, 0, stream); }
    const ftrain::Result failure = status != FTRAIN_STATUS_SUCCESS ? ftrain::getLastResult() : ftrain::Result{};
    if (plan != nullptr) { ftrainPlanDestroy(plan); }
    if (args != nullptr) { ftrainArgsDestroy(args); }
    if (status != FTRAIN_STATUS_SUCCESS) { ftrain::setLastResult(failure.getStatus(), failure.getMessage()); }
    return status;
}
