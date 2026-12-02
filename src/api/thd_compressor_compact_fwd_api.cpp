// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/api.hpp"
#include "flash_train/trace.hpp"
#include "flash_train/flash_train.h"

namespace ftrain {
namespace {
struct ThdCompressorCompactFwdEntry {
    FTrainOps ops = nullptr;
    FTrainTensorId hidden{};
    FTrainTensorId halo{};
    FTrainTensorId cu_seqlens{};
    FTrainTensorId compact{};
    FTrainTensorId group_ids{};
    FTrainTensorId positions{};
    FTrainTensorId local_cu{};
    FTrainTensorId local_cu_comp{};
    FTrainTensorId global_cu_comp{};
    FTrainTensorId global_start{};
    FTrainTensorId ratio{};
    FTrainTensorId compressor_halo{};
    FTrainThdCompressorCompactFwdOpId operation{};
    Result result{};
};

const ThdCompressorCompactFwdEntry& thdCompressorCompactFwdEntry() {
    static const ThdCompressorCompactFwdEntry entry = [] {
        ThdCompressorCompactFwdEntry entry;
        FTrainPattern pattern = nullptr;
        auto status           = ftrainPatternCreate(&pattern);
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.hidden); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.halo); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.cu_seqlens); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.compact); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.group_ids); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.positions); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.local_cu); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.local_cu_comp); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.global_cu_comp); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.global_start); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.ratio); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.compressor_halo); }
        if (status == FTRAIN_STATUS_SUCCESS) {
            status = ftrainPatternAddThdCompressorCompactFwd(
                pattern, &entry.operation, entry.hidden, entry.halo, entry.cu_seqlens, entry.compact, entry.group_ids,
                entry.positions, entry.local_cu, entry.local_cu_comp, entry.global_cu_comp, entry.global_start,
                entry.ratio, entry.compressor_halo);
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

extern "C" FTrainStatus ftrainThdCompressorCompactFwd(FTrainStorageView hidden, FTrainStorageView halo,
                                                      FTrainStorageView cu_seqlens, FTrainStorageView compact,
                                                      FTrainStorageView group_ids, FTrainStorageView positions,
                                                      FTrainStorageView local_cu, FTrainStorageView local_cu_comp,
                                                      FTrainStorageView global_cu_comp, FTrainStorageView global_start,
                                                      FTrainStorageView ratio, FTrainStorageView compressor_halo,
                                                      FTrainStream stream) {
    ftrain::ScopedTraceRange trace_range{"ftrainThdCompressorCompactFwd"};
    const auto& entry = ftrain::thdCompressorCompactFwdEntry();
    if (!entry.result.isSuccess()) {
        ftrain::setLastResult(entry.result.getStatus(), entry.result.getMessage());
        return entry.result.getStatus();
    }
    FTrainArgs args = nullptr;
    FTrainPlan plan = nullptr;
    auto status     = ftrainArgsCreate(&args, entry.ops);
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.hidden, hidden); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.halo, halo); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.cu_seqlens, cu_seqlens); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.compact, compact); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.group_ids, group_ids); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.positions, positions); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.local_cu, local_cu); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.local_cu_comp, local_cu_comp); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.global_cu_comp, global_cu_comp); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.global_start, global_start); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.ratio, ratio); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.compressor_halo, compressor_halo); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetThdCompressorCompactFwd(args, entry.operation); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPlanCreate(&plan, args); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPlanExecutePrimitive(plan, 0, nullptr, 0, stream); }
    const ftrain::Result failure = status != FTRAIN_STATUS_SUCCESS ? ftrain::getLastResult() : ftrain::Result{};
    if (plan != nullptr) { ftrainPlanDestroy(plan); }
    if (args != nullptr) { ftrainArgsDestroy(args); }
    if (status != FTRAIN_STATUS_SUCCESS) { ftrain::setLastResult(failure.getStatus(), failure.getMessage()); }
    return status;
}
