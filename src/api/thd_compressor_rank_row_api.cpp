// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/api.hpp"
#include "flash_train/trace.hpp"
#include "flash_train/flash_train.h"

namespace ftrain {
namespace {
struct ThdCompressorRankRowEntry {
    FTrainOps ops = nullptr;
    FTrainTensorId cu_seqlens{};
    FTrainTensorId cu_seqlens_comp{};
    FTrainTensorId rank_rows{};
    FTrainTensorId local_rows{};
    FTrainTensorId cp_size{};
    FTrainTensorId ratio{};
    FTrainTensorId compressor_halo{};
    FTrainTensorId capacity{};
    FTrainThdCompressorRankRowOpId operation{};
    Result result{};
};

const ThdCompressorRankRowEntry& thdCompressorRankRowEntry() {
    static const ThdCompressorRankRowEntry entry = [] {
        ThdCompressorRankRowEntry entry;
        FTrainPattern pattern = nullptr;
        auto status           = ftrainPatternCreate(&pattern);
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.cu_seqlens); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.cu_seqlens_comp); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.rank_rows); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.local_rows); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.cp_size); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.ratio); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.compressor_halo); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.capacity); }
        if (status == FTRAIN_STATUS_SUCCESS) {
            status = ftrainPatternAddThdCompressorRankRow(
                pattern, &entry.operation, entry.cu_seqlens, entry.cu_seqlens_comp, entry.rank_rows, entry.local_rows,
                entry.cp_size, entry.ratio, entry.compressor_halo, entry.capacity);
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

extern "C" FTrainStatus ftrainThdCompressorRankRow(FTrainStorageView cu_seqlens, FTrainStorageView cu_seqlens_comp,
                                                   FTrainStorageView rank_rows, FTrainStorageView local_rows,
                                                   FTrainStorageView cp_size, FTrainStorageView ratio,
                                                   FTrainStorageView compressor_halo, FTrainStorageView capacity,
                                                   FTrainStream stream) {
    ftrain::ScopedTraceRange trace_range{"ftrainThdCompressorRankRow"};
    const auto& entry = ftrain::thdCompressorRankRowEntry();
    if (!entry.result.isSuccess()) {
        ftrain::setLastResult(entry.result.getStatus(), entry.result.getMessage());
        return entry.result.getStatus();
    }
    FTrainArgs args = nullptr;
    FTrainPlan plan = nullptr;
    auto status     = ftrainArgsCreate(&args, entry.ops);
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.cu_seqlens, cu_seqlens); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.cu_seqlens_comp, cu_seqlens_comp); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.rank_rows, rank_rows); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.local_rows, local_rows); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.cp_size, cp_size); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.ratio, ratio); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.compressor_halo, compressor_halo); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.capacity, capacity); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetThdCompressorRankRow(args, entry.operation); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPlanCreate(&plan, args); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPlanExecutePrimitive(plan, 0, nullptr, 0, stream); }
    const ftrain::Result failure = status != FTRAIN_STATUS_SUCCESS ? ftrain::getLastResult() : ftrain::Result{};
    if (plan != nullptr) { ftrainPlanDestroy(plan); }
    if (args != nullptr) { ftrainArgsDestroy(args); }
    if (status != FTRAIN_STATUS_SUCCESS) { ftrain::setLastResult(failure.getStatus(), failure.getMessage()); }
    return status;
}
