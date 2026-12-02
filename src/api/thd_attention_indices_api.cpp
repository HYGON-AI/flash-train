// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "flash_train/api.hpp"
#include "flash_train/trace.hpp"
#include "flash_train/flash_train.h"

namespace ftrain {
namespace {
struct ThdAttentionIndicesEntry {
    FTrainOps ops = nullptr;
    FTrainTensorId cu_seqlens{};
    FTrainTensorId cu_unpadded{};
    FTrainTensorId cu_compressed{};
    FTrainTensorId compressed_topk{};
    FTrainTensorId seq_to_rank_row{};
    FTrainTensorId indices{};
    FTrainTensorId topk_length{};
    FTrainTensorId physical_rows{};
    FTrainTensorId padding_mask{};
    FTrainTensorId window_indices{};
    FTrainTensorId global_start{};
    FTrainTensorId window_halo{};
    FTrainTensorId window_size{};
    FTrainTensorId ratio{};
    FTrainTensorId compressed_width{};
    FTrainTensorId sequence_major_rows{};
    FTrainTensorId compressed_rows{};
    FTrainTensorId compressed_base{};
    FTrainTensorId for_indexer_loss{};
    FTrainTensorId compressed_is_sequence_major{};
    FTrainTensorId compressed_topk_is_physical{};
    FTrainTensorId mask_padding_rows{};
    FTrainThdAttentionIndicesOpId operation{};
    Result result{};
};

const ThdAttentionIndicesEntry& thdAttentionIndicesEntry() {
    static const ThdAttentionIndicesEntry entry = [] {
        ThdAttentionIndicesEntry entry;
        FTrainPattern pattern = nullptr;
        auto status           = ftrainPatternCreate(&pattern);
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.cu_seqlens); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.cu_unpadded); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.cu_compressed); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.compressed_topk); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.seq_to_rank_row); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.indices); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.topk_length); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.physical_rows); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.padding_mask); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.window_indices); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.global_start); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.window_halo); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.window_size); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.ratio); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.compressed_width); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.sequence_major_rows); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.compressed_rows); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.compressed_base); }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.for_indexer_loss); }
        if (status == FTRAIN_STATUS_SUCCESS) {
            status = ftrainPatternAddTensor(pattern, &entry.compressed_is_sequence_major);
        }
        if (status == FTRAIN_STATUS_SUCCESS) {
            status = ftrainPatternAddTensor(pattern, &entry.compressed_topk_is_physical);
        }
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &entry.mask_padding_rows); }
        if (status == FTRAIN_STATUS_SUCCESS) {
            status = ftrainPatternAddThdAttentionIndices(
                pattern, &entry.operation, entry.cu_seqlens, entry.cu_unpadded, entry.cu_compressed,
                entry.compressed_topk, entry.seq_to_rank_row, entry.indices, entry.topk_length, entry.physical_rows,
                entry.padding_mask, entry.window_indices, entry.global_start, entry.window_halo, entry.window_size,
                entry.ratio, entry.compressed_width, entry.sequence_major_rows, entry.compressed_rows,
                entry.compressed_base, entry.for_indexer_loss, entry.compressed_is_sequence_major,
                entry.compressed_topk_is_physical, entry.mask_padding_rows);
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

extern "C" FTrainStatus ftrainThdAttentionIndices(
    FTrainStorageView cu_seqlens, FTrainStorageView cu_unpadded, FTrainStorageView cu_compressed,
    FTrainStorageView compressed_topk, FTrainStorageView seq_to_rank_row, FTrainStorageView indices,
    FTrainStorageView topk_length, FTrainStorageView physical_rows, FTrainStorageView padding_mask,
    FTrainStorageView window_indices, FTrainStorageView global_start, FTrainStorageView window_halo,
    FTrainStorageView window_size, FTrainStorageView ratio, FTrainStorageView compressed_width,
    FTrainStorageView sequence_major_rows, FTrainStorageView compressed_rows, FTrainStorageView compressed_base,
    FTrainStorageView for_indexer_loss, FTrainStorageView compressed_is_sequence_major,
    FTrainStorageView compressed_topk_is_physical, FTrainStorageView mask_padding_rows, FTrainStream stream) {
    ftrain::ScopedTraceRange trace_range{"ftrainThdAttentionIndices"};
    const auto& entry = ftrain::thdAttentionIndicesEntry();
    if (!entry.result.isSuccess()) {
        ftrain::setLastResult(entry.result.getStatus(), entry.result.getMessage());
        return entry.result.getStatus();
    }
    FTrainArgs args = nullptr;
    FTrainPlan plan = nullptr;
    auto status     = ftrainArgsCreate(&args, entry.ops);
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.cu_seqlens, cu_seqlens); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.cu_unpadded, cu_unpadded); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.cu_compressed, cu_compressed); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.compressed_topk, compressed_topk); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.seq_to_rank_row, seq_to_rank_row); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.indices, indices); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.topk_length, topk_length); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.physical_rows, physical_rows); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.padding_mask, padding_mask); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.window_indices, window_indices); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.global_start, global_start); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.window_halo, window_halo); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.window_size, window_size); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.ratio, ratio); }
    if (status == FTRAIN_STATUS_SUCCESS) {
        status = ftrainArgsSetTensor(args, entry.compressed_width, compressed_width);
    }
    if (status == FTRAIN_STATUS_SUCCESS) {
        status = ftrainArgsSetTensor(args, entry.sequence_major_rows, sequence_major_rows);
    }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.compressed_rows, compressed_rows); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetTensor(args, entry.compressed_base, compressed_base); }
    if (status == FTRAIN_STATUS_SUCCESS) {
        status = ftrainArgsSetTensor(args, entry.for_indexer_loss, for_indexer_loss);
    }
    if (status == FTRAIN_STATUS_SUCCESS) {
        status = ftrainArgsSetTensor(args, entry.compressed_is_sequence_major, compressed_is_sequence_major);
    }
    if (status == FTRAIN_STATUS_SUCCESS) {
        status = ftrainArgsSetTensor(args, entry.compressed_topk_is_physical, compressed_topk_is_physical);
    }
    if (status == FTRAIN_STATUS_SUCCESS) {
        status = ftrainArgsSetTensor(args, entry.mask_padding_rows, mask_padding_rows);
    }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsSetThdAttentionIndices(args, entry.operation); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPlanCreate(&plan, args); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPlanExecutePrimitive(plan, 0, nullptr, 0, stream); }
    const ftrain::Result failure = status != FTRAIN_STATUS_SUCCESS ? ftrain::getLastResult() : ftrain::Result{};
    if (plan != nullptr) { ftrainPlanDestroy(plan); }
    if (args != nullptr) { ftrainArgsDestroy(args); }
    if (status != FTRAIN_STATUS_SUCCESS) { ftrain::setLastResult(failure.getStatus(), failure.getMessage()); }
    return status;
}
