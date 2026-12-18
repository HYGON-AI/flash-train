// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <type_traits>
#include <string>

#include <flash_train/flash_train.h>

#include "kda_bridge.h"

namespace flash_train_torch {
namespace {
// Adapted operators accept arbitrary tensor ranks and storage dtypes.
// Like GEMM's matrix helper, this only describes contiguous device storage.
FTrainStorageView makeDeviceTensorView(const void* memory, const std::int64_t* dims, std::uint8_t rank,
                                       FTrainNumericType dtype) {
    return FTrainStorageView{const_cast<void*>(memory),    dims, nullptr, rank, dtype,
                             FTRAIN_INDEX_TYPE_CONTINUOUS, false};
}

// Scalar views borrow stack storage only during synchronous argument assembly/configure;
// primitives copy host scalar values before kernels are submitted asynchronously.
FTrainStorageView makeHostScalarView(const void* value, FTrainNumericType dtype) {
    return FTrainStorageView{const_cast<void*>(value), nullptr, nullptr, 0, dtype, FTRAIN_INDEX_TYPE_CONTINUOUS, true};
}

// Only operators with dynamic workspace need a staged query. Execution uses
// the convenience C API, as GEMM does. Query primitive 0, which that API executes.
template<std::uint64_t N, typename AddOperation, typename SetAttributes>
unsigned char queryWorkspace(const FTrainStorageView (&views)[N], AddOperation add_operation,
                             SetAttributes set_attributes, std::uint64_t* bytes) {
    FTrainPattern pattern = nullptr;
    FTrainOps ops         = nullptr;
    FTrainArgs args       = nullptr;
    FTrainPlan plan       = nullptr;
    FTrainTensorId ids[N]{};
    FTrainStatus status = ftrainPatternCreate(&pattern);
    for (std::uint64_t i = 0; i < N && status == FTRAIN_STATUS_SUCCESS; ++i) {
        status = ftrainPatternAddTensor(pattern, &ids[i]);
    }
    if (status == FTRAIN_STATUS_SUCCESS) { status = add_operation(pattern, ids); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainOpsCreate(&ops, pattern); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainArgsCreate(&args, ops); }
    for (std::uint64_t i = 0; i < N && status == FTRAIN_STATUS_SUCCESS; ++i) {
        status = ftrainArgsSetTensor(args, ids[i], views[i]);
    }
    if (status == FTRAIN_STATUS_SUCCESS) { status = set_attributes(args); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPlanCreate(&plan, args); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPlanGetPrimitiveRequiredWorkspaceBytes(plan, 0, bytes); }
    if (plan != nullptr) { ftrainPlanDestroy(plan); }
    if (args != nullptr) { ftrainArgsDestroy(args); }
    if (ops != nullptr) { ftrainOpsDestroy(ops); }
    if (pattern != nullptr) { ftrainPatternDestroy(pattern); }
    // This private query reports only its returned status; cleanup may replace the public TLS result.
    return static_cast<unsigned char>(status);
}
// Keep the configured primitive and its workspace size together across allocation and launch.
template<typename OpId, std::size_t N, typename AddOperation, typename SetAttributes>
unsigned char executeWithWorkspace(const FTrainStorageView (&views)[N], AddOperation add_operation,
                             SetAttributes set_attributes, void* stream,
                                   const std::function<void*(std::uint64_t)>& allocate_workspace) {
    struct Entry {
        FTrainOps ops = nullptr;
        FTrainTensorId ids[N]{};
        OpId operation{};
        FTrainStatus status = FTRAIN_STATUS_SUCCESS;
    };
    const static Entry entry = [add_operation] {
        Entry cached;
        FTrainPattern pattern = nullptr;
        cached.status = ftrainPatternCreate(&pattern);
        for (std::size_t i = 0; i < N && cached.status == FTRAIN_STATUS_SUCCESS; ++i) {
            cached.status = ftrainPatternAddTensor(pattern, &cached.ids[i]);
        }
        if (cached.status == FTRAIN_STATUS_SUCCESS) {
            cached.status = add_operation(pattern, &cached.operation, cached.ids);
        }
        if (cached.status == FTRAIN_STATUS_SUCCESS) cached.status = ftrainOpsCreate(&cached.ops, pattern);
        if (pattern) ftrainPatternDestroy(pattern);
        return cached;
    }();
    if (entry.status != FTRAIN_STATUS_SUCCESS) { return static_cast<unsigned char>(entry.status); }

    FTrainArgs args = nullptr;
    FTrainPlan plan = nullptr;
    auto status = ftrainArgsCreate(&args, entry.ops);
    for (std::size_t i = 0; i < N && status == FTRAIN_STATUS_SUCCESS; ++i) {
        status = ftrainArgsSetTensor(args, entry.ids[i], views[i]);
    }
    if (status == FTRAIN_STATUS_SUCCESS) { status = set_attributes(args, entry.operation); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPlanCreate(&plan, args); }
    if (args) { ftrainArgsDestroy(args); }
    const std::unique_ptr<std::remove_pointer_t<FTrainPlan>, decltype(&ftrainPlanDestroy)> owned(plan,
                                                                                               ftrainPlanDestroy);
    if (status != FTRAIN_STATUS_SUCCESS) { return static_cast<unsigned char>(status); }

    std::uint64_t bytes = 0;
    status = ftrainPlanGetPrimitiveRequiredWorkspaceBytes(plan, 0, &bytes);
    if (status != FTRAIN_STATUS_SUCCESS) { return static_cast<unsigned char>(status); }
    void* workspace = bytes ? allocate_workspace(bytes) : nullptr;
    return static_cast<unsigned char>(
        ftrainPlanExecutePrimitive(plan, 0, workspace, bytes, static_cast<FTrainStream>(stream)));
}

}  // namespace

std::uint8_t numericTypeCodeFp32() { return FTRAIN_NUMERIC_TYPE_FP32; }
std::uint8_t numericTypeCodeFp16() { return FTRAIN_NUMERIC_TYPE_FP16; }
std::uint8_t numericTypeCodeBf16() { return FTRAIN_NUMERIC_TYPE_BF16; }
std::uint8_t numericTypeCodeInt32() { return FTRAIN_NUMERIC_TYPE_INT32; }

unsigned char callSparseIndexerPredict(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                       std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                       std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
                                       const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type,
                                       const void* topk_indices_data, const std::int64_t* topk_indices_dims,
                                       std::uint8_t topk_indices_rank, const void* predict_data,
                                       const std::int64_t* predict_dims, std::uint8_t predict_rank, double sm_scale,
                                       bool topk_indices_global, void* workspace, std::uint64_t workspace_bytes,
                                       void* stream, std::uint8_t compute_type) {
    const float sm_scale_storage                   = static_cast<float>(sm_scale);
    const std::uint8_t topk_indices_global_storage = static_cast<std::uint8_t>(topk_indices_global);
    return static_cast<unsigned char>(ftrainSparseIndexerPredict(
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(w_data, w_dims, w_rank, static_cast<FTrainNumericType>(w_type)),
        makeDeviceTensorView(topk_indices_data, topk_indices_dims, topk_indices_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(predict_data, predict_dims, predict_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&topk_indices_global_storage, FTRAIN_NUMERIC_TYPE_UINT8),
        static_cast<FTrainNumericType>(compute_type), workspace, workspace_bytes, static_cast<FTrainStream>(stream)));
}

unsigned char querySparseIndexerPredict(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                        std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                        std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
                                        const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type,
                                        const void* topk_indices_data, const std::int64_t* topk_indices_dims,
                                        std::uint8_t topk_indices_rank, const void* predict_data,
                                        const std::int64_t* predict_dims, std::uint8_t predict_rank, double sm_scale,
                                        bool topk_indices_global, std::uint64_t* workspace_bytes,
                                        std::uint8_t compute_type) {
    const float sm_scale_storage                   = static_cast<float>(sm_scale);
    const std::uint8_t topk_indices_global_storage = static_cast<std::uint8_t>(topk_indices_global);
    const FTrainStorageView views[]{
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(w_data, w_dims, w_rank, static_cast<FTrainNumericType>(w_type)),
        makeDeviceTensorView(topk_indices_data, topk_indices_dims, topk_indices_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(predict_data, predict_dims, predict_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&topk_indices_global_storage, FTRAIN_NUMERIC_TYPE_UINT8)};
    FTrainSparseIndexerPredictOpId operation{};
    return queryWorkspace(
        views,
        [&](FTrainPattern pattern, const auto& ids) {
            return ftrainPatternAddSparseIndexerPredict(pattern, &operation, ids[0], ids[1], ids[2], ids[3], ids[4],
                                                        ids[5], ids[6]);
        },
        [&](FTrainArgs args) {
            return ftrainArgsSetSparseIndexerPredict(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        workspace_bytes);
}

unsigned char callIndexerFwd(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type,
                             const void* k_data, const std::int64_t* k_dims, std::uint8_t k_rank, std::uint8_t k_type,
                             const void* w_data, const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type,
                             const void* scores_data, const std::int64_t* scores_dims, std::uint8_t scores_rank,
                             int64_t ratio, double sm_scale, void* workspace, std::uint64_t workspace_bytes,
                             void* stream, std::uint8_t compute_type) {
    const std::int64_t ratio_storage = ratio;
    const float sm_scale_storage     = static_cast<float>(sm_scale);
    return static_cast<unsigned char>(ftrainIndexerFwd(
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(w_data, w_dims, w_rank, static_cast<FTrainNumericType>(w_type)),
        makeDeviceTensorView(scores_data, scores_dims, scores_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32), static_cast<FTrainNumericType>(compute_type),
        workspace, workspace_bytes, static_cast<FTrainStream>(stream)));
}

unsigned char queryIndexerFwd(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type,
                              const void* k_data, const std::int64_t* k_dims, std::uint8_t k_rank, std::uint8_t k_type,
                              const void* w_data, const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type,
                              const void* scores_data, const std::int64_t* scores_dims, std::uint8_t scores_rank,
                              int64_t ratio, double sm_scale, std::uint64_t* workspace_bytes,
                              std::uint8_t compute_type) {
    const std::int64_t ratio_storage = ratio;
    const float sm_scale_storage     = static_cast<float>(sm_scale);
    const FTrainStorageView views[]{
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(w_data, w_dims, w_rank, static_cast<FTrainNumericType>(w_type)),
        makeDeviceTensorView(scores_data, scores_dims, scores_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32)};
    FTrainIndexerFwdOpId operation{};
    return queryWorkspace(
        views,
        [&](FTrainPattern pattern, const auto& ids) {
            return ftrainPatternAddIndexerFwd(pattern, &operation, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5]);
        },
        [&](FTrainArgs args) {
            return ftrainArgsSetIndexerFwd(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        workspace_bytes);
}

unsigned char callIndexerFwdThd(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* k_data,
    const std::int64_t* k_dims, std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
    const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type, const void* cu_seqlens_q_data,
    const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank, const void* cu_seqlens_kv_data,
    const std::int64_t* cu_seqlens_kv_dims, std::uint8_t cu_seqlens_kv_rank, const void* q_causal_offsets_data,
    const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank, const void* scores_data,
    const std::int64_t* scores_dims, std::uint8_t scores_rank, int64_t ratio, double sm_scale, int64_t max_seqlen_kv,
    void* workspace, std::uint64_t workspace_bytes, void* stream, std::uint8_t compute_type) {
    const std::int64_t ratio_storage         = ratio;
    const float sm_scale_storage             = static_cast<float>(sm_scale);
    const std::int64_t max_seqlen_kv_storage = max_seqlen_kv;
    return static_cast<unsigned char>(ftrainIndexerFwdThd(
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(w_data, w_dims, w_rank, static_cast<FTrainNumericType>(w_type)),
        makeDeviceTensorView(cu_seqlens_q_data, cu_seqlens_q_dims, cu_seqlens_q_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(cu_seqlens_kv_data, cu_seqlens_kv_dims, cu_seqlens_kv_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(q_causal_offsets_data, q_causal_offsets_dims, q_causal_offsets_rank,
                             FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(scores_data, scores_dims, scores_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&max_seqlen_kv_storage, FTRAIN_NUMERIC_TYPE_INT64),
        static_cast<FTrainNumericType>(compute_type), workspace, workspace_bytes, static_cast<FTrainStream>(stream)));
}

unsigned char queryIndexerFwdThd(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* k_data,
    const std::int64_t* k_dims, std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
    const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type, const void* cu_seqlens_q_data,
    const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank, const void* cu_seqlens_kv_data,
    const std::int64_t* cu_seqlens_kv_dims, std::uint8_t cu_seqlens_kv_rank, const void* q_causal_offsets_data,
    const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank, const void* scores_data,
    const std::int64_t* scores_dims, std::uint8_t scores_rank, int64_t ratio, double sm_scale, int64_t max_seqlen_kv,
    std::uint64_t* workspace_bytes, std::uint8_t compute_type) {
    const std::int64_t ratio_storage         = ratio;
    const float sm_scale_storage             = static_cast<float>(sm_scale);
    const std::int64_t max_seqlen_kv_storage = max_seqlen_kv;
    const FTrainStorageView views[]{
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(w_data, w_dims, w_rank, static_cast<FTrainNumericType>(w_type)),
        makeDeviceTensorView(cu_seqlens_q_data, cu_seqlens_q_dims, cu_seqlens_q_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(cu_seqlens_kv_data, cu_seqlens_kv_dims, cu_seqlens_kv_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(q_causal_offsets_data, q_causal_offsets_dims, q_causal_offsets_rank,
                             FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(scores_data, scores_dims, scores_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&max_seqlen_kv_storage, FTRAIN_NUMERIC_TYPE_INT64)};
    FTrainIndexerFwdThdOpId operation{};
    return queryWorkspace(
        views,
        [&](FTrainPattern pattern, const auto& ids) {
            return ftrainPatternAddIndexerFwdThd(pattern, &operation, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5],
                                                 ids[6], ids[7], ids[8], ids[9]);
        },
        [&](FTrainArgs args) {
            return ftrainArgsSetIndexerFwdThd(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        workspace_bytes);
}

unsigned char callDenseIndexerScore(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                    std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                    std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
                                    const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type,
                                    const void* out_data, const std::int64_t* out_dims, std::uint8_t out_rank,
                                    const void* denom_data, const std::int64_t* denom_dims, std::uint8_t denom_rank,
                                    int64_t ratio, double sm_scale, void* workspace, std::uint64_t workspace_bytes,
                                    void* stream, std::uint8_t compute_type) {
    const std::int64_t ratio_storage = ratio;
    const float sm_scale_storage     = static_cast<float>(sm_scale);
    return static_cast<unsigned char>(ftrainDenseIndexerScore(
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(w_data, w_dims, w_rank, static_cast<FTrainNumericType>(w_type)),
        makeDeviceTensorView(out_data, out_dims, out_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(denom_data, denom_dims, denom_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32), static_cast<FTrainNumericType>(compute_type),
        workspace, workspace_bytes, static_cast<FTrainStream>(stream)));
}

unsigned char queryDenseIndexerScore(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                     std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                     std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
                                     const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type,
                                     const void* out_data, const std::int64_t* out_dims, std::uint8_t out_rank,
                                     const void* denom_data, const std::int64_t* denom_dims, std::uint8_t denom_rank,
                                     int64_t ratio, double sm_scale, std::uint64_t* workspace_bytes,
                                     std::uint8_t compute_type) {
    const std::int64_t ratio_storage = ratio;
    const float sm_scale_storage     = static_cast<float>(sm_scale);
    const FTrainStorageView views[]{
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(w_data, w_dims, w_rank, static_cast<FTrainNumericType>(w_type)),
        makeDeviceTensorView(out_data, out_dims, out_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(denom_data, denom_dims, denom_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32)};
    FTrainDenseIndexerScoreOpId operation{};
    return queryWorkspace(
        views,
        [&](FTrainPattern pattern, const auto& ids) {
            return ftrainPatternAddDenseIndexerScore(pattern, &operation, ids[0], ids[1], ids[2], ids[3], ids[4],
                                                     ids[5], ids[6]);
        },
        [&](FTrainArgs args) {
            return ftrainArgsSetDenseIndexerScore(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        workspace_bytes);
}

unsigned char callDenseIndexerScoreThd(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* k_data,
    const std::int64_t* k_dims, std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
    const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type, const void* cu_seqlens_q_data,
    const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank, const void* cu_seqlens_kv_data,
    const std::int64_t* cu_seqlens_kv_dims, std::uint8_t cu_seqlens_kv_rank, const void* q_causal_offsets_data,
    const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank, const void* out_data,
    const std::int64_t* out_dims, std::uint8_t out_rank, const void* denom_data, const std::int64_t* denom_dims,
    std::uint8_t denom_rank, int64_t ratio, double sm_scale, int64_t max_seqlen_kv, void* workspace,
    std::uint64_t workspace_bytes, void* stream, std::uint8_t compute_type) {
    const std::int64_t ratio_storage         = ratio;
    const float sm_scale_storage             = static_cast<float>(sm_scale);
    const std::int64_t max_seqlen_kv_storage = max_seqlen_kv;
    return static_cast<unsigned char>(ftrainDenseIndexerScoreThd(
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(w_data, w_dims, w_rank, static_cast<FTrainNumericType>(w_type)),
        makeDeviceTensorView(cu_seqlens_q_data, cu_seqlens_q_dims, cu_seqlens_q_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(cu_seqlens_kv_data, cu_seqlens_kv_dims, cu_seqlens_kv_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(q_causal_offsets_data, q_causal_offsets_dims, q_causal_offsets_rank,
                             FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(out_data, out_dims, out_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(denom_data, denom_dims, denom_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&max_seqlen_kv_storage, FTRAIN_NUMERIC_TYPE_INT64),
        static_cast<FTrainNumericType>(compute_type), workspace, workspace_bytes, static_cast<FTrainStream>(stream)));
}

unsigned char queryDenseIndexerScoreThd(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* k_data,
    const std::int64_t* k_dims, std::uint8_t k_rank, std::uint8_t k_type, const void* w_data,
    const std::int64_t* w_dims, std::uint8_t w_rank, std::uint8_t w_type, const void* cu_seqlens_q_data,
    const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank, const void* cu_seqlens_kv_data,
    const std::int64_t* cu_seqlens_kv_dims, std::uint8_t cu_seqlens_kv_rank, const void* q_causal_offsets_data,
    const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank, const void* out_data,
    const std::int64_t* out_dims, std::uint8_t out_rank, const void* denom_data, const std::int64_t* denom_dims,
    std::uint8_t denom_rank, int64_t ratio, double sm_scale, int64_t max_seqlen_kv, std::uint64_t* workspace_bytes,
    std::uint8_t compute_type) {
    const std::int64_t ratio_storage         = ratio;
    const float sm_scale_storage             = static_cast<float>(sm_scale);
    const std::int64_t max_seqlen_kv_storage = max_seqlen_kv;
    const FTrainStorageView views[]{
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(w_data, w_dims, w_rank, static_cast<FTrainNumericType>(w_type)),
        makeDeviceTensorView(cu_seqlens_q_data, cu_seqlens_q_dims, cu_seqlens_q_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(cu_seqlens_kv_data, cu_seqlens_kv_dims, cu_seqlens_kv_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(q_causal_offsets_data, q_causal_offsets_dims, q_causal_offsets_rank,
                             FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(out_data, out_dims, out_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(denom_data, denom_dims, denom_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&max_seqlen_kv_storage, FTRAIN_NUMERIC_TYPE_INT64)};
    FTrainDenseIndexerScoreThdOpId operation{};
    return queryWorkspace(
        views,
        [&](FTrainPattern pattern, const auto& ids) {
            return ftrainPatternAddDenseIndexerScoreThd(pattern, &operation, ids[0], ids[1], ids[2], ids[3], ids[4],
                                                        ids[5], ids[6], ids[7], ids[8], ids[9], ids[10]);
        },
        [&](FTrainArgs args) {
            return ftrainArgsSetDenseIndexerScoreThd(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        workspace_bytes);
}

unsigned char callSparseAttnFwd(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                std::uint8_t q_type, const void* kv_data, const std::int64_t* kv_dims,
                                std::uint8_t kv_rank, std::uint8_t kv_type, const void* attn_sink_data,
                                const std::int64_t* attn_sink_dims, std::uint8_t attn_sink_rank,
                                const void* topk_indices_data, const std::int64_t* topk_indices_dims,
                                std::uint8_t topk_indices_rank, const void* topk_length_data,
                                const std::int64_t* topk_length_dims, std::uint8_t topk_length_rank,
                                const void* out_data, const std::int64_t* out_dims, std::uint8_t out_rank,
                                std::uint8_t out_type, const void* lse_data, const std::int64_t* lse_dims,
                                std::uint8_t lse_rank, double softmax_scale, void* workspace,
                                std::uint64_t workspace_bytes, void* stream, std::uint8_t compute_type) {
    const float softmax_scale_storage = static_cast<float>(softmax_scale);
    return static_cast<unsigned char>(ftrainSparseAttnFwd(
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(kv_data, kv_dims, kv_rank, static_cast<FTrainNumericType>(kv_type)),
        makeDeviceTensorView(attn_sink_data, attn_sink_dims, attn_sink_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(topk_indices_data, topk_indices_dims, topk_indices_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(topk_length_data, topk_length_dims, topk_length_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(out_data, out_dims, out_rank, static_cast<FTrainNumericType>(out_type)),
        makeDeviceTensorView(lse_data, lse_dims, lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&softmax_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        static_cast<FTrainNumericType>(compute_type), workspace, workspace_bytes, static_cast<FTrainStream>(stream)));
}

unsigned char querySparseAttnFwd(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                 std::uint8_t q_type, const void* kv_data, const std::int64_t* kv_dims,
                                 std::uint8_t kv_rank, std::uint8_t kv_type, const void* attn_sink_data,
                                 const std::int64_t* attn_sink_dims, std::uint8_t attn_sink_rank,
                                 const void* topk_indices_data, const std::int64_t* topk_indices_dims,
                                 std::uint8_t topk_indices_rank, const void* topk_length_data,
                                 const std::int64_t* topk_length_dims, std::uint8_t topk_length_rank,
                                 const void* out_data, const std::int64_t* out_dims, std::uint8_t out_rank,
                                 std::uint8_t out_type, const void* lse_data, const std::int64_t* lse_dims,
                                 std::uint8_t lse_rank, double softmax_scale, std::uint64_t* workspace_bytes,
                                 std::uint8_t compute_type) {
    const float softmax_scale_storage = static_cast<float>(softmax_scale);
    const FTrainStorageView views[]{
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(kv_data, kv_dims, kv_rank, static_cast<FTrainNumericType>(kv_type)),
        makeDeviceTensorView(attn_sink_data, attn_sink_dims, attn_sink_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(topk_indices_data, topk_indices_dims, topk_indices_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(topk_length_data, topk_length_dims, topk_length_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(out_data, out_dims, out_rank, static_cast<FTrainNumericType>(out_type)),
        makeDeviceTensorView(lse_data, lse_dims, lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&softmax_scale_storage, FTRAIN_NUMERIC_TYPE_FP32)};
    FTrainSparseAttnFwdOpId operation{};
    return queryWorkspace(
        views,
        [&](FTrainPattern pattern, const auto& ids) {
            return ftrainPatternAddSparseAttnFwd(pattern, &operation, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5],
                                                 ids[6], ids[7]);
        },
        [&](FTrainArgs args) {
            return ftrainArgsSetSparseAttnFwd(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        workspace_bytes);
}

unsigned char callSparseAttnFwdIndexer(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* kv_data,
    const std::int64_t* kv_dims, std::uint8_t kv_rank, std::uint8_t kv_type, const void* attn_sink_data,
    const std::int64_t* attn_sink_dims, std::uint8_t attn_sink_rank, const void* topk_indices_data,
    const std::int64_t* topk_indices_dims, std::uint8_t topk_indices_rank, const void* topk_length_data,
    const std::int64_t* topk_length_dims, std::uint8_t topk_length_rank, const void* out_data,
    const std::int64_t* out_dims, std::uint8_t out_rank, std::uint8_t out_type, const void* max_logits_data,
    const std::int64_t* max_logits_dims, std::uint8_t max_logits_rank, const void* lse_data,
    const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* lse_indexer_data,
    const std::int64_t* lse_indexer_dims, std::uint8_t lse_indexer_rank, double softmax_scale, int64_t indexer_topk,
    void* workspace, std::uint64_t workspace_bytes, void* stream, std::uint8_t compute_type) {
    const float softmax_scale_storage       = static_cast<float>(softmax_scale);
    const std::int64_t indexer_topk_storage = indexer_topk;
    return static_cast<unsigned char>(ftrainSparseAttnFwdIndexer(
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(kv_data, kv_dims, kv_rank, static_cast<FTrainNumericType>(kv_type)),
        makeDeviceTensorView(attn_sink_data, attn_sink_dims, attn_sink_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(topk_indices_data, topk_indices_dims, topk_indices_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(topk_length_data, topk_length_dims, topk_length_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(out_data, out_dims, out_rank, static_cast<FTrainNumericType>(out_type)),
        makeDeviceTensorView(max_logits_data, max_logits_dims, max_logits_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(lse_data, lse_dims, lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(lse_indexer_data, lse_indexer_dims, lse_indexer_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&softmax_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&indexer_topk_storage, FTRAIN_NUMERIC_TYPE_INT64),
        static_cast<FTrainNumericType>(compute_type), workspace, workspace_bytes, static_cast<FTrainStream>(stream)));
}

unsigned char querySparseAttnFwdIndexer(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* kv_data,
    const std::int64_t* kv_dims, std::uint8_t kv_rank, std::uint8_t kv_type, const void* attn_sink_data,
    const std::int64_t* attn_sink_dims, std::uint8_t attn_sink_rank, const void* topk_indices_data,
    const std::int64_t* topk_indices_dims, std::uint8_t topk_indices_rank, const void* topk_length_data,
    const std::int64_t* topk_length_dims, std::uint8_t topk_length_rank, const void* out_data,
    const std::int64_t* out_dims, std::uint8_t out_rank, std::uint8_t out_type, const void* max_logits_data,
    const std::int64_t* max_logits_dims, std::uint8_t max_logits_rank, const void* lse_data,
    const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* lse_indexer_data,
    const std::int64_t* lse_indexer_dims, std::uint8_t lse_indexer_rank, double softmax_scale, int64_t indexer_topk,
    std::uint64_t* workspace_bytes, std::uint8_t compute_type) {
    const float softmax_scale_storage       = static_cast<float>(softmax_scale);
    const std::int64_t indexer_topk_storage = indexer_topk;
    const FTrainStorageView views[]{
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(kv_data, kv_dims, kv_rank, static_cast<FTrainNumericType>(kv_type)),
        makeDeviceTensorView(attn_sink_data, attn_sink_dims, attn_sink_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(topk_indices_data, topk_indices_dims, topk_indices_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(topk_length_data, topk_length_dims, topk_length_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(out_data, out_dims, out_rank, static_cast<FTrainNumericType>(out_type)),
        makeDeviceTensorView(max_logits_data, max_logits_dims, max_logits_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(lse_data, lse_dims, lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(lse_indexer_data, lse_indexer_dims, lse_indexer_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&softmax_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&indexer_topk_storage, FTRAIN_NUMERIC_TYPE_INT64)};
    FTrainSparseAttnFwdIndexerOpId operation{};
    return queryWorkspace(
        views,
        [&](FTrainPattern pattern, const auto& ids) {
            return ftrainPatternAddSparseAttnFwdIndexer(pattern, &operation, ids[0], ids[1], ids[2], ids[3], ids[4],
                                                        ids[5], ids[6], ids[7], ids[8], ids[9], ids[10]);
        },
        [&](FTrainArgs args) {
            return ftrainArgsSetSparseAttnFwdIndexer(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        workspace_bytes);
}

unsigned char callSparseAttnBwd(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* kv_data,
    const std::int64_t* kv_dims, std::uint8_t kv_rank, std::uint8_t kv_type, const void* out_data,
    const std::int64_t* out_dims, std::uint8_t out_rank, std::uint8_t out_type, const void* dout_data,
    const std::int64_t* dout_dims, std::uint8_t dout_rank, std::uint8_t dout_type, const void* lse_data,
    const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* attn_sink_data, const std::int64_t* attn_sink_dims,
    std::uint8_t attn_sink_rank, const void* topk_indices_data, const std::int64_t* topk_indices_dims,
    std::uint8_t topk_indices_rank, const void* topk_length_data, const std::int64_t* topk_length_dims,
    std::uint8_t topk_length_rank, const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank,
    std::uint8_t dq_type, const void* dkv_data, const std::int64_t* dkv_dims, std::uint8_t dkv_rank,
    std::uint8_t dkv_type, const void* dsink_data, const std::int64_t* dsink_dims, std::uint8_t dsink_rank,
    double softmax_scale, void* workspace, std::uint64_t workspace_bytes, void* stream, std::uint8_t compute_type) {
    const float softmax_scale_storage = static_cast<float>(softmax_scale);
    return static_cast<unsigned char>(ftrainSparseAttnBwd(
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(kv_data, kv_dims, kv_rank, static_cast<FTrainNumericType>(kv_type)),
        makeDeviceTensorView(out_data, out_dims, out_rank, static_cast<FTrainNumericType>(out_type)),
        makeDeviceTensorView(dout_data, dout_dims, dout_rank, static_cast<FTrainNumericType>(dout_type)),
        makeDeviceTensorView(lse_data, lse_dims, lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(attn_sink_data, attn_sink_dims, attn_sink_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(topk_indices_data, topk_indices_dims, topk_indices_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(topk_length_data, topk_length_dims, topk_length_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(dq_data, dq_dims, dq_rank, static_cast<FTrainNumericType>(dq_type)),
        makeDeviceTensorView(dkv_data, dkv_dims, dkv_rank, static_cast<FTrainNumericType>(dkv_type)),
        makeDeviceTensorView(dsink_data, dsink_dims, dsink_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&softmax_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        static_cast<FTrainNumericType>(compute_type), workspace, workspace_bytes, static_cast<FTrainStream>(stream)));
}

unsigned char querySparseAttnBwd(
    const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank, std::uint8_t q_type, const void* kv_data,
    const std::int64_t* kv_dims, std::uint8_t kv_rank, std::uint8_t kv_type, const void* out_data,
    const std::int64_t* out_dims, std::uint8_t out_rank, std::uint8_t out_type, const void* dout_data,
    const std::int64_t* dout_dims, std::uint8_t dout_rank, std::uint8_t dout_type, const void* lse_data,
    const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* attn_sink_data, const std::int64_t* attn_sink_dims,
    std::uint8_t attn_sink_rank, const void* topk_indices_data, const std::int64_t* topk_indices_dims,
    std::uint8_t topk_indices_rank, const void* topk_length_data, const std::int64_t* topk_length_dims,
    std::uint8_t topk_length_rank, const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank,
    std::uint8_t dq_type, const void* dkv_data, const std::int64_t* dkv_dims, std::uint8_t dkv_rank,
    std::uint8_t dkv_type, const void* dsink_data, const std::int64_t* dsink_dims, std::uint8_t dsink_rank,
    double softmax_scale, std::uint64_t* workspace_bytes, std::uint8_t compute_type) {
    const float softmax_scale_storage = static_cast<float>(softmax_scale);
    const FTrainStorageView views[]{
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(kv_data, kv_dims, kv_rank, static_cast<FTrainNumericType>(kv_type)),
        makeDeviceTensorView(out_data, out_dims, out_rank, static_cast<FTrainNumericType>(out_type)),
        makeDeviceTensorView(dout_data, dout_dims, dout_rank, static_cast<FTrainNumericType>(dout_type)),
        makeDeviceTensorView(lse_data, lse_dims, lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(attn_sink_data, attn_sink_dims, attn_sink_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(topk_indices_data, topk_indices_dims, topk_indices_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(topk_length_data, topk_length_dims, topk_length_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(dq_data, dq_dims, dq_rank, static_cast<FTrainNumericType>(dq_type)),
        makeDeviceTensorView(dkv_data, dkv_dims, dkv_rank, static_cast<FTrainNumericType>(dkv_type)),
        makeDeviceTensorView(dsink_data, dsink_dims, dsink_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&softmax_scale_storage, FTRAIN_NUMERIC_TYPE_FP32)};
    FTrainSparseAttnBwdOpId operation{};
    return queryWorkspace(
        views,
        [&](FTrainPattern pattern, const auto& ids) {
            return ftrainPatternAddSparseAttnBwd(pattern, &operation, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5],
                                                 ids[6], ids[7], ids[8], ids[9], ids[10], ids[11]);
        },
        [&](FTrainArgs args) {
            return ftrainArgsSetSparseAttnBwd(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        workspace_bytes);
}

unsigned char callDenseAttnScore(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                 std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                 std::uint8_t k_rank, std::uint8_t k_type, const void* lse_data,
                                 const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* out_data,
                                 const std::int64_t* out_dims, std::uint8_t out_rank, const void* denom_data,
                                 const std::int64_t* denom_dims, std::uint8_t denom_rank, int64_t ratio,
                                 double softmax_scale, void* workspace, std::uint64_t workspace_bytes, void* stream,
                                 std::uint8_t compute_type) {
    const std::int64_t ratio_storage  = ratio;
    const float softmax_scale_storage = static_cast<float>(softmax_scale);
    return static_cast<unsigned char>(ftrainDenseAttnScore(
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(lse_data, lse_dims, lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(out_data, out_dims, out_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(denom_data, denom_dims, denom_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&softmax_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        static_cast<FTrainNumericType>(compute_type), workspace, workspace_bytes, static_cast<FTrainStream>(stream)));
}

unsigned char queryDenseAttnScore(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                  std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                  std::uint8_t k_rank, std::uint8_t k_type, const void* lse_data,
                                  const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* out_data,
                                  const std::int64_t* out_dims, std::uint8_t out_rank, const void* denom_data,
                                  const std::int64_t* denom_dims, std::uint8_t denom_rank, int64_t ratio,
                                  double softmax_scale, std::uint64_t* workspace_bytes, std::uint8_t compute_type) {
    const std::int64_t ratio_storage  = ratio;
    const float softmax_scale_storage = static_cast<float>(softmax_scale);
    const FTrainStorageView views[]{
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(lse_data, lse_dims, lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(out_data, out_dims, out_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(denom_data, denom_dims, denom_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&softmax_scale_storage, FTRAIN_NUMERIC_TYPE_FP32)};
    FTrainDenseAttnScoreOpId operation{};
    return queryWorkspace(
        views,
        [&](FTrainPattern pattern, const auto& ids) {
            return ftrainPatternAddDenseAttnScore(pattern, &operation, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5],
                                                  ids[6]);
        },
        [&](FTrainArgs args) {
            return ftrainArgsSetDenseAttnScore(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        workspace_bytes);
}

unsigned char callDenseAttnScoreThd(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                    std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                    std::uint8_t k_rank, std::uint8_t k_type, const void* lse_data,
                                    const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* cu_seqlens_q_data,
                                    const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank,
                                    const void* cu_seqlens_kv_data, const std::int64_t* cu_seqlens_kv_dims,
                                    std::uint8_t cu_seqlens_kv_rank, const void* q_causal_offsets_data,
                                    const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank,
                                    const void* out_data, const std::int64_t* out_dims, std::uint8_t out_rank,
                                    const void* denom_data, const std::int64_t* denom_dims, std::uint8_t denom_rank,
                                    int64_t ratio, double softmax_scale, int64_t max_seqlen_kv, void* workspace,
                                    std::uint64_t workspace_bytes, void* stream, std::uint8_t compute_type) {
    const std::int64_t ratio_storage         = ratio;
    const float softmax_scale_storage        = static_cast<float>(softmax_scale);
    const std::int64_t max_seqlen_kv_storage = max_seqlen_kv;
    return static_cast<unsigned char>(ftrainDenseAttnScoreThd(
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(lse_data, lse_dims, lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(cu_seqlens_q_data, cu_seqlens_q_dims, cu_seqlens_q_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(cu_seqlens_kv_data, cu_seqlens_kv_dims, cu_seqlens_kv_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(q_causal_offsets_data, q_causal_offsets_dims, q_causal_offsets_rank,
                             FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(out_data, out_dims, out_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(denom_data, denom_dims, denom_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&softmax_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&max_seqlen_kv_storage, FTRAIN_NUMERIC_TYPE_INT64),
        static_cast<FTrainNumericType>(compute_type), workspace, workspace_bytes, static_cast<FTrainStream>(stream)));
}

unsigned char queryDenseAttnScoreThd(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                     std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                     std::uint8_t k_rank, std::uint8_t k_type, const void* lse_data,
                                     const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* cu_seqlens_q_data,
                                     const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank,
                                     const void* cu_seqlens_kv_data, const std::int64_t* cu_seqlens_kv_dims,
                                     std::uint8_t cu_seqlens_kv_rank, const void* q_causal_offsets_data,
                                     const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank,
                                     const void* out_data, const std::int64_t* out_dims, std::uint8_t out_rank,
                                     const void* denom_data, const std::int64_t* denom_dims, std::uint8_t denom_rank,
                                     int64_t ratio, double softmax_scale, int64_t max_seqlen_kv,
                                     std::uint64_t* workspace_bytes, std::uint8_t compute_type) {
    const std::int64_t ratio_storage         = ratio;
    const float softmax_scale_storage        = static_cast<float>(softmax_scale);
    const std::int64_t max_seqlen_kv_storage = max_seqlen_kv;
    const FTrainStorageView views[]{
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(lse_data, lse_dims, lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(cu_seqlens_q_data, cu_seqlens_q_dims, cu_seqlens_q_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(cu_seqlens_kv_data, cu_seqlens_kv_dims, cu_seqlens_kv_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(q_causal_offsets_data, q_causal_offsets_dims, q_causal_offsets_rank,
                             FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(out_data, out_dims, out_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(denom_data, denom_dims, denom_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&softmax_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&max_seqlen_kv_storage, FTRAIN_NUMERIC_TYPE_INT64)};
    FTrainDenseAttnScoreThdOpId operation{};
    return queryWorkspace(
        views,
        [&](FTrainPattern pattern, const auto& ids) {
            return ftrainPatternAddDenseAttnScoreThd(pattern, &operation, ids[0], ids[1], ids[2], ids[3], ids[4],
                                                     ids[5], ids[6], ids[7], ids[8], ids[9], ids[10]);
        },
        [&](FTrainArgs args) {
            return ftrainArgsSetDenseAttnScoreThd(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        workspace_bytes);
}

unsigned char callSparseAttnTarget(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                   std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                   std::uint8_t k_rank, std::uint8_t k_type, const void* lse_data,
                                   const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* topk_indices_data,
                                   const std::int64_t* topk_indices_dims, std::uint8_t topk_indices_rank,
                                   const void* target_data, const std::int64_t* target_dims, std::uint8_t target_rank,
                                   double softmax_scale, bool topk_indices_global, void* workspace,
                                   std::uint64_t workspace_bytes, void* stream, std::uint8_t compute_type) {
    const float softmax_scale_storage              = static_cast<float>(softmax_scale);
    const std::uint8_t topk_indices_global_storage = static_cast<std::uint8_t>(topk_indices_global);
    return static_cast<unsigned char>(ftrainSparseAttnTarget(
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(lse_data, lse_dims, lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(topk_indices_data, topk_indices_dims, topk_indices_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(target_data, target_dims, target_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&softmax_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&topk_indices_global_storage, FTRAIN_NUMERIC_TYPE_UINT8),
        static_cast<FTrainNumericType>(compute_type), workspace, workspace_bytes, static_cast<FTrainStream>(stream)));
}

unsigned char querySparseAttnTarget(const void* q_data, const std::int64_t* q_dims, std::uint8_t q_rank,
                                    std::uint8_t q_type, const void* k_data, const std::int64_t* k_dims,
                                    std::uint8_t k_rank, std::uint8_t k_type, const void* lse_data,
                                    const std::int64_t* lse_dims, std::uint8_t lse_rank, const void* topk_indices_data,
                                    const std::int64_t* topk_indices_dims, std::uint8_t topk_indices_rank,
                                    const void* target_data, const std::int64_t* target_dims, std::uint8_t target_rank,
                                    double softmax_scale, bool topk_indices_global, std::uint64_t* workspace_bytes,
                                    std::uint8_t compute_type) {
    const float softmax_scale_storage              = static_cast<float>(softmax_scale);
    const std::uint8_t topk_indices_global_storage = static_cast<std::uint8_t>(topk_indices_global);
    const FTrainStorageView views[]{
        makeDeviceTensorView(q_data, q_dims, q_rank, static_cast<FTrainNumericType>(q_type)),
        makeDeviceTensorView(k_data, k_dims, k_rank, static_cast<FTrainNumericType>(k_type)),
        makeDeviceTensorView(lse_data, lse_dims, lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(topk_indices_data, topk_indices_dims, topk_indices_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(target_data, target_dims, target_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&softmax_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&topk_indices_global_storage, FTRAIN_NUMERIC_TYPE_UINT8)};
    FTrainSparseAttnTargetOpId operation{};
    return queryWorkspace(
        views,
        [&](FTrainPattern pattern, const auto& ids) {
            return ftrainPatternAddSparseAttnTarget(pattern, &operation, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5],
                                                    ids[6]);
        },
        [&](FTrainArgs args) {
            return ftrainArgsSetSparseAttnTarget(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        workspace_bytes);
}

unsigned char callFp32IndexerTopK(const void* input_values_data, const std::int64_t* input_values_dims,
                                  std::uint8_t input_values_rank, const void* seq_lens_data,
                                  const std::int64_t* seq_lens_dims, std::uint8_t seq_lens_rank,
                                  const void* out_indices_data, const std::int64_t* out_indices_dims,
                                  std::uint8_t out_indices_rank, const void* out_values_data,
                                  const std::int64_t* out_values_dims, std::uint8_t out_values_rank, int64_t top_k,
                                  int64_t next_n, bool order_values, void* workspace, std::uint64_t workspace_bytes, void* stream) {
    const std::int64_t top_k_storage        = top_k;
    const std::int64_t next_n_storage       = next_n;
    const std::uint8_t order_values_storage = static_cast<std::uint8_t>(order_values);
    return static_cast<unsigned char>(ftrainIndexerTopK(
        FTrainStorageView{const_cast<void*>(input_values_data), input_values_dims, nullptr, input_values_rank,
                          FTRAIN_NUMERIC_TYPE_FP32, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(seq_lens_data), seq_lens_dims, nullptr, seq_lens_rank,
                          FTRAIN_NUMERIC_TYPE_INT32, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(out_indices_data), out_indices_dims, nullptr, out_indices_rank,
                          FTRAIN_NUMERIC_TYPE_INT32, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(out_values_data), out_values_dims, nullptr, out_values_rank,
                          FTRAIN_NUMERIC_TYPE_FP32, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        makeHostScalarView(&top_k_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&next_n_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&order_values_storage, FTRAIN_NUMERIC_TYPE_UINT8), workspace, workspace_bytes,
        static_cast<FTrainStream>(stream)));
}
unsigned char callFp32IndexerTopKThd(const void* input_values_data, const std::int64_t* input_values_dims,
                                     std::uint8_t input_values_rank, const void* cu_seqlens_q_data,
                                     const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank,
                                     const void* cu_seqlens_kv_data, const std::int64_t* cu_seqlens_kv_dims,
                                     std::uint8_t cu_seqlens_kv_rank, const void* q_causal_offsets_data,
                                     const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank,
                                     const void* out_indices_data, const std::int64_t* out_indices_dims,
                                     std::uint8_t out_indices_rank, const void* out_values_data,
                                     const std::int64_t* out_values_dims, std::uint8_t out_values_rank, int64_t ratio,
                                     int64_t top_k, bool order_values, void* workspace,
                                     std::uint64_t workspace_bytes, void* stream) {
    const std::int64_t ratio_storage        = ratio;
    const std::int64_t top_k_storage        = top_k;
    const std::uint8_t order_values_storage = static_cast<std::uint8_t>(order_values);
    return static_cast<unsigned char>(ftrainIndexerTopKThd(
        FTrainStorageView{const_cast<void*>(input_values_data), input_values_dims, nullptr, input_values_rank,
                          FTRAIN_NUMERIC_TYPE_FP32, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(cu_seqlens_q_data), cu_seqlens_q_dims, nullptr, cu_seqlens_q_rank,
                          FTRAIN_NUMERIC_TYPE_INT32, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(cu_seqlens_kv_data), cu_seqlens_kv_dims, nullptr, cu_seqlens_kv_rank,
                          FTRAIN_NUMERIC_TYPE_INT32, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(q_causal_offsets_data), q_causal_offsets_dims, nullptr,
                          q_causal_offsets_rank, FTRAIN_NUMERIC_TYPE_INT32, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(out_indices_data), out_indices_dims, nullptr, out_indices_rank,
                          FTRAIN_NUMERIC_TYPE_INT32, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(out_values_data), out_values_dims, nullptr, out_values_rank,
                          FTRAIN_NUMERIC_TYPE_FP32, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&top_k_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&order_values_storage, FTRAIN_NUMERIC_TYPE_UINT8), workspace, workspace_bytes,
        static_cast<FTrainStream>(stream)));
}
unsigned char callInt32Compactify(const void* indices_data, const std::int64_t* indices_dims, std::uint8_t indices_rank,
                                  const void* output_data, const std::int64_t* output_dims, std::uint8_t output_rank,
                                  const void* topk_length_data, const std::int64_t* topk_length_dims,
                                  std::uint8_t topk_length_rank, void* stream) {
    return static_cast<unsigned char>(ftrainCompactify(
        FTrainStorageView{const_cast<void*>(indices_data), indices_dims, nullptr, indices_rank,
                          FTRAIN_NUMERIC_TYPE_INT32, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(output_data), output_dims, nullptr, output_rank, FTRAIN_NUMERIC_TYPE_INT32,
                          FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(topk_length_data), topk_length_dims, nullptr, topk_length_rank,
                          FTRAIN_NUMERIC_TYPE_INT32, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        nullptr, 0, static_cast<FTrainStream>(stream)));
}
unsigned char callIndexerBwdSparse(
    const void* index_q_data, const std::int64_t* index_q_dims, std::uint8_t index_q_rank, std::uint8_t index_q_type,
    const void* weights_data, const std::int64_t* weights_dims, std::uint8_t weights_rank, std::uint8_t weights_type,
    const void* index_k_data, const std::int64_t* index_k_dims, std::uint8_t index_k_rank, std::uint8_t index_k_type,
    const void* attn_score_data, const std::int64_t* attn_score_dims, std::uint8_t attn_score_rank,
    const void* index_score_data, const std::int64_t* index_score_dims, std::uint8_t index_score_rank,
    const void* topk_indices_data, const std::int64_t* topk_indices_dims, std::uint8_t topk_indices_rank,
    const void* grad_attn_score_data, const std::int64_t* grad_attn_score_dims, std::uint8_t grad_attn_score_rank,
    const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank, std::uint8_t dq_type, const void* dw_data,
    const std::int64_t* dw_dims, std::uint8_t dw_rank, std::uint8_t dw_type, const void* dk_data,
    const std::int64_t* dk_dims, std::uint8_t dk_rank, std::uint8_t dk_type, double sm_scale, double loss_coeff,
    double grad_loss, bool topk_indices_global, void* workspace, std::uint64_t workspace_bytes, void* stream,
    const void* grad_loss_data, std::uint8_t compute_type) {
    const float sm_scale_storage                   = static_cast<float>(sm_scale);
    const float loss_coeff_storage                 = static_cast<float>(loss_coeff);
    const float grad_loss_storage                  = static_cast<float>(grad_loss);
    const std::uint8_t topk_indices_global_storage = static_cast<std::uint8_t>(topk_indices_global);
    return static_cast<unsigned char>(ftrainIndexerBwdSparse(
        makeDeviceTensorView(index_q_data, index_q_dims, index_q_rank, static_cast<FTrainNumericType>(index_q_type)),
        makeDeviceTensorView(weights_data, weights_dims, weights_rank, static_cast<FTrainNumericType>(weights_type)),
        makeDeviceTensorView(index_k_data, index_k_dims, index_k_rank, static_cast<FTrainNumericType>(index_k_type)),
        makeDeviceTensorView(attn_score_data, attn_score_dims, attn_score_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(index_score_data, index_score_dims, index_score_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(topk_indices_data, topk_indices_dims, topk_indices_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(grad_attn_score_data, grad_attn_score_dims, grad_attn_score_rank,
                             FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(dq_data, dq_dims, dq_rank, static_cast<FTrainNumericType>(dq_type)),
        makeDeviceTensorView(dw_data, dw_dims, dw_rank, static_cast<FTrainNumericType>(dw_type)),
        makeDeviceTensorView(dk_data, dk_dims, dk_rank, static_cast<FTrainNumericType>(dk_type)),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&loss_coeff_storage, FTRAIN_NUMERIC_TYPE_FP32),
        FTrainStorageView{const_cast<void*>(grad_loss_data != nullptr ? grad_loss_data : &grad_loss_storage), nullptr,
                          nullptr, 0, FTRAIN_NUMERIC_TYPE_FP32, FTRAIN_INDEX_TYPE_CONTINUOUS,
                          grad_loss_data == nullptr},
        makeHostScalarView(&topk_indices_global_storage, FTRAIN_NUMERIC_TYPE_UINT8),
        static_cast<FTrainNumericType>(compute_type), workspace, workspace_bytes, static_cast<FTrainStream>(stream)));
}

unsigned char queryIndexerBwdSparse(
    const void* index_q_data, const std::int64_t* index_q_dims, std::uint8_t index_q_rank, std::uint8_t index_q_type,
    const void* weights_data, const std::int64_t* weights_dims, std::uint8_t weights_rank, std::uint8_t weights_type,
    const void* index_k_data, const std::int64_t* index_k_dims, std::uint8_t index_k_rank, std::uint8_t index_k_type,
    const void* attn_score_data, const std::int64_t* attn_score_dims, std::uint8_t attn_score_rank,
    const void* index_score_data, const std::int64_t* index_score_dims, std::uint8_t index_score_rank,
    const void* topk_indices_data, const std::int64_t* topk_indices_dims, std::uint8_t topk_indices_rank,
    const void* grad_attn_score_data, const std::int64_t* grad_attn_score_dims, std::uint8_t grad_attn_score_rank,
    const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank, std::uint8_t dq_type, const void* dw_data,
    const std::int64_t* dw_dims, std::uint8_t dw_rank, std::uint8_t dw_type, const void* dk_data,
    const std::int64_t* dk_dims, std::uint8_t dk_rank, std::uint8_t dk_type, double sm_scale, double loss_coeff,
    double grad_loss, bool topk_indices_global, std::uint64_t* workspace_bytes, const void* grad_loss_data,
    std::uint8_t compute_type) {
    const float sm_scale_storage                   = static_cast<float>(sm_scale);
    const float loss_coeff_storage                 = static_cast<float>(loss_coeff);
    const float grad_loss_storage                  = static_cast<float>(grad_loss);
    const std::uint8_t topk_indices_global_storage = static_cast<std::uint8_t>(topk_indices_global);
    const FTrainStorageView views[]{
        makeDeviceTensorView(index_q_data, index_q_dims, index_q_rank, static_cast<FTrainNumericType>(index_q_type)),
        makeDeviceTensorView(weights_data, weights_dims, weights_rank, static_cast<FTrainNumericType>(weights_type)),
        makeDeviceTensorView(index_k_data, index_k_dims, index_k_rank, static_cast<FTrainNumericType>(index_k_type)),
        makeDeviceTensorView(attn_score_data, attn_score_dims, attn_score_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(index_score_data, index_score_dims, index_score_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(topk_indices_data, topk_indices_dims, topk_indices_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(grad_attn_score_data, grad_attn_score_dims, grad_attn_score_rank,
                             FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(dq_data, dq_dims, dq_rank, static_cast<FTrainNumericType>(dq_type)),
        makeDeviceTensorView(dw_data, dw_dims, dw_rank, static_cast<FTrainNumericType>(dw_type)),
        makeDeviceTensorView(dk_data, dk_dims, dk_rank, static_cast<FTrainNumericType>(dk_type)),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&loss_coeff_storage, FTRAIN_NUMERIC_TYPE_FP32),
        FTrainStorageView{const_cast<void*>(grad_loss_data != nullptr ? grad_loss_data : &grad_loss_storage), nullptr,
                          nullptr, 0, FTRAIN_NUMERIC_TYPE_FP32, FTRAIN_INDEX_TYPE_CONTINUOUS,
                          grad_loss_data == nullptr},
        makeHostScalarView(&topk_indices_global_storage, FTRAIN_NUMERIC_TYPE_UINT8)
    };
    FTrainIndexerBwdSparseOpId operation{};
    return queryWorkspace(
        views,
        [&](FTrainPattern pattern, const auto& ids) {
            return ftrainPatternAddIndexerBwdSparse(pattern, &operation, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5],
                                                    ids[6], ids[7], ids[8], ids[9], ids[10], ids[11], ids[12], ids[13]);
        },
        [&](FTrainArgs args) {
            return ftrainArgsSetIndexerBwdSparse(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        workspace_bytes);
}

unsigned char callIndexerBwdDense(
    const void* index_q_data, const std::int64_t* index_q_dims, std::uint8_t index_q_rank, std::uint8_t index_q_type,
    const void* weights_data, const std::int64_t* weights_dims, std::uint8_t weights_rank, std::uint8_t weights_type,
    const void* index_k_data, const std::int64_t* index_k_dims, std::uint8_t index_k_rank, std::uint8_t index_k_type,
    const void* attn_score_data, const std::int64_t* attn_score_dims, std::uint8_t attn_score_rank,
    const void* attn_l1norm_data, const std::int64_t* attn_l1norm_dims, std::uint8_t attn_l1norm_rank,
    const void* index_score_data, const std::int64_t* index_score_dims, std::uint8_t index_score_rank,
    const void* index_lse_data, const std::int64_t* index_lse_dims, std::uint8_t index_lse_rank,
    const void* grad_index_score_data, const std::int64_t* grad_index_score_dims, std::uint8_t grad_index_score_rank,
    const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank, std::uint8_t dq_type, const void* dw_data,
    const std::int64_t* dw_dims, std::uint8_t dw_rank, std::uint8_t dw_type, const void* dk_data,
    const std::int64_t* dk_dims, std::uint8_t dk_rank, std::uint8_t dk_type, double sm_scale, double loss_coeff,
    double grad_loss, const void* grad_loss_device, int64_t ratio, void* workspace, std::uint64_t workspace_bytes, void* stream,
    std::uint8_t compute_type) {
    const float sm_scale_storage     = static_cast<float>(sm_scale);
    const float loss_coeff_storage   = static_cast<float>(loss_coeff);
    const float grad_loss_storage    = static_cast<float>(grad_loss);
    const std::int64_t ratio_storage = ratio;
    return static_cast<unsigned char>(ftrainIndexerBwdDense(
        makeDeviceTensorView(index_q_data, index_q_dims, index_q_rank, static_cast<FTrainNumericType>(index_q_type)),
        makeDeviceTensorView(weights_data, weights_dims, weights_rank, static_cast<FTrainNumericType>(weights_type)),
        makeDeviceTensorView(index_k_data, index_k_dims, index_k_rank, static_cast<FTrainNumericType>(index_k_type)),
        makeDeviceTensorView(attn_score_data, attn_score_dims, attn_score_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(attn_l1norm_data, attn_l1norm_dims, attn_l1norm_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(index_score_data, index_score_dims, index_score_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(index_lse_data, index_lse_dims, index_lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(grad_index_score_data, grad_index_score_dims, grad_index_score_rank,
                             FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(dq_data, dq_dims, dq_rank, static_cast<FTrainNumericType>(dq_type)),
        makeDeviceTensorView(dw_data, dw_dims, dw_rank, static_cast<FTrainNumericType>(dw_type)),
        makeDeviceTensorView(dk_data, dk_dims, dk_rank, static_cast<FTrainNumericType>(dk_type)),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&loss_coeff_storage, FTRAIN_NUMERIC_TYPE_FP32),
        grad_loss_device ? makeDeviceTensorView(grad_loss_device, nullptr, 0, FTRAIN_NUMERIC_TYPE_FP32)
                         : makeHostScalarView(&grad_loss_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64), static_cast<FTrainNumericType>(compute_type),
        workspace, workspace_bytes, static_cast<FTrainStream>(stream)));
}

unsigned char queryIndexerBwdDense(
    const void* index_q_data, const std::int64_t* index_q_dims, std::uint8_t index_q_rank, std::uint8_t index_q_type,
    const void* weights_data, const std::int64_t* weights_dims, std::uint8_t weights_rank, std::uint8_t weights_type,
    const void* index_k_data, const std::int64_t* index_k_dims, std::uint8_t index_k_rank, std::uint8_t index_k_type,
    const void* attn_score_data, const std::int64_t* attn_score_dims, std::uint8_t attn_score_rank,
    const void* attn_l1norm_data, const std::int64_t* attn_l1norm_dims, std::uint8_t attn_l1norm_rank,
    const void* index_score_data, const std::int64_t* index_score_dims, std::uint8_t index_score_rank,
    const void* index_lse_data, const std::int64_t* index_lse_dims, std::uint8_t index_lse_rank,
    const void* grad_index_score_data, const std::int64_t* grad_index_score_dims, std::uint8_t grad_index_score_rank,
    const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank, std::uint8_t dq_type, const void* dw_data,
    const std::int64_t* dw_dims, std::uint8_t dw_rank, std::uint8_t dw_type, const void* dk_data,
    const std::int64_t* dk_dims, std::uint8_t dk_rank, std::uint8_t dk_type, double sm_scale, double loss_coeff,
    double grad_loss, const void* grad_loss_device, int64_t ratio, std::uint64_t* workspace_bytes, std::uint8_t compute_type) {
    const float sm_scale_storage     = static_cast<float>(sm_scale);
    const float loss_coeff_storage   = static_cast<float>(loss_coeff);
    const float grad_loss_storage    = static_cast<float>(grad_loss);
    const std::int64_t ratio_storage = ratio;
    const FTrainStorageView views[]{
        makeDeviceTensorView(index_q_data, index_q_dims, index_q_rank, static_cast<FTrainNumericType>(index_q_type)),
        makeDeviceTensorView(weights_data, weights_dims, weights_rank, static_cast<FTrainNumericType>(weights_type)),
        makeDeviceTensorView(index_k_data, index_k_dims, index_k_rank, static_cast<FTrainNumericType>(index_k_type)),
        makeDeviceTensorView(attn_score_data, attn_score_dims, attn_score_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(attn_l1norm_data, attn_l1norm_dims, attn_l1norm_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(index_score_data, index_score_dims, index_score_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(index_lse_data, index_lse_dims, index_lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(grad_index_score_data, grad_index_score_dims, grad_index_score_rank,
                             FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(dq_data, dq_dims, dq_rank, static_cast<FTrainNumericType>(dq_type)),
        makeDeviceTensorView(dw_data, dw_dims, dw_rank, static_cast<FTrainNumericType>(dw_type)),
        makeDeviceTensorView(dk_data, dk_dims, dk_rank, static_cast<FTrainNumericType>(dk_type)),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&loss_coeff_storage, FTRAIN_NUMERIC_TYPE_FP32),
        grad_loss_device ? makeDeviceTensorView(grad_loss_device, nullptr, 0, FTRAIN_NUMERIC_TYPE_FP32)
                         : makeHostScalarView(&grad_loss_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64)};
    FTrainIndexerBwdDenseOpId operation{};
    return queryWorkspace(
        views,
        [&](FTrainPattern pattern, const auto& ids) {
            return ftrainPatternAddIndexerBwdDense(pattern, &operation, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5],
                                                   ids[6], ids[7], ids[8], ids[9], ids[10], ids[11], ids[12], ids[13],
                                                   ids[14]);
        },
        [&](FTrainArgs args) {
            return ftrainArgsSetIndexerBwdDense(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        workspace_bytes);
}

unsigned char callIndexerBwdDenseThd(
    const void* index_q_data, const std::int64_t* index_q_dims, std::uint8_t index_q_rank, std::uint8_t index_q_type,
    const void* weights_data, const std::int64_t* weights_dims, std::uint8_t weights_rank, std::uint8_t weights_type,
    const void* index_k_data, const std::int64_t* index_k_dims, std::uint8_t index_k_rank, std::uint8_t index_k_type,
    const void* attn_score_data, const std::int64_t* attn_score_dims, std::uint8_t attn_score_rank,
    const void* attn_l1norm_data, const std::int64_t* attn_l1norm_dims, std::uint8_t attn_l1norm_rank,
    const void* index_score_data, const std::int64_t* index_score_dims, std::uint8_t index_score_rank,
    const void* index_lse_data, const std::int64_t* index_lse_dims, std::uint8_t index_lse_rank,
    const void* cu_seqlens_q_data, const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank,
    const void* cu_seqlens_k_data, const std::int64_t* cu_seqlens_k_dims, std::uint8_t cu_seqlens_k_rank,
    const void* q_causal_offsets_data, const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank,
    const void* grad_index_score_data, const std::int64_t* grad_index_score_dims, std::uint8_t grad_index_score_rank,
    const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank, std::uint8_t dq_type, const void* dw_data,
    const std::int64_t* dw_dims, std::uint8_t dw_rank, std::uint8_t dw_type, const void* dk_data,
    const std::int64_t* dk_dims, std::uint8_t dk_rank, std::uint8_t dk_type, double sm_scale, double loss_coeff,
    double grad_loss, const void* grad_loss_device, int64_t ratio, void* workspace, std::uint64_t workspace_bytes, void* stream,
    std::uint8_t compute_type) {
    const float sm_scale_storage     = static_cast<float>(sm_scale);
    const float loss_coeff_storage   = static_cast<float>(loss_coeff);
    const float grad_loss_storage    = static_cast<float>(grad_loss);
    const std::int64_t ratio_storage = ratio;
    return static_cast<unsigned char>(ftrainIndexerBwdDenseThd(
        makeDeviceTensorView(index_q_data, index_q_dims, index_q_rank, static_cast<FTrainNumericType>(index_q_type)),
        makeDeviceTensorView(weights_data, weights_dims, weights_rank, static_cast<FTrainNumericType>(weights_type)),
        makeDeviceTensorView(index_k_data, index_k_dims, index_k_rank, static_cast<FTrainNumericType>(index_k_type)),
        makeDeviceTensorView(attn_score_data, attn_score_dims, attn_score_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(attn_l1norm_data, attn_l1norm_dims, attn_l1norm_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(index_score_data, index_score_dims, index_score_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(index_lse_data, index_lse_dims, index_lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(cu_seqlens_q_data, cu_seqlens_q_dims, cu_seqlens_q_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(cu_seqlens_k_data, cu_seqlens_k_dims, cu_seqlens_k_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(q_causal_offsets_data, q_causal_offsets_dims, q_causal_offsets_rank,
                             FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(grad_index_score_data, grad_index_score_dims, grad_index_score_rank,
                             FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(dq_data, dq_dims, dq_rank, static_cast<FTrainNumericType>(dq_type)),
        makeDeviceTensorView(dw_data, dw_dims, dw_rank, static_cast<FTrainNumericType>(dw_type)),
        makeDeviceTensorView(dk_data, dk_dims, dk_rank, static_cast<FTrainNumericType>(dk_type)),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&loss_coeff_storage, FTRAIN_NUMERIC_TYPE_FP32),
        grad_loss_device ? makeDeviceTensorView(grad_loss_device, nullptr, 0, FTRAIN_NUMERIC_TYPE_FP32)
                         : makeHostScalarView(&grad_loss_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64), static_cast<FTrainNumericType>(compute_type),
        workspace, workspace_bytes, static_cast<FTrainStream>(stream)));
}

unsigned char queryIndexerBwdDenseThd(
    const void* index_q_data, const std::int64_t* index_q_dims, std::uint8_t index_q_rank, std::uint8_t index_q_type,
    const void* weights_data, const std::int64_t* weights_dims, std::uint8_t weights_rank, std::uint8_t weights_type,
    const void* index_k_data, const std::int64_t* index_k_dims, std::uint8_t index_k_rank, std::uint8_t index_k_type,
    const void* attn_score_data, const std::int64_t* attn_score_dims, std::uint8_t attn_score_rank,
    const void* attn_l1norm_data, const std::int64_t* attn_l1norm_dims, std::uint8_t attn_l1norm_rank,
    const void* index_score_data, const std::int64_t* index_score_dims, std::uint8_t index_score_rank,
    const void* index_lse_data, const std::int64_t* index_lse_dims, std::uint8_t index_lse_rank,
    const void* cu_seqlens_q_data, const std::int64_t* cu_seqlens_q_dims, std::uint8_t cu_seqlens_q_rank,
    const void* cu_seqlens_k_data, const std::int64_t* cu_seqlens_k_dims, std::uint8_t cu_seqlens_k_rank,
    const void* q_causal_offsets_data, const std::int64_t* q_causal_offsets_dims, std::uint8_t q_causal_offsets_rank,
    const void* grad_index_score_data, const std::int64_t* grad_index_score_dims, std::uint8_t grad_index_score_rank,
    const void* dq_data, const std::int64_t* dq_dims, std::uint8_t dq_rank, std::uint8_t dq_type, const void* dw_data,
    const std::int64_t* dw_dims, std::uint8_t dw_rank, std::uint8_t dw_type, const void* dk_data,
    const std::int64_t* dk_dims, std::uint8_t dk_rank, std::uint8_t dk_type, double sm_scale, double loss_coeff,
    double grad_loss, const void* grad_loss_device, int64_t ratio, std::uint64_t* workspace_bytes, std::uint8_t compute_type) {
    const float sm_scale_storage     = static_cast<float>(sm_scale);
    const float loss_coeff_storage   = static_cast<float>(loss_coeff);
    const float grad_loss_storage    = static_cast<float>(grad_loss);
    const std::int64_t ratio_storage = ratio;
    const FTrainStorageView views[]{
        makeDeviceTensorView(index_q_data, index_q_dims, index_q_rank, static_cast<FTrainNumericType>(index_q_type)),
        makeDeviceTensorView(weights_data, weights_dims, weights_rank, static_cast<FTrainNumericType>(weights_type)),
        makeDeviceTensorView(index_k_data, index_k_dims, index_k_rank, static_cast<FTrainNumericType>(index_k_type)),
        makeDeviceTensorView(attn_score_data, attn_score_dims, attn_score_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(attn_l1norm_data, attn_l1norm_dims, attn_l1norm_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(index_score_data, index_score_dims, index_score_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(index_lse_data, index_lse_dims, index_lse_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(cu_seqlens_q_data, cu_seqlens_q_dims, cu_seqlens_q_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(cu_seqlens_k_data, cu_seqlens_k_dims, cu_seqlens_k_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(q_causal_offsets_data, q_causal_offsets_dims, q_causal_offsets_rank,
                             FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(grad_index_score_data, grad_index_score_dims, grad_index_score_rank,
                             FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(dq_data, dq_dims, dq_rank, static_cast<FTrainNumericType>(dq_type)),
        makeDeviceTensorView(dw_data, dw_dims, dw_rank, static_cast<FTrainNumericType>(dw_type)),
        makeDeviceTensorView(dk_data, dk_dims, dk_rank, static_cast<FTrainNumericType>(dk_type)),
        makeHostScalarView(&sm_scale_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&loss_coeff_storage, FTRAIN_NUMERIC_TYPE_FP32),
        grad_loss_device ? makeDeviceTensorView(grad_loss_device, nullptr, 0, FTRAIN_NUMERIC_TYPE_FP32)
                         : makeHostScalarView(&grad_loss_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64)};
    FTrainIndexerBwdDenseThdOpId operation{};
    return queryWorkspace(
        views,
        [&](FTrainPattern pattern, const auto& ids) {
            return ftrainPatternAddIndexerBwdDenseThd(pattern, &operation, ids[0], ids[1], ids[2], ids[3], ids[4],
                                                      ids[5], ids[6], ids[7], ids[8], ids[9], ids[10], ids[11], ids[12],
                                                      ids[13], ids[14], ids[15], ids[16], ids[17]);
        },
        [&](FTrainArgs args) {
            return ftrainArgsSetIndexerBwdDenseThd(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        workspace_bytes);
}

unsigned char callBf16CSACompressorFwd(const void* kv_data, const std::int64_t* kv_dims, std::uint8_t kv_rank,
                                       const void* score_data, const std::int64_t* score_dims, std::uint8_t score_rank,
                                       const void* ape_data, const std::int64_t* ape_dims, std::uint8_t ape_rank,
                                       const void* cu_seqlens_data, const std::int64_t* cu_seqlens_dims,
                                       std::uint8_t cu_seqlens_rank, const void* cu_seqlens_comp_data,
                                       const std::int64_t* cu_seqlens_comp_dims, std::uint8_t cu_seqlens_comp_rank,
                                       const void* compressed_data, const std::int64_t* compressed_dims,
                                       std::uint8_t compressed_rank, int64_t ratio, int64_t head_dim, int64_t coff,
                                       int64_t total_comp, void* stream) {
    const std::int64_t ratio_storage      = ratio;
    const std::int64_t head_dim_storage   = head_dim;
    const std::int64_t coff_storage       = coff;
    const std::int64_t total_comp_storage = total_comp;
    return static_cast<unsigned char>(ftrainCSACompressorFwd(
        FTrainStorageView{const_cast<void*>(kv_data), kv_dims, nullptr, kv_rank, FTRAIN_NUMERIC_TYPE_BF16,
                          FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(score_data), score_dims, nullptr, score_rank, FTRAIN_NUMERIC_TYPE_BF16,
                          FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(ape_data), ape_dims, nullptr, ape_rank, FTRAIN_NUMERIC_TYPE_FP32,
                          FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(cu_seqlens_data), cu_seqlens_dims, nullptr, cu_seqlens_rank,
                          FTRAIN_NUMERIC_TYPE_INT32, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(cu_seqlens_comp_data), cu_seqlens_comp_dims, nullptr, cu_seqlens_comp_rank,
                          FTRAIN_NUMERIC_TYPE_INT32, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        FTrainStorageView{const_cast<void*>(compressed_data), compressed_dims, nullptr, compressed_rank,
                          FTRAIN_NUMERIC_TYPE_BF16, FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&head_dim_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&coff_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&total_comp_storage, FTRAIN_NUMERIC_TYPE_INT64), FTRAIN_NUMERIC_TYPE_BF16, nullptr, 0,
        static_cast<FTrainStream>(stream)));
}
unsigned char callBf16CSACompressorBwd(
    const void* kv_data, const std::int64_t* kv_dims, std::uint8_t kv_rank, const void* score_data,
    const std::int64_t* score_dims, std::uint8_t score_rank, const void* ape_data, const std::int64_t* ape_dims,
    std::uint8_t ape_rank, const void* cu_seqlens_data, const std::int64_t* cu_seqlens_dims,
    std::uint8_t cu_seqlens_rank, const void* cu_seqlens_comp_data, const std::int64_t* cu_seqlens_comp_dims,
    std::uint8_t cu_seqlens_comp_rank, const void* grad_compressed_data, const std::int64_t* grad_compressed_dims,
    std::uint8_t grad_compressed_rank, const void* grad_kv_data, const std::int64_t* grad_kv_dims,
    std::uint8_t grad_kv_rank, const void* grad_score_data, const std::int64_t* grad_score_dims,
    std::uint8_t grad_score_rank, const void* grad_ape_data, const std::int64_t* grad_ape_dims,
    std::uint8_t grad_ape_rank, int64_t ratio, int64_t head_dim, int64_t coff, void* workspace, std::uint64_t bytes, void* stream, std::uint64_t* query_bytes) {
    const std::int64_t ratio_storage    = ratio;
    const std::int64_t head_dim_storage = head_dim;
    const std::int64_t coff_storage     = coff;
    const FTrainStorageView views[] = {
        makeDeviceTensorView(kv_data, kv_dims, kv_rank, FTRAIN_NUMERIC_TYPE_BF16),
        makeDeviceTensorView(score_data, score_dims, score_rank, FTRAIN_NUMERIC_TYPE_BF16),
        makeDeviceTensorView(ape_data, ape_dims, ape_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(cu_seqlens_data, cu_seqlens_dims, cu_seqlens_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(cu_seqlens_comp_data, cu_seqlens_comp_dims, cu_seqlens_comp_rank, FTRAIN_NUMERIC_TYPE_INT32),
        makeDeviceTensorView(grad_compressed_data, grad_compressed_dims, grad_compressed_rank, FTRAIN_NUMERIC_TYPE_BF16),
        makeDeviceTensorView(grad_kv_data, grad_kv_dims, grad_kv_rank, FTRAIN_NUMERIC_TYPE_BF16),
        makeDeviceTensorView(grad_score_data, grad_score_dims, grad_score_rank, FTRAIN_NUMERIC_TYPE_BF16),
        makeDeviceTensorView(grad_ape_data, grad_ape_dims, grad_ape_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&ratio_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&head_dim_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&coff_storage, FTRAIN_NUMERIC_TYPE_INT64)};
    if (query_bytes != nullptr) {
        FTrainCSACompressorBwdOpId op{};
        return queryWorkspace(
            views,
            [&](FTrainPattern pattern, const auto& ids) {
                return ftrainPatternAddCSACompressorBwd(pattern, &op, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5],
                                                       ids[6], ids[7], ids[8], ids[9], ids[10], ids[11]);
            },
            [&](FTrainArgs args) { return ftrainArgsSetCSACompressorBwd(args, op, FTRAIN_NUMERIC_TYPE_BF16); },
            query_bytes);
    }
    return static_cast<unsigned char>(ftrainCSACompressorBwd(
        views[0], views[1], views[2], views[3], views[4], views[5], views[6], views[7], views[8],
        views[9], views[10], views[11], FTRAIN_NUMERIC_TYPE_BF16, workspace, bytes, static_cast<FTrainStream>(stream)));
}
unsigned char callSinkhornFwd(const void* logits_data, const std::int64_t* logits_dims, std::uint8_t logits_rank,
                              std::uint8_t logits_type, const void* output_data, const std::int64_t* output_dims,
                              std::uint8_t output_rank, std::uint8_t output_type, const void* m_init_data,
                              const std::int64_t* m_init_dims, std::uint8_t m_init_rank, int64_t num_iterations,
                              double eps, void* stream, std::uint8_t compute_type) {
    const std::int64_t num_iterations_storage = num_iterations;
    const float eps_storage                   = static_cast<float>(eps);
    return static_cast<unsigned char>(ftrainSinkhornFwd(
        makeDeviceTensorView(logits_data, logits_dims, logits_rank, static_cast<FTrainNumericType>(logits_type)),
        makeDeviceTensorView(output_data, output_dims, output_rank, static_cast<FTrainNumericType>(output_type)),
        makeDeviceTensorView(m_init_data, m_init_dims, m_init_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&num_iterations_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&eps_storage, FTRAIN_NUMERIC_TYPE_FP32), static_cast<FTrainNumericType>(compute_type),
        nullptr, 0, static_cast<FTrainStream>(stream)));
}

unsigned char callSinkhornBwd(const void* grad_output_data, const std::int64_t* grad_output_dims,
                              std::uint8_t grad_output_rank, std::uint8_t grad_output_type, const void* m_init_data,
                              const std::int64_t* m_init_dims, std::uint8_t m_init_rank, const void* grad_logits_data,
                              const std::int64_t* grad_logits_dims, std::uint8_t grad_logits_rank,
                              std::uint8_t grad_logits_type, int64_t num_iterations, double eps, void* stream,
                              std::uint8_t compute_type) {
    const std::int64_t num_iterations_storage = num_iterations;
    const float eps_storage                   = static_cast<float>(eps);
    return static_cast<unsigned char>(
        ftrainSinkhornBwd(makeDeviceTensorView(grad_output_data, grad_output_dims, grad_output_rank,
                                               static_cast<FTrainNumericType>(grad_output_type)),
                          makeDeviceTensorView(m_init_data, m_init_dims, m_init_rank, FTRAIN_NUMERIC_TYPE_FP32),
                          makeDeviceTensorView(grad_logits_data, grad_logits_dims, grad_logits_rank,
                                               static_cast<FTrainNumericType>(grad_logits_type)),
                          makeHostScalarView(&num_iterations_storage, FTRAIN_NUMERIC_TYPE_INT64),
                          makeHostScalarView(&eps_storage, FTRAIN_NUMERIC_TYPE_FP32),
                          static_cast<FTrainNumericType>(compute_type), nullptr, 0, static_cast<FTrainStream>(stream)));
}

unsigned char callHAggregateFwd(const void* x_data, const std::int64_t* x_dims, std::uint8_t x_rank,
                                std::uint8_t x_type, const void* h_pre_data, const std::int64_t* h_pre_dims,
                                std::uint8_t h_pre_rank, std::uint8_t h_pre_type, const void* aggregated_data,
                                const std::int64_t* aggregated_dims, std::uint8_t aggregated_rank,
                                std::uint8_t aggregated_type, void* stream, std::uint8_t compute_type) {
    return static_cast<unsigned char>(ftrainHAggregateFwd(
        makeDeviceTensorView(x_data, x_dims, x_rank, static_cast<FTrainNumericType>(x_type)),
        makeDeviceTensorView(h_pre_data, h_pre_dims, h_pre_rank, static_cast<FTrainNumericType>(h_pre_type)),
        makeDeviceTensorView(aggregated_data, aggregated_dims, aggregated_rank,
                             static_cast<FTrainNumericType>(aggregated_type)),
        static_cast<FTrainNumericType>(compute_type), nullptr, 0, static_cast<FTrainStream>(stream)));
}

unsigned char callHAggregateBwd(const void* grad_aggregated_data, const std::int64_t* grad_aggregated_dims,
                                std::uint8_t grad_aggregated_rank, std::uint8_t grad_aggregated_type,
                                const void* x_data, const std::int64_t* x_dims, std::uint8_t x_rank,
                                std::uint8_t x_type, const void* h_pre_data, const std::int64_t* h_pre_dims,
                                std::uint8_t h_pre_rank, std::uint8_t h_pre_type,
                                const void* grad_x_data, const std::int64_t* grad_x_dims,
                                std::uint8_t grad_x_rank, std::uint8_t grad_x_type, const void* grad_h_pre_data,
                                const std::int64_t* grad_h_pre_dims, std::uint8_t grad_h_pre_rank, void* stream, std::uint8_t compute_type,
    const std::function<void*(std::uint64_t)>& allocate_workspace) {
    const FTrainStorageView views[]{
        makeDeviceTensorView(grad_aggregated_data, grad_aggregated_dims, grad_aggregated_rank,
                             static_cast<FTrainNumericType>(grad_aggregated_type)),
        makeDeviceTensorView(x_data, x_dims, x_rank, static_cast<FTrainNumericType>(x_type)),
        makeDeviceTensorView(h_pre_data, h_pre_dims, h_pre_rank, static_cast<FTrainNumericType>(h_pre_type)),
        makeDeviceTensorView(grad_x_data, grad_x_dims, grad_x_rank, static_cast<FTrainNumericType>(grad_x_type)),
        makeDeviceTensorView(grad_h_pre_data, grad_h_pre_dims, grad_h_pre_rank, static_cast<FTrainNumericType>(h_pre_type))};
    return executeWithWorkspace<FTrainHAggregateBwdOpId>(
        views,
        [](FTrainPattern pattern, FTrainHAggregateBwdOpId* operation, const auto& ids) {
            return ftrainPatternAddHAggregateBwd(pattern, operation, ids[0], ids[1], ids[2], ids[3], ids[4]);
        },
        [&](FTrainArgs args, FTrainHAggregateBwdOpId operation) {
            return ftrainArgsSetHAggregateBwd(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        stream, allocate_workspace);
}

unsigned char callHPostBdaFwd(const void* h_res_data, const std::int64_t* h_res_dims, std::uint8_t h_res_rank,
                              std::uint8_t h_res_type, const void* residual_data, const std::int64_t* residual_dims,
                              std::uint8_t residual_rank, std::uint8_t residual_type, const void* h_post_data,
                              const std::int64_t* h_post_dims, std::uint8_t h_post_rank, std::uint8_t h_post_type,
                              const void* x_data, const std::int64_t* x_dims, std::uint8_t x_rank, std::uint8_t x_type,
                              const void* bias_data, const std::int64_t* bias_dims, std::uint8_t bias_rank,
                              const void* output_data, const std::int64_t* output_dims, std::uint8_t output_rank,
                              std::uint8_t output_type, void* stream, std::uint8_t compute_type) {
    return static_cast<unsigned char>(ftrainHPostBdaFwd(
        makeDeviceTensorView(h_res_data, h_res_dims, h_res_rank, static_cast<FTrainNumericType>(h_res_type)),
        makeDeviceTensorView(residual_data, residual_dims, residual_rank,
                             static_cast<FTrainNumericType>(residual_type)),
        makeDeviceTensorView(h_post_data, h_post_dims, h_post_rank, static_cast<FTrainNumericType>(h_post_type)),
        makeDeviceTensorView(x_data, x_dims, x_rank, static_cast<FTrainNumericType>(x_type)),
        makeDeviceTensorView(bias_data, bias_dims, bias_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(output_data, output_dims, output_rank, static_cast<FTrainNumericType>(output_type)),
        static_cast<FTrainNumericType>(compute_type), nullptr, 0, static_cast<FTrainStream>(stream)));
}

unsigned char callHPostBdaBwd(
    const void* grad_output_data, const std::int64_t* grad_output_dims, std::uint8_t grad_output_rank,
    std::uint8_t grad_output_type, const void* residual_data, const std::int64_t* residual_dims,
    std::uint8_t residual_rank, std::uint8_t residual_type, const void* x_data, const std::int64_t* x_dims,
    std::uint8_t x_rank, std::uint8_t x_type, const void* bias_data, const std::int64_t* bias_dims,
    std::uint8_t bias_rank, const void* h_res_data, const std::int64_t* h_res_dims, std::uint8_t h_res_rank,
    std::uint8_t h_res_type, const void* h_post_data, const std::int64_t* h_post_dims, std::uint8_t h_post_rank,
    std::uint8_t h_post_type, const void* grad_residual_data, const std::int64_t* grad_residual_dims,
    std::uint8_t grad_residual_rank, std::uint8_t grad_residual_type, const void* grad_x_data,
    const std::int64_t* grad_x_dims, std::uint8_t grad_x_rank, std::uint8_t grad_x_type, const void* grad_h_res_data,
    const std::int64_t* grad_h_res_dims, std::uint8_t grad_h_res_rank, std::uint8_t grad_h_res_type,
    const void* grad_h_post_data, const std::int64_t* grad_h_post_dims, std::uint8_t grad_h_post_rank,
    std::uint8_t grad_h_post_type, const void* grad_bias_data, const std::int64_t* grad_bias_dims,
    std::uint8_t grad_bias_rank, std::uint8_t grad_bias_type, void* stream, std::uint8_t compute_type,
    const std::function<void*(std::uint64_t)>& allocate_workspace) {
    const FTrainStorageView views[]{
        makeDeviceTensorView(grad_output_data, grad_output_dims, grad_output_rank,
                             static_cast<FTrainNumericType>(grad_output_type)),
        makeDeviceTensorView(residual_data, residual_dims, residual_rank,
                             static_cast<FTrainNumericType>(residual_type)),
        makeDeviceTensorView(x_data, x_dims, x_rank, static_cast<FTrainNumericType>(x_type)),
        makeDeviceTensorView(bias_data, bias_dims, bias_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(h_res_data, h_res_dims, h_res_rank, static_cast<FTrainNumericType>(h_res_type)),
        makeDeviceTensorView(h_post_data, h_post_dims, h_post_rank, static_cast<FTrainNumericType>(h_post_type)),
        makeDeviceTensorView(grad_residual_data, grad_residual_dims, grad_residual_rank,
                             static_cast<FTrainNumericType>(grad_residual_type)),
        makeDeviceTensorView(grad_x_data, grad_x_dims, grad_x_rank, static_cast<FTrainNumericType>(grad_x_type)),
        makeDeviceTensorView(grad_h_res_data, grad_h_res_dims, grad_h_res_rank,
                             static_cast<FTrainNumericType>(grad_h_res_type)),
        makeDeviceTensorView(grad_h_post_data, grad_h_post_dims, grad_h_post_rank,
                             static_cast<FTrainNumericType>(grad_h_post_type)),
        makeDeviceTensorView(grad_bias_data, grad_bias_dims, grad_bias_rank, static_cast<FTrainNumericType>(grad_bias_type))};
    return executeWithWorkspace<FTrainHPostBdaBwdOpId>(
        views,
        [](FTrainPattern pattern, FTrainHPostBdaBwdOpId* operation, const auto& ids) {
            return ftrainPatternAddHPostBdaBwd(pattern, operation, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6], ids[7], ids[8], ids[9], ids[10]);
        },
        [&](FTrainArgs args, FTrainHPostBdaBwdOpId operation) {
            return ftrainArgsSetHPostBdaBwd(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        stream, allocate_workspace);
}

unsigned char callProjRmsFwd(const void* x_data, const std::int64_t* x_dims, std::uint8_t x_rank, std::uint8_t x_type,
                              const void* weight_data, const std::int64_t* weight_dims, std::uint8_t weight_rank,
                              std::uint8_t weight_type, const void* proj_data, const std::int64_t* proj_dims,
                              std::uint8_t proj_rank, std::uint8_t proj_type, const void* r_data,
                              const std::int64_t* r_dims, std::uint8_t r_rank, std::uint8_t r_type, double eps,
                              void* stream, std::uint8_t compute_type,
    const std::function<void*(std::uint64_t)>& allocate_workspace) {
    const float eps_storage = static_cast<float>(eps);
    const FTrainStorageView views[]{
        makeDeviceTensorView(x_data, x_dims, x_rank, static_cast<FTrainNumericType>(x_type)),
        makeDeviceTensorView(weight_data, weight_dims, weight_rank, static_cast<FTrainNumericType>(weight_type)),
        makeDeviceTensorView(proj_data, proj_dims, proj_rank, static_cast<FTrainNumericType>(proj_type)),
        makeDeviceTensorView(r_data, r_dims, r_rank, static_cast<FTrainNumericType>(r_type)),
        makeHostScalarView(&eps_storage, FTRAIN_NUMERIC_TYPE_FP32)};
    return executeWithWorkspace<FTrainProjRmsFwdOpId>(
        views,
        [](FTrainPattern pattern, FTrainProjRmsFwdOpId* operation, const auto& ids) {
            return ftrainPatternAddProjRmsFwd(pattern, operation, ids[0], ids[1], ids[2], ids[3], ids[4]);
        },
        [&](FTrainArgs args, FTrainProjRmsFwdOpId operation) {
            return ftrainArgsSetProjRmsFwd(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        stream, allocate_workspace);
}

unsigned char callProjRmsBwd(const void* grad_proj_data, const std::int64_t* grad_proj_dims,
                             std::uint8_t grad_proj_rank, std::uint8_t grad_proj_type, const void* grad_r_data,
                             const std::int64_t* grad_r_dims, std::uint8_t grad_r_rank, std::uint8_t grad_r_type,
                             const void* x_data, const std::int64_t* x_dims, std::uint8_t x_rank, std::uint8_t x_type,
                             const void* weight_data, const std::int64_t* weight_dims, std::uint8_t weight_rank,
                             std::uint8_t weight_type, const void* r_data, const std::int64_t* r_dims,
                             std::uint8_t r_rank, std::uint8_t r_type, const void* grad_x_data,
                             const std::int64_t* grad_x_dims, std::uint8_t grad_x_rank, std::uint8_t grad_x_type,
                             const void* grad_weight_data, const std::int64_t* grad_weight_dims,
                             std::uint8_t grad_weight_rank, std::uint8_t grad_weight_type, double eps, void* stream,
                             std::uint8_t compute_type) {
    const float eps_storage = static_cast<float>(eps);
    return static_cast<unsigned char>(ftrainProjRmsBwd(
        makeDeviceTensorView(grad_proj_data, grad_proj_dims, grad_proj_rank,
                             static_cast<FTrainNumericType>(grad_proj_type)),
        makeDeviceTensorView(grad_r_data, grad_r_dims, grad_r_rank, static_cast<FTrainNumericType>(grad_r_type)),
        makeDeviceTensorView(x_data, x_dims, x_rank, static_cast<FTrainNumericType>(x_type)),
        makeDeviceTensorView(weight_data, weight_dims, weight_rank, static_cast<FTrainNumericType>(weight_type)),
        makeDeviceTensorView(r_data, r_dims, r_rank, static_cast<FTrainNumericType>(r_type)),
        makeDeviceTensorView(grad_x_data, grad_x_dims, grad_x_rank, static_cast<FTrainNumericType>(grad_x_type)),
        makeDeviceTensorView(grad_weight_data, grad_weight_dims, grad_weight_rank,
                             static_cast<FTrainNumericType>(grad_weight_type)),
        makeHostScalarView(&eps_storage, FTRAIN_NUMERIC_TYPE_FP32), static_cast<FTrainNumericType>(compute_type),
        nullptr, 0, static_cast<FTrainStream>(stream)));
}

unsigned char callProjRmsComputeHFwd(
    const void* x_data, const std::int64_t* x_dims, std::uint8_t x_rank, std::uint8_t x_type, const void* weight_data,
    const std::int64_t* weight_dims, std::uint8_t weight_rank, std::uint8_t weight_type, const void* alpha_pre_data,
    const std::int64_t* alpha_pre_dims, std::uint8_t alpha_pre_rank, const void* alpha_post_data,
    const std::int64_t* alpha_post_dims, std::uint8_t alpha_post_rank, const void* alpha_res_data,
    const std::int64_t* alpha_res_dims, std::uint8_t alpha_res_rank, const void* bias_data,
    const std::int64_t* bias_dims, std::uint8_t bias_rank, const void* h_pre_data, const std::int64_t* h_pre_dims,
    std::uint8_t h_pre_rank, std::uint8_t h_pre_type, const void* h_post_data, const std::int64_t* h_post_dims,
    std::uint8_t h_post_rank, std::uint8_t h_post_type, const void* h_res_data, const std::int64_t* h_res_dims,
    std::uint8_t h_res_rank, std::uint8_t h_res_type, const void* r_data, const std::int64_t* r_dims,
    std::uint8_t r_rank, std::uint8_t r_type, const void* proj_data, const std::int64_t* proj_dims,
    std::uint8_t proj_rank, std::uint8_t proj_type, int64_t n, double eps, double compute_h_eps,
    void* stream, std::uint8_t compute_type,
    const std::function<void*(std::uint64_t)>& allocate_workspace) {
    const std::int64_t n_storage      = n;
    const float eps_storage           = static_cast<float>(eps);
    const float compute_h_eps_storage = static_cast<float>(compute_h_eps);
    const FTrainStorageView views[]{
        makeDeviceTensorView(x_data, x_dims, x_rank, static_cast<FTrainNumericType>(x_type)),
        makeDeviceTensorView(weight_data, weight_dims, weight_rank, static_cast<FTrainNumericType>(weight_type)),
        makeDeviceTensorView(alpha_pre_data, alpha_pre_dims, alpha_pre_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(alpha_post_data, alpha_post_dims, alpha_post_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(alpha_res_data, alpha_res_dims, alpha_res_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(bias_data, bias_dims, bias_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(h_pre_data, h_pre_dims, h_pre_rank, static_cast<FTrainNumericType>(h_pre_type)),
        makeDeviceTensorView(h_post_data, h_post_dims, h_post_rank, static_cast<FTrainNumericType>(h_post_type)),
        makeDeviceTensorView(h_res_data, h_res_dims, h_res_rank, static_cast<FTrainNumericType>(h_res_type)),
        makeDeviceTensorView(r_data, r_dims, r_rank, static_cast<FTrainNumericType>(r_type)),
        makeDeviceTensorView(proj_data, proj_dims, proj_rank, static_cast<FTrainNumericType>(proj_type)),
        makeHostScalarView(&n_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&eps_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&compute_h_eps_storage, FTRAIN_NUMERIC_TYPE_FP32)};
    return executeWithWorkspace<FTrainProjRmsComputeHFwdOpId>(
        views,
        [](FTrainPattern pattern, FTrainProjRmsComputeHFwdOpId* operation, const auto& ids) {
            return ftrainPatternAddProjRmsComputeHFwd(pattern, operation, ids[0], ids[1], ids[2], ids[3], ids[4],
                                                      ids[5], ids[6], ids[7], ids[8], ids[9], ids[10], ids[11], ids[12],
                                                      ids[13]);
        },
        [&](FTrainArgs args, FTrainProjRmsComputeHFwdOpId operation) {
            return ftrainArgsSetProjRmsComputeHFwd(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        stream, allocate_workspace);
}

unsigned char callProjRmsComputeHBwd(
    const void* grad_h_pre_data, const std::int64_t* grad_h_pre_dims, std::uint8_t grad_h_pre_rank,
    std::uint8_t grad_h_pre_type, const void* grad_h_post_data, const std::int64_t* grad_h_post_dims,
    std::uint8_t grad_h_post_rank, std::uint8_t grad_h_post_type, const void* grad_h_res_data,
    const std::int64_t* grad_h_res_dims, std::uint8_t grad_h_res_rank, std::uint8_t grad_h_res_type,
    const void* grad_r_data, const std::int64_t* grad_r_dims, std::uint8_t grad_r_rank, std::uint8_t grad_r_type,
    const void* h_pre_data, const std::int64_t* h_pre_dims, std::uint8_t h_pre_rank, std::uint8_t h_pre_type,
    const void* h_post_data, const std::int64_t* h_post_dims, std::uint8_t h_post_rank, std::uint8_t h_post_type,
    const void* proj_data, const std::int64_t* proj_dims, std::uint8_t proj_rank, std::uint8_t proj_type,
    const void* r_ch_data, const std::int64_t* r_ch_dims, std::uint8_t r_ch_rank, std::uint8_t r_ch_type,
    const void* x_data, const std::int64_t* x_dims, std::uint8_t x_rank, std::uint8_t x_type, const void* weight_data,
    const std::int64_t* weight_dims, std::uint8_t weight_rank, std::uint8_t weight_type, const void* alpha_pre_data,
    const std::int64_t* alpha_pre_dims, std::uint8_t alpha_pre_rank, const void* alpha_post_data,
    const std::int64_t* alpha_post_dims, std::uint8_t alpha_post_rank, const void* alpha_res_data,
    const std::int64_t* alpha_res_dims, std::uint8_t alpha_res_rank, const void* grad_x_data,
    const std::int64_t* grad_x_dims, std::uint8_t grad_x_rank, std::uint8_t grad_x_type, const void* grad_weight_data,
    const std::int64_t* grad_weight_dims, std::uint8_t grad_weight_rank, std::uint8_t grad_weight_type,
    const void* grad_alpha_data, const std::int64_t* grad_alpha_dims, std::uint8_t grad_alpha_rank,
    const void* grad_bias_data, const std::int64_t* grad_bias_dims, std::uint8_t grad_bias_rank, int64_t n, double eps,
    double compute_h_eps, void* stream, std::uint8_t compute_type,
    const std::function<void*(std::uint64_t)>& allocate_workspace) {
    const std::int64_t n_storage      = n;
    const float eps_storage           = static_cast<float>(eps);
    const float compute_h_eps_storage = static_cast<float>(compute_h_eps);
    const FTrainStorageView views[]{
        makeDeviceTensorView(grad_h_pre_data, grad_h_pre_dims, grad_h_pre_rank,
                             static_cast<FTrainNumericType>(grad_h_pre_type)),
        makeDeviceTensorView(grad_h_post_data, grad_h_post_dims, grad_h_post_rank,
                             static_cast<FTrainNumericType>(grad_h_post_type)),
        makeDeviceTensorView(grad_h_res_data, grad_h_res_dims, grad_h_res_rank,
                             static_cast<FTrainNumericType>(grad_h_res_type)),
        makeDeviceTensorView(grad_r_data, grad_r_dims, grad_r_rank, static_cast<FTrainNumericType>(grad_r_type)),
        makeDeviceTensorView(h_pre_data, h_pre_dims, h_pre_rank, static_cast<FTrainNumericType>(h_pre_type)),
        makeDeviceTensorView(h_post_data, h_post_dims, h_post_rank, static_cast<FTrainNumericType>(h_post_type)),
        makeDeviceTensorView(proj_data, proj_dims, proj_rank, static_cast<FTrainNumericType>(proj_type)),
        makeDeviceTensorView(r_ch_data, r_ch_dims, r_ch_rank, static_cast<FTrainNumericType>(r_ch_type)),
        makeDeviceTensorView(x_data, x_dims, x_rank, static_cast<FTrainNumericType>(x_type)),
        makeDeviceTensorView(weight_data, weight_dims, weight_rank, static_cast<FTrainNumericType>(weight_type)),
        makeDeviceTensorView(alpha_pre_data, alpha_pre_dims, alpha_pre_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(alpha_post_data, alpha_post_dims, alpha_post_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(alpha_res_data, alpha_res_dims, alpha_res_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(grad_x_data, grad_x_dims, grad_x_rank, static_cast<FTrainNumericType>(grad_x_type)),
        makeDeviceTensorView(grad_weight_data, grad_weight_dims, grad_weight_rank,
                             static_cast<FTrainNumericType>(grad_weight_type)),
        makeDeviceTensorView(grad_alpha_data, grad_alpha_dims, grad_alpha_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeDeviceTensorView(grad_bias_data, grad_bias_dims, grad_bias_rank, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&n_storage, FTRAIN_NUMERIC_TYPE_INT64),
        makeHostScalarView(&eps_storage, FTRAIN_NUMERIC_TYPE_FP32),
        makeHostScalarView(&compute_h_eps_storage, FTRAIN_NUMERIC_TYPE_FP32)};
    return executeWithWorkspace<FTrainProjRmsComputeHBwdOpId>(
        views,
        [](FTrainPattern pattern, FTrainProjRmsComputeHBwdOpId* operation, const auto& ids) {
            return ftrainPatternAddProjRmsComputeHBwd(pattern, operation, ids[0], ids[1], ids[2], ids[3], ids[4],
                                                      ids[5], ids[6], ids[7], ids[8], ids[9], ids[10], ids[11], ids[12],
                                                      ids[13], ids[14], ids[15], ids[16], ids[17], ids[18], ids[19]);
        },
        [&](FTrainArgs args, FTrainProjRmsComputeHBwdOpId operation) {
            return ftrainArgsSetProjRmsComputeHBwd(args, operation, static_cast<FTrainNumericType>(compute_type));
        },
        stream, allocate_workspace);
}

namespace {

FTrainStorageView makeDeviceMatrixView(const void* memory, const std::int64_t* dims) {
    return FTrainStorageView{const_cast<void*>(memory),    dims, nullptr, 2, FTRAIN_NUMERIC_TYPE_FP32,
                             FTRAIN_INDEX_TYPE_CONTINUOUS, false};
}

FTrainStorageView makeHostScalarView(const void* value) {
    return FTrainStorageView{const_cast<void*>(value),     nullptr, nullptr, 0, FTRAIN_NUMERIC_TYPE_FP32,
                             FTRAIN_INDEX_TYPE_CONTINUOUS, true};
}

}  // namespace

// The HIP-flavored half of the binding: builds StorageViews from plain
// pointers and calls the staged C API. See flash_train_torch.cpp for why the
// two worlds stay in separate translation units.
unsigned char callFp32Gemm(const void* a, const std::int64_t* a_dims, const void* b, const std::int64_t* b_dims,
                           const void* c, const std::int64_t* c_dims, void* d, const std::int64_t* d_dims,
                           const void* alpha, const void* beta, void* stream) {
    return static_cast<unsigned char>(
        ftrainGemm(makeDeviceMatrixView(a, a_dims), makeDeviceMatrixView(b, b_dims), makeDeviceMatrixView(c, c_dims),
                   makeDeviceMatrixView(d, d_dims), makeHostScalarView(alpha), makeHostScalarView(beta),
                   FTRAIN_NUMERIC_TYPE_FP32, nullptr, 0, static_cast<FTrainStream>(stream)));
}

namespace {
thread_local std::string gdn_error;

unsigned char recordGdnStatus(FTrainStatus status) {
    if (status != FTRAIN_STATUS_SUCCESS) gdn_error = ftrainGetLastMessage();
    return status;
}
}  // namespace

const char* lastGdnMessage() { return gdn_error.c_str(); }

void* prepareGdnPlan(int kind, const void* const* memory, const std::int64_t* const* dims, const std::uint8_t* ranks,
                     const std::uint8_t* types, float scale, std::uint64_t* workspace_bytes, unsigned char* result) {
    const int count       = kind == 0 ? 8 : kind == 1 ? 14 : kind == 2 ? 7 : 13;
    FTrainPattern pattern = nullptr;
    FTrainOps ops         = nullptr;
    FTrainArgs args       = nullptr;
    FTrainPlan plan       = nullptr;
    FTrainTensorId ids[14]{};
    FTrainGdnForwardOpId gdn_fwd{};
    FTrainGdnBackwardOpId gdn_bwd{};
    FTrainGdn2ForwardOpId gdn2_fwd{};
    FTrainGdn2BackwardOpId gdn2_bwd{};
    FTrainStatus status = ftrainPatternCreate(&pattern);
    for (int i = 0; i < count && status == FTRAIN_STATUS_SUCCESS; ++i)
        status = ftrainPatternAddTensor(pattern, &ids[i]);
    if (status == FTRAIN_STATUS_SUCCESS) {
        if (kind == 0)
            status = ftrainPatternAddGdnForward(pattern, &gdn_fwd, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5],
                                                ids[6], ids[7]);
        else if (kind == 1)
            status = ftrainPatternAddGdnBackward(pattern, &gdn_bwd, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5],
                                                 ids[6], ids[7], ids[8], ids[9], ids[10], ids[11], ids[12], ids[13]);
        else if (kind == 2)
            status =
                ftrainPatternAddGdn2Forward(pattern, &gdn2_fwd, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6]);
        else
            status = ftrainPatternAddGdn2Backward(pattern, &gdn2_bwd, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5],
                                                  ids[6], ids[7], ids[8], ids[9], ids[10], ids[11], ids[12]);
    }
    if (status == FTRAIN_STATUS_SUCCESS) status = ftrainOpsCreate(&ops, pattern);
    if (status == FTRAIN_STATUS_SUCCESS) status = ftrainArgsCreate(&args, ops);
    for (int i = 0; i < count && status == FTRAIN_STATUS_SUCCESS; ++i) {
        const FTrainStorageView view{const_cast<void*>(memory[i]), dims[i], nullptr, ranks[i], types[i],
                                     FTRAIN_INDEX_TYPE_CONTINUOUS, false};
        status = ftrainArgsSetTensor(args, ids[i], view);
    }
    if (status == FTRAIN_STATUS_SUCCESS) {
        if (kind == 0)
            status = ftrainArgsSetGdnForward(args, gdn_fwd, scale);
        else if (kind == 1)
            status = ftrainArgsSetGdnBackward(args, gdn_bwd, scale);
        else if (kind == 2)
            status = ftrainArgsSetGdn2Forward(args, gdn2_fwd, scale);
        else
            status = ftrainArgsSetGdn2Backward(args, gdn2_bwd, scale);
    }
    if (status == FTRAIN_STATUS_SUCCESS) status = ftrainPlanCreate(&plan, args);
    if (status == FTRAIN_STATUS_SUCCESS)
        status = ftrainPlanGetPrimitiveRequiredWorkspaceBytes(plan, 0, workspace_bytes);
    *result = recordGdnStatus(status);
    if (args) ftrainArgsDestroy(args);
    if (ops) ftrainOpsDestroy(ops);
    if (pattern) ftrainPatternDestroy(pattern);
    if (status != FTRAIN_STATUS_SUCCESS && plan) ftrainPlanDestroy(plan);
    return status == FTRAIN_STATUS_SUCCESS ? plan : nullptr;
}

unsigned char executeGdnPlan(void* plan, void* workspace, std::uint64_t workspace_bytes, void* stream) {
    return recordGdnStatus(ftrainPlanExecutePrimitive(static_cast<FTrainPlan>(plan), 0, workspace, workspace_bytes,
                                                      static_cast<FTrainStream>(stream)));
}

void destroyGdnPlan(void* plan) {
    if (plan) ftrainPlanDestroy(static_cast<FTrainPlan>(plan));
}

namespace {

FTrainStorageView makeKdaView(const KdaBridgeView& v) {
    static const std::int64_t kEmpty[1] = {0};
    const FTrainNumericType type        = v.type == kKdaBf16   ? FTRAIN_NUMERIC_TYPE_BF16
                                          : v.type == kKdaFp32 ? FTRAIN_NUMERIC_TYPE_FP32
                                                               : FTRAIN_NUMERIC_TYPE_INT32;
    if (v.memory == nullptr) {  // unused optional port
        return FTrainStorageView{nullptr, kEmpty, nullptr, 1, type, FTRAIN_INDEX_TYPE_CONTINUOUS, false};
    }
    return FTrainStorageView{const_cast<void*>(v.memory),  v.dims, nullptr, static_cast<std::uint8_t>(v.num_dims), type,
                             FTRAIN_INDEX_TYPE_CONTINUOUS, false};
}

FTrainKdaAttributes makeKdaAttributes(const KdaBridgeAttributes& a) {
    return FTrainKdaAttributes{a.scale, a.lower_bound, a.gate_in_kernel, a.l2norm_qk, a.cp_phase};
}

template<typename Tensors, std::size_t N, typename Query, typename Exec>
unsigned char callKda(const KdaBridgeView* views, KdaBridgeAttributes attributes, void* workspace,
                      std::uint64_t workspace_bytes, std::uint64_t* query_bytes, void* stream, const char** message,
                      Query query, Exec exec) {
    static_assert(sizeof(Tensors) == N * sizeof(FTrainStorageView));
    FTrainStorageView ports[N];
    for (std::size_t i = 0; i < N; ++i) { ports[i] = makeKdaView(views[i]); }
    const Tensors* tensors    = reinterpret_cast<const Tensors*>(ports);
    const FTrainStatus status = query_bytes != nullptr ? query(tensors, makeKdaAttributes(attributes), query_bytes)
                                                       : exec(tensors, makeKdaAttributes(attributes), workspace,
                                                              workspace_bytes, static_cast<FTrainStream>(stream));
    if (status != FTRAIN_STATUS_SUCCESS && message != nullptr) { *message = ftrainGetLastMessage(); }
    return static_cast<unsigned char>(status);
}

template<std::size_t N, typename OpId>
struct KdaPlanEntry {
    FTrainOps ops{nullptr};
    std::array<FTrainTensorId, N> ports{};
    OpId op{};
    FTrainStatus status{FTRAIN_STATUS_SUCCESS};
};

using KdaForwardPlanEntry  = KdaPlanEntry<19, FTrainKdaForwardOpId>;
using KdaBackwardPlanEntry = KdaPlanEntry<27, FTrainKdaBackwardOpId>;

template<typename Entry, typename AddOp>
Entry buildKdaPlanEntry(AddOp&& add_op) {
    Entry entry;
    FTrainPattern pattern = nullptr;
    FTrainStatus status   = ftrainPatternCreate(&pattern);
    for (FTrainTensorId& id : entry.ports) {
        if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPatternAddTensor(pattern, &id); }
    }
    if (status == FTRAIN_STATUS_SUCCESS) { status = add_op(pattern, entry); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainOpsCreate(&entry.ops, pattern); }
    if (pattern != nullptr) { ftrainPatternDestroy(pattern); }
    entry.status = status;
    return entry;
}

const KdaForwardPlanEntry& kdaForwardPlanEntry() {
    static const KdaForwardPlanEntry entry =
        buildKdaPlanEntry<KdaForwardPlanEntry>([](FTrainPattern pattern, KdaForwardPlanEntry& e) {
            const auto& p = e.ports;
            return ftrainPatternAddKdaForward(pattern, &e.op, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
                                              p[9], p[10], p[11], p[12], p[13], p[14], p[15], p[16], p[17], p[18]);
        });
    return entry;
}

const KdaBackwardPlanEntry& kdaBackwardPlanEntry() {
    static const KdaBackwardPlanEntry entry =
        buildKdaPlanEntry<KdaBackwardPlanEntry>([](FTrainPattern pattern, KdaBackwardPlanEntry& e) {
            const auto& p = e.ports;
            return ftrainPatternAddKdaBackward(pattern, &e.op, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8],
                                               p[9], p[10], p[11], p[12], p[13], p[14], p[15], p[16], p[17], p[18],
                                               p[19], p[20], p[21], p[22], p[23], p[24], p[25], p[26]);
        });
    return entry;
}

FTrainStatus setKdaPlanOp(FTrainArgs args, FTrainKdaForwardOpId op, FTrainKdaAttributes a) {
    return ftrainArgsSetKdaForward(args, op, a);
}
FTrainStatus setKdaPlanOp(FTrainArgs args, FTrainKdaBackwardOpId op, FTrainKdaAttributes a) {
    return ftrainArgsSetKdaBackward(args, op, a);
}

template<typename Entry>
void* createKdaPlanImpl(const Entry& entry, const KdaBridgeView* views, KdaBridgeAttributes attributes,
                        std::uint64_t* workspace_bytes, unsigned char* status_out, const char** message) {
    if (entry.status != FTRAIN_STATUS_SUCCESS) {
        if (message != nullptr) { *message = ftrainGetLastMessage(); }
        *status_out = static_cast<unsigned char>(entry.status);
        return nullptr;
    }
    FTrainArgs args     = nullptr;
    FTrainPlan plan     = nullptr;
    FTrainStatus status = ftrainArgsCreate(&args, entry.ops);
    for (std::size_t i = 0; i < entry.ports.size() && status == FTRAIN_STATUS_SUCCESS; ++i) {
        status = ftrainArgsSetTensor(args, entry.ports[i], makeKdaView(views[i]));
    }
    if (status == FTRAIN_STATUS_SUCCESS) { status = setKdaPlanOp(args, entry.op, makeKdaAttributes(attributes)); }
    if (status == FTRAIN_STATUS_SUCCESS) { status = ftrainPlanCreate(&plan, args); }
    if (status == FTRAIN_STATUS_SUCCESS) {
        status = ftrainPlanGetPrimitiveRequiredWorkspaceBytes(plan, 0, workspace_bytes);
    }
    if (status != FTRAIN_STATUS_SUCCESS && message != nullptr) { *message = ftrainGetLastMessage(); }
    if (args != nullptr) { ftrainArgsDestroy(args); }
    if (status != FTRAIN_STATUS_SUCCESS && plan != nullptr) {
        ftrainPlanDestroy(plan);
        plan = nullptr;
    }
    *status_out = static_cast<unsigned char>(status);
    return plan;
}

}  // namespace

void* createKdaForwardPlan(const KdaBridgeView* views, KdaBridgeAttributes attributes,
                           std::uint64_t* workspace_bytes, unsigned char* status_out, const char** message) {
    return createKdaPlanImpl(kdaForwardPlanEntry(), views, attributes, workspace_bytes, status_out, message);
}

void* createKdaBackwardPlan(const KdaBridgeView* views, KdaBridgeAttributes attributes,
                            std::uint64_t* workspace_bytes, unsigned char* status_out, const char** message) {
    return createKdaPlanImpl(kdaBackwardPlanEntry(), views, attributes, workspace_bytes, status_out, message);
}

unsigned char executeKdaPlan(void* plan, void* workspace, std::uint64_t workspace_bytes, void* stream,
                             const char** message) {
    const FTrainStatus status = ftrainPlanExecutePrimitive(static_cast<FTrainPlan>(plan), 0, workspace, workspace_bytes,
                                                           static_cast<FTrainStream>(stream));
    if (status != FTRAIN_STATUS_SUCCESS && message != nullptr) { *message = ftrainGetLastMessage(); }
    return static_cast<unsigned char>(status);
}

void destroyKdaPlan(void* plan) {
    if (plan != nullptr) { ftrainPlanDestroy(static_cast<FTrainPlan>(plan)); }
}

std::uint64_t kdaStateElements(std::int64_t tokens, std::int64_t heads, std::int64_t seqs, bool has_cu_seqlens) {
    return ftrainKdaStateElements(tokens, heads, seqs, has_cu_seqlens ? 1 : 0);
}

std::uint64_t kdaSavedHElements(std::int64_t tokens, std::int64_t heads, std::int64_t seqs, bool has_cu_seqlens) {
    return ftrainKdaSavedHElements(tokens, heads, seqs, has_cu_seqlens ? 1 : 0);
}

unsigned char callKdaForward(const KdaBridgeView* views, KdaBridgeAttributes attributes, void* workspace,
                             std::uint64_t workspace_bytes, std::uint64_t* query_bytes, void* stream,
                             const char** message) {
    return callKda<FTrainKdaForwardTensors, 19>(views, attributes, workspace, workspace_bytes, query_bytes, stream,
                                                message, ftrainKdaForwardGetWorkspaceBytes, ftrainKdaForward);
}

unsigned char callKdaBackward(const KdaBridgeView* views, KdaBridgeAttributes attributes, void* workspace,
                              std::uint64_t workspace_bytes, std::uint64_t* query_bytes, void* stream,
                              const char** message) {
    return callKda<FTrainKdaBackwardTensors, 27>(views, attributes, workspace, workspace_bytes, query_bytes, stream,
                                                 message, ftrainKdaBackwardGetWorkspaceBytes, ftrainKdaBackward);
}

}  // namespace flash_train_torch
