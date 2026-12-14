// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <pybind11/native_enum.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

#include <flash_train/flash_train.h>

// The SDK header does not declare the DSA operators of the refactor yet; remove this block once it does. Every
// operator has the same six calls. A plan's ports follow the contract that common.h states for the operator's
// ftrainPatternAdd<Op> function; its scalars are passed by value, grad_loss as a rank-zero FP32 view, and an absent
// optional port is a null rank-one view of length zero.

/**
 * @brief How the number of a compressed group becomes the physical row of the compressed block.
 */
typedef enum {
    FTRAIN_DSA_COMPRESSED_LAYOUT_RANK_MAJOR     = 0, /**< Through seq_to_rank_row. */
    FTRAIN_DSA_COMPRESSED_LAYOUT_SEQUENCE_MAJOR = 1, /**< The number is the row. */
    FTRAIN_DSA_COMPRESSED_LAYOUT_PHYSICAL       = 2, /**< compressed_topk holds physical rows already. */
} FTrainDSACompressedLayout;

extern "C" {

typedef struct FTrainDSAIndexerFwdStruct* FTrainDSAIndexerFwd;
typedef struct FTrainDSAIndexerFwdPlanStruct* FTrainDSAIndexerFwdPlan;

FTRAIN_API FTrainStatus ftrainDSAIndexerFwdOpCreate(FTrainDSAIndexerFwd* operation);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanCreate(FTrainDSAIndexerFwd operation, FTrainStorageView q,
                                                      FTrainStorageView k, FTrainStorageView w,
                                                      FTrainStorageView scores, int64_t ratio, float sm_scale,
                                                      FTrainDSAIndexerFwdPlan* plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanGetPrimWs(FTrainDSAIndexerFwdPlan plan, uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanExecutePrim(FTrainDSAIndexerFwdPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanDestroy(FTrainDSAIndexerFwdPlan plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdOpDestroy(FTrainDSAIndexerFwd operation);

typedef struct FTrainDSAIndexerFwdThdStruct* FTrainDSAIndexerFwdThd;
typedef struct FTrainDSAIndexerFwdThdPlanStruct* FTrainDSAIndexerFwdThdPlan;

FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdOpCreate(FTrainDSAIndexerFwdThd* operation);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanCreate(
    FTrainDSAIndexerFwdThd operation, FTrainStorageView q, FTrainStorageView k, FTrainStorageView w,
    FTrainStorageView cu_seqlens_q, FTrainStorageView cu_seqlens_kv, FTrainStorageView q_causal_offsets,
    FTrainStorageView scores, int64_t ratio, float sm_scale, int64_t max_seqlen_kv, FTrainDSAIndexerFwdThdPlan* plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanGetPrimWs(FTrainDSAIndexerFwdThdPlan plan, uint32_t index,
                                                            uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanExecutePrim(FTrainDSAIndexerFwdThdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanDestroy(FTrainDSAIndexerFwdThdPlan plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdOpDestroy(FTrainDSAIndexerFwdThd operation);

typedef struct FTrainDSADenseIndexerScoreStruct* FTrainDSADenseIndexerScore;
typedef struct FTrainDSADenseIndexerScorePlanStruct* FTrainDSADenseIndexerScorePlan;

FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreOpCreate(FTrainDSADenseIndexerScore* operation);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanCreate(FTrainDSADenseIndexerScore operation, FTrainStorageView q,
                                                             FTrainStorageView k, FTrainStorageView w,
                                                             FTrainStorageView out, FTrainStorageView denom,
                                                             int64_t ratio, float sm_scale,
                                                             FTrainDSADenseIndexerScorePlan* plan);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanGetPrimWs(FTrainDSADenseIndexerScorePlan plan, uint32_t index,
                                                                uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanExecutePrim(FTrainDSADenseIndexerScorePlan plan, uint32_t index,
                                                                  void* workspace, uint64_t workspace_bytes,
                                                                  FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanDestroy(FTrainDSADenseIndexerScorePlan plan);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreOpDestroy(FTrainDSADenseIndexerScore operation);

typedef struct FTrainDSADenseIndexerScoreThdStruct* FTrainDSADenseIndexerScoreThd;
typedef struct FTrainDSADenseIndexerScoreThdPlanStruct* FTrainDSADenseIndexerScoreThdPlan;

FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdOpCreate(FTrainDSADenseIndexerScoreThd* operation);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanCreate(
    FTrainDSADenseIndexerScoreThd operation, FTrainStorageView q, FTrainStorageView k, FTrainStorageView w,
    FTrainStorageView cu_seqlens_q, FTrainStorageView cu_seqlens_kv, FTrainStorageView q_causal_offsets,
    FTrainStorageView out, FTrainStorageView denom, int64_t ratio, float sm_scale, int64_t max_seqlen_kv,
    FTrainDSADenseIndexerScoreThdPlan* plan);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanGetPrimWs(FTrainDSADenseIndexerScoreThdPlan plan,
                                                                   uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanExecutePrim(FTrainDSADenseIndexerScoreThdPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanDestroy(FTrainDSADenseIndexerScoreThdPlan plan);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdOpDestroy(FTrainDSADenseIndexerScoreThd operation);

typedef struct FTrainDSADenseAttnScoreStruct* FTrainDSADenseAttnScore;
typedef struct FTrainDSADenseAttnScorePlanStruct* FTrainDSADenseAttnScorePlan;

FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreOpCreate(FTrainDSADenseAttnScore* operation);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanCreate(FTrainDSADenseAttnScore operation, FTrainStorageView q,
                                                          FTrainStorageView k, FTrainStorageView lse,
                                                          FTrainStorageView out, FTrainStorageView denom, int64_t ratio,
                                                          float softmax_scale, FTrainDSADenseAttnScorePlan* plan);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanGetPrimWs(FTrainDSADenseAttnScorePlan plan, uint32_t index,
                                                             uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanExecutePrim(FTrainDSADenseAttnScorePlan plan, uint32_t index,
                                                               void* workspace, uint64_t workspace_bytes,
                                                               FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanDestroy(FTrainDSADenseAttnScorePlan plan);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreOpDestroy(FTrainDSADenseAttnScore operation);

typedef struct FTrainDSADenseAttnScoreThdStruct* FTrainDSADenseAttnScoreThd;
typedef struct FTrainDSADenseAttnScoreThdPlanStruct* FTrainDSADenseAttnScoreThdPlan;

FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdOpCreate(FTrainDSADenseAttnScoreThd* operation);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanCreate(
    FTrainDSADenseAttnScoreThd operation, FTrainStorageView q, FTrainStorageView k, FTrainStorageView lse,
    FTrainStorageView cu_seqlens_q, FTrainStorageView cu_seqlens_kv, FTrainStorageView q_causal_offsets,
    FTrainStorageView out, FTrainStorageView denom, int64_t ratio, float softmax_scale, int64_t max_seqlen_kv,
    FTrainDSADenseAttnScoreThdPlan* plan);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanGetPrimWs(FTrainDSADenseAttnScoreThdPlan plan, uint32_t index,
                                                                uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanExecutePrim(FTrainDSADenseAttnScoreThdPlan plan, uint32_t index,
                                                                  void* workspace, uint64_t workspace_bytes,
                                                                  FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanDestroy(FTrainDSADenseAttnScoreThdPlan plan);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdOpDestroy(FTrainDSADenseAttnScoreThd operation);

typedef struct FTrainDSASparseIndexerPredictStruct* FTrainDSASparseIndexerPredict;
typedef struct FTrainDSASparseIndexerPredictPlanStruct* FTrainDSASparseIndexerPredictPlan;

FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictOpCreate(FTrainDSASparseIndexerPredict* operation);
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanCreate(FTrainDSASparseIndexerPredict operation,
                                                                FTrainStorageView q, FTrainStorageView k,
                                                                FTrainStorageView w, FTrainStorageView topk_indices,
                                                                FTrainStorageView predict, float sm_scale,
                                                                bool topk_indices_global,
                                                                FTrainDSASparseIndexerPredictPlan* plan);
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanGetPrimWs(FTrainDSASparseIndexerPredictPlan plan,
                                                                   uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanExecutePrim(FTrainDSASparseIndexerPredictPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanDestroy(FTrainDSASparseIndexerPredictPlan plan);
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictOpDestroy(FTrainDSASparseIndexerPredict operation);

typedef struct FTrainDSASparseAttnTargetStruct* FTrainDSASparseAttnTarget;
typedef struct FTrainDSASparseAttnTargetPlanStruct* FTrainDSASparseAttnTargetPlan;

FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetOpCreate(FTrainDSASparseAttnTarget* operation);
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanCreate(FTrainDSASparseAttnTarget operation, FTrainStorageView q,
                                                            FTrainStorageView k, FTrainStorageView lse,
                                                            FTrainStorageView topk_indices, FTrainStorageView target,
                                                            float softmax_scale, bool topk_indices_global,
                                                            FTrainDSASparseAttnTargetPlan* plan);
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanGetPrimWs(FTrainDSASparseAttnTargetPlan plan, uint32_t index,
                                                               uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanExecutePrim(FTrainDSASparseAttnTargetPlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanDestroy(FTrainDSASparseAttnTargetPlan plan);
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetOpDestroy(FTrainDSASparseAttnTarget operation);

typedef struct FTrainDSASparseAttnFwdStruct* FTrainDSASparseAttnFwd;
typedef struct FTrainDSASparseAttnFwdPlanStruct* FTrainDSASparseAttnFwdPlan;

FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdOpCreate(FTrainDSASparseAttnFwd* operation);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanCreate(FTrainDSASparseAttnFwd operation, FTrainStorageView q,
                                                         FTrainStorageView kv, FTrainStorageView attn_sink,
                                                         FTrainStorageView topk_indices, FTrainStorageView topk_length,
                                                         FTrainStorageView out, FTrainStorageView lse,
                                                         float softmax_scale, FTrainDSASparseAttnFwdPlan* plan);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanGetPrimWs(FTrainDSASparseAttnFwdPlan plan, uint32_t index,
                                                            uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanExecutePrim(FTrainDSASparseAttnFwdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanDestroy(FTrainDSASparseAttnFwdPlan plan);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdOpDestroy(FTrainDSASparseAttnFwd operation);

typedef struct FTrainDSASparseAttnFwdIndexerStruct* FTrainDSASparseAttnFwdIndexer;
typedef struct FTrainDSASparseAttnFwdIndexerPlanStruct* FTrainDSASparseAttnFwdIndexerPlan;

FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerOpCreate(FTrainDSASparseAttnFwdIndexer* operation);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanCreate(
    FTrainDSASparseAttnFwdIndexer operation, FTrainStorageView q, FTrainStorageView kv, FTrainStorageView attn_sink,
    FTrainStorageView topk_indices, FTrainStorageView topk_length, FTrainStorageView out, FTrainStorageView max_logits,
    FTrainStorageView lse, FTrainStorageView lse_indexer, int64_t indexer_topk, float softmax_scale,
    FTrainDSASparseAttnFwdIndexerPlan* plan);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanGetPrimWs(FTrainDSASparseAttnFwdIndexerPlan plan,
                                                                   uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanExecutePrim(FTrainDSASparseAttnFwdIndexerPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanDestroy(FTrainDSASparseAttnFwdIndexerPlan plan);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerOpDestroy(FTrainDSASparseAttnFwdIndexer operation);

typedef struct FTrainDSASparseAttnBwdStruct* FTrainDSASparseAttnBwd;
typedef struct FTrainDSASparseAttnBwdPlanStruct* FTrainDSASparseAttnBwdPlan;

FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdOpCreate(FTrainDSASparseAttnBwd* operation);
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanCreate(FTrainDSASparseAttnBwd operation, FTrainStorageView q,
                                                         FTrainStorageView kv, FTrainStorageView out,
                                                         FTrainStorageView dout, FTrainStorageView lse,
                                                         FTrainStorageView attn_sink, FTrainStorageView topk_indices,
                                                         FTrainStorageView topk_length, FTrainStorageView dq,
                                                         FTrainStorageView dkv, FTrainStorageView dsink,
                                                         float softmax_scale, FTrainDSASparseAttnBwdPlan* plan);
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanGetPrimWs(FTrainDSASparseAttnBwdPlan plan, uint32_t index,
                                                            uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanExecutePrim(FTrainDSASparseAttnBwdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanDestroy(FTrainDSASparseAttnBwdPlan plan);
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdOpDestroy(FTrainDSASparseAttnBwd operation);

typedef struct FTrainDSAIndexerBwdSparseStruct* FTrainDSAIndexerBwdSparse;
typedef struct FTrainDSAIndexerBwdSparsePlanStruct* FTrainDSAIndexerBwdSparsePlan;

FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparseOpCreate(FTrainDSAIndexerBwdSparse* operation);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanCreate(
    FTrainDSAIndexerBwdSparse operation, FTrainStorageView index_q, FTrainStorageView weights,
    FTrainStorageView index_k, FTrainStorageView attn_score, FTrainStorageView index_score,
    FTrainStorageView topk_indices, FTrainStorageView grad_attn_score, FTrainStorageView dq, FTrainStorageView dw,
    FTrainStorageView dk, float sm_scale, float loss_coeff, FTrainStorageView grad_loss, bool topk_indices_global,
    FTrainDSAIndexerBwdSparsePlan* plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanGetPrimWs(FTrainDSAIndexerBwdSparsePlan plan, uint32_t index,
                                                               uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanExecutePrim(FTrainDSAIndexerBwdSparsePlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanDestroy(FTrainDSAIndexerBwdSparsePlan plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparseOpDestroy(FTrainDSAIndexerBwdSparse operation);

typedef struct FTrainDSAIndexerBwdDenseStruct* FTrainDSAIndexerBwdDense;
typedef struct FTrainDSAIndexerBwdDensePlanStruct* FTrainDSAIndexerBwdDensePlan;

FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseOpCreate(FTrainDSAIndexerBwdDense* operation);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanCreate(
    FTrainDSAIndexerBwdDense operation, FTrainStorageView index_q, FTrainStorageView weights, FTrainStorageView index_k,
    FTrainStorageView attn_score, FTrainStorageView attn_l1norm, FTrainStorageView index_score,
    FTrainStorageView index_lse, FTrainStorageView grad_index_score, FTrainStorageView dq, FTrainStorageView dw,
    FTrainStorageView dk, float sm_scale, float loss_coeff, FTrainStorageView grad_loss, int64_t ratio,
    FTrainDSAIndexerBwdDensePlan* plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanGetPrimWs(FTrainDSAIndexerBwdDensePlan plan, uint32_t index,
                                                              uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanExecutePrim(FTrainDSAIndexerBwdDensePlan plan, uint32_t index,
                                                                void* workspace, uint64_t workspace_bytes,
                                                                FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanDestroy(FTrainDSAIndexerBwdDensePlan plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseOpDestroy(FTrainDSAIndexerBwdDense operation);

typedef struct FTrainDSAIndexerBwdDenseThdStruct* FTrainDSAIndexerBwdDenseThd;
typedef struct FTrainDSAIndexerBwdDenseThdPlanStruct* FTrainDSAIndexerBwdDenseThdPlan;

FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdOpCreate(FTrainDSAIndexerBwdDenseThd* operation);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanCreate(
    FTrainDSAIndexerBwdDenseThd operation, FTrainStorageView index_q, FTrainStorageView weights,
    FTrainStorageView index_k, FTrainStorageView attn_score, FTrainStorageView attn_l1norm,
    FTrainStorageView index_score, FTrainStorageView index_lse, FTrainStorageView cu_seqlens_q,
    FTrainStorageView cu_seqlens_k, FTrainStorageView q_causal_offsets, FTrainStorageView grad_index_score,
    FTrainStorageView dq, FTrainStorageView dw, FTrainStorageView dk, float sm_scale, float loss_coeff,
    FTrainStorageView grad_loss, int64_t ratio, FTrainDSAIndexerBwdDenseThdPlan* plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanGetPrimWs(FTrainDSAIndexerBwdDenseThdPlan plan, uint32_t index,
                                                                 uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanExecutePrim(FTrainDSAIndexerBwdDenseThdPlan plan, uint32_t index,
                                                                   void* workspace, uint64_t workspace_bytes,
                                                                   FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanDestroy(FTrainDSAIndexerBwdDenseThdPlan plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdOpDestroy(FTrainDSAIndexerBwdDenseThd operation);

typedef struct FTrainDSAIndexerTopKStruct* FTrainDSAIndexerTopK;
typedef struct FTrainDSAIndexerTopKPlanStruct* FTrainDSAIndexerTopKPlan;

FTRAIN_API FTrainStatus ftrainDSAIndexerTopKOpCreate(FTrainDSAIndexerTopK* operation);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanCreate(FTrainDSAIndexerTopK operation, FTrainStorageView input_values,
                                                       FTrainStorageView seq_lens, FTrainStorageView out_indices,
                                                       FTrainStorageView out_values, int64_t top_k, int64_t next_n,
                                                       bool order_values, FTrainDSAIndexerTopKPlan* plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanGetPrimWs(FTrainDSAIndexerTopKPlan plan, uint32_t index,
                                                          uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanExecutePrim(FTrainDSAIndexerTopKPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanDestroy(FTrainDSAIndexerTopKPlan plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKOpDestroy(FTrainDSAIndexerTopK operation);

typedef struct FTrainDSAIndexerTopKThdStruct* FTrainDSAIndexerTopKThd;
typedef struct FTrainDSAIndexerTopKThdPlanStruct* FTrainDSAIndexerTopKThdPlan;

FTRAIN_API FTrainStatus ftrainDSAIndexerTopKThdOpCreate(FTrainDSAIndexerTopKThd* operation);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKThdPlanCreate(
    FTrainDSAIndexerTopKThd operation, FTrainStorageView input_values, FTrainStorageView cu_seqlens_q,
    FTrainStorageView cu_seqlens_kv, FTrainStorageView q_causal_offsets, FTrainStorageView out_indices,
    FTrainStorageView out_values, int64_t ratio, int64_t top_k, bool order_values, FTrainDSAIndexerTopKThdPlan* plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKThdPlanGetPrimWs(FTrainDSAIndexerTopKThdPlan plan, uint32_t index,
                                                             uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKThdPlanExecutePrim(FTrainDSAIndexerTopKThdPlan plan, uint32_t index,
                                                               void* workspace, uint64_t workspace_bytes,
                                                               FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKThdPlanDestroy(FTrainDSAIndexerTopKThdPlan plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKThdOpDestroy(FTrainDSAIndexerTopKThd operation);

typedef struct FTrainDSAThdCompressorCompactFwdStruct* FTrainDSAThdCompressorCompactFwd;
typedef struct FTrainDSAThdCompressorCompactFwdPlanStruct* FTrainDSAThdCompressorCompactFwdPlan;

FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdOpCreate(FTrainDSAThdCompressorCompactFwd* operation);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanCreate(
    FTrainDSAThdCompressorCompactFwd operation, FTrainStorageView hidden, FTrainStorageView halo,
    FTrainStorageView cu_seqlens, FTrainStorageView compact, FTrainStorageView group_ids, FTrainStorageView positions,
    FTrainStorageView local_cu, FTrainStorageView local_cu_comp, FTrainStorageView global_cu_comp, int64_t global_start,
    int64_t ratio, int64_t compressor_halo, FTrainDSAThdCompressorCompactFwdPlan* plan);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanGetPrimWs(FTrainDSAThdCompressorCompactFwdPlan plan,
                                                                      uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanExecutePrim(FTrainDSAThdCompressorCompactFwdPlan plan,
                                                                        uint32_t index, void* workspace,
                                                                        uint64_t workspace_bytes, FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanDestroy(FTrainDSAThdCompressorCompactFwdPlan plan);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdOpDestroy(FTrainDSAThdCompressorCompactFwd operation);

typedef struct FTrainDSAThdCompressorCompactBwdStruct* FTrainDSAThdCompressorCompactBwd;
typedef struct FTrainDSAThdCompressorCompactBwdPlanStruct* FTrainDSAThdCompressorCompactBwdPlan;

FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdOpCreate(FTrainDSAThdCompressorCompactBwd* operation);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanCreate(
    FTrainDSAThdCompressorCompactBwd operation, FTrainStorageView grad_compact, FTrainStorageView cu_seqlens,
    FTrainStorageView grad_hidden, FTrainStorageView grad_halo, int64_t global_start, int64_t ratio,
    int64_t compressor_halo, FTrainDSAThdCompressorCompactBwdPlan* plan);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanGetPrimWs(FTrainDSAThdCompressorCompactBwdPlan plan,
                                                                      uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanExecutePrim(FTrainDSAThdCompressorCompactBwdPlan plan,
                                                                        uint32_t index, void* workspace,
                                                                        uint64_t workspace_bytes, FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanDestroy(FTrainDSAThdCompressorCompactBwdPlan plan);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdOpDestroy(FTrainDSAThdCompressorCompactBwd operation);

typedef struct FTrainDSAThdCompressorRankRowStruct* FTrainDSAThdCompressorRankRow;
typedef struct FTrainDSAThdCompressorRankRowPlanStruct* FTrainDSAThdCompressorRankRowPlan;

FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowOpCreate(FTrainDSAThdCompressorRankRow* operation);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanCreate(
    FTrainDSAThdCompressorRankRow operation, FTrainStorageView cu_seqlens, FTrainStorageView cu_seqlens_comp,
    FTrainStorageView rank_rows, int64_t local_rows, int64_t cp_size, int64_t ratio, int64_t compressor_halo,
    int64_t capacity, FTrainDSAThdCompressorRankRowPlan* plan);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanGetPrimWs(FTrainDSAThdCompressorRankRowPlan plan,
                                                                   uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanExecutePrim(FTrainDSAThdCompressorRankRowPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanDestroy(FTrainDSAThdCompressorRankRowPlan plan);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowOpDestroy(FTrainDSAThdCompressorRankRow operation);

typedef struct FTrainDSAThdAttentionIndicesStruct* FTrainDSAThdAttentionIndices;
typedef struct FTrainDSAThdAttentionIndicesPlanStruct* FTrainDSAThdAttentionIndicesPlan;

FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesOpCreate(FTrainDSAThdAttentionIndices* operation);
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanCreate(
    FTrainDSAThdAttentionIndices operation, FTrainStorageView cu_seqlens, FTrainStorageView cu_unpadded,
    FTrainStorageView cu_compressed, FTrainStorageView compressed_topk, FTrainStorageView seq_to_rank_row,
    FTrainStorageView indices, FTrainStorageView topk_length, FTrainStorageView physical_rows,
    FTrainStorageView padding_mask, FTrainStorageView window_indices, int64_t global_start, int64_t window_halo,
    int64_t window_size, int64_t ratio, int64_t compressed_width, int64_t sequence_major_rows, int64_t compressed_rows,
    int64_t compressed_base, FTrainDSACompressedLayout layout, bool for_indexer_loss, bool mask_padding_rows,
    FTrainDSAThdAttentionIndicesPlan* plan);
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanGetPrimWs(FTrainDSAThdAttentionIndicesPlan plan, uint32_t index,
                                                                  uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanExecutePrim(FTrainDSAThdAttentionIndicesPlan plan,
                                                                    uint32_t index, void* workspace,
                                                                    uint64_t workspace_bytes, FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanDestroy(FTrainDSAThdAttentionIndicesPlan plan);
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesOpDestroy(FTrainDSAThdAttentionIndices operation);

typedef struct FTrainDSACompactifyStruct* FTrainDSACompactify;
typedef struct FTrainDSACompactifyPlanStruct* FTrainDSACompactifyPlan;

FTRAIN_API FTrainStatus ftrainDSACompactifyOpCreate(FTrainDSACompactify* operation);
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanCreate(FTrainDSACompactify operation, FTrainStorageView indices,
                                                      FTrainStorageView output, FTrainStorageView topk_length,
                                                      FTrainDSACompactifyPlan* plan);
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanGetPrimWs(FTrainDSACompactifyPlan plan, uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanExecutePrim(FTrainDSACompactifyPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanDestroy(FTrainDSACompactifyPlan plan);
FTRAIN_API FTrainStatus ftrainDSACompactifyOpDestroy(FTrainDSACompactify operation);

typedef struct FTrainDSACSACompressorFwdStruct* FTrainDSACSACompressorFwd;
typedef struct FTrainDSACSACompressorFwdPlanStruct* FTrainDSACSACompressorFwdPlan;

FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdOpCreate(FTrainDSACSACompressorFwd* operation);
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanCreate(
    FTrainDSACSACompressorFwd operation, FTrainStorageView kv, FTrainStorageView score, FTrainStorageView ape,
    FTrainStorageView cu_seqlens, FTrainStorageView cu_seqlens_comp, FTrainStorageView compressed, int64_t ratio,
    int64_t head_dim, int64_t coff, int64_t total_comp, FTrainDSACSACompressorFwdPlan* plan);
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanGetPrimWs(FTrainDSACSACompressorFwdPlan plan, uint32_t index,
                                                               uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanExecutePrim(FTrainDSACSACompressorFwdPlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanDestroy(FTrainDSACSACompressorFwdPlan plan);
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdOpDestroy(FTrainDSACSACompressorFwd operation);

typedef struct FTrainDSACSACompressorBwdStruct* FTrainDSACSACompressorBwd;
typedef struct FTrainDSACSACompressorBwdPlanStruct* FTrainDSACSACompressorBwdPlan;

FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdOpCreate(FTrainDSACSACompressorBwd* operation);
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanCreate(
    FTrainDSACSACompressorBwd operation, FTrainStorageView kv, FTrainStorageView score, FTrainStorageView ape,
    FTrainStorageView cu_seqlens, FTrainStorageView cu_seqlens_comp, FTrainStorageView grad_compressed,
    FTrainStorageView grad_kv, FTrainStorageView grad_score, FTrainStorageView grad_ape, int64_t ratio,
    int64_t head_dim, int64_t coff, FTrainDSACSACompressorBwdPlan* plan);
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanGetPrimWs(FTrainDSACSACompressorBwdPlan plan, uint32_t index,
                                                               uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanExecutePrim(FTrainDSACSACompressorBwdPlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 FTrainStream stream);
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanDestroy(FTrainDSACSACompressorBwdPlan plan);
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdOpDestroy(FTrainDSACSACompressorBwd operation);

}  // extern "C"

namespace py = pybind11;

namespace {

class HipDeviceGuard final {
  public:
    explicit HipDeviceGuard(int device) {
        if (hipGetDevice(&previous_) != hipSuccess || hipSetDevice(device) != hipSuccess) {
            throw std::runtime_error("Cannot select the DSA HIP device");
        }
    }
    ~HipDeviceGuard() { static_cast<void>(hipSetDevice(previous_)); }

  private:
    int previous_ = 0;
};

int64_t checkInteger(int64_t value, const char* name, int64_t minimum = 1) {
    const int64_t maximum = std::numeric_limits<int32_t>::max();
    if (value < minimum || value > maximum) {
        throw py::value_error(std::string(name) + " must be in [" + std::to_string(minimum) + ", " +
                              std::to_string(maximum) + "]");
    }
    return value;
}

std::string shapeString(at::IntArrayRef shape) {
    std::string result = "(";
    for (size_t index = 0; index < shape.size(); ++index) {
        result += (index == 0 ? "" : ", ") + std::to_string(shape[index]);
    }
    return result + (shape.size() == 1 ? ",)" : ")");
}

void check(FTrainStatus status) {
    if (status != FTRAIN_STATUS_SUCCESS) {
        throw std::runtime_error("DSA C API failed (status " + std::to_string(status) + "): " + ftrainGetLastMessage());
    }
}

// Every tensor of a call lives on the device of its leading tensor, whatever the calling thread's current device is.
at::Device deviceOf(const at::Tensor& tensor, const char* name) {
    if (!tensor.is_cuda()) { throw py::value_error(std::string(name) + " must be on a cuda device"); }
    return tensor.device();
}

at::Tensor checkTensor(const at::Tensor& tensor, const char* name, at::IntArrayRef shape,
                       at::ArrayRef<at::ScalarType> dtypes, at::Device device) {
    if (tensor.device() != device) { throw py::value_error(std::string(name) + " must be on " + device.str()); }
    if (std::find(dtypes.begin(), dtypes.end(), tensor.scalar_type()) == dtypes.end()) {
        throw py::value_error(std::string(name) + " has an unsupported dtype");
    }
    if (tensor.layout() != at::kStrided || !tensor.is_contiguous() || !tensor.sizes().equals(shape)) {
        throw py::value_error(std::string(name) + " must be a contiguous tensor with shape " + shapeString(shape));
    }
    return tensor;
}

void checkRank(const at::Tensor& tensor, const char* name, int64_t rank, const char* expected) {
    if (tensor.dim() != rank) {
        throw py::value_error(std::string(name) + " must be " + expected + ", " + std::to_string(rank) + "-D, not " +
                              std::to_string(tensor.dim()) + "-D");
    }
}

void checkNoGrad(const std::vector<at::Tensor>& values) {
    if (at::GradMode::is_enabled() && std::any_of(values.begin(), values.end(), [](const at::Tensor& value) {
            return value.defined() && value.requires_grad();
        })) {
        throw std::runtime_error("DSA bindings are forward-only; autograd is not implemented (use torch.no_grad())");
    }
}

c10::Stream selectStream(std::optional<c10::Stream> stream, at::Device device, const char* name) {
    const c10::Stream selected = stream ? *stream : c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    if (selected.device() != device) {
        throw py::value_error(std::string("stream must belong to the device of ") + name);
    }
    return selected;
}

FTrainStream nativeStream(c10::Stream stream) {
    return reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream());
}

FTrainNumericType numericType(at::ScalarType type) {
    switch (type) {
        case at::kBFloat16: return FTRAIN_NUMERIC_TYPE_BF16;
        case at::kHalf: return FTRAIN_NUMERIC_TYPE_FP16;
        case at::kFloat: return FTRAIN_NUMERIC_TYPE_FP32;
        case at::kInt: return FTRAIN_NUMERIC_TYPE_INT32;
        case at::kLong: return FTRAIN_NUMERIC_TYPE_INT64;
        case at::kBool: return FTRAIN_NUMERIC_TYPE_UINT8;
        default: throw std::runtime_error("DSA bindings met a dtype they cannot describe");
    }
}

// An optional port the call leaves out: a null rank-one view of length zero, as the SDK's header prescribes.
FTrainStorageView absent(FTrainNumericType type) {
    static constexpr int64_t empty = 0;
    return {nullptr, &empty, nullptr, 1, type, FTRAIN_INDEX_TYPE_CONTINUOUS, false};
}

// A tensor of the call; an optional one that is undefined is described with the type it would have had.
class Port final {
  public:
    Port(const at::Tensor& tensor) : tensor_(tensor) {}
    Port(const at::Tensor& tensor, FTrainNumericType absent_type) : tensor_(tensor), absent_type_(absent_type) {}
    const at::Tensor& tensor() const { return tensor_; }
    FTrainNumericType absent_type() const { return absent_type_; }

  private:
    at::Tensor tensor_;
    FTrainNumericType absent_type_ = FTRAIN_NUMERIC_TYPE_INT32;
};

// The tensors of a call as the C API sees them, and the shape arrays their descriptions point into. Every tensor is
// recorded on the call's stream; an undefined tensor is an absent optional port.
class PortViews final {
  public:
    PortViews(std::initializer_list<Port> tensors, c10::Stream stream) {
        for (const Port& port : tensors) {
            const at::Tensor& tensor = port.tensor();
            if (!tensor.defined()) {
                native.push_back(absent(port.absent_type()));
                continue;
            }
            tensor.record_stream(stream);
            dimensions_.emplace_back(tensor.sizes().begin(), tensor.sizes().end());
            native.push_back({tensor.data_ptr(), dimensions_.back().data(), nullptr,
                              static_cast<uint8_t>(dimensions_.back().size()), numericType(tensor.scalar_type()),
                              FTRAIN_INDEX_TYPE_CONTINUOUS, false});
        }
    }

    std::vector<FTrainStorageView> native;

  private:
    std::vector<std::vector<int64_t>> dimensions_;
};

// The SDK writes a tensor's memory behind torch's back, so the tensor counts as modified.
void markWritten(const at::Tensor& tensor) {
    if (tensor.defined() && !tensor.is_inference()) { tensor.unsafeGetTensorImpl()->bump_version(); }
}

at::Tensor floats(at::IntArrayRef shape, at::Device device) {
    return at::empty(shape, at::TensorOptions().dtype(at::kFloat).device(device));
}

at::Tensor ints(at::IntArrayRef shape, at::Device device) {
    return at::empty(shape, at::TensorOptions().dtype(at::kInt).device(device));
}

// One call's operator and plan: made for the call and released with it. The SDK's functions of an operator are the
// template arguments, so every DSA operator gets its own type.
template<typename Op, typename Plan, auto Create, auto DestroyOp, auto DestroyPlan, auto WorkspaceBytes, auto Execute>
class DsaCall final {
  public:
    explicit DsaCall(at::Device device) : device_(device) {
        FTrainStatus status = FTRAIN_STATUS_INTERNAL_ERROR;
        {
            py::gil_scoped_release release;
            HipDeviceGuard guard(device_.index());
            status = Create(&op_);
        }
        check(status);
    }
    DsaCall(const DsaCall&)            = delete;
    DsaCall& operator=(const DsaCall&) = delete;
    ~DsaCall() {
        if (plan_ != nullptr) { static_cast<void>(DestroyPlan(plan_)); }
        static_cast<void>(DestroyOp(op_));
    }

    // make takes the operator and the plan to fill, and returns the status of making the plan.
    template<typename Make>
    void plan(Make make) {
        FTrainStatus status = FTRAIN_STATUS_INTERNAL_ERROR;
        {
            py::gil_scoped_release release;
            HipDeviceGuard guard(device_.index());
            status = make(op_, &plan_);
        }
        check(status);
    }

    // Runs primitive 0 with a workspace of the size it asks for.
    void run(c10::Stream stream) {
        FTrainStatus status = FTRAIN_STATUS_INTERNAL_ERROR;
        uint64_t bytes      = 0;
        {
            py::gil_scoped_release release;
            HipDeviceGuard guard(device_.index());
            status = WorkspaceBytes(plan_, 0, &bytes);
        }
        check(status);
        at::Tensor workspace;
        if (bytes != 0) {
            workspace = at::empty({static_cast<int64_t>(bytes)}, at::TensorOptions().dtype(at::kByte).device(device_));
            workspace.record_stream(stream);
        }
        {
            py::gil_scoped_release release;
            HipDeviceGuard guard(device_.index());
            status = Execute(plan_, 0, bytes == 0 ? nullptr : workspace.data_ptr(), bytes, nativeStream(stream));
        }
        check(status);
    }

  private:
    at::Device device_;
    Op op_     = nullptr;
    Plan plan_ = nullptr;
};

using IndexerFwdCall =
    DsaCall<FTrainDSAIndexerFwd, FTrainDSAIndexerFwdPlan, ftrainDSAIndexerFwdOpCreate, ftrainDSAIndexerFwdOpDestroy,
            ftrainDSAIndexerFwdPlanDestroy, ftrainDSAIndexerFwdPlanGetPrimWs, ftrainDSAIndexerFwdPlanExecutePrim>;
using IndexerFwdThdCall = DsaCall<FTrainDSAIndexerFwdThd, FTrainDSAIndexerFwdThdPlan, ftrainDSAIndexerFwdThdOpCreate,
                                  ftrainDSAIndexerFwdThdOpDestroy, ftrainDSAIndexerFwdThdPlanDestroy,
                                  ftrainDSAIndexerFwdThdPlanGetPrimWs, ftrainDSAIndexerFwdThdPlanExecutePrim>;
using DenseIndexerScoreCall =
    DsaCall<FTrainDSADenseIndexerScore, FTrainDSADenseIndexerScorePlan, ftrainDSADenseIndexerScoreOpCreate,
            ftrainDSADenseIndexerScoreOpDestroy, ftrainDSADenseIndexerScorePlanDestroy,
            ftrainDSADenseIndexerScorePlanGetPrimWs, ftrainDSADenseIndexerScorePlanExecutePrim>;
using DenseIndexerScoreThdCall =
    DsaCall<FTrainDSADenseIndexerScoreThd, FTrainDSADenseIndexerScoreThdPlan, ftrainDSADenseIndexerScoreThdOpCreate,
            ftrainDSADenseIndexerScoreThdOpDestroy, ftrainDSADenseIndexerScoreThdPlanDestroy,
            ftrainDSADenseIndexerScoreThdPlanGetPrimWs, ftrainDSADenseIndexerScoreThdPlanExecutePrim>;
using DenseAttnScoreCall =
    DsaCall<FTrainDSADenseAttnScore, FTrainDSADenseAttnScorePlan, ftrainDSADenseAttnScoreOpCreate,
            ftrainDSADenseAttnScoreOpDestroy, ftrainDSADenseAttnScorePlanDestroy, ftrainDSADenseAttnScorePlanGetPrimWs,
            ftrainDSADenseAttnScorePlanExecutePrim>;
using DenseAttnScoreThdCall =
    DsaCall<FTrainDSADenseAttnScoreThd, FTrainDSADenseAttnScoreThdPlan, ftrainDSADenseAttnScoreThdOpCreate,
            ftrainDSADenseAttnScoreThdOpDestroy, ftrainDSADenseAttnScoreThdPlanDestroy,
            ftrainDSADenseAttnScoreThdPlanGetPrimWs, ftrainDSADenseAttnScoreThdPlanExecutePrim>;
using SparseIndexerPredictCall =
    DsaCall<FTrainDSASparseIndexerPredict, FTrainDSASparseIndexerPredictPlan, ftrainDSASparseIndexerPredictOpCreate,
            ftrainDSASparseIndexerPredictOpDestroy, ftrainDSASparseIndexerPredictPlanDestroy,
            ftrainDSASparseIndexerPredictPlanGetPrimWs, ftrainDSASparseIndexerPredictPlanExecutePrim>;
using SparseAttnTargetCall =
    DsaCall<FTrainDSASparseAttnTarget, FTrainDSASparseAttnTargetPlan, ftrainDSASparseAttnTargetOpCreate,
            ftrainDSASparseAttnTargetOpDestroy, ftrainDSASparseAttnTargetPlanDestroy,
            ftrainDSASparseAttnTargetPlanGetPrimWs, ftrainDSASparseAttnTargetPlanExecutePrim>;
using SparseAttnFwdCall = DsaCall<FTrainDSASparseAttnFwd, FTrainDSASparseAttnFwdPlan, ftrainDSASparseAttnFwdOpCreate,
                                  ftrainDSASparseAttnFwdOpDestroy, ftrainDSASparseAttnFwdPlanDestroy,
                                  ftrainDSASparseAttnFwdPlanGetPrimWs, ftrainDSASparseAttnFwdPlanExecutePrim>;
using SparseAttnFwdIndexerCall =
    DsaCall<FTrainDSASparseAttnFwdIndexer, FTrainDSASparseAttnFwdIndexerPlan, ftrainDSASparseAttnFwdIndexerOpCreate,
            ftrainDSASparseAttnFwdIndexerOpDestroy, ftrainDSASparseAttnFwdIndexerPlanDestroy,
            ftrainDSASparseAttnFwdIndexerPlanGetPrimWs, ftrainDSASparseAttnFwdIndexerPlanExecutePrim>;
using SparseAttnBwdCall = DsaCall<FTrainDSASparseAttnBwd, FTrainDSASparseAttnBwdPlan, ftrainDSASparseAttnBwdOpCreate,
                                  ftrainDSASparseAttnBwdOpDestroy, ftrainDSASparseAttnBwdPlanDestroy,
                                  ftrainDSASparseAttnBwdPlanGetPrimWs, ftrainDSASparseAttnBwdPlanExecutePrim>;
using IndexerBwdSparseCall =
    DsaCall<FTrainDSAIndexerBwdSparse, FTrainDSAIndexerBwdSparsePlan, ftrainDSAIndexerBwdSparseOpCreate,
            ftrainDSAIndexerBwdSparseOpDestroy, ftrainDSAIndexerBwdSparsePlanDestroy,
            ftrainDSAIndexerBwdSparsePlanGetPrimWs, ftrainDSAIndexerBwdSparsePlanExecutePrim>;
using IndexerBwdDenseCall =
    DsaCall<FTrainDSAIndexerBwdDense, FTrainDSAIndexerBwdDensePlan, ftrainDSAIndexerBwdDenseOpCreate,
            ftrainDSAIndexerBwdDenseOpDestroy, ftrainDSAIndexerBwdDensePlanDestroy,
            ftrainDSAIndexerBwdDensePlanGetPrimWs, ftrainDSAIndexerBwdDensePlanExecutePrim>;
using IndexerBwdDenseThdCall =
    DsaCall<FTrainDSAIndexerBwdDenseThd, FTrainDSAIndexerBwdDenseThdPlan, ftrainDSAIndexerBwdDenseThdOpCreate,
            ftrainDSAIndexerBwdDenseThdOpDestroy, ftrainDSAIndexerBwdDenseThdPlanDestroy,
            ftrainDSAIndexerBwdDenseThdPlanGetPrimWs, ftrainDSAIndexerBwdDenseThdPlanExecutePrim>;
using IndexerTopKCall =
    DsaCall<FTrainDSAIndexerTopK, FTrainDSAIndexerTopKPlan, ftrainDSAIndexerTopKOpCreate, ftrainDSAIndexerTopKOpDestroy,
            ftrainDSAIndexerTopKPlanDestroy, ftrainDSAIndexerTopKPlanGetPrimWs, ftrainDSAIndexerTopKPlanExecutePrim>;
using IndexerTopKThdCall =
    DsaCall<FTrainDSAIndexerTopKThd, FTrainDSAIndexerTopKThdPlan, ftrainDSAIndexerTopKThdOpCreate,
            ftrainDSAIndexerTopKThdOpDestroy, ftrainDSAIndexerTopKThdPlanDestroy, ftrainDSAIndexerTopKThdPlanGetPrimWs,
            ftrainDSAIndexerTopKThdPlanExecutePrim>;
using ThdCompressorCompactFwdCall =
    DsaCall<FTrainDSAThdCompressorCompactFwd, FTrainDSAThdCompressorCompactFwdPlan,
            ftrainDSAThdCompressorCompactFwdOpCreate, ftrainDSAThdCompressorCompactFwdOpDestroy,
            ftrainDSAThdCompressorCompactFwdPlanDestroy, ftrainDSAThdCompressorCompactFwdPlanGetPrimWs,
            ftrainDSAThdCompressorCompactFwdPlanExecutePrim>;
using ThdCompressorCompactBwdCall =
    DsaCall<FTrainDSAThdCompressorCompactBwd, FTrainDSAThdCompressorCompactBwdPlan,
            ftrainDSAThdCompressorCompactBwdOpCreate, ftrainDSAThdCompressorCompactBwdOpDestroy,
            ftrainDSAThdCompressorCompactBwdPlanDestroy, ftrainDSAThdCompressorCompactBwdPlanGetPrimWs,
            ftrainDSAThdCompressorCompactBwdPlanExecutePrim>;
using ThdCompressorRankRowCall =
    DsaCall<FTrainDSAThdCompressorRankRow, FTrainDSAThdCompressorRankRowPlan, ftrainDSAThdCompressorRankRowOpCreate,
            ftrainDSAThdCompressorRankRowOpDestroy, ftrainDSAThdCompressorRankRowPlanDestroy,
            ftrainDSAThdCompressorRankRowPlanGetPrimWs, ftrainDSAThdCompressorRankRowPlanExecutePrim>;
using ThdAttentionIndicesCall =
    DsaCall<FTrainDSAThdAttentionIndices, FTrainDSAThdAttentionIndicesPlan, ftrainDSAThdAttentionIndicesOpCreate,
            ftrainDSAThdAttentionIndicesOpDestroy, ftrainDSAThdAttentionIndicesPlanDestroy,
            ftrainDSAThdAttentionIndicesPlanGetPrimWs, ftrainDSAThdAttentionIndicesPlanExecutePrim>;
using CompactifyCall =
    DsaCall<FTrainDSACompactify, FTrainDSACompactifyPlan, ftrainDSACompactifyOpCreate, ftrainDSACompactifyOpDestroy,
            ftrainDSACompactifyPlanDestroy, ftrainDSACompactifyPlanGetPrimWs, ftrainDSACompactifyPlanExecutePrim>;
using CSACompressorFwdCall =
    DsaCall<FTrainDSACSACompressorFwd, FTrainDSACSACompressorFwdPlan, ftrainDSACSACompressorFwdOpCreate,
            ftrainDSACSACompressorFwdOpDestroy, ftrainDSACSACompressorFwdPlanDestroy,
            ftrainDSACSACompressorFwdPlanGetPrimWs, ftrainDSACSACompressorFwdPlanExecutePrim>;
using CSACompressorBwdCall =
    DsaCall<FTrainDSACSACompressorBwd, FTrainDSACSACompressorBwdPlan, ftrainDSACSACompressorBwdOpCreate,
            ftrainDSACSACompressorBwdOpDestroy, ftrainDSACSACompressorBwdPlanDestroy,
            ftrainDSACSACompressorBwdPlanGetPrimWs, ftrainDSACSACompressorBwdPlanExecutePrim>;

// The prefixes of a packed call: both are int32 [B+1] and q_causal_offsets has one int32 entry per sequence.
struct Prefixes {
    at::Tensor cu_seqlens_q;
    at::Tensor cu_seqlens_kv;
    at::Tensor q_causal_offsets;
};

Prefixes checkPrefixes(const std::optional<at::Tensor>& cu_seqlens_q, const std::optional<at::Tensor>& cu_seqlens_kv,
                       const std::optional<at::Tensor>& q_causal_offsets, const char* kv_name, at::Device device) {
    if (!cu_seqlens_q || !cu_seqlens_kv) {
        throw py::value_error(std::string("a packed call needs both cu_seqlens_q and ") + kv_name);
    }
    checkRank(*cu_seqlens_q, "cu_seqlens_q", 1, "a vector");
    if (cu_seqlens_q->size(0) < 2) { throw py::value_error("cu_seqlens_q must hold at least two entries"); }
    Prefixes prefixes;
    prefixes.cu_seqlens_q     = *cu_seqlens_q;
    prefixes.cu_seqlens_kv    = *cu_seqlens_kv;
    prefixes.q_causal_offsets = q_causal_offsets ? *q_causal_offsets : at::Tensor();
    checkTensor(prefixes.cu_seqlens_q, "cu_seqlens_q", {cu_seqlens_q->size(0)}, {at::kInt}, device);
    checkTensor(prefixes.cu_seqlens_kv, kv_name, {cu_seqlens_q->size(0)}, {at::kInt}, device);
    if (q_causal_offsets) {
        checkTensor(prefixes.q_causal_offsets, "q_causal_offsets", {cu_seqlens_q->size(0) - 1}, {at::kInt}, device);
    }
    return prefixes;
}

// The form of a call whose leading tensor is 3-D for a packed batch and 4-D otherwise; the packed arguments go with
// the packed form alone.
bool packedForm(const at::Tensor& leading, const char* name, const char* dense, const char* packed,
                const std::optional<at::Tensor>& cu_seqlens_q, const std::optional<at::Tensor>& cu_seqlens_kv,
                const std::optional<at::Tensor>& q_causal_offsets, const char* kv_name) {
    if (leading.dim() == 3) { return true; }
    if (leading.dim() != 4) {
        throw py::value_error(std::string(name) + " must be " + dense + ", or " + packed + " with cu_seqlens_q and " +
                              kv_name);
    }
    if (cu_seqlens_q || cu_seqlens_kv || q_causal_offsets) {
        throw py::value_error(std::string("cu_seqlens_q, ") + kv_name +
                              " and q_causal_offsets go with a packed 3-D tensor");
    }
    return false;
}

// The width of a score row of a packed call, max_seqlen_kv, which a dense call must leave out.
int64_t packedWidth(bool packed, const std::optional<int64_t>& max_seqlen_kv) {
    if (packed) {
        if (!max_seqlen_kv) { throw py::value_error("a packed call needs max_seqlen_kv"); }
        return checkInteger(*max_seqlen_kv, "max_seqlen_kv");
    }
    if (max_seqlen_kv) { throw py::value_error("max_seqlen_kv goes with a packed call"); }
    return 0;
}

// grad_loss as the SDK takes it: a rank-zero FP32 view of an FP32 tensor on the device, which stays on the stream, or
// of a host value made from a number or any other one-element tensor.
class GradLoss final {
  public:
    GradLoss(const py::object& grad_loss, at::Device device) {
        // A tensor is recognized through torch's own caster: torch registers none with pybind, so an isinstance query
        // does not know it.
        py::detail::type_caster<at::Tensor> caster;
        if (caster.load(grad_loss, false)) {
            const at::Tensor tensor = caster;
            if (tensor.numel() != 1) { throw py::value_error("grad_loss must hold one element"); }
            if (tensor.is_cuda() && tensor.scalar_type() == at::kFloat) {
                checkTensor(tensor, "grad_loss", tensor.sizes(), {at::kFloat}, device);
                tensor_ = tensor;
                return;
            }
            value_ = tensor.item<float>();
            return;
        }
        if (!py::isinstance<py::float_>(grad_loss) && !py::isinstance<py::int_>(grad_loss)) {
            throw py::type_error("grad_loss must be a number or a tensor holding one element");
        }
        value_ = py::cast<float>(grad_loss);
    }

    // The host form's view points into this object, which must outlive the call.
    FTrainStorageView view(c10::Stream stream) const {
        if (tensor_.defined()) {
            tensor_.record_stream(stream);
            return {tensor_.data_ptr(),           nullptr, nullptr, 0, FTRAIN_NUMERIC_TYPE_FP32,
                    FTRAIN_INDEX_TYPE_CONTINUOUS, false};
        }
        return {const_cast<float*>(&value_),  nullptr, nullptr, 0, FTRAIN_NUMERIC_TYPE_FP32,
                FTRAIN_INDEX_TYPE_CONTINUOUS, true};
    }

  private:
    at::Tensor tensor_;  // defined for the device form alone
    float value_ = 1.0F;
};

at::Tensor indexerForward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w, double scale, int64_t ratio,
                          const std::optional<at::Tensor>& cu_seqlens_q, const std::optional<at::Tensor>& cu_seqlens_kv,
                          const std::optional<int64_t>& max_seqlen_kv,
                          const std::optional<at::Tensor>& q_causal_offsets, std::optional<c10::Stream> stream) {
    // Every tensor of the call lives on the device of q, whatever the calling thread's current device is.
    const at::Device device = deviceOf(q, "q");
    checkInteger(ratio, "ratio");
    const bool packed =
        packedForm(q, "q", "[B,Sq,Hq,D]", "[Tq,Hq,D]", cu_seqlens_q, cu_seqlens_kv, q_causal_offsets, "cu_seqlens_kv");
    const int64_t width = packedWidth(packed, max_seqlen_kv);
    const Prefixes prefixes =
        packed ? checkPrefixes(cu_seqlens_q, cu_seqlens_kv, q_causal_offsets, "cu_seqlens_kv", device) : Prefixes{};
    at::Tensor scores;
    if (packed) {
        checkRank(k, "k", 3, "[Tk,1,D]");
        checkRank(w, "w", 2, "[Tq,Hq]");
        scores = floats({q.size(0), width}, device);
        checkTensor(k, "k", {k.size(0), 1, q.size(2)}, {at::kBFloat16, at::kHalf, at::kFloat}, device);
        checkTensor(w, "w", {q.size(0), q.size(1)}, {at::kBFloat16, at::kHalf, at::kFloat}, device);
    } else {
        checkRank(k, "k", 4, "[B,Sk,1,D]");
        checkRank(w, "w", 3, "[B,Sq,Hq]");
        scores = floats({q.size(0), q.size(1), k.size(1)}, device);
        checkTensor(k, "k", {q.size(0), k.size(1), 1, q.size(3)}, {at::kBFloat16, at::kHalf, at::kFloat}, device);
        checkTensor(w, "w", {q.size(0), q.size(1), q.size(2)}, {at::kBFloat16, at::kHalf, at::kFloat}, device);
    }
    checkTensor(q, "q", q.sizes(), {at::kBFloat16, at::kHalf, at::kFloat}, device);
    checkNoGrad({q, k, w});
    const c10::Stream selected = selectStream(stream, device, "q");
    const PortViews views{
        {q, k, w, prefixes.cu_seqlens_q, prefixes.cu_seqlens_kv, prefixes.q_causal_offsets, scores},
        selected
    };
    if (packed) {
        IndexerFwdThdCall call(device);
        call.plan([&](FTrainDSAIndexerFwdThd operation, FTrainDSAIndexerFwdThdPlan* plan) {
            return ftrainDSAIndexerFwdThdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                    views.native[3], views.native[4], views.native[5], views.native[6],
                                                    ratio, static_cast<float>(scale), width, plan);
        });
        call.run(selected);
    } else {
        IndexerFwdCall call(device);
        call.plan([&](FTrainDSAIndexerFwd operation, FTrainDSAIndexerFwdPlan* plan) {
            return ftrainDSAIndexerFwdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                 views.native[6], ratio, static_cast<float>(scale), plan);
        });
        call.run(selected);
    }
    markWritten(scores);
    return scores;
}

std::tuple<at::Tensor, at::Tensor> denseIndexerScore(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w,
                                                     double scale, int64_t ratio,
                                                     const std::optional<at::Tensor>& cu_seqlens_q,
                                                     const std::optional<at::Tensor>& cu_seqlens_kv,
                                                     const std::optional<int64_t>& max_seqlen_kv,
                                                     const std::optional<at::Tensor>& q_causal_offsets,
                                                     std::optional<c10::Stream> stream) {
    const at::Device device = deviceOf(q, "q");
    checkInteger(ratio, "ratio");
    const bool packed =
        packedForm(q, "q", "[B,Sq,Hq,D]", "[Tq,Hq,D]", cu_seqlens_q, cu_seqlens_kv, q_causal_offsets, "cu_seqlens_kv");
    const int64_t width = packedWidth(packed, max_seqlen_kv);
    const Prefixes prefixes =
        packed ? checkPrefixes(cu_seqlens_q, cu_seqlens_kv, q_causal_offsets, "cu_seqlens_kv", device) : Prefixes{};
    at::Tensor out;
    at::Tensor denom;
    if (packed) {
        checkRank(k, "k", 3, "[Tk,1,D]");
        checkRank(w, "w", 2, "[Tq,Hq]");
        out   = floats({q.size(0), width}, device);
        denom = floats({q.size(0)}, device);
        checkTensor(k, "k", {k.size(0), 1, q.size(2)}, {at::kBFloat16, at::kHalf, at::kFloat}, device);
        checkTensor(w, "w", {q.size(0), q.size(1)}, {at::kBFloat16, at::kHalf, at::kFloat}, device);
    } else {
        checkRank(k, "k", 4, "[B,Sk,1,D]");
        checkRank(w, "w", 3, "[B,Sq,Hq]");
        out   = floats({q.size(0), q.size(1), k.size(1)}, device);
        denom = floats({q.size(0), q.size(1)}, device);
        checkTensor(k, "k", {q.size(0), k.size(1), 1, q.size(3)}, {at::kBFloat16, at::kHalf, at::kFloat}, device);
        checkTensor(w, "w", {q.size(0), q.size(1), q.size(2)}, {at::kBFloat16, at::kHalf, at::kFloat}, device);
    }
    checkTensor(q, "q", q.sizes(), {at::kBFloat16, at::kHalf, at::kFloat}, device);
    checkNoGrad({q, k, w});
    const c10::Stream selected = selectStream(stream, device, "q");
    const PortViews views{
        {q, k, w, prefixes.cu_seqlens_q, prefixes.cu_seqlens_kv, prefixes.q_causal_offsets, out, denom},
        selected
    };
    if (packed) {
        DenseIndexerScoreThdCall call(device);
        call.plan([&](FTrainDSADenseIndexerScoreThd operation, FTrainDSADenseIndexerScoreThdPlan* plan) {
            return ftrainDSADenseIndexerScoreThdPlanCreate(
                operation, views.native[0], views.native[1], views.native[2], views.native[3], views.native[4],
                views.native[5], views.native[6], views.native[7], ratio, static_cast<float>(scale), width, plan);
        });
        call.run(selected);
    } else {
        DenseIndexerScoreCall call(device);
        call.plan([&](FTrainDSADenseIndexerScore operation, FTrainDSADenseIndexerScorePlan* plan) {
            return ftrainDSADenseIndexerScorePlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                        views.native[6], views.native[7], ratio,
                                                        static_cast<float>(scale), plan);
        });
        call.run(selected);
    }
    markWritten(out);
    markWritten(denom);
    return {out, denom};
}

std::tuple<at::Tensor, at::Tensor> denseAttentionScore(const at::Tensor& q, const at::Tensor& k, const at::Tensor& lse,
                                                       double scale, int64_t ratio,
                                                       const std::optional<at::Tensor>& cu_seqlens_q,
                                                       const std::optional<at::Tensor>& cu_seqlens_kv,
                                                       const std::optional<int64_t>& max_seqlen_kv,
                                                       const std::optional<at::Tensor>& q_causal_offsets,
                                                       std::optional<c10::Stream> stream) {
    const at::Device device = deviceOf(q, "q");
    checkInteger(ratio, "ratio");
    const bool packed =
        packedForm(q, "q", "[B,Sq,Hq,D]", "[Tq,Hq,D]", cu_seqlens_q, cu_seqlens_kv, q_causal_offsets, "cu_seqlens_kv");
    const int64_t width = packedWidth(packed, max_seqlen_kv);
    const Prefixes prefixes =
        packed ? checkPrefixes(cu_seqlens_q, cu_seqlens_kv, q_causal_offsets, "cu_seqlens_kv", device) : Prefixes{};
    at::Tensor out;
    at::Tensor denom;
    if (packed) {
        checkRank(k, "k", 3, "[Tk,1,D]");
        checkRank(lse, "lse", 2, "[Tq,Hq]");
        out   = floats({q.size(0), width}, device);
        denom = floats({q.size(0)}, device);
        checkTensor(k, "k", {k.size(0), 1, q.size(2)}, {at::kBFloat16, at::kHalf, at::kFloat}, device);
        checkTensor(lse, "lse", {q.size(0), q.size(1)}, {at::kFloat}, device);
    } else {
        checkRank(k, "k", 4, "[B,Sk,1,D]");
        checkRank(lse, "lse", 3, "[B,Sq,Hq]");
        out   = floats({q.size(0), q.size(1), k.size(1)}, device);
        denom = floats({q.size(0), q.size(1)}, device);
        checkTensor(k, "k", {q.size(0), k.size(1), 1, q.size(3)}, {at::kBFloat16, at::kHalf, at::kFloat}, device);
        checkTensor(lse, "lse", {q.size(0), q.size(1), q.size(2)}, {at::kFloat}, device);
    }
    checkTensor(q, "q", q.sizes(), {at::kBFloat16, at::kHalf, at::kFloat}, device);
    checkNoGrad({q, k, lse});
    const c10::Stream selected = selectStream(stream, device, "q");
    const PortViews views{
        {q, k, lse, prefixes.cu_seqlens_q, prefixes.cu_seqlens_kv, prefixes.q_causal_offsets, out, denom},
        selected
    };
    if (packed) {
        DenseAttnScoreThdCall call(device);
        call.plan([&](FTrainDSADenseAttnScoreThd operation, FTrainDSADenseAttnScoreThdPlan* plan) {
            return ftrainDSADenseAttnScoreThdPlanCreate(
                operation, views.native[0], views.native[1], views.native[2], views.native[3], views.native[4],
                views.native[5], views.native[6], views.native[7], ratio, static_cast<float>(scale), width, plan);
        });
        call.run(selected);
    } else {
        DenseAttnScoreCall call(device);
        call.plan([&](FTrainDSADenseAttnScore operation, FTrainDSADenseAttnScorePlan* plan) {
            return ftrainDSADenseAttnScorePlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                     views.native[6], views.native[7], ratio, static_cast<float>(scale),
                                                     plan);
        });
        call.run(selected);
    }
    markWritten(out);
    markWritten(denom);
    return {out, denom};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> indexerBackwardDense(
    const at::Tensor& index_q, const at::Tensor& weights, const at::Tensor& index_k, const at::Tensor& attn_score,
    const at::Tensor& attn_l1norm, const at::Tensor& index_score, const at::Tensor& index_lse, double scale,
    int64_t ratio, double loss_coeff, const py::object& grad_loss, const std::optional<at::Tensor>& cu_seqlens_q,
    const std::optional<at::Tensor>& cu_seqlens_k, const std::optional<at::Tensor>& q_causal_offsets,
    std::optional<c10::Stream> stream) {
    const at::Device device = deviceOf(index_q, "index_q");
    checkInteger(ratio, "ratio");
    const bool packed = packedForm(index_q, "index_q", "[B,Sq,H,D]", "[Tq,H,D]", cu_seqlens_q, cu_seqlens_k,
                                   q_causal_offsets, "cu_seqlens_k");
    const Prefixes prefixes =
        packed ? checkPrefixes(cu_seqlens_q, cu_seqlens_k, q_causal_offsets, "cu_seqlens_k", device) : Prefixes{};
    at::Tensor dq;
    at::Tensor dw;
    at::Tensor dk;
    if (packed) {
        checkRank(index_k, "index_k", 2, "[Tk,D]");
        checkRank(attn_score, "attn_score", 2, "[Tq,W]");
        checkTensor(attn_l1norm, "attn_l1norm", {index_q.size(0)}, {at::kFloat}, device);
        checkTensor(index_lse, "index_lse", {index_q.size(0)}, {at::kFloat}, device);
        checkTensor(attn_score, "attn_score", {index_q.size(0), attn_score.size(1)}, {at::kFloat}, device);
        checkTensor(index_score, "index_score", attn_score.sizes(), {at::kFloat}, device);
        checkTensor(index_k, "index_k", {index_k.size(0), index_q.size(2)}, {at::kBFloat16, at::kHalf, at::kFloat},
                    device);
    } else {
        checkRank(index_k, "index_k", 3, "[B,Sk,D]");
        checkRank(attn_score, "attn_score", 3, "[B,Sq,Sk]");
        checkTensor(attn_l1norm, "attn_l1norm", {index_q.size(0), index_q.size(1)}, {at::kFloat}, device);
        checkTensor(index_lse, "index_lse", {index_q.size(0), index_q.size(1)}, {at::kFloat}, device);
        checkTensor(attn_score, "attn_score", {index_q.size(0), index_q.size(1), index_k.size(1)}, {at::kFloat},
                    device);
        checkTensor(index_score, "index_score", attn_score.sizes(), {at::kFloat}, device);
        checkTensor(index_k, "index_k", {index_q.size(0), index_k.size(1), index_q.size(3)},
                    {at::kBFloat16, at::kHalf, at::kFloat}, device);
    }
    checkRank(weights, "weights", packed ? 2 : 3, packed ? "[Tq,H]" : "[B,Sq,H]");
    checkTensor(index_q, "index_q", index_q.sizes(), {at::kBFloat16, at::kHalf, at::kFloat}, device);
    checkTensor(weights, "weights", weights.sizes(), {at::kBFloat16, at::kHalf, at::kFloat}, device);
    dq = at::empty_like(index_q);
    dw = at::empty_like(weights);
    dk = at::empty_like(index_k);
    checkNoGrad({index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse});
    const GradLoss loss(grad_loss, device);
    const c10::Stream selected = selectStream(stream, device, "index_q");
    // The SDK writes the gradient of index_score into index_score itself.
    const PortViews views{
        {index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, prefixes.cu_seqlens_q,
         prefixes.cu_seqlens_kv, prefixes.q_causal_offsets, index_score, dq, dw, dk},
        selected
    };
    const FTrainStorageView loss_view = loss.view(selected);
    if (packed) {
        IndexerBwdDenseThdCall call(device);
        call.plan([&](FTrainDSAIndexerBwdDenseThd operation, FTrainDSAIndexerBwdDenseThdPlan* plan) {
            return ftrainDSAIndexerBwdDenseThdPlanCreate(
                operation, views.native[0], views.native[1], views.native[2], views.native[3], views.native[4],
                views.native[5], views.native[6], views.native[7], views.native[8], views.native[9], views.native[10],
                views.native[11], views.native[12], views.native[13], static_cast<float>(scale),
                static_cast<float>(loss_coeff), loss_view, ratio, plan);
        });
        call.run(selected);
    } else {
        IndexerBwdDenseCall call(device);
        call.plan([&](FTrainDSAIndexerBwdDense operation, FTrainDSAIndexerBwdDensePlan* plan) {
            return ftrainDSAIndexerBwdDensePlanCreate(
                operation, views.native[0], views.native[1], views.native[2], views.native[3], views.native[4],
                views.native[5], views.native[6], views.native[10], views.native[11], views.native[12],
                views.native[13], static_cast<float>(scale), static_cast<float>(loss_coeff), loss_view, ratio, plan);
        });
        call.run(selected);
    }
    markWritten(index_score);
    markWritten(dq);
    markWritten(dw);
    markWritten(dk);
    return {index_score, dq, dw, dk};
}

std::tuple<at::Tensor, std::optional<at::Tensor>> indexerTopk(const at::Tensor& scores, int64_t top_k,
                                                              const std::optional<at::Tensor>& seq_lens, int64_t next_n,
                                                              const std::optional<at::Tensor>& cu_seqlens_q,
                                                              const std::optional<at::Tensor>& cu_seqlens_kv,
                                                              const std::optional<int64_t>& ratio,
                                                              const std::optional<at::Tensor>& q_causal_offsets,
                                                              bool order_values, std::optional<c10::Stream> stream) {
    const at::Device device = deviceOf(scores, "scores");
    checkRank(scores, "scores", 2, "[rows,columns]");
    checkInteger(top_k, "top_k");
    const bool packed   = cu_seqlens_q || cu_seqlens_kv || ratio || q_causal_offsets;
    int64_t compression = 0;
    Prefixes prefixes;
    if (packed) {
        if (seq_lens || next_n != 1) {
            throw py::value_error("seq_lens and next_n go with a batch of rows of equal length; a packed batch takes "
                                  "cu_seqlens_q, cu_seqlens_kv and ratio");
        }
        if (!ratio) { throw py::value_error("a packed call needs ratio"); }
        compression = checkInteger(*ratio, "ratio");
        prefixes    = checkPrefixes(cu_seqlens_q, cu_seqlens_kv, q_causal_offsets, "cu_seqlens_kv", device);
    } else {
        if (!seq_lens) {
            throw py::value_error("seq_lens is needed unless the batch is packed; a packed batch takes "
                                  "cu_seqlens_q, cu_seqlens_kv and ratio");
        }
        checkInteger(next_n, "next_n");
        checkRank(*seq_lens, "seq_lens", 1, "a vector");
        const int64_t needed = (scores.size(0) + next_n - 1) / next_n;
        if (seq_lens->size(0) < needed) {
            throw py::value_error("seq_lens must hold at least " + std::to_string(needed) + " entries for " +
                                  std::to_string(scores.size(0)) + " rows and next_n = " + std::to_string(next_n) +
                                  ", got " + std::to_string(seq_lens->size(0)));
        }
        checkTensor(*seq_lens, "seq_lens", {seq_lens->size(0)}, {at::kInt}, device);
    }
    checkTensor(scores, "scores", scores.sizes(), {at::kFloat}, device);
    at::Tensor indices = ints({scores.size(0), top_k}, device);
    at::Tensor values;
    if (order_values) { values = floats({scores.size(0), top_k}, device); }
    checkNoGrad({scores});
    const c10::Stream selected = selectStream(stream, device, "scores");
    const PortViews views{
        {scores,
         prefixes.cu_seqlens_q,
         prefixes.cu_seqlens_kv,
         prefixes.q_causal_offsets,
         seq_lens ? *seq_lens : at::Tensor(),
         indices, {values, FTRAIN_NUMERIC_TYPE_FP32}},
        selected
    };
    if (packed) {
        IndexerTopKThdCall call(device);
        call.plan([&](FTrainDSAIndexerTopKThd operation, FTrainDSAIndexerTopKThdPlan* plan) {
            return ftrainDSAIndexerTopKThdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                     views.native[3], views.native[5], views.native[6], compression,
                                                     top_k, order_values, plan);
        });
        call.run(selected);
    } else {
        IndexerTopKCall call(device);
        call.plan([&](FTrainDSAIndexerTopK operation, FTrainDSAIndexerTopKPlan* plan) {
            return ftrainDSAIndexerTopKPlanCreate(operation, views.native[0], views.native[4], views.native[5],
                                                  views.native[6], top_k, next_n, order_values, plan);
        });
        call.run(selected);
    }
    markWritten(indices);
    markWritten(values);
    return {indices, order_values ? std::optional<at::Tensor>(values) : std::nullopt};
}

std::tuple<at::Tensor, at::Tensor> compactify(const at::Tensor& indices, std::optional<c10::Stream> stream) {
    const at::Device device = deviceOf(indices, "indices");
    checkRank(indices, "indices", 2, "[rows,topk]");
    at::Tensor output      = ints(indices.sizes(), device);
    at::Tensor topk_length = ints({indices.size(0)}, device);
    checkTensor(indices, "indices", indices.sizes(), {at::kInt}, device);
    const c10::Stream selected = selectStream(stream, device, "indices");
    const PortViews views{
        {indices, output, topk_length},
        selected
    };
    CompactifyCall call(device);
    call.plan([&](FTrainDSACompactify operation, FTrainDSACompactifyPlan* plan) {
        return ftrainDSACompactifyPlanCreate(operation, views.native[0], views.native[1], views.native[2], plan);
    });
    call.run(selected);
    markWritten(output);
    markWritten(topk_length);
    return {output, topk_length};
}

at::Tensor sparseIndexerPredict(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w,
                                const at::Tensor& topk_indices, double scale, bool topk_indices_global,
                                std::optional<c10::Stream> stream) {
    const at::Device device = deviceOf(q, "q");
    checkRank(q, "q", 4, "[B,Sq,Hq,D]");
    checkRank(k, "k", 3, "[B,Sk,D]");
    checkRank(w, "w", 3, "[B,Sq,Hq]");
    checkRank(topk_indices, "topk_indices", 3, "[B,Sq,K]");
    at::Tensor predict = floats({q.size(0), q.size(1), topk_indices.size(2)}, device);
    checkTensor(q, "q", q.sizes(), {at::kBFloat16, at::kHalf, at::kFloat}, device);
    checkTensor(k, "k", {q.size(0), k.size(1), q.size(3)}, {at::kBFloat16, at::kHalf, at::kFloat}, device);
    checkTensor(w, "w", {q.size(0), q.size(1), q.size(2)}, {at::kBFloat16, at::kHalf, at::kFloat}, device);
    checkTensor(topk_indices, "topk_indices", {q.size(0), q.size(1), topk_indices.size(2)}, {at::kInt}, device);
    checkNoGrad({q, k, w});
    const c10::Stream selected = selectStream(stream, device, "q");
    const PortViews views{
        {q, k, w, topk_indices, predict},
        selected
    };
    SparseIndexerPredictCall call(device);
    call.plan([&](FTrainDSASparseIndexerPredict operation, FTrainDSASparseIndexerPredictPlan* plan) {
        return ftrainDSASparseIndexerPredictPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                       views.native[3], views.native[4], static_cast<float>(scale),
                                                       topk_indices_global, plan);
    });
    call.run(selected);
    markWritten(predict);
    return predict;
}

at::Tensor sparseAttentionTarget(const at::Tensor& q, const at::Tensor& k, const at::Tensor& lse,
                                 const at::Tensor& topk_indices, double scale, bool topk_indices_global,
                                 std::optional<c10::Stream> stream) {
    const at::Device device = deviceOf(q, "q");
    checkRank(q, "q", 4, "[B,Sq,Hq,D]");
    checkRank(k, "k", 3, "[B,Sk,D]");
    checkRank(lse, "lse", 3, "[B,Sq,Hq]");
    checkRank(topk_indices, "topk_indices", 3, "[B,Sq,K]");
    at::Tensor target = floats({q.size(0), q.size(1), topk_indices.size(2)}, device);
    checkTensor(q, "q", q.sizes(), {at::kBFloat16, at::kHalf, at::kFloat}, device);
    checkTensor(k, "k", {q.size(0), k.size(1), q.size(3)}, {at::kBFloat16, at::kHalf, at::kFloat}, device);
    checkTensor(lse, "lse", {q.size(0), q.size(1), q.size(2)}, {at::kFloat}, device);
    checkTensor(topk_indices, "topk_indices", {q.size(0), q.size(1), topk_indices.size(2)}, {at::kInt}, device);
    checkNoGrad({q, k, lse});
    const c10::Stream selected = selectStream(stream, device, "q");
    const PortViews views{
        {q, k, lse, topk_indices, target},
        selected
    };
    SparseAttnTargetCall call(device);
    call.plan([&](FTrainDSASparseAttnTarget operation, FTrainDSASparseAttnTargetPlan* plan) {
        return ftrainDSASparseAttnTargetPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                   views.native[3], views.native[4], static_cast<float>(scale),
                                                   topk_indices_global, plan);
    });
    call.run(selected);
    markWritten(target);
    return target;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> indexerBackwardSparse(
    const at::Tensor& index_q, const at::Tensor& weights, const at::Tensor& index_k, const at::Tensor& attn_score,
    const at::Tensor& index_score, const at::Tensor& topk_indices, double scale, double loss_coeff,
    const py::object& grad_loss, bool topk_indices_global, std::optional<c10::Stream> stream) {
    const at::Device device = deviceOf(index_q, "index_q");
    checkRank(index_q, "index_q", 4, "[B,Sq,H,D]");
    checkRank(weights, "weights", 3, "[B,Sq,H]");
    checkRank(index_k, "index_k", 3, "[B,Sk,D]");
    checkRank(attn_score, "attn_score", 3, "[B,Sq,K]");
    at::Tensor dq;
    at::Tensor dw;
    at::Tensor dk;
    checkTensor(index_q, "index_q", index_q.sizes(), {at::kBFloat16, at::kHalf, at::kFloat}, device);
    checkTensor(weights, "weights", {index_q.size(0), index_q.size(1), index_q.size(2)},
                {at::kBFloat16, at::kHalf, at::kFloat}, device);
    checkTensor(index_k, "index_k", {index_q.size(0), index_k.size(1), index_q.size(3)},
                {at::kBFloat16, at::kHalf, at::kFloat}, device);
    checkTensor(attn_score, "attn_score", {index_q.size(0), index_q.size(1), topk_indices.size(2)}, {at::kFloat},
                device);
    checkTensor(index_score, "index_score", attn_score.sizes(), {at::kFloat}, device);
    checkTensor(topk_indices, "topk_indices", attn_score.sizes(), {at::kInt}, device);
    dq = at::empty_like(index_q);
    dw = at::empty_like(weights);
    dk = at::empty_like(index_k);
    checkNoGrad({index_q, weights, index_k, attn_score, index_score});
    const GradLoss loss(grad_loss, device);
    const c10::Stream selected = selectStream(stream, device, "index_q");
    // The SDK writes the gradient into attn_score itself.
    const PortViews views{
        {index_q, weights, index_k, attn_score, index_score, topk_indices, attn_score, dq, dw, dk},
        selected
    };
    const FTrainStorageView loss_view = loss.view(selected);
    IndexerBwdSparseCall call(device);
    call.plan([&](FTrainDSAIndexerBwdSparse operation, FTrainDSAIndexerBwdSparsePlan* plan) {
        return ftrainDSAIndexerBwdSparsePlanCreate(
            operation, views.native[0], views.native[1], views.native[2], views.native[3], views.native[4],
            views.native[5], views.native[6], views.native[7], views.native[8], views.native[9],
            static_cast<float>(scale), static_cast<float>(loss_coeff), loss_view, topk_indices_global, plan);
    });
    call.run(selected);
    markWritten(attn_score);
    markWritten(dq);
    markWritten(dw);
    markWritten(dk);
    return {attn_score, dq, dw, dk};
}

// q [Tq,Hq,D] with a shared KV cache [Tk,D] or [Tk,1,D]: the ranks and the head width, which kv repeats.
void checkSparseAttentionShapes(const at::Tensor& q, const at::Tensor& kv, const at::Tensor& attn_sink,
                                const at::Tensor& topk_indices, const at::Tensor& topk_length, at::Device device) {
    checkRank(q, "q", 3, "[Tq,Hq,D]");
    if (kv.dim() != 2 && kv.dim() != 3) { throw py::value_error("kv must be [Tk,D] or [Tk,1,D], 2-D or 3-D"); }
    if (kv.dim() == 3 && kv.size(1) != 1) { throw py::value_error("a 3-D kv must be [Tk,1,D]"); }
    checkRank(attn_sink, "attn_sink", 1, "[Hq]");
    checkRank(topk_indices, "topk_indices", 2, "[Tq,K]");
    checkTensor(q, "q", q.sizes(), {at::kBFloat16, at::kHalf, at::kFloat}, device);
    checkTensor(kv, "kv", kv.sizes(), {at::kBFloat16, at::kHalf, at::kFloat}, device);
    if (kv.size(kv.dim() - 1) != q.size(2)) {
        throw py::value_error("kv.shape[-1] must be q's head width, " + std::to_string(q.size(2)) + ", got " +
                              std::to_string(kv.size(kv.dim() - 1)));
    }
    checkTensor(attn_sink, "attn_sink", {q.size(1)}, {at::kFloat}, device);
    checkTensor(topk_indices, "topk_indices", {q.size(0), topk_indices.size(1)}, {at::kInt}, device);
    if (topk_length.defined()) { checkTensor(topk_length, "topk_length", {q.size(0)}, {at::kInt}, device); }
}

std::tuple<at::Tensor, at::Tensor> sparseAttentionForward(const at::Tensor& q, const at::Tensor& kv,
                                                          const at::Tensor& attn_sink, const at::Tensor& topk_indices,
                                                          double scale, const std::optional<at::Tensor>& topk_length,
                                                          std::optional<c10::Stream> stream) {
    const at::Device device  = deviceOf(q, "q");
    const at::Tensor lengths = topk_length ? *topk_length : at::Tensor();
    checkSparseAttentionShapes(q, kv, attn_sink, topk_indices, lengths, device);
    at::Tensor out = at::empty({q.size(0), q.size(1), 512}, q.options());
    at::Tensor lse = floats({q.size(0), q.size(1)}, device);
    checkNoGrad({q, kv, attn_sink});
    const c10::Stream selected = selectStream(stream, device, "q");
    const PortViews views{
        {q, kv, attn_sink, topk_indices, lengths, out, lse},
        selected
    };
    SparseAttnFwdCall call(device);
    call.plan([&](FTrainDSASparseAttnFwd operation, FTrainDSASparseAttnFwdPlan* plan) {
        return ftrainDSASparseAttnFwdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                views.native[3], views.native[4], views.native[5], views.native[6],
                                                static_cast<float>(scale), plan);
    });
    call.run(selected);
    markWritten(out);
    markWritten(lse);
    return {out, lse};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> sparseAttentionForwardIndexer(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& attn_sink, const at::Tensor& topk_indices,
    double scale, int64_t indexer_topk, const std::optional<at::Tensor>& topk_length,
    std::optional<c10::Stream> stream) {
    const at::Device device  = deviceOf(q, "q");
    const at::Tensor lengths = topk_length ? *topk_length : at::Tensor();
    checkSparseAttentionShapes(q, kv, attn_sink, topk_indices, lengths, device);
    checkInteger(indexer_topk, "indexer_topk");
    if (indexer_topk > topk_indices.size(1)) {
        throw py::value_error("indexer_topk must not exceed the selection width topk_indices.shape[1], " +
                              std::to_string(topk_indices.size(1)) + ", got " + std::to_string(indexer_topk));
    }
    at::Tensor out         = at::empty({q.size(0), q.size(1), 512}, q.options());
    at::Tensor max_logits  = floats({q.size(0), q.size(1)}, device);
    at::Tensor lse         = floats({q.size(0), q.size(1)}, device);
    at::Tensor lse_indexer = floats({q.size(0), q.size(1)}, device);
    checkNoGrad({q, kv, attn_sink});
    const c10::Stream selected = selectStream(stream, device, "q");
    const PortViews views{
        {q, kv, attn_sink, topk_indices, lengths, out, max_logits, lse, lse_indexer},
        selected
    };
    SparseAttnFwdIndexerCall call(device);
    call.plan([&](FTrainDSASparseAttnFwdIndexer operation, FTrainDSASparseAttnFwdIndexerPlan* plan) {
        return ftrainDSASparseAttnFwdIndexerPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                       views.native[3], views.native[4], views.native[5],
                                                       views.native[6], views.native[7], views.native[8], indexer_topk,
                                                       static_cast<float>(scale), plan);
    });
    call.run(selected);
    markWritten(out);
    markWritten(max_logits);
    markWritten(lse);
    markWritten(lse_indexer);
    return {out, max_logits, lse, lse_indexer};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> sparseAttentionBackward(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& out, const at::Tensor& grad_out, const at::Tensor& lse,
    const at::Tensor& attn_sink, const at::Tensor& topk_indices, double scale,
    const std::optional<at::Tensor>& topk_length, std::optional<c10::Stream> stream) {
    const at::Device device  = deviceOf(q, "q");
    const at::Tensor lengths = topk_length ? *topk_length : at::Tensor();
    checkSparseAttentionShapes(q, kv, attn_sink, topk_indices, lengths, device);
    checkRank(out, "out", 3, "[Tq,Hq,512]");
    if (kv.size(0) == 0) { throw py::value_error("kv must hold at least one entry"); }
    if (topk_indices.size(1) == 0) { throw py::value_error("topk_indices must hold at least one column"); }
    const int64_t values = out.size(2);
    if (values < 1 || values > q.size(2)) {
        throw py::value_error("out.shape[2] must lie between 1 and q's head width, " + std::to_string(q.size(2)) +
                              ", got " + std::to_string(values));
    }
    checkTensor(out, "out", {q.size(0), q.size(1), values}, {q.scalar_type()}, device);
    checkTensor(grad_out, "grad_out", {q.size(0), q.size(1), values}, {q.scalar_type()}, device);
    checkTensor(lse, "lse", {q.size(0), q.size(1)}, {at::kFloat}, device);
    at::Tensor dq    = at::empty_like(q);
    at::Tensor dkv   = at::empty_like(kv);
    at::Tensor dsink = floats({q.size(1)}, device);
    checkNoGrad({q, kv, out, grad_out, lse, attn_sink});
    const c10::Stream selected = selectStream(stream, device, "q");
    const PortViews views{
        {q, kv, out, grad_out, lse, attn_sink, topk_indices, lengths, dq, dkv, dsink},
        selected
    };
    SparseAttnBwdCall call(device);
    call.plan([&](FTrainDSASparseAttnBwd operation, FTrainDSASparseAttnBwdPlan* plan) {
        return ftrainDSASparseAttnBwdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                views.native[3], views.native[4], views.native[5], views.native[6],
                                                views.native[7], views.native[8], views.native[9], views.native[10],
                                                static_cast<float>(scale), plan);
    });
    call.run(selected);
    markWritten(dq);
    markWritten(dkv);
    markWritten(dsink);
    return {dq, dkv, dsink};
}

// The CSA compressor's token and block prefixes and the width its tensors share.
void checkCsaShapes(const at::Tensor& kv, const at::Tensor& score, const at::Tensor& ape, const at::Tensor& cu_seqlens,
                    const at::Tensor& cu_seqlens_comp, int64_t head_dim, int64_t& ratio, int64_t& coff,
                    at::Device device) {
    checkRank(kv, "kv", 2, "[T,coff*head_dim]");
    checkRank(score, "score", 2, "[T,coff*head_dim]");
    checkRank(ape, "ape", 2, "[ratio,coff*head_dim]");
    checkRank(cu_seqlens, "cu_seqlens", 1, "a vector");
    if (kv.size(1) % head_dim != 0 || kv.size(1) == 0) {
        throw py::value_error("kv.shape[1] must be a positive multiple of head_dim, " + std::to_string(head_dim) +
                              ", got " + std::to_string(kv.size(1)));
    }
    coff  = kv.size(1) / head_dim;
    ratio = checkInteger(ape.size(0), "ratio, ape.shape[0]");
    checkRank(cu_seqlens_comp, "cu_seqlens_comp", 1, "a vector");
    if (cu_seqlens.size(0) < 2) { throw py::value_error("cu_seqlens must hold at least two entries"); }
    checkTensor(kv, "kv", {kv.size(0), kv.size(1)}, {at::kBFloat16}, device);
    checkTensor(score, "score", {kv.size(0), kv.size(1)}, {at::kBFloat16}, device);
    checkTensor(ape, "ape", {ratio, kv.size(1)}, {at::kFloat}, device);
    checkTensor(cu_seqlens, "cu_seqlens", {cu_seqlens.size(0)}, {at::kInt}, device);
    checkTensor(cu_seqlens_comp, "cu_seqlens_comp", {cu_seqlens.size(0)}, {at::kInt}, device);
}

at::Tensor csaCompressorForward(const at::Tensor& kv, const at::Tensor& score, const at::Tensor& ape,
                                const at::Tensor& cu_seqlens, const at::Tensor& cu_seqlens_comp, int64_t head_dim,
                                int64_t total_comp, std::optional<c10::Stream> stream) {
    const at::Device device = deviceOf(kv, "kv");
    checkInteger(head_dim, "head_dim");
    checkInteger(total_comp, "total_comp", 0);
    int64_t ratio = 0;
    int64_t coff  = 0;
    checkCsaShapes(kv, score, ape, cu_seqlens, cu_seqlens_comp, head_dim, ratio, coff, device);
    at::Tensor compressed = at::empty({total_comp, head_dim}, kv.options());
    checkNoGrad({kv, score, ape});
    const c10::Stream selected = selectStream(stream, device, "kv");
    const PortViews views{
        {kv, score, ape, cu_seqlens, cu_seqlens_comp, compressed},
        selected
    };
    CSACompressorFwdCall call(device);
    call.plan([&](FTrainDSACSACompressorFwd operation, FTrainDSACSACompressorFwdPlan* plan) {
        return ftrainDSACSACompressorFwdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                   views.native[3], views.native[4], views.native[5], ratio, head_dim,
                                                   coff, total_comp, plan);
    });
    call.run(selected);
    markWritten(compressed);
    return compressed;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> csaCompressorBackward(
    const at::Tensor& kv, const at::Tensor& score, const at::Tensor& ape, const at::Tensor& cu_seqlens,
    const at::Tensor& cu_seqlens_comp, const at::Tensor& grad_compressed, int64_t head_dim,
    std::optional<c10::Stream> stream) {
    const at::Device device = deviceOf(kv, "kv");
    checkInteger(head_dim, "head_dim");
    int64_t ratio = 0;
    int64_t coff  = 0;
    checkCsaShapes(kv, score, ape, cu_seqlens, cu_seqlens_comp, head_dim, ratio, coff, device);
    checkRank(grad_compressed, "grad_compressed", 2, "[total_comp,head_dim]");
    checkTensor(grad_compressed, "grad_compressed", {grad_compressed.size(0), head_dim}, {at::kBFloat16}, device);
    at::Tensor grad_kv    = at::empty_like(kv);
    at::Tensor grad_score = at::empty_like(score);
    at::Tensor grad_ape   = at::empty_like(ape);
    checkNoGrad({kv, score, ape, grad_compressed});
    const c10::Stream selected = selectStream(stream, device, "kv");
    const PortViews views{
        {kv, score, ape, cu_seqlens, cu_seqlens_comp, grad_compressed, grad_kv, grad_score, grad_ape},
        selected
    };
    CSACompressorBwdCall call(device);
    call.plan([&](FTrainDSACSACompressorBwd operation, FTrainDSACSACompressorBwdPlan* plan) {
        return ftrainDSACSACompressorBwdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                   views.native[3], views.native[4], views.native[5], views.native[6],
                                                   views.native[7], views.native[8], ratio, head_dim, coff, plan);
    });
    call.run(selected);
    markWritten(grad_kv);
    markWritten(grad_score);
    markWritten(grad_ape);
    return {grad_kv, grad_score, grad_ape};
}

// The geometry of the THD compressor: global_start is this rank's first global token, local_rows its own row count,
// halo_rows the rows before it and compressor_halo the rows of them the compressor reads.
void checkCompressorGeometry(int64_t global_start, int64_t local_rows, int64_t halo_rows, int64_t compressor_halo) {
    const int64_t maximum = std::numeric_limits<int32_t>::max();
    checkInteger(global_start, "global_start", 0);
    checkInteger(local_rows, "the local row count", 0);
    checkInteger(halo_rows, "the halo row count", 0);
    checkInteger(compressor_halo, "compressor_halo", 0);
    if (halo_rows > maximum - local_rows || global_start > maximum - local_rows) {
        throw py::value_error("global_start, the local rows and the halo rows must leave room within " +
                              std::to_string(maximum));
    }
}

// The output row tensor of a THD compressor call: shape like the input's, with another row count.
at::Tensor rowsLike(const at::Tensor& tensor, int64_t rows) {
    std::vector<int64_t> shape(tensor.sizes().begin(), tensor.sizes().end());
    shape.front() = rows;
    return at::empty(shape, tensor.options());
}

// The row tensors of a THD compressor call: one dtype and trailing dimensions, the halo within the compressor's reach.
void checkCompressorRows(const at::Tensor& local, const at::Tensor& halo, int64_t halo_rows, int64_t compressor_halo,
                         at::Device device) {
    checkTensor(local, "hidden", local.sizes(), {at::kBFloat16, at::kHalf, at::kFloat}, device);
    if (halo.sizes().slice(1) != local.sizes().slice(1) || halo.scalar_type() != local.scalar_type()) {
        throw py::value_error("halo must have the dtype and the dimensions of hidden apart from its row count");
    }
    checkTensor(halo, "halo", halo.sizes(), {local.scalar_type()}, device);
    if (compressor_halo > halo_rows) {
        throw py::value_error("compressor_halo must not exceed the rows of halo, " + std::to_string(halo_rows) +
                              ", got " + std::to_string(compressor_halo));
    }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> thdCompressorCompactForward(
    const at::Tensor& hidden, const at::Tensor& halo, const at::Tensor& cu_seqlens, int64_t global_start, int64_t ratio,
    int64_t capacity, const std::optional<int64_t>& compressor_halo, std::optional<c10::Stream> stream) {
    // Every tensor of the call lives on the device of hidden, whatever the calling thread's current device is.
    const at::Device device = deviceOf(hidden, "hidden");
    checkInteger(ratio, "ratio");
    checkInteger(capacity, "capacity");
    const int64_t compact_rows = checkInteger(capacity * ratio, "capacity * ratio");
    if (hidden.dim() == 0 || halo.dim() == 0) { throw py::value_error("hidden and halo must have a row dimension"); }
    const int64_t halo_rows = halo.size(0);
    const int64_t reach     = compressor_halo ? checkInteger(*compressor_halo, "compressor_halo", 0) : halo_rows;
    checkCompressorGeometry(global_start, hidden.size(0), halo_rows, reach);
    at::Tensor compact = rowsLike(hidden, compact_rows);
    at::Tensor group_ids;
    at::Tensor positions;
    at::Tensor local_cu;
    at::Tensor local_cu_comp;
    at::Tensor global_cu_comp;
    checkRank(cu_seqlens, "cu_seqlens", 1, "a vector");
    if (cu_seqlens.size(0) == 0) { throw py::value_error("cu_seqlens must not be empty"); }
    group_ids      = ints({capacity}, device);
    positions      = ints({capacity}, device);
    local_cu       = ints({cu_seqlens.size(0)}, device);
    local_cu_comp  = ints({cu_seqlens.size(0)}, device);
    global_cu_comp = ints({cu_seqlens.size(0)}, device);
    checkCompressorRows(hidden, halo, halo_rows, reach, device);
    checkTensor(cu_seqlens, "cu_seqlens", {cu_seqlens.size(0)}, {at::kInt}, device);
    checkNoGrad({hidden, halo});
    const c10::Stream selected = selectStream(stream, device, "hidden");
    const PortViews views{
        {hidden, halo, cu_seqlens, compact, group_ids, positions, local_cu, local_cu_comp, global_cu_comp},
        selected
    };
    ThdCompressorCompactFwdCall call(device);
    call.plan([&](FTrainDSAThdCompressorCompactFwd operation, FTrainDSAThdCompressorCompactFwdPlan* plan) {
        return ftrainDSAThdCompressorCompactFwdPlanCreate(
            operation, views.native[0], views.native[1], views.native[2], views.native[3], views.native[4],
            views.native[5], views.native[6], views.native[7], views.native[8], global_start, ratio, reach, plan);
    });
    call.run(selected);
    for (const at::Tensor& output : {compact, group_ids, positions, local_cu, local_cu_comp, global_cu_comp}) {
        markWritten(output);
    }
    return {compact, group_ids, positions, local_cu, local_cu_comp, global_cu_comp};
}

std::tuple<at::Tensor, at::Tensor> thdCompressorCompactBackward(const at::Tensor& grad_compact,
                                                                const at::Tensor& cu_seqlens, int64_t global_start,
                                                                int64_t ratio, int64_t local_rows, int64_t halo_rows,
                                                                const std::optional<int64_t>& compressor_halo,
                                                                std::optional<c10::Stream> stream) {
    const at::Device device = deviceOf(grad_compact, "grad_compact");
    checkInteger(ratio, "ratio");
    if (grad_compact.dim() == 0) { throw py::value_error("grad_compact must have a row dimension"); }
    const int64_t reach = compressor_halo ? checkInteger(*compressor_halo, "compressor_halo", 0) : halo_rows;
    checkCompressorGeometry(global_start, local_rows, halo_rows, reach);
    checkRank(cu_seqlens, "cu_seqlens", 1, "a vector");
    if (cu_seqlens.size(0) == 0) { throw py::value_error("cu_seqlens must not be empty"); }
    at::Tensor grad_hidden = rowsLike(grad_compact, local_rows);
    at::Tensor grad_halo   = rowsLike(grad_compact, halo_rows);
    checkTensor(grad_compact, "grad_compact", grad_compact.sizes(), {at::kBFloat16, at::kHalf, at::kFloat}, device);
    checkTensor(cu_seqlens, "cu_seqlens", {cu_seqlens.size(0)}, {at::kInt}, device);
    checkNoGrad({grad_compact});
    const c10::Stream selected = selectStream(stream, device, "grad_compact");
    const PortViews views{
        {grad_compact, cu_seqlens, grad_hidden, grad_halo},
        selected
    };
    ThdCompressorCompactBwdCall call(device);
    call.plan([&](FTrainDSAThdCompressorCompactBwd operation, FTrainDSAThdCompressorCompactBwdPlan* plan) {
        return ftrainDSAThdCompressorCompactBwdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                          views.native[3], global_start, ratio, reach, plan);
    });
    call.run(selected);
    markWritten(grad_hidden);
    markWritten(grad_halo);
    return {grad_hidden, grad_halo};
}

at::Tensor thdCompressorRankRow(const at::Tensor& cu_seqlens, const at::Tensor& cu_seqlens_comp, int64_t local_rows,
                                int64_t cp_size, int64_t ratio, int64_t compressor_halo, int64_t capacity,
                                std::optional<c10::Stream> stream) {
    const at::Device device = deviceOf(cu_seqlens, "cu_seqlens");
    checkInteger(local_rows, "local_rows", 0);
    checkInteger(cp_size, "cp_size");
    checkInteger(ratio, "ratio");
    checkInteger(compressor_halo, "compressor_halo", 0);
    checkInteger(capacity, "capacity");
    checkInteger(cp_size * capacity, "cp_size * capacity");
    checkInteger(local_rows * cp_size, "local_rows * cp_size");
    checkRank(cu_seqlens, "cu_seqlens", 1, "a vector");
    checkRank(cu_seqlens_comp, "cu_seqlens_comp", 1, "a vector");
    if (cu_seqlens.size(0) == 0) { throw py::value_error("cu_seqlens must not be empty"); }
    at::Tensor rank_rows = ints({local_rows * cp_size / ratio}, device);
    checkTensor(cu_seqlens, "cu_seqlens", {cu_seqlens.size(0)}, {at::kInt}, device);
    checkTensor(cu_seqlens_comp, "cu_seqlens_comp", {cu_seqlens.size(0)}, {at::kInt}, device);
    const c10::Stream selected = selectStream(stream, device, "cu_seqlens");
    const PortViews views{
        {cu_seqlens, cu_seqlens_comp, rank_rows},
        selected
    };
    ThdCompressorRankRowCall call(device);
    call.plan([&](FTrainDSAThdCompressorRankRow operation, FTrainDSAThdCompressorRankRowPlan* plan) {
        return ftrainDSAThdCompressorRankRowPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                       local_rows, cp_size, ratio, compressor_halo, capacity, plan);
    });
    call.run(selected);
    markWritten(rank_rows);
    return rank_rows;
}

py::tuple thdAttentionIndices(
    const at::Tensor& cu_seqlens, int64_t local_rows, int64_t window_size, int64_t window_halo, int64_t global_start,
    int64_t ratio, int64_t compressed_width, const std::optional<int64_t>& compressed_base,
    const std::optional<int64_t>& compressed_rows, const std::optional<int64_t>& sequence_major_rows,
    const std::optional<at::Tensor>& cu_compressed, const std::optional<at::Tensor>& compressed_topk,
    const std::optional<at::Tensor>& seq_to_rank_row, const std::optional<at::Tensor>& cu_unpadded,
    FTrainDSACompressedLayout layout, bool for_indexer_loss, bool mask_padding_rows, bool window_indices,
    int64_t alignment, std::optional<c10::Stream> stream) {
    const at::Device device = deviceOf(cu_seqlens, "cu_seqlens");
    const int64_t maximum   = std::numeric_limits<int32_t>::max();
    checkInteger(local_rows, "local_rows", 0);
    checkInteger(window_size, "window_size", 0);
    checkInteger(window_halo, "window_halo", 0);
    checkInteger(global_start, "global_start", 0);
    checkInteger(ratio, "ratio", 0);
    checkInteger(compressed_width, "compressed_width", 0);
    checkInteger(alignment, "alignment");
    if (window_halo > maximum - local_rows) {
        throw py::value_error("window_halo and local_rows must leave room within " + std::to_string(maximum));
    }
    const int64_t width = ((window_size + compressed_width) + alignment - 1) / alignment * alignment;
    checkInteger(width, "window_size + compressed_width rounded up to alignment");
    if (!compressed_rows && compressed_width != 0) {
        throw py::value_error("compressed_rows is needed when compressed_width is not zero");
    }
    if (ratio == 0 && compressed_width != 0) {
        throw py::value_error("ratio must be positive when compressed_width is not zero");
    }
    const int64_t rows = compressed_rows ? checkInteger(*compressed_rows, "compressed_rows", 0) : 0;
    const int64_t base =
        compressed_base ? checkInteger(*compressed_base, "compressed_base", 0) : window_halo + local_rows;
    const bool mapped = layout == FTRAIN_DSA_COMPRESSED_LAYOUT_RANK_MAJOR;
    if (for_indexer_loss && !compressed_topk) { throw py::value_error("for_indexer_loss needs compressed_topk"); }
    if (layout == FTRAIN_DSA_COMPRESSED_LAYOUT_PHYSICAL && compressed_width != 0 && !(ratio > 0 && cu_compressed)) {
        throw py::value_error(
            "CompressedLayout.PHYSICAL with compressed keys needs a positive ratio and cu_compressed");
    }
    if (mask_padding_rows && !cu_unpadded) { throw py::value_error("mask_padding_rows needs cu_unpadded"); }
    checkRank(cu_seqlens, "cu_seqlens", 1, "a vector");
    if (cu_seqlens.size(0) == 0) { throw py::value_error("cu_seqlens must not be empty"); }
    checkTensor(cu_seqlens, "cu_seqlens", {cu_seqlens.size(0)}, {at::kInt, at::kLong}, device);
    const int64_t length = cu_seqlens.size(0);
    if (cu_unpadded) { checkTensor(*cu_unpadded, "cu_unpadded", {length}, {cu_seqlens.scalar_type()}, device); }
    if (cu_compressed) { checkTensor(*cu_compressed, "cu_compressed", {length}, {cu_seqlens.scalar_type()}, device); }
    if (compressed_topk) {
        checkTensor(*compressed_topk, "compressed_topk", {local_rows, compressed_width}, {at::kInt}, device);
    }
    if (seq_to_rank_row) {
        checkRank(*seq_to_rank_row, "seq_to_rank_row", 1, "a vector");
        checkTensor(*seq_to_rank_row, "seq_to_rank_row", {seq_to_rank_row->numel()}, {at::kInt}, device);
    }
    if (mapped && compressed_width != 0 && !seq_to_rank_row) {
        throw py::value_error("CompressedLayout.RANK_MAJOR with compressed keys needs seq_to_rank_row");
    }
    // A key's number within its sequence is read at most up to sequence_major_rows: the map's length or compressed_rows
    // when the call leaves it out.
    const int64_t map_rows = mapped ? (seq_to_rank_row ? static_cast<int64_t>(seq_to_rank_row->numel()) : 0) : rows;
    const int64_t limit = sequence_major_rows ? checkInteger(*sequence_major_rows, "sequence_major_rows", 0) : map_rows;
    if (limit > map_rows) {
        throw py::value_error("sequence_major_rows must not exceed " + std::to_string(map_rows) +
                              ", the rows the layout maps to, got " + std::to_string(limit));
    }
    if (base > maximum - rows + 1) {
        throw py::value_error("compressed_base + compressed_rows must not exceed " + std::to_string(maximum) + " + 1");
    }
    at::Tensor indices     = ints({local_rows, width}, device);
    at::Tensor topk_length = for_indexer_loss ? at::Tensor() : ints({local_rows}, device);
    at::Tensor physical    = for_indexer_loss ? ints({local_rows, compressed_width}, device) : at::Tensor();
    at::Tensor padding =
        cu_unpadded ? at::empty({local_rows}, at::TensorOptions().dtype(at::kBool).device(device)) : at::Tensor();
    at::Tensor window          = window_indices ? ints({local_rows, window_size}, device) : at::Tensor();
    const c10::Stream selected = selectStream(stream, device, "cu_seqlens");
    const PortViews views{
        {cu_seqlens,
         {cu_unpadded ? *cu_unpadded : at::Tensor(), numericType(cu_seqlens.scalar_type())},
         {cu_compressed ? *cu_compressed : at::Tensor(), numericType(cu_seqlens.scalar_type())},
         compressed_topk ? *compressed_topk : at::Tensor(),
         seq_to_rank_row ? *seq_to_rank_row : at::Tensor(),
         indices, topk_length,
         physical, {padding, FTRAIN_NUMERIC_TYPE_UINT8},
         window},
        selected
    };
    ThdAttentionIndicesCall call(device);
    call.plan([&](FTrainDSAThdAttentionIndices operation, FTrainDSAThdAttentionIndicesPlan* plan) {
        return ftrainDSAThdAttentionIndicesPlanCreate(
            operation, views.native[0], views.native[1], views.native[2], views.native[3], views.native[4],
            views.native[5], views.native[6], views.native[7], views.native[8], views.native[9], global_start,
            window_halo, window_size, ratio, compressed_width, limit, rows, base, layout, for_indexer_loss,
            mask_padding_rows, plan);
    });
    call.run(selected);
    std::vector<at::Tensor> outputs{indices};
    if (for_indexer_loss) {
        outputs.push_back(physical);
    } else {
        outputs.push_back(topk_length);
    }
    if (cu_unpadded) { outputs.push_back(padding); }
    if (window_indices) { outputs.push_back(window); }
    py::tuple result(outputs.size());
    for (size_t index = 0; index < outputs.size(); ++index) {
        markWritten(outputs[index]);
        result[index] = py::cast(outputs[index]);
    }
    return result;
}

}  // namespace

void bindDsa(py::module_& module) {
    py::module_ dsa = module.def_submodule("dsa", "DeepSeek Sparse Attention");
    py::native_enum<FTrainDSACompressedLayout>(dsa, "CompressedLayout", "enum.Enum",
                                               "Where a compressed group's physical row comes from: from the "
                                               "group's number within its sequence, mapped through "
                                               "seq_to_rank_row to the row of a rank-major block (RANK_MAJOR) or "
                                               "taken as the row of a sequence-major block (SEQUENCE_MAJOR); "
                                               "with PHYSICAL the entries of compressed_topk are such rows "
                                               "already.")
        .value("RANK_MAJOR", FTRAIN_DSA_COMPRESSED_LAYOUT_RANK_MAJOR)
        .value("SEQUENCE_MAJOR", FTRAIN_DSA_COMPRESSED_LAYOUT_SEQUENCE_MAJOR)
        .value("PHYSICAL", FTRAIN_DSA_COMPRESSED_LAYOUT_PHYSICAL)
        .finalize();
    dsa.def("indexer_forward", &indexerForward, py::arg("q"), py::arg("k"), py::arg("w"), py::kw_only(),
            py::arg("scale"), py::arg("ratio"), py::arg("cu_seqlens_q") = py::none(),
            py::arg("cu_seqlens_kv") = py::none(), py::arg("max_seqlen_kv") = py::none(),
            py::arg("q_causal_offsets") = py::none(), py::arg("stream") = py::none(),
            "The indexer's logits for every key up to the compressed-KV causal limit.\n\n"
            "q is [B,Sq,Hq,D], k is [B,Sk,1,D] and w the per-head weights [B,Sq,Hq]. Returns the FP32 scores "
            "[B,Sq,Sk], whose entry [b,t,s] is the sum over heads of w[b,t,h] * relu(scale * dot(q[b,t,h], "
            "k[b,s,0])) for the keys s < (t+1)//ratio, and -inf for the others. q, k and w are bf16, fp16 or "
            "fp32.\n\n"
            "With a packed batch q is [Tq,Hq,D], k is [Tk,1,D] and w is [Tq,Hq], and the call takes the int32 "
            "prefixes cu_seqlens_q and cu_seqlens_kv [B+1] and max_seqlen_kv, the width of a score row. A query "
            "at local position p of sequence b sees the keys s < min(len_kv_b, (offset+p+1)//ratio), where "
            "len_kv_b is the sequence's entry count in cu_seqlens_kv and offset its entry of the int32 "
            "q_causal_offsets [B], zero when q_causal_offsets is omitted. Returns [Tq,max_seqlen_kv], with -inf "
            "in the invisible columns.");
    dsa.def("dense_indexer_score", &denseIndexerScore, py::arg("q"), py::arg("k"), py::arg("w"), py::kw_only(),
            py::arg("scale"), py::arg("ratio"), py::arg("cu_seqlens_q") = py::none(),
            py::arg("cu_seqlens_kv") = py::none(), py::arg("max_seqlen_kv") = py::none(),
            py::arg("q_causal_offsets") = py::none(), py::arg("stream") = py::none(),
            "The scores of indexer_forward and their log-sum-exp over the visible keys.\n\n"
            "The inputs are those of indexer_forward, dense or packed. Returns the FP32 scores [B,Sq,Sk] and the "
            "FP32 denom [B,Sq], the log-sum-exp of each row's visible scores; packed, [Tq,max_seqlen_kv] and "
            "[Tq].");
    dsa.def("dense_attention_score", &denseAttentionScore, py::arg("q"), py::arg("k"), py::arg("lse"),
            py::kw_only(), py::arg("scale"), py::arg("ratio"), py::arg("cu_seqlens_q") = py::none(),
            py::arg("cu_seqlens_kv") = py::none(), py::arg("max_seqlen_kv") = py::none(),
            py::arg("q_causal_offsets") = py::none(), py::arg("stream") = py::none(),
            "The attention's weights over every key up to the compressed-KV causal limit, before their "
            "normalization.\n\n"
            "q is [B,Sq,Hq,D], k is [B,Sk,1,D] and lse the FP32 [B,Sq,Hq] log-sum-exp of the forward attention. "
            "Returns the FP32 out [B,Sq,Sk]: entry [b,t,s] is the sum over heads of exp(scale * dot(q[b,t,h], "
            "k[b,s,0]) - lse[b,t,h]) for the keys s < (t+1)//ratio and -inf for the others; and the FP32 denom "
            "[B,Sq], each row's sum over its visible keys. The packed form is that of indexer_forward, with lse "
            "[Tq,Hq], out [Tq,max_seqlen_kv] and denom [Tq].");
    dsa.def("indexer_backward_dense", &indexerBackwardDense, py::arg("index_q"), py::arg("weights"),
            py::arg("index_k"), py::arg("attn_score"), py::arg("attn_l1norm"), py::arg("index_score"),
            py::arg("index_lse"), py::kw_only(), py::arg("scale"), py::arg("ratio"),
            py::arg("loss_coeff") = 1.0, py::arg("grad_loss") = 1.0, py::arg("cu_seqlens_q") = py::none(),
            py::arg("cu_seqlens_k") = py::none(), py::arg("q_causal_offsets") = py::none(),
            py::arg("stream") = py::none(),
            "Backward of the KL divergence from the attention to the indexer over every visible key.\n\n"
            "index_q is [B,Sq,H,D], weights [B,Sq,H] and index_k [B,Sk,D]; attn_score and attn_l1norm are the "
            "outputs of dense_attention_score, index_score and index_lse those of dense_indexer_score, all FP32. "
            "The loss is the mean over the B*Sq queries of the KL divergence from attn_score/(attn_l1norm+1e-10) "
            "to the indexer's softmax of index_score, times loss_coeff. index_score is overwritten with its "
            "gradient and returned first; d_index_q, d_weights and d_index_k follow, shaped like their inputs. "
            "grad_loss multiplies every gradient: a number, or a tensor holding one element; an FP32 tensor on "
            "the device is read on the stream.\n\n"
            "With a packed batch index_q is [Tq,H,D], weights [Tq,H], index_k [Tk,D], attn_score and index_score "
            "[Tq,W], the two norms [Tq], and the call takes the int32 cu_seqlens_q and cu_seqlens_k [B+1] and the "
            "int32 q_causal_offsets [B] as indexer_forward does.");
    dsa.def("indexer_topk", &indexerTopk, py::arg("scores"), py::kw_only(), py::arg("top_k"),
            py::arg("seq_lens") = py::none(), py::arg("next_n") = 1, py::arg("cu_seqlens_q") = py::none(),
            py::arg("cu_seqlens_kv") = py::none(), py::arg("ratio") = py::none(),
            py::arg("q_causal_offsets") = py::none(), py::arg("order_values") = true,
            py::arg("stream") = py::none(),
            "The top_k largest scores of every row within the row's visible prefix.\n\n"
            "scores is FP32 [rows,columns]. seq_lens is the int32 vector whose entry row//next_n is the key count "
            "of the row's block of next_n rows; the row that is i-th in its block sees all but the last next_n - "
            "1 - i of them, and next_n is 1 when omitted. For a packed batch pass the int32 cu_seqlens_q and "
            "cu_seqlens_kv [B+1] and ratio instead: a query at local position p of sequence b sees min(len_kv_b, "
            "(offset+p+1)//ratio) keys, with the int32 q_causal_offsets [B] as in indexer_forward, and the "
            "returned indices count from the sequence's start.\n\n"
            "Returns the int32 indices [rows,top_k] and the FP32 values [rows,top_k] in descending order; a slot "
            "beyond the visible prefix is -1 and -inf. With order_values=False the values are not returned and "
            "the order within a row is unspecified.");
    dsa.def("compactify", &compactify, py::arg("indices"), py::kw_only(), py::arg("stream") = py::none(),
            "The valid entries of every row of indices, packed to the front.\n\n"
            "indices is int32 [rows,topk]; an entry is valid when it is at least zero. Returns the int32 output "
            "[rows,topk], whose first topk_length[row] entries are the row's valid entries in their order, and "
            "the int32 topk_length [rows]. The rest of output is not written.");
    dsa.def("sparse_indexer_predict", &sparseIndexerPredict, py::arg("q"), py::arg("k"), py::arg("w"),
            py::arg("topk_indices"), py::kw_only(), py::arg("scale"),
            py::arg("topk_indices_global") = false, py::arg("stream") = py::none(),
            "The indexer's distribution over the selected keys.\n\n"
            "q is [B,Sq,Hq,D], k is [B,Sk,D], w is [B,Sq,Hq] and topk_indices the int32 [B,Sq,K] selection. "
            "Returns the FP32 predict [B,Sq,K]: for each row the softmax over its selected entries of the indexer "
            "logits, the sum over heads of w * relu(scale * dot(q, k)). topk_indices_global=True when the indices "
            "are row ids of the flattened batch, not ids within the batch entry.");
    dsa.def("sparse_attention_target", &sparseAttentionTarget, py::arg("q"), py::arg("k"), py::arg("lse"),
            py::arg("topk_indices"), py::kw_only(), py::arg("scale"),
            py::arg("topk_indices_global") = false, py::arg("stream") = py::none(),
            "The attention's distribution over the selected keys, recomputed from the forward's lse.\n\n"
            "q is [B,Sq,Hq,D], k is [B,Sk,D], lse is the FP32 [B,Sq,Hq] log-sum-exp of the forward attention and "
            "topk_indices the int32 [B,Sq,K] selection. Returns the FP32 target [B,Sq,K]: for each row the sum "
            "over heads of exp(scale * dot(q, k) - lse) over each selected entry, normalized over the row's "
            "selected entries. topk_indices_global=True when the indices are row ids of the flattened batch.");
    dsa.def("indexer_backward_sparse", &indexerBackwardSparse, py::arg("index_q"), py::arg("weights"),
            py::arg("index_k"), py::arg("attn_score"), py::arg("index_score"), py::arg("topk_indices"),
            py::kw_only(), py::arg("scale"), py::arg("loss_coeff") = 1.0, py::arg("grad_loss") = 1.0,
            py::arg("topk_indices_global") = false, py::arg("stream") = py::none(),
            "Backward of the KL divergence from the attention to the indexer over the selected keys.\n\n"
            "index_q is [B,Sq,H,D], weights [B,Sq,H] and index_k [B,Sk,D]; attn_score is the output of "
            "sparse_attention_target, index_score that of sparse_indexer_predict and topk_indices the int32 "
            "[B,Sq,K] selection they share, all FP32. The loss is the mean over the B*Sq queries of the "
            "cross-entropy of predict under target, times loss_coeff. attn_score is overwritten with the gradient "
            "of that loss with respect to the indexer's logits and returned first; d_index_q, d_weights and "
            "d_index_k follow, shaped like their inputs. grad_loss multiplies every gradient: a number, or a "
            "tensor holding one element; an FP32 tensor on the device is read on the stream. "
            "topk_indices_global=True when the indices are row ids of the flattened batch.");
    dsa.def("sparse_attention_forward", &sparseAttentionForward, py::arg("q"), py::arg("kv"),
            py::arg("attn_sink"), py::arg("topk_indices"), py::kw_only(), py::arg("scale"),
            py::arg("topk_length") = py::none(), py::arg("stream") = py::none(),
            "Attention over the selected entries of a shared KV cache, with the attention sink folded into the "
            "softmax.\n\n"
            "q is [Tq,Hq,D] and kv is [Tk,D] or [Tk,1,D] with the same D; attn_sink is the FP32 [Hq] sink logit "
            "of each head; topk_indices is the int32 [Tq,K] selection, -1 for an unused slot. Returns out "
            "[Tq,Hq,512] in q's dtype, the weighted sum of the first 512 channels of the selected entries, and "
            "the FP32 lse [Tq,Hq] of the selected entries alone. topk_length, int32 [Tq], limits a row to its "
            "first topk_length entries; omitted, every entry of the row counts. q and kv are bf16, fp16 or fp32.");
    dsa.def("sparse_attention_forward_indexer", &sparseAttentionForwardIndexer, py::arg("q"),
            py::arg("kv"), py::arg("attn_sink"), py::arg("topk_indices"), py::kw_only(),
            py::arg("scale"), py::arg("indexer_topk"), py::arg("topk_length") = py::none(),
            py::arg("stream") = py::none(),
            "Sparse attention as in sparse_attention_forward, with the statistics of the indexer's selections.\n\n"
            "The first indexer_topk columns of topk_indices are the indexer's selections, the rest the sliding "
            "window. Returns out [Tq,Hq,512]; the FP32 max_logits [Tq,Hq], the largest selected logit of each "
            "query; the FP32 lse [Tq,Hq] of every selected entry without the sink; and the FP32 lse_indexer "
            "[Tq,Hq] of the indexer's columns with the sink.");
    dsa.def("sparse_attention_backward", &sparseAttentionBackward, py::arg("q"), py::arg("kv"),
            py::arg("out"), py::arg("grad_out"), py::arg("lse"), py::arg("attn_sink"),
            py::arg("topk_indices"), py::kw_only(), py::arg("scale"),
            py::arg("topk_length") = py::none(), py::arg("stream") = py::none(),
            "Backward of sparse_attention_forward.\n\n"
            "out is its output and grad_out the gradient of the loss with respect to it, both [Tq,Hq,512]; lse, "
            "attn_sink, topk_indices and topk_length are those of the forward call. Returns dq [Tq,Hq,D], dkv "
            "shaped like kv and the FP32 dsink [Hq].");
    dsa.def("csa_compressor_forward", &csaCompressorForward, py::arg("kv"), py::arg("score"),
            py::arg("ape"), py::arg("cu_seqlens"), py::arg("cu_seqlens_comp"), py::kw_only(),
            py::arg("head_dim"), py::arg("total_comp"), py::arg("stream") = py::none(),
            "Compresses each block of ratio tokens into one row, gated per column.\n\n"
            "kv and score are bf16 [T,coff*head_dim] and ape is fp32 [ratio,coff*head_dim], the position "
            "embedding that counts from the block's first token; ratio is ape.shape[0] and coff is "
            "kv.shape[1]//head_dim. cu_seqlens and cu_seqlens_comp are the int32 [B+1] prefixes of the tokens and "
            "of the blocks. For every complete block, the output row holds, per column, the block's kv weighted "
            "by the softmax over the block's tokens of score + ape; with coff=2 the previous block's tokens join "
            "the softmax, read from the first head_dim columns while the block's own come from the second. "
            "Returns the bf16 compressed [total_comp,head_dim], total_comp being the block count of every "
            "sequence; a block without its full window is zero.");
    dsa.def("csa_compressor_backward", &csaCompressorBackward, py::arg("kv"), py::arg("score"),
            py::arg("ape"), py::arg("cu_seqlens"), py::arg("cu_seqlens_comp"),
            py::arg("grad_compressed"), py::kw_only(), py::arg("head_dim"),
            py::arg("stream") = py::none(),
            "Backward of csa_compressor_forward.\n\n"
            "grad_compressed is bf16 [total_comp,head_dim] and the other inputs are the forward's. Returns "
            "grad_kv, grad_score and grad_ape, shaped like kv, score and ape: every position is zeroed and then "
            "receives the gradients of the blocks that read it.");
    dsa.def("thd_compressor_compact_forward", &thdCompressorCompactForward, py::arg("hidden"),
            py::arg("halo"), py::arg("cu_seqlens"), py::kw_only(), py::arg("global_start"),
            py::arg("ratio"), py::arg("capacity"), py::arg("compressor_halo") = py::none(),
            py::arg("stream") = py::none(),
            "Gathers the compressed groups a rank's compressor reads from its own hidden rows and their left "
            "halo, for a packed batch under context parallelism.\n\n"
            "hidden is [local_rows,...] and halo holds the rows of the same shape and dtype that precede it on "
            "the left neighbour; cu_seqlens is the int32 [B+1] prefix of the padded sequences and local row 0 is "
            "global token global_start. Each complete group of ratio tokens that lies within this rank, as far "
            "back as the compressor_halo halo rows allow (every halo row when omitted), takes the next of the "
            "capacity slots: compact [capacity*ratio,...] holds the group's rows and positions its first token's "
            "position within its sequence; an unused slot is zero, with the group id -1. Returns compact, the "
            "int32 group_ids [capacity], the group's number within its sequence, positions, and three int32 "
            "prefixes shaped like cu_seqlens: local_cu of the local rows the visible complete groups cover, "
            "local_cu_comp of the groups the compressor reads and global_cu_comp of every group of the sequences. "
            "hidden and halo are bf16, fp16 or fp32.");
    dsa.def("thd_compressor_compact_backward", &thdCompressorCompactBackward, py::arg("grad_compact"),
            py::arg("cu_seqlens"), py::kw_only(), py::arg("global_start"), py::arg("ratio"),
            py::arg("local_rows"), py::arg("halo_rows"), py::arg("compressor_halo") = py::none(),
            py::arg("stream") = py::none(),
            "Backward of thd_compressor_compact_forward.\n\n"
            "grad_compact is [capacity*ratio,...] and cu_seqlens, global_start, ratio and compressor_halo are the "
            "forward's; local_rows and halo_rows are the row counts of the forward's hidden and halo, and "
            "compressor_halo is every halo row when omitted. Returns grad_hidden [local_rows,...] and grad_halo "
            "[halo_rows,...], zero outside the gathered rows.");
    dsa.def("thd_compressor_rank_row", &thdCompressorRankRow, py::arg("cu_seqlens"),
            py::arg("cu_seqlens_comp"), py::kw_only(), py::arg("local_rows"), py::arg("cp_size"),
            py::arg("ratio"), py::arg("compressor_halo"), py::arg("capacity"),
            py::arg("stream") = py::none(),
            "Maps every sequence-major compressed group to the row of the rank that holds it.\n\n"
            "cu_seqlens and cu_seqlens_comp are the int32 [B+1] prefixes of the padded tokens and of their "
            "compressed groups; each of the cp_size ranks holds local_rows tokens and capacity compressed groups. "
            "Returns the int32 rank_rows [local_rows*cp_size//ratio]: for a sequence's group, capacity times the "
            "rank that holds the group's last token plus the group's slot there, as the compressor sees it given "
            "ratio and compressor_halo; -1 when no rank's capacity holds it.");
    dsa.def("thd_attention_indices", &thdAttentionIndices, py::arg("cu_seqlens"), py::kw_only(),
            py::arg("local_rows"), py::arg("window_size"), py::arg("window_halo"),
            py::arg("global_start"), py::arg("ratio") = 0, py::arg("compressed_width") = 0,
            py::arg("compressed_base") = py::none(), py::arg("compressed_rows") = py::none(),
            py::arg("sequence_major_rows") = py::none(), py::arg("cu_compressed") = py::none(),
            py::arg("compressed_topk") = py::none(), py::arg("seq_to_rank_row") = py::none(),
            py::arg("cu_unpadded") = py::none(),
            py::arg("layout") = FTRAIN_DSA_COMPRESSED_LAYOUT_RANK_MAJOR,
            py::arg("for_indexer_loss") = false, py::arg("mask_padding_rows") = false,
            py::arg("window_indices") = false, py::arg("alignment") = 1,
            py::arg("stream") = py::none(),
            "Builds every local query's attention candidates in the block of halo rows, local rows and compressed "
            "rows of a packed batch under context parallelism.\n\n"
            "cu_seqlens is the int32 or int64 [B+1] prefix of the padded sequences; local row 0 is global token "
            "global_start. A query takes its previous window_size tokens, whose rows in the block start at "
            "window_halo + row - count + 1, and then, when compressed_width > 0, compressed keys: the first "
            "compressed_width columns of compressed_topk [local_rows,compressed_width], int32, or every visible "
            "one when compressed_topk is omitted. A key ends up as compressed_base + its physical row, -1 filling "
            "the rest of the row; compressed_base is window_halo + local_rows when omitted. ratio is the "
            "compression ratio, compressed_rows the row count of the compressed block and cu_compressed the [B+1] "
            "prefix of the compressed keys, the token prefix when omitted. layout says how a key's number within "
            "its sequence becomes its physical row; with CompressedLayout.RANK_MAJOR, seq_to_rank_row is the map "
            "and sequence_major_rows limits the numbers read through it: the map's length when omitted, "
            "compressed_rows with the other layouts.\n\n"
            "Returns the int32 indices [local_rows,width] and the int32 topk_length [local_rows]: a row holds its "
            "window, then its compressed keys, then -1, and width is window_size + compressed_width rounded up to "
            "alignment. With for_indexer_loss=True the compressed keys come first and the second return is the "
            "int32 physical_rows [local_rows,compressed_width], the physical row of every selection or -1. When "
            "cu_unpadded, the [B+1] prefix of the real lengths, is given, the bool padding_mask [local_rows] "
            "follows, True for a padding row, which mask_padding_rows then leaves all -1 with length 0 instead of "
            "the single index 0. With window_indices=True the int32 window_indices [local_rows,window_size] "
            "follows last, holding the window part alone.");
}
