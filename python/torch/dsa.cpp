// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

#include <flash_train/flash_train.h>

// The SDK header does not declare the DSA operators of the refactor yet; remove this block once it
// does. A plan's ports follow the contract that common.h states for the operator's
// ftrainPatternAdd<Op> function.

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
    FTrainStorageView lse, FTrainStorageView lse_indexer, float softmax_scale, int64_t indexer_topk,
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
    int64_t compressed_base, bool for_indexer_loss, bool compressed_is_sequence_major, bool compressed_topk_is_physical,
    bool mask_padding_rows, FTrainDSAThdAttentionIndicesPlan* plan);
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

void check(FTrainStatus status) {
    if (status != FTRAIN_STATUS_SUCCESS) {
        throw std::runtime_error("DSA C API failed (status " + std::to_string(status) + "): " + ftrainGetLastMessage());
    }
}

void require(bool condition, const std::string& message) {
    if (!condition) { throw py::value_error(message); }
}

std::string shapeString(at::IntArrayRef shape) {
    std::string result = "(";
    for (size_t index = 0; index < shape.size(); ++index) {
        result += (index == 0 ? "" : ", ") + std::to_string(shape[index]);
    }
    return result + (shape.size() == 1 ? ",)" : ")");
}

std::string dtypeName(at::ScalarType type) {
    switch (type) {
        case at::kFloat: return "FP32";
        case at::kHalf: return "FP16";
        case at::kBFloat16: return "BF16";
        case at::kDouble: return "FP64";
        case at::kInt: return "int32";
        case at::kLong: return "int64";
        case at::kBool: return "bool";
        case at::kByte: return "uint8";
        default: return "torch dtype " + std::to_string(static_cast<int>(type));
    }
}

std::string describe(const at::Tensor& tensor) {
    if (!tensor.defined()) { return "None"; }
    return "a " + dtypeName(tensor.scalar_type()) + " tensor of shape " + shapeString(tensor.sizes()) +
           (tensor.is_contiguous() ? "" : " with strides " + shapeString(tensor.strides())) + " on " +
           tensor.device().str();
}

bool floating(const at::Tensor& tensor) {
    const at::ScalarType type = tensor.scalar_type();
    return type == at::kFloat || type == at::kHalf || type == at::kBFloat16;
}

void checkDeviceTensor(const char* function, const at::Tensor& tensor, const char* name) {
    require(
        tensor.defined() && tensor.layout() == at::kStrided && !tensor.is_nested() && tensor.is_cuda(),
        std::string(function) + ": " + name + " must be a strided tensor on a cuda device; got " + describe(tensor));
}

void checkRank(const char* function, const at::Tensor& tensor, const char* name, int64_t rank, const char* expected) {
    require(tensor.dim() == rank, std::string(function) + ": " + name + " must be " + std::to_string(rank) + "-D " +
                                      expected + "; got " + describe(tensor));
}

void checkDtype(const char* function, const at::Tensor& tensor, const char* name, at::ScalarType type,
                const char* expected) {
    require(tensor.scalar_type() == type,
            std::string(function) + ": " + name + " must be " + expected + "; got " + describe(tensor));
}

void checkFloating(const char* function, const at::Tensor& tensor, const char* name) {
    require(floating(tensor),
            std::string(function) + ": " + name + " must be FP32, FP16 or BF16; got " + describe(tensor));
}

void checkThdTensor(const char* function, const at::Tensor& tensor, const char* name, at::Device device) {
    checkDeviceTensor(function, tensor, name);
    require(tensor.device() == device, std::string(function) + ": " + name + " must be on " + device.str() +
                                           ", the device of the call's leading tensor; got " + describe(tensor));
    require(floating(tensor) || tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong ||
                tensor.scalar_type() == at::kBool,
            std::string(function) + ": " + name + " must be FP32, FP16, BF16, int32, int64 or bool; got " +
                describe(tensor));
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

// The SDK's form of an optional port a call leaves out, as common.h prescribes for
// ftrainPatternAddThdAttentionIndices.
FTrainStorageView absent(FTrainNumericType type) {
    static constexpr int64_t empty = 0;
    return {nullptr, &empty, nullptr, 1, type, FTRAIN_INDEX_TYPE_CONTINUOUS, false};
}

// An undefined tensor is an absent optional port, described with absent_type.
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

// The dimension and stride arrays the views point into must outlive the call.
class PortViews final {
  public:
    PortViews(std::initializer_list<Port> tensors) {
        for (const Port& port : tensors) {
            const at::Tensor& tensor = port.tensor();
            if (!tensor.defined()) {
                native.push_back(absent(port.absent_type()));
                continue;
            }
            dimensions_.emplace_back(tensor.sizes().begin(), tensor.sizes().end());
            strides_.emplace_back(tensor.strides().begin(), tensor.strides().end());
            const bool continuous            = tensor.is_contiguous();
            const FTrainIndexType index_type = continuous ? FTRAIN_INDEX_TYPE_CONTINUOUS : FTRAIN_INDEX_TYPE_INVALID;
            native.push_back({tensor.data_ptr(), dimensions_.back().data(),
                              continuous ? nullptr : strides_.back().data(),
                              static_cast<uint8_t>(dimensions_.back().size()), numericType(tensor.scalar_type()),
                              index_type, false});
        }
    }

    std::vector<FTrainStorageView> native;

  private:
    std::vector<std::vector<int64_t>> dimensions_;
    std::vector<std::vector<int64_t>> strides_;
};

at::Tensor floats(at::IntArrayRef shape, at::Device device) {
    return at::empty(shape, at::TensorOptions().dtype(at::kFloat).device(device));
}

at::Tensor ints(at::IntArrayRef shape, at::Device device) {
    return at::empty(shape, at::TensorOptions().dtype(at::kInt).device(device));
}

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

    template<typename Make>
    void run(c10::Stream stream, Make make) {
        FTrainStatus status = FTRAIN_STATUS_INTERNAL_ERROR;
        {
            py::gil_scoped_release release;
            HipDeviceGuard guard(device_.index());
            status = make(op_, &plan_);
        }
        check(status);
        uint64_t bytes = 0;
        {
            py::gil_scoped_release release;
            HipDeviceGuard guard(device_.index());
            status = WorkspaceBytes(plan_, 0, &bytes);
        }
        check(status);
        at::Tensor workspace;
        if (bytes != 0) {
            workspace = at::empty({static_cast<int64_t>(bytes)}, at::TensorOptions().dtype(at::kByte).device(device_));
        }
        {
            py::gil_scoped_release release;
            HipDeviceGuard guard(device_.index());
            status = Execute(plan_, 0, bytes == 0 ? nullptr : workspace.data_ptr(), bytes,
                             reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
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

void checkPrefixes(const char* function, const at::Tensor& cu_seqlens_q, const char* q_name,
                   const at::Tensor& cu_seqlens_kv, const char* kv_name,
                   const std::optional<at::Tensor>& q_causal_offsets) {
    checkDeviceTensor(function, cu_seqlens_q, q_name);
    checkDtype(function, cu_seqlens_q, q_name, at::kInt, "int32");
    checkDeviceTensor(function, cu_seqlens_kv, kv_name);
    checkDtype(function, cu_seqlens_kv, kv_name, at::kInt, "int32");
    if (q_causal_offsets) {
        checkDeviceTensor(function, *q_causal_offsets, "q_causal_offsets");
        checkDtype(function, *q_causal_offsets, "q_causal_offsets", at::kInt, "int32");
    }
}

struct GradLoss {
    // The host form's view points into this object, which must outlive the call.
    FTrainStorageView view() const {
        if (tensor.defined()) {
            return {
                tensor.data_ptr(), nullptr, nullptr, 0, FTRAIN_NUMERIC_TYPE_FP32, FTRAIN_INDEX_TYPE_CONTINUOUS, false};
        }
        return {const_cast<float*>(&value),   nullptr, nullptr, 0, FTRAIN_NUMERIC_TYPE_FP32,
                FTRAIN_INDEX_TYPE_CONTINUOUS, true};
    }

    at::Tensor tensor;
    float value = 1.0F;
};

// torch registers no pybind class for its tensors, so an isinstance query does not recognize them
// and torch's own caster is asked.
bool asTensor(const py::object& object, at::Tensor& tensor) {
    py::detail::type_caster<at::Tensor> caster;
    if (!caster.load(object, false)) { return false; }
    tensor = caster;
    return true;
}

void checkOneElement(const at::Tensor& tensor, const char* function) {
    require(tensor.numel() == 1, std::string(function) + ": grad_loss must hold one element; got " + describe(tensor));
}

float hostNumber(const py::object& grad_loss, const char* function) {
    try {
        return static_cast<float>(grad_loss.cast<double>());
    }
    catch (const py::cast_error&) {
        throw py::type_error(std::string(function) + ": grad_loss must be a number or a tensor holding one element");
    }
}

GradLoss gradLoss(const py::object& grad_loss, const char* function, const at::Device& device) {
    GradLoss loss;
    at::Tensor tensor;
    if (asTensor(grad_loss, tensor)) {
        checkOneElement(tensor, function);
        if (tensor.is_cuda()) {
            require(tensor.device() == device, std::string(function) + ": grad_loss must be on " + device.str() +
                                                   ", the device of index_q; got " + describe(tensor));
            loss.tensor = tensor.to(at::kFloat);
            return loss;
        }
        loss.value = static_cast<float>(tensor.item<double>());
        return loss;
    }
    loss.value = hostNumber(grad_loss, function);
    return loss;
}

at::Tensor indexerFwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w, int64_t ratio, double sm_scale) {
    checkDeviceTensor("indexer_fwd", q, "q");
    const at::Device device = q.device();
    checkDeviceTensor("indexer_fwd", k, "k");
    checkDeviceTensor("indexer_fwd", w, "w");
    checkRank("indexer_fwd", q, "q", 4, "[B,Sq,Hq,D]");
    checkRank("indexer_fwd", k, "k", 4, "[B,Sk,1,D]");
    checkRank("indexer_fwd", w, "w", 3, "[B,Sq,Hq]");
    at::Tensor scores = floats({q.size(0), q.size(1), k.size(1)}, device);
    checkFloating("indexer_fwd", q, "q");
    checkFloating("indexer_fwd", k, "k");
    checkFloating("indexer_fwd", w, "w");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {q, k, w, scores}
    };
    IndexerFwdCall(device).run(stream, [&](FTrainDSAIndexerFwd operation, FTrainDSAIndexerFwdPlan* plan) {
        return ftrainDSAIndexerFwdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                             views.native[3], ratio, static_cast<float>(sm_scale), plan);
    });
    return scores;
}

at::Tensor indexerFwdThd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w, const at::Tensor& cu_seqlens_q,
                         const at::Tensor& cu_seqlens_kv, int64_t ratio, double sm_scale, int64_t max_seqlen_kv,
                         const std::optional<at::Tensor>& q_causal_offsets) {
    checkDeviceTensor("indexer_fwd_thd", q, "q");
    const at::Device device = q.device();
    checkDeviceTensor("indexer_fwd_thd", k, "k");
    checkDeviceTensor("indexer_fwd_thd", w, "w");
    checkPrefixes("indexer_fwd_thd", cu_seqlens_q, "cu_seqlens_q", cu_seqlens_kv, "cu_seqlens_kv", q_causal_offsets);
    checkRank("indexer_fwd_thd", q, "q", 3, "[Tq,Hq,D]");
    checkRank("indexer_fwd_thd", k, "k", 3, "[Tk,1,D]");
    checkRank("indexer_fwd_thd", w, "w", 2, "[Tq,Hq]");
    require(max_seqlen_kv > 0, "indexer_fwd_thd: max_seqlen_kv must be positive; got " + std::to_string(max_seqlen_kv));
    at::Tensor scores = floats({q.size(0), max_seqlen_kv}, device);
    checkFloating("indexer_fwd_thd", q, "q");
    checkFloating("indexer_fwd_thd", k, "k");
    checkFloating("indexer_fwd_thd", w, "w");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {q, k, w, cu_seqlens_q, cu_seqlens_kv, q_causal_offsets.value_or(at::Tensor()), scores}
    };
    IndexerFwdThdCall(device).run(stream, [&](FTrainDSAIndexerFwdThd operation, FTrainDSAIndexerFwdThdPlan* plan) {
        return ftrainDSAIndexerFwdThdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                views.native[3], views.native[4], views.native[5], views.native[6],
                                                ratio, static_cast<float>(sm_scale), max_seqlen_kv, plan);
    });
    return scores;
}

std::vector<at::Tensor> denseIndexerScore(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w, int64_t ratio,
                                          double sm_scale) {
    checkDeviceTensor("dense_indexer_score", q, "q");
    const at::Device device = q.device();
    checkDeviceTensor("dense_indexer_score", k, "k");
    checkDeviceTensor("dense_indexer_score", w, "w");
    checkRank("dense_indexer_score", q, "q", 4, "[B,Sq,Hq,D]");
    checkRank("dense_indexer_score", k, "k", 4, "[B,Sk,1,D]");
    checkRank("dense_indexer_score", w, "w", 3, "[B,Sq,Hq]");
    at::Tensor out   = floats({q.size(0), q.size(1), k.size(1)}, device);
    at::Tensor denom = floats({q.size(0), q.size(1)}, device);
    checkFloating("dense_indexer_score", q, "q");
    checkFloating("dense_indexer_score", k, "k");
    checkFloating("dense_indexer_score", w, "w");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {q, k, w, out, denom}
    };
    DenseIndexerScoreCall(device).run(
        stream, [&](FTrainDSADenseIndexerScore operation, FTrainDSADenseIndexerScorePlan* plan) {
            return ftrainDSADenseIndexerScorePlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                        views.native[3], views.native[4], ratio,
                                                        static_cast<float>(sm_scale), plan);
        });
    return {out, denom};
}

std::vector<at::Tensor> denseIndexerScoreThd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w,
                                             const at::Tensor& cu_seqlens_q, const at::Tensor& cu_seqlens_kv,
                                             int64_t ratio, double sm_scale, int64_t max_seqlen_kv,
                                             const std::optional<at::Tensor>& q_causal_offsets) {
    checkDeviceTensor("dense_indexer_score_thd", q, "q");
    const at::Device device = q.device();
    checkDeviceTensor("dense_indexer_score_thd", k, "k");
    checkDeviceTensor("dense_indexer_score_thd", w, "w");
    checkPrefixes("dense_indexer_score_thd", cu_seqlens_q, "cu_seqlens_q", cu_seqlens_kv, "cu_seqlens_kv",
                  q_causal_offsets);
    checkRank("dense_indexer_score_thd", q, "q", 3, "[Tq,Hq,D]");
    checkRank("dense_indexer_score_thd", k, "k", 3, "[Tk,1,D]");
    checkRank("dense_indexer_score_thd", w, "w", 2, "[Tq,Hq]");
    require(max_seqlen_kv > 0,
            "dense_indexer_score_thd: max_seqlen_kv must be positive; got " + std::to_string(max_seqlen_kv));
    at::Tensor out   = floats({q.size(0), max_seqlen_kv}, device);
    at::Tensor denom = floats({q.size(0)}, device);
    checkFloating("dense_indexer_score_thd", q, "q");
    checkFloating("dense_indexer_score_thd", k, "k");
    checkFloating("dense_indexer_score_thd", w, "w");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {q, k, w, cu_seqlens_q, cu_seqlens_kv, q_causal_offsets.value_or(at::Tensor()), out, denom}
    };
    DenseIndexerScoreThdCall(device).run(
        stream, [&](FTrainDSADenseIndexerScoreThd operation, FTrainDSADenseIndexerScoreThdPlan* plan) {
            return ftrainDSADenseIndexerScoreThdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                           views.native[3], views.native[4], views.native[5],
                                                           views.native[6], views.native[7], ratio,
                                                           static_cast<float>(sm_scale), max_seqlen_kv, plan);
        });
    return {out, denom};
}

std::vector<at::Tensor> denseAttnScore(const at::Tensor& q, const at::Tensor& k, const at::Tensor& lse, int64_t ratio,
                                       double softmax_scale) {
    checkDeviceTensor("dense_attn_score", q, "q");
    const at::Device device = q.device();
    checkDeviceTensor("dense_attn_score", k, "k");
    checkDeviceTensor("dense_attn_score", lse, "lse");
    checkRank("dense_attn_score", q, "q", 4, "[B,Sq,Hq,D]");
    checkRank("dense_attn_score", k, "k", 4, "[B,Sk,1,D]");
    checkRank("dense_attn_score", lse, "lse", 3, "[B,Sq,Hq]");
    at::Tensor out   = floats({q.size(0), q.size(1), k.size(1)}, device);
    at::Tensor denom = floats({q.size(0), q.size(1)}, device);
    checkDtype("dense_attn_score", lse, "lse", at::kFloat, "FP32");
    checkFloating("dense_attn_score", q, "q");
    checkFloating("dense_attn_score", k, "k");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {q, k, lse, out, denom}
    };
    DenseAttnScoreCall(device).run(stream, [&](FTrainDSADenseAttnScore operation, FTrainDSADenseAttnScorePlan* plan) {
        return ftrainDSADenseAttnScorePlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                 views.native[3], views.native[4], ratio,
                                                 static_cast<float>(softmax_scale), plan);
    });
    return {out, denom};
}

std::vector<at::Tensor> denseAttnScoreThd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& lse,
                                          const at::Tensor& cu_seqlens_q, const at::Tensor& cu_seqlens_kv,
                                          int64_t ratio, double softmax_scale, int64_t max_seqlen_kv,
                                          const std::optional<at::Tensor>& q_causal_offsets) {
    checkDeviceTensor("dense_attn_score_thd", q, "q");
    const at::Device device = q.device();
    checkDeviceTensor("dense_attn_score_thd", k, "k");
    checkDeviceTensor("dense_attn_score_thd", lse, "lse");
    checkPrefixes("dense_attn_score_thd", cu_seqlens_q, "cu_seqlens_q", cu_seqlens_kv, "cu_seqlens_kv",
                  q_causal_offsets);
    checkRank("dense_attn_score_thd", q, "q", 3, "[Tq,Hq,D]");
    checkRank("dense_attn_score_thd", k, "k", 3, "[Tk,1,D]");
    checkRank("dense_attn_score_thd", lse, "lse", 2, "[Tq,Hq]");
    require(max_seqlen_kv > 0,
            "dense_attn_score_thd: max_seqlen_kv must be positive; got " + std::to_string(max_seqlen_kv));
    at::Tensor out   = floats({q.size(0), max_seqlen_kv}, device);
    at::Tensor denom = floats({q.size(0)}, device);
    checkDtype("dense_attn_score_thd", lse, "lse", at::kFloat, "FP32");
    checkFloating("dense_attn_score_thd", q, "q");
    checkFloating("dense_attn_score_thd", k, "k");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {q, k, lse, cu_seqlens_q, cu_seqlens_kv, q_causal_offsets.value_or(at::Tensor()), out, denom}
    };
    DenseAttnScoreThdCall(device).run(
        stream, [&](FTrainDSADenseAttnScoreThd operation, FTrainDSADenseAttnScoreThdPlan* plan) {
            return ftrainDSADenseAttnScoreThdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                        views.native[3], views.native[4], views.native[5],
                                                        views.native[6], views.native[7], ratio,
                                                        static_cast<float>(softmax_scale), max_seqlen_kv, plan);
        });
    return {out, denom};
}

// The index_score the dense backward overwrites with its gradient is passed to the SDK twice: as the
// score it reads and as the gradient it writes.
std::vector<at::Tensor> indexerBwdDense(const at::Tensor& index_q, const at::Tensor& weights, const at::Tensor& index_k,
                                        const at::Tensor& attn_score, const at::Tensor& attn_l1norm,
                                        const at::Tensor& index_score, const at::Tensor& index_lse, double sm_scale,
                                        double loss_coeff, const py::object& grad_loss, int64_t ratio) {
    checkDeviceTensor("indexer_bwd_dense", index_q, "index_q");
    const at::Device device = index_q.device();
    GradLoss loss           = gradLoss(grad_loss, "indexer_bwd_dense", device);
    checkDeviceTensor("indexer_bwd_dense", weights, "weights");
    checkDeviceTensor("indexer_bwd_dense", index_k, "index_k");
    checkDeviceTensor("indexer_bwd_dense", attn_score, "attn_score");
    checkDeviceTensor("indexer_bwd_dense", attn_l1norm, "attn_l1norm");
    checkDeviceTensor("indexer_bwd_dense", index_score, "index_score");
    checkDeviceTensor("indexer_bwd_dense", index_lse, "index_lse");
    checkRank("indexer_bwd_dense", index_q, "index_q", 4, "[B,Sq,H,D]");
    checkRank("indexer_bwd_dense", weights, "weights", 3, "[B,Sq,H]");
    checkRank("indexer_bwd_dense", index_k, "index_k", 3, "[B,Sk,D]");
    checkRank("indexer_bwd_dense", attn_score, "attn_score", 3, "[B,Sq,Sk]");
    checkRank("indexer_bwd_dense", index_lse, "index_lse", 2, "[B,Sq]");
    at::Tensor dq = at::empty_like(index_q);
    at::Tensor dw = at::empty_like(weights);
    at::Tensor dk = at::empty_like(index_k);
    checkDtype("indexer_bwd_dense", attn_score, "attn_score", at::kFloat, "FP32");
    checkDtype("indexer_bwd_dense", attn_l1norm, "attn_l1norm", at::kFloat, "FP32");
    checkDtype("indexer_bwd_dense", index_score, "index_score", at::kFloat, "FP32");
    checkDtype("indexer_bwd_dense", index_lse, "index_lse", at::kFloat, "FP32");
    checkFloating("indexer_bwd_dense", index_q, "index_q");
    checkFloating("indexer_bwd_dense", weights, "weights");
    checkFloating("indexer_bwd_dense", index_k, "index_k");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, index_score, dq, dw, dk}
    };
    const FTrainStorageView loss_view = loss.view();
    IndexerBwdDenseCall(device).run(
        stream, [&](FTrainDSAIndexerBwdDense operation, FTrainDSAIndexerBwdDensePlan* plan) {
            return ftrainDSAIndexerBwdDensePlanCreate(
                operation, views.native[0], views.native[1], views.native[2], views.native[3], views.native[4],
                views.native[5], views.native[6], views.native[7], views.native[8], views.native[9], views.native[10],
                static_cast<float>(sm_scale), static_cast<float>(loss_coeff), loss_view, ratio, plan);
        });
    return {index_score, dq, dw, dk};
}

std::vector<at::Tensor> indexerBwdDenseThd(const at::Tensor& index_q, const at::Tensor& weights,
                                           const at::Tensor& index_k, const at::Tensor& attn_score,
                                           const at::Tensor& attn_l1norm, const at::Tensor& index_score,
                                           const at::Tensor& index_lse, const at::Tensor& cu_seqlens_q,
                                           const at::Tensor& cu_seqlens_k, double sm_scale, double loss_coeff,
                                           const py::object& grad_loss, int64_t ratio,
                                           const std::optional<at::Tensor>& q_causal_offsets) {
    checkDeviceTensor("indexer_bwd_dense_thd", index_q, "index_q");
    const at::Device device = index_q.device();
    GradLoss loss           = gradLoss(grad_loss, "indexer_bwd_dense_thd", device);
    checkDeviceTensor("indexer_bwd_dense_thd", weights, "weights");
    checkDeviceTensor("indexer_bwd_dense_thd", index_k, "index_k");
    checkDeviceTensor("indexer_bwd_dense_thd", attn_score, "attn_score");
    checkDeviceTensor("indexer_bwd_dense_thd", attn_l1norm, "attn_l1norm");
    checkDeviceTensor("indexer_bwd_dense_thd", index_score, "index_score");
    checkDeviceTensor("indexer_bwd_dense_thd", index_lse, "index_lse");
    checkPrefixes("indexer_bwd_dense_thd", cu_seqlens_q, "cu_seqlens_q", cu_seqlens_k, "cu_seqlens_k",
                  q_causal_offsets);
    checkRank("indexer_bwd_dense_thd", index_q, "index_q", 3, "[Tq,H,D]");
    checkRank("indexer_bwd_dense_thd", weights, "weights", 2, "[Tq,H]");
    checkRank("indexer_bwd_dense_thd", index_k, "index_k", 2, "[Tk,D]");
    checkRank("indexer_bwd_dense_thd", attn_score, "attn_score", 2, "[Tq,W]");
    checkRank("indexer_bwd_dense_thd", index_lse, "index_lse", 1, "[Tq]");
    at::Tensor dq = at::empty_like(index_q);
    at::Tensor dw = at::empty_like(weights);
    at::Tensor dk = at::empty_like(index_k);
    checkDtype("indexer_bwd_dense_thd", attn_score, "attn_score", at::kFloat, "FP32");
    checkDtype("indexer_bwd_dense_thd", attn_l1norm, "attn_l1norm", at::kFloat, "FP32");
    checkDtype("indexer_bwd_dense_thd", index_score, "index_score", at::kFloat, "FP32");
    checkDtype("indexer_bwd_dense_thd", index_lse, "index_lse", at::kFloat, "FP32");
    checkFloating("indexer_bwd_dense_thd", index_q, "index_q");
    checkFloating("indexer_bwd_dense_thd", weights, "weights");
    checkFloating("indexer_bwd_dense_thd", index_k, "index_k");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, cu_seqlens_q, cu_seqlens_k,
         q_causal_offsets.value_or(at::Tensor()), index_score, dq, dw, dk}
    };
    const FTrainStorageView loss_view = loss.view();
    IndexerBwdDenseThdCall(device).run(
        stream, [&](FTrainDSAIndexerBwdDenseThd operation, FTrainDSAIndexerBwdDenseThdPlan* plan) {
            return ftrainDSAIndexerBwdDenseThdPlanCreate(
                operation, views.native[0], views.native[1], views.native[2], views.native[3], views.native[4],
                views.native[5], views.native[6], views.native[7], views.native[8], views.native[9], views.native[10],
                views.native[11], views.native[12], views.native[13], static_cast<float>(sm_scale),
                static_cast<float>(loss_coeff), loss_view, ratio, plan);
        });
    return {index_score, dq, dw, dk};
}

// The attn_score the sparse backward overwrites with its gradient is passed to the SDK twice, as
// index_score above.
std::vector<at::Tensor> indexerBwdSparse(const at::Tensor& index_q, const at::Tensor& weights,
                                         const at::Tensor& index_k, const at::Tensor& attn_score,
                                         const at::Tensor& index_score, const at::Tensor& topk_idxs, double sm_scale,
                                         double loss_coeff, const py::object& grad_loss, bool topk_indices_global) {
    checkDeviceTensor("indexer_bwd_sparse", index_q, "index_q");
    const at::Device device = index_q.device();
    checkDeviceTensor("indexer_bwd_sparse", weights, "weights");
    checkDeviceTensor("indexer_bwd_sparse", index_k, "index_k");
    checkDeviceTensor("indexer_bwd_sparse", attn_score, "attn_score");
    checkDeviceTensor("indexer_bwd_sparse", index_score, "index_score");
    checkDeviceTensor("indexer_bwd_sparse", topk_idxs, "topk_idxs");
    checkRank("indexer_bwd_sparse", index_q, "index_q", 4, "[B,Sq,H,D]");
    checkRank("indexer_bwd_sparse", weights, "weights", 3, "[B,Sq,H]");
    checkRank("indexer_bwd_sparse", index_k, "index_k", 3, "[B,Sk,D]");
    checkRank("indexer_bwd_sparse", attn_score, "attn_score", 3, "[B,Sq,K]");
    GradLoss loss = gradLoss(grad_loss, "indexer_bwd_sparse", device);
    at::Tensor dq = at::empty_like(index_q);
    at::Tensor dw = at::empty_like(weights);
    at::Tensor dk = at::empty_like(index_k);
    checkDtype("indexer_bwd_sparse", attn_score, "attn_score", at::kFloat, "FP32");
    checkDtype("indexer_bwd_sparse", index_score, "index_score", at::kFloat, "FP32");
    checkDtype("indexer_bwd_sparse", topk_idxs, "topk_idxs", at::kInt, "int32");
    checkFloating("indexer_bwd_sparse", index_q, "index_q");
    checkFloating("indexer_bwd_sparse", weights, "weights");
    checkFloating("indexer_bwd_sparse", index_k, "index_k");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {index_q, weights, index_k, attn_score, index_score, topk_idxs, attn_score, dq, dw, dk}
    };
    const FTrainStorageView loss_view = loss.view();
    IndexerBwdSparseCall(device).run(
        stream, [&](FTrainDSAIndexerBwdSparse operation, FTrainDSAIndexerBwdSparsePlan* plan) {
            return ftrainDSAIndexerBwdSparsePlanCreate(
                operation, views.native[0], views.native[1], views.native[2], views.native[3], views.native[4],
                views.native[5], views.native[6], views.native[7], views.native[8], views.native[9],
                static_cast<float>(sm_scale), static_cast<float>(loss_coeff), loss_view, topk_indices_global, plan);
        });
    return {attn_score, dq, dw, dk};
}

std::vector<at::Tensor> indexerTopK(const at::Tensor& input_values, const at::Tensor& seq_lens, int64_t top_k,
                                    int64_t next_n, bool order_values) {
    checkDeviceTensor("indexer_topk", input_values, "input_values");
    const at::Device device = input_values.device();
    checkDeviceTensor("indexer_topk", seq_lens, "seq_lens");
    checkRank("indexer_topk", input_values, "input_values", 2, "[rows,columns]");
    checkRank("indexer_topk", seq_lens, "seq_lens", 1, "[ceil(rows/next_n)]");
    at::Tensor indices = ints({input_values.size(0), top_k}, device);
    at::Tensor values  = order_values ? floats({input_values.size(0), top_k}, device) : at::Tensor();
    checkDtype("indexer_topk", input_values, "input_values", at::kFloat, "FP32");
    checkDtype("indexer_topk", seq_lens, "seq_lens", at::kInt, "int32");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {input_values, seq_lens, indices, {values, FTRAIN_NUMERIC_TYPE_FP32}}
    };
    IndexerTopKCall(device).run(stream, [&](FTrainDSAIndexerTopK operation, FTrainDSAIndexerTopKPlan* plan) {
        return ftrainDSAIndexerTopKPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                              views.native[3], top_k, next_n, order_values, plan);
    });
    return {indices, values};
}

std::vector<at::Tensor> compactify(const at::Tensor& indices) {
    checkDeviceTensor("compactify", indices, "indices");
    const at::Device device = indices.device();
    checkRank("compactify", indices, "indices", 2, "[rows,topk]");
    checkDtype("compactify", indices, "indices", at::kInt, "int32");
    at::Tensor output        = at::empty_like(indices);
    at::Tensor topk_length   = ints({indices.size(0)}, device);
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {indices, output, topk_length}
    };
    CompactifyCall(device).run(stream, [&](FTrainDSACompactify operation, FTrainDSACompactifyPlan* plan) {
        return ftrainDSACompactifyPlanCreate(operation, views.native[0], views.native[1], views.native[2], plan);
    });
    return {output, topk_length};
}

at::Tensor sparseIndexerPredict(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w,
                                const at::Tensor& topk_idxs, double softmax_scale, bool topk_indices_global) {
    checkDeviceTensor("sparse_indexer_predict", q, "q");
    const at::Device device = q.device();
    checkDeviceTensor("sparse_indexer_predict", k, "k");
    checkDeviceTensor("sparse_indexer_predict", w, "w");
    checkDeviceTensor("sparse_indexer_predict", topk_idxs, "topk_idxs");
    checkRank("sparse_indexer_predict", q, "q", 4, "[B,Sq,Hq,D]");
    checkRank("sparse_indexer_predict", k, "k", 3, "[B,Sk,D]");
    checkRank("sparse_indexer_predict", w, "w", 3, "[B,Sq,Hq]");
    checkRank("sparse_indexer_predict", topk_idxs, "topk_idxs", 3, "[B,Sq,K]");
    at::Tensor predict = floats({q.size(0), q.size(1), topk_idxs.size(2)}, device);
    checkDtype("sparse_indexer_predict", topk_idxs, "topk_idxs", at::kInt, "int32");
    checkFloating("sparse_indexer_predict", q, "q");
    checkFloating("sparse_indexer_predict", k, "k");
    checkFloating("sparse_indexer_predict", w, "w");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {q, k, w, topk_idxs, predict}
    };
    SparseIndexerPredictCall(device).run(
        stream, [&](FTrainDSASparseIndexerPredict operation, FTrainDSASparseIndexerPredictPlan* plan) {
            return ftrainDSASparseIndexerPredictPlanCreate(
                operation, views.native[0], views.native[1], views.native[2], views.native[3], views.native[4],
                static_cast<float>(softmax_scale), topk_indices_global, plan);
        });
    return predict;
}

at::Tensor sparseAttnTarget(const at::Tensor& q, const at::Tensor& k, const at::Tensor& lse,
                            const at::Tensor& topk_idxs, double softmax_scale, bool topk_indices_global) {
    checkDeviceTensor("sparse_attn_target", q, "q");
    const at::Device device = q.device();
    checkDeviceTensor("sparse_attn_target", k, "k");
    checkDeviceTensor("sparse_attn_target", lse, "lse");
    checkDeviceTensor("sparse_attn_target", topk_idxs, "topk_idxs");
    checkRank("sparse_attn_target", q, "q", 4, "[B,Sq,Hq,D]");
    checkRank("sparse_attn_target", k, "k", 3, "[B,Sk,D]");
    checkRank("sparse_attn_target", lse, "lse", 3, "[B,Sq,Hq]");
    checkRank("sparse_attn_target", topk_idxs, "topk_idxs", 3, "[B,Sq,K]");
    at::Tensor target = floats({q.size(0), q.size(1), topk_idxs.size(2)}, device);
    checkDtype("sparse_attn_target", lse, "lse", at::kFloat, "FP32");
    checkDtype("sparse_attn_target", topk_idxs, "topk_idxs", at::kInt, "int32");
    checkFloating("sparse_attn_target", q, "q");
    checkFloating("sparse_attn_target", k, "k");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {q, k, lse, topk_idxs, target}
    };
    SparseAttnTargetCall(device).run(
        stream, [&](FTrainDSASparseAttnTarget operation, FTrainDSASparseAttnTargetPlan* plan) {
            return ftrainDSASparseAttnTargetPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                       views.native[3], views.native[4],
                                                       static_cast<float>(softmax_scale), topk_indices_global, plan);
        });
    return target;
}

std::vector<at::Tensor> sparseAttnFwd(const at::Tensor& q, const at::Tensor& kv, const at::Tensor& attn_sink,
                                      const at::Tensor& topk_idxs, double softmax_scale,
                                      const std::optional<at::Tensor>& topk_length, int64_t d_v) {
    checkDeviceTensor("sparse_attn_fwd", q, "q");
    const at::Device device = q.device();
    checkDeviceTensor("sparse_attn_fwd", kv, "kv");
    checkDeviceTensor("sparse_attn_fwd", attn_sink, "attn_sink");
    checkDeviceTensor("sparse_attn_fwd", topk_idxs, "topk_idxs");
    checkRank("sparse_attn_fwd", q, "q", 3, "[Tq,Hq,D]");
    require(kv.dim() == 2 || kv.dim() == 3,
            "sparse_attn_fwd: kv must be 2-D [Tk,D] or 3-D [Tk,1,D]; got " + describe(kv));
    checkRank("sparse_attn_fwd", topk_idxs, "topk_idxs", 2, "[Tq,K]");
    require(d_v > 0, "sparse_attn_fwd: d_v must be positive; got " + std::to_string(d_v));
    if (topk_length) { checkDeviceTensor("sparse_attn_fwd", *topk_length, "topk_length"); }
    at::Tensor out = at::empty({q.size(0), q.size(1), d_v}, q.options());
    at::Tensor lse = floats({q.size(0), q.size(1)}, device);
    checkDtype("sparse_attn_fwd", attn_sink, "attn_sink", at::kFloat, "FP32");
    checkDtype("sparse_attn_fwd", topk_idxs, "topk_idxs", at::kInt, "int32");
    if (topk_length) { checkDtype("sparse_attn_fwd", *topk_length, "topk_length", at::kInt, "int32"); }
    checkFloating("sparse_attn_fwd", q, "q");
    checkFloating("sparse_attn_fwd", kv, "kv");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {q, kv, attn_sink, topk_idxs, topk_length.value_or(at::Tensor()), out, lse}
    };
    SparseAttnFwdCall(device).run(stream, [&](FTrainDSASparseAttnFwd operation, FTrainDSASparseAttnFwdPlan* plan) {
        return ftrainDSASparseAttnFwdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                views.native[3], views.native[4], views.native[5], views.native[6],
                                                static_cast<float>(softmax_scale), plan);
    });
    return {out, lse};
}

std::vector<at::Tensor> sparseAttnFwdIndexer(const at::Tensor& q, const at::Tensor& kv, const at::Tensor& attn_sink,
                                             const at::Tensor& topk_idxs, double softmax_scale,
                                             const std::optional<at::Tensor>& topk_length, int64_t d_v,
                                             int64_t indexer_topk) {
    checkDeviceTensor("sparse_attn_fwd_indexer", q, "q");
    const at::Device device = q.device();
    checkDeviceTensor("sparse_attn_fwd_indexer", kv, "kv");
    checkDeviceTensor("sparse_attn_fwd_indexer", attn_sink, "attn_sink");
    checkDeviceTensor("sparse_attn_fwd_indexer", topk_idxs, "topk_idxs");
    checkRank("sparse_attn_fwd_indexer", q, "q", 3, "[Tq,Hq,D]");
    require(kv.dim() == 2 || kv.dim() == 3,
            "sparse_attn_fwd_indexer: kv must be 2-D [Tk,D] or 3-D [Tk,1,D]; got " + describe(kv));
    checkRank("sparse_attn_fwd_indexer", topk_idxs, "topk_idxs", 2, "[Tq,K]");
    require(d_v > 0, "sparse_attn_fwd_indexer: d_v must be positive; got " + std::to_string(d_v));
    require(indexer_topk > 0,
            "sparse_attn_fwd_indexer: indexer_topk must be positive; got " + std::to_string(indexer_topk));
    if (topk_length) { checkDeviceTensor("sparse_attn_fwd_indexer", *topk_length, "topk_length"); }
    at::Tensor out         = at::empty({q.size(0), q.size(1), d_v}, q.options());
    at::Tensor max_logits  = floats({q.size(0), q.size(1)}, device);
    at::Tensor lse         = floats({q.size(0), q.size(1)}, device);
    at::Tensor lse_indexer = floats({q.size(0), q.size(1)}, device);
    checkDtype("sparse_attn_fwd_indexer", attn_sink, "attn_sink", at::kFloat, "FP32");
    checkDtype("sparse_attn_fwd_indexer", topk_idxs, "topk_idxs", at::kInt, "int32");
    if (topk_length) { checkDtype("sparse_attn_fwd_indexer", *topk_length, "topk_length", at::kInt, "int32"); }
    checkFloating("sparse_attn_fwd_indexer", q, "q");
    checkFloating("sparse_attn_fwd_indexer", kv, "kv");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {q, kv, attn_sink, topk_idxs, topk_length.value_or(at::Tensor()), out, max_logits, lse, lse_indexer}
    };
    SparseAttnFwdIndexerCall(device).run(
        stream, [&](FTrainDSASparseAttnFwdIndexer operation, FTrainDSASparseAttnFwdIndexerPlan* plan) {
            return ftrainDSASparseAttnFwdIndexerPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                           views.native[3], views.native[4], views.native[5],
                                                           views.native[6], views.native[7], views.native[8],
                                                           static_cast<float>(softmax_scale), indexer_topk, plan);
        });
    return {out, max_logits, lse, lse_indexer};
}

std::vector<at::Tensor> sparseAttnBwd(const at::Tensor& q, const at::Tensor& kv, const at::Tensor& out,
                                      const at::Tensor& dout, const at::Tensor& lse, const at::Tensor& attn_sink,
                                      const at::Tensor& topk_idxs, double softmax_scale,
                                      const std::optional<at::Tensor>& topk_length) {
    checkDeviceTensor("sparse_attn_bwd", q, "q");
    const at::Device device = q.device();
    checkDeviceTensor("sparse_attn_bwd", kv, "kv");
    checkDeviceTensor("sparse_attn_bwd", out, "out");
    checkDeviceTensor("sparse_attn_bwd", dout, "dout");
    require(dout.device() == device, std::string("sparse_attn_bwd: dout must be on ") + device.str() +
                                         ", the device of q; got " + describe(dout));
    checkDeviceTensor("sparse_attn_bwd", lse, "lse");
    checkDeviceTensor("sparse_attn_bwd", attn_sink, "attn_sink");
    checkDeviceTensor("sparse_attn_bwd", topk_idxs, "topk_idxs");
    checkRank("sparse_attn_bwd", q, "q", 3, "[Tq,Hq,D]");
    require(kv.dim() == 2 || kv.dim() == 3,
            "sparse_attn_bwd: kv must be 2-D [Tk,D] or 3-D [Tk,1,D]; got " + describe(kv));
    checkRank("sparse_attn_bwd", topk_idxs, "topk_idxs", 2, "[Tq,K]");
    if (topk_length) { checkDeviceTensor("sparse_attn_bwd", *topk_length, "topk_length"); }
    at::Tensor dq    = at::empty_like(q);
    at::Tensor dkv   = at::empty_like(kv);
    at::Tensor dsink = at::empty_like(attn_sink);
    checkDtype("sparse_attn_bwd", lse, "lse", at::kFloat, "FP32");
    checkDtype("sparse_attn_bwd", attn_sink, "attn_sink", at::kFloat, "FP32");
    checkDtype("sparse_attn_bwd", topk_idxs, "topk_idxs", at::kInt, "int32");
    if (topk_length) { checkDtype("sparse_attn_bwd", *topk_length, "topk_length", at::kInt, "int32"); }
    checkFloating("sparse_attn_bwd", q, "q");
    checkFloating("sparse_attn_bwd", kv, "kv");
    checkFloating("sparse_attn_bwd", out, "out");
    checkFloating("sparse_attn_bwd", dout, "dout");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {q, kv, out, dout, lse, attn_sink, topk_idxs, topk_length.value_or(at::Tensor()), dq, dkv, dsink}
    };
    SparseAttnBwdCall(device).run(stream, [&](FTrainDSASparseAttnBwd operation, FTrainDSASparseAttnBwdPlan* plan) {
        return ftrainDSASparseAttnBwdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                views.native[3], views.native[4], views.native[5], views.native[6],
                                                views.native[7], views.native[8], views.native[9], views.native[10],
                                                static_cast<float>(softmax_scale), plan);
    });
    return {dq, dkv, dsink};
}

at::Tensor csaCompressorFwd(const at::Tensor& kv, const at::Tensor& score, const at::Tensor& ape,
                            const at::Tensor& cu_seqlens, const at::Tensor& cu_seqlens_comp, int64_t ratio,
                            int64_t head_dim, int64_t coff, int64_t total_comp) {
    checkDeviceTensor("csa_compressor_fwd", kv, "kv");
    const at::Device device = kv.device();
    checkDeviceTensor("csa_compressor_fwd", score, "score");
    checkDeviceTensor("csa_compressor_fwd", ape, "ape");
    checkDeviceTensor("csa_compressor_fwd", cu_seqlens, "cu_seqlens");
    checkDeviceTensor("csa_compressor_fwd", cu_seqlens_comp, "cu_seqlens_comp");
    checkRank("csa_compressor_fwd", kv, "kv", 2, "[T,coff*head_dim]");
    checkRank("csa_compressor_fwd", score, "score", 2, "[T,coff*head_dim]");
    checkRank("csa_compressor_fwd", ape, "ape", 2, "[ratio,coff*head_dim]");
    at::Tensor compressed = at::empty({total_comp, head_dim}, kv.options());
    checkDtype("csa_compressor_fwd", kv, "kv", at::kBFloat16, "BF16");
    checkDtype("csa_compressor_fwd", score, "score", at::kBFloat16, "BF16");
    checkDtype("csa_compressor_fwd", ape, "ape", at::kFloat, "FP32");
    checkDtype("csa_compressor_fwd", cu_seqlens, "cu_seqlens", at::kInt, "int32");
    checkDtype("csa_compressor_fwd", cu_seqlens_comp, "cu_seqlens_comp", at::kInt, "int32");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {kv, score, ape, cu_seqlens, cu_seqlens_comp, compressed}
    };
    CSACompressorFwdCall(device).run(
        stream, [&](FTrainDSACSACompressorFwd operation, FTrainDSACSACompressorFwdPlan* plan) {
            return ftrainDSACSACompressorFwdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                       views.native[3], views.native[4], views.native[5], ratio,
                                                       head_dim, coff, total_comp, plan);
        });
    return compressed;
}

std::vector<at::Tensor> csaCompressorBwd(const at::Tensor& kv, const at::Tensor& score, const at::Tensor& ape,
                                         const at::Tensor& cu_seqlens, const at::Tensor& cu_seqlens_comp,
                                         const at::Tensor& grad_compressed, int64_t ratio, int64_t head_dim,
                                         int64_t coff) {
    checkDeviceTensor("csa_compressor_bwd", kv, "kv");
    const at::Device device = kv.device();
    checkDeviceTensor("csa_compressor_bwd", score, "score");
    checkDeviceTensor("csa_compressor_bwd", ape, "ape");
    checkDeviceTensor("csa_compressor_bwd", cu_seqlens, "cu_seqlens");
    checkDeviceTensor("csa_compressor_bwd", cu_seqlens_comp, "cu_seqlens_comp");
    checkDeviceTensor("csa_compressor_bwd", grad_compressed, "grad_compressed");
    checkRank("csa_compressor_bwd", kv, "kv", 2, "[T,coff*head_dim]");
    checkRank("csa_compressor_bwd", score, "score", 2, "[T,coff*head_dim]");
    checkRank("csa_compressor_bwd", grad_compressed, "grad_compressed", 2, "[total_comp,head_dim]");
    at::Tensor grad_kv    = at::empty_like(kv);
    at::Tensor grad_score = at::empty_like(score);
    at::Tensor grad_ape   = at::empty_like(ape);
    checkDtype("csa_compressor_bwd", kv, "kv", at::kBFloat16, "BF16");
    checkDtype("csa_compressor_bwd", score, "score", at::kBFloat16, "BF16");
    checkDtype("csa_compressor_bwd", ape, "ape", at::kFloat, "FP32");
    checkDtype("csa_compressor_bwd", cu_seqlens, "cu_seqlens", at::kInt, "int32");
    checkDtype("csa_compressor_bwd", cu_seqlens_comp, "cu_seqlens_comp", at::kInt, "int32");
    checkDtype("csa_compressor_bwd", grad_compressed, "grad_compressed", at::kBFloat16, "BF16");
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {kv, score, ape, cu_seqlens, cu_seqlens_comp, grad_compressed, grad_kv, grad_score, grad_ape}
    };
    CSACompressorBwdCall(device).run(
        stream, [&](FTrainDSACSACompressorBwd operation, FTrainDSACSACompressorBwdPlan* plan) {
            return ftrainDSACSACompressorBwdPlanCreate(
                operation, views.native[0], views.native[1], views.native[2], views.native[3], views.native[4],
                views.native[5], views.native[6], views.native[7], views.native[8], ratio, head_dim, coff, plan);
        });
    return {grad_kv, grad_score, grad_ape};
}

// The cast allocates, so a cast prefix must not share its memory with an output of the same call.
at::Tensor thdPrefix(const char* function, const at::Tensor& prefix, const char* name, at::ScalarType type,
                     at::Device device, at::ArrayRef<at::Tensor> outputs) {
    checkDeviceTensor(function, prefix, name);
    require(prefix.device() == device && (prefix.scalar_type() == at::kInt || prefix.scalar_type() == at::kLong),
            std::string(function) + ": " + name + " must be int32 or int64 on " + device.str() + "; got " +
                describe(prefix));
    if (prefix.scalar_type() == type) { return prefix; }
    for (const at::Tensor& output : outputs) {
        require(!output.defined() || !output.is_alias_of(prefix),
                std::string(function) + ": " + name +
                    " is cast and must not share its memory with an output of the call; got " + describe(prefix));
    }
    return prefix.to(type);
}

void runRankRows(const char* function, const at::Tensor& cu_seqlens, const at::Tensor& cu_seqlens_comp,
                 const at::Tensor& rank_rows, const char* rows_name, int64_t rows, int64_t cp_size, int64_t ratio,
                 int64_t d_comp, int64_t c_cap) {
    const at::Device device = cu_seqlens.device();
    checkThdTensor(function, cu_seqlens, "cu_seqlens", device);
    checkThdTensor(function, cu_seqlens_comp, "cu_seqlens_comp", device);
    checkThdTensor(function, rank_rows, rows_name, device);
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {cu_seqlens, cu_seqlens_comp, rank_rows}
    };
    ThdCompressorRankRowCall(device).run(
        stream, [&](FTrainDSAThdCompressorRankRow operation, FTrainDSAThdCompressorRankRowPlan* plan) {
            return ftrainDSAThdCompressorRankRowPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                           rows, cp_size, ratio, d_comp, c_cap, plan);
        });
}

py::object compressorInputCompactForward(const at::Tensor& hidden_local, const at::Tensor& boundary_hidden,
                                         const at::Tensor& cu_seqlens,
                                         const std::optional<std::array<at::Tensor, 6>>& outputs, int64_t global_start,
                                         int ratio, int d_comp, int c_cap, const std::optional<at::Tensor>& rank_rows,
                                         int cp_size) {
    constexpr int64_t maximum = std::numeric_limits<int32_t>::max();
    checkDeviceTensor("compressor_input_compact_forward", hidden_local, "hidden_local");
    require(hidden_local.dim() > 0,
            "compressor_input_compact_forward: hidden_local must have a row dimension; got " + describe(hidden_local));
    require(boundary_hidden.dim() > 0,
            "compressor_input_compact_forward: boundary_hidden must have a row dimension; got " +
                describe(boundary_hidden));
    const at::Device device = hidden_local.device();
    const int64_t rows      = hidden_local.size(0);
    require(c_cap > 0 && ratio > 0, "compressor_input_compact_forward: c_cap and ratio must be positive; got " +
                                        std::to_string(c_cap) + " and " + std::to_string(ratio));
    require(c_cap <= maximum / ratio, "compressor_input_compact_forward: c_cap * ratio must not exceed " +
                                          std::to_string(maximum) + "; got " + std::to_string(c_cap) + " * " +
                                          std::to_string(ratio));
    const int64_t compact_rows = static_cast<int64_t>(c_cap) * ratio;
    require(global_start >= 0,
            "compressor_input_compact_forward: global_start must not be negative; got " + std::to_string(global_start));
    require(rows <= maximum && global_start <= maximum - rows,
            "compressor_input_compact_forward: global_start + the rows of hidden_local must not exceed " +
                std::to_string(maximum) + "; got " + std::to_string(global_start) + " + " + std::to_string(rows));
    if (cp_size != 0 || rank_rows || !outputs) {
        require(cp_size > 0,
                "compressor_input_compact_forward: cp_size must be positive when rank_rows is given or outputs is "
                "None, and must not be negative otherwise; got " + std::to_string(cp_size));
        require(cp_size <= maximum / c_cap, "compressor_input_compact_forward: cp_size * c_cap must not exceed " +
                                                std::to_string(maximum) + "; got " + std::to_string(cp_size) + " * " +
                                                std::to_string(c_cap));
        require(rows <= maximum / cp_size,
                "compressor_input_compact_forward: cp_size * the rows of hidden_local must not exceed " +
                    std::to_string(maximum) + "; got " + std::to_string(cp_size) + " * " + std::to_string(rows));
        require(global_start + rows <= rows * cp_size,
                "compressor_input_compact_forward: global_start + the rows of hidden_local must not exceed the rows "
                "of hidden_local times cp_size; got " + std::to_string(global_start + rows) + " over " +
                    std::to_string(rows * cp_size));
        require(!outputs || rank_rows,
                "compressor_input_compact_forward: rank_rows must be given when outputs is given and cp_size is not "
                "zero");
    }
    const int64_t seq_major_rows = rows * cp_size / ratio;
    if (rank_rows) {
        require(rank_rows->scalar_type() == at::kInt && rank_rows->sizes() == at::IntArrayRef({seq_major_rows}),
                "compressor_input_compact_forward: rank_rows must be int32 [" + std::to_string(seq_major_rows) +
                    "]; got " + describe(*rank_rows));
    }
    if (outputs) {
        require(
            (*outputs)[0].defined() && (*outputs)[0].dim() > 0 && (*outputs)[0].size(0) == compact_rows,
            "compressor_input_compact_forward: hidden_compact, the first of outputs, must have c_cap * ratio rows, " +
                std::to_string(compact_rows) + "; got " + describe((*outputs)[0]));
    }
    const at::Tensor prefix = thdPrefix("compressor_input_compact_forward", cu_seqlens, "cu_seqlens", at::kInt, device,
                                        outputs ? at::ArrayRef<at::Tensor>(*outputs) : at::ArrayRef<at::Tensor>());
    std::array<at::Tensor, 6> out;
    if (outputs) {
        out = *outputs;
    } else {
        std::vector<int64_t> shape(hidden_local.sizes().begin(), hidden_local.sizes().end());
        shape[0]             = compact_rows;
        const int64_t length = cu_seqlens.size(0);
        out                  = {at::empty(shape, hidden_local.options()),
                                ints({c_cap}, device),
                                ints({c_cap}, device),
                                ints({length}, device),
                                ints({length}, device),
                                ints({length}, device)};
    }
    at::Tensor rank_rows_out = rank_rows.value_or(at::Tensor());
    if (!outputs) { rank_rows_out = ints({seq_major_rows}, device); }
    if (outputs && rank_rows_out.defined()) {
        checkThdTensor("compressor_input_compact_forward", rank_rows_out, "rank_rows", device);
        for (const at::Tensor& operand :
             {hidden_local, boundary_hidden, cu_seqlens, out[0], out[1], out[2], out[3], out[4], out[5]}) {
            require(!rank_rows_out.is_alias_of(operand),
                    "compressor_input_compact_forward: rank_rows must not share its memory with another tensor of "
                    "the call; got " + describe(rank_rows_out));
        }
    }
    checkThdTensor("compressor_input_compact_forward", hidden_local, "hidden_local", device);
    checkThdTensor("compressor_input_compact_forward", boundary_hidden, "boundary_hidden", device);
    checkThdTensor("compressor_input_compact_forward", prefix, "cu_seqlens", device);
    const char* const names[6] = {"hidden_compact",        "comp_ids",       "position_ids", "local_cu_seqlens",
                                  "local_cu_seqlens_comp", "cu_seqlens_comp"};
    for (int index = 0; index < 6; ++index) {
        checkThdTensor("compressor_input_compact_forward", out[index], names[index], device);
    }
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {hidden_local, boundary_hidden, prefix, out[0], out[1], out[2], out[3], out[4], out[5]}
    };
    ThdCompressorCompactFwdCall(device).run(
        stream, [&](FTrainDSAThdCompressorCompactFwd operation, FTrainDSAThdCompressorCompactFwdPlan* plan) {
            return ftrainDSAThdCompressorCompactFwdPlanCreate(
                operation, views.native[0], views.native[1], views.native[2], views.native[3], views.native[4],
                views.native[5], views.native[6], views.native[7], views.native[8], global_start, ratio, d_comp, plan);
        });
    if (rank_rows_out.defined()) {
        runRankRows("compressor_input_compact_forward", prefix, out[5], rank_rows_out, "rank_rows", rows, cp_size,
                    ratio, d_comp, c_cap);
    }
    if (outputs) { return py::none(); }
    return py::make_tuple(out[0], out[1], out[2], out[3], out[4], out[5], rank_rows_out);
}

py::object compressorInputCompactBackward(const at::Tensor& grad_hidden_compact, const at::Tensor& cu_seqlens,
                                          const std::optional<std::array<at::Tensor, 2>>& outputs, int64_t global_start,
                                          int64_t l_local, int64_t d_window, int ratio, int d_comp) {
    constexpr int64_t maximum = std::numeric_limits<int32_t>::max();
    checkDeviceTensor("compressor_input_compact_backward", grad_hidden_compact, "grad_hidden_compact");
    require(grad_hidden_compact.dim() > 0,
            "compressor_input_compact_backward: grad_hidden_compact must have a row dimension; got " +
                describe(grad_hidden_compact));
    require(l_local >= 0 && l_local <= maximum, "compressor_input_compact_backward: l_local must lie in [0, " +
                                                    std::to_string(maximum) + "]; got " + std::to_string(l_local));
    require(d_window >= 0 && d_window <= maximum, "compressor_input_compact_backward: d_window must lie in [0, " +
                                                      std::to_string(maximum) + "]; got " + std::to_string(d_window));
    const at::Device device = grad_hidden_compact.device();
    std::array<at::Tensor, 2> out;
    if (outputs) {
        require((*outputs)[0].defined() && (*outputs)[1].defined() && (*outputs)[0].dim() > 0 &&
                    (*outputs)[1].dim() > 0 && (*outputs)[0].size(0) == l_local && (*outputs)[1].size(0) == d_window,
                "compressor_input_compact_backward: grad_hidden_local and grad_boundary_hidden, the two of outputs, "
                "must have l_local and d_window rows, " + std::to_string(l_local) + " and " + std::to_string(d_window) +
                    "; got " + describe((*outputs)[0]) + " and " + describe((*outputs)[1]));
        out = *outputs;
    } else {
        std::vector<int64_t> shape(grad_hidden_compact.sizes().begin(), grad_hidden_compact.sizes().end());
        shape[0] = l_local;
        out[0]   = at::empty(shape, grad_hidden_compact.options());
        shape[0] = d_window;
        out[1]   = at::empty(shape, grad_hidden_compact.options());
    }
    const at::Tensor prefix = thdPrefix("compressor_input_compact_backward", cu_seqlens, "cu_seqlens", at::kInt, device,
                                        outputs ? at::ArrayRef<at::Tensor>(*outputs) : at::ArrayRef<at::Tensor>());
    checkThdTensor("compressor_input_compact_backward", grad_hidden_compact, "grad_hidden_compact", device);
    checkThdTensor("compressor_input_compact_backward", prefix, "cu_seqlens", device);
    checkThdTensor("compressor_input_compact_backward", out[0], "grad_hidden_local", device);
    checkThdTensor("compressor_input_compact_backward", out[1], "grad_boundary_hidden", device);
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {grad_hidden_compact, prefix, out[0], out[1]}
    };
    ThdCompressorCompactBwdCall(device).run(stream, [&](FTrainDSAThdCompressorCompactBwd operation,
                                                        FTrainDSAThdCompressorCompactBwdPlan* plan) {
        return ftrainDSAThdCompressorCompactBwdPlanCreate(operation, views.native[0], views.native[1], views.native[2],
                                                          views.native[3], global_start, ratio, d_comp, plan);
    });
    if (outputs) { return py::none(); }
    return py::make_tuple(out[0], out[1]);
}

void compressorRankRow(const at::Tensor& cu_seqlens, const at::Tensor& cu_seqlens_comp,
                       const at::Tensor& seq_to_rank_row, int64_t l_local, int cp_size, int ratio, int d_comp,
                       int c_cap) {
    checkDeviceTensor("compressor_rank_row", cu_seqlens, "cu_seqlens");
    const at::Device device = cu_seqlens.device();
    const at::Tensor prefix = thdPrefix("compressor_rank_row", cu_seqlens, "cu_seqlens", at::kInt, device,
                                        at::ArrayRef<at::Tensor>(seq_to_rank_row));
    runRankRows("compressor_rank_row", prefix, cu_seqlens_comp, seq_to_rank_row, "seq_to_rank_row", l_local, cp_size,
                ratio, d_comp, c_cap);
}

py::object buildAttentionIndices(const at::Tensor& cu_seqlens, int64_t global_start, int l_local, int d_window,
                                 int window_size, int ratio, int compressed_width,
                                 const std::optional<at::Tensor>& compressed_topk,
                                 const std::optional<at::Tensor>& cu_seqlens_compressed,
                                 const std::optional<at::Tensor>& seq_to_rank_row, bool for_indexer_loss,
                                 int compressed_base, int compressed_rows, bool compressed_is_sequence_major,
                                 const std::optional<at::Tensor>& cu_seqlens_unpadded, bool compressed_topk_is_physical,
                                 bool mask_padding_rows, const std::optional<at::Tensor>& window_indices_out,
                                 const std::optional<std::array<std::optional<at::Tensor>, 4>>& outputs,
                                 int total_width, const std::optional<int>& seq_major_rows) {
    constexpr int64_t maximum = std::numeric_limits<int32_t>::max();
    const std::array<std::optional<at::Tensor>, 4> none{};
    const auto& [topk_idxs, topk_length, indexer_physical_rows, q_padding_mask] = outputs ? *outputs : none;
    checkDeviceTensor("build_attention_indices", cu_seqlens, "cu_seqlens");
    const at::Device device = cu_seqlens.device();
    require(l_local >= 0 && total_width >= 0 && compressed_width >= 0,
            "build_attention_indices: l_local, total_width and compressed_width must not be negative; got " +
                std::to_string(l_local) + ", " + std::to_string(total_width) + " and " +
                std::to_string(compressed_width));
    require(!outputs || (topk_idxs && topk_idxs->sizes() == at::IntArrayRef({l_local, total_width})),
            "build_attention_indices: topk_idxs, the first of outputs, must have " + std::to_string(l_local) +
                " rows and " + std::to_string(total_width) + " columns; got " +
                describe(topk_idxs.value_or(at::Tensor())));
    const int64_t mapped_rows = compressed_is_sequence_major
                                    ? compressed_rows
                                    : (seq_to_rank_row ? static_cast<int64_t>(seq_to_rank_row->numel()) : 0);
    require(mapped_rows <= maximum,
            "build_attention_indices: the rows the keys map to, compressed_rows over a sequence-major block or the "
            "length of seq_to_rank_row, must not exceed " + std::to_string(maximum) + "; got " +
                std::to_string(mapped_rows));
    const int64_t mapped_limit = seq_major_rows.value_or(static_cast<int>(mapped_rows));
    const bool wide            = cu_seqlens.scalar_type() == at::kLong ||
                      (cu_seqlens_unpadded && cu_seqlens_unpadded->scalar_type() == at::kLong) ||
                      (cu_seqlens_compressed && cu_seqlens_compressed->scalar_type() == at::kLong);
    const at::ScalarType type    = wide ? at::kLong : at::kInt;
    const at::Tensor indices_out = outputs ? *topk_idxs : ints({l_local, total_width}, device);
    const at::Tensor lengths_out =
        outputs ? topk_length.value_or(at::Tensor{}) : (for_indexer_loss ? at::Tensor{} : ints({l_local}, device));
    const at::Tensor physical_out = outputs
                                        ? indexer_physical_rows.value_or(at::Tensor{})
                                        : (for_indexer_loss ? ints({l_local, compressed_width}, device) : at::Tensor{});
    const at::Tensor padding_out =
        outputs ? q_padding_mask.value_or(at::Tensor{})
                : (cu_seqlens_unpadded ? at::empty({l_local}, cu_seqlens.options().dtype(at::kBool)) : at::Tensor{});
    const std::array<at::Tensor, 5> prefix_outputs{indices_out, lengths_out, physical_out, padding_out,
                                                   window_indices_out.value_or(at::Tensor{})};
    const at::Tensor padded =
        thdPrefix("build_attention_indices", cu_seqlens, "cu_seqlens", type, device, prefix_outputs);
    const at::Tensor real    = cu_seqlens_unpadded ? thdPrefix("build_attention_indices", *cu_seqlens_unpadded,
                                                               "cu_seqlens_unpadded", type, device, prefix_outputs)
                                                   : at::Tensor();
    const at::Tensor compact = cu_seqlens_compressed ? thdPrefix("build_attention_indices", *cu_seqlens_compressed,
                                                                 "cu_seqlens_compressed", type, device, prefix_outputs)
                                                     : at::Tensor();
    checkThdTensor("build_attention_indices", padded, "cu_seqlens", device);
    if (cu_seqlens_unpadded) { checkThdTensor("build_attention_indices", real, "cu_seqlens_unpadded", device); }
    if (cu_seqlens_compressed) { checkThdTensor("build_attention_indices", compact, "cu_seqlens_compressed", device); }
    if (compressed_topk) { checkThdTensor("build_attention_indices", *compressed_topk, "compressed_topk", device); }
    if (seq_to_rank_row) { checkThdTensor("build_attention_indices", *seq_to_rank_row, "seq_to_rank_row", device); }
    checkThdTensor("build_attention_indices", indices_out, "topk_idxs", device);
    if (lengths_out.defined()) { checkThdTensor("build_attention_indices", lengths_out, "topk_length", device); }
    if (physical_out.defined()) {
        checkThdTensor("build_attention_indices", physical_out, "indexer_physical_rows", device);
    }
    if (padding_out.defined()) { checkThdTensor("build_attention_indices", padding_out, "q_padding_mask", device); }
    if (window_indices_out) {
        checkThdTensor("build_attention_indices", *window_indices_out, "window_indices_out", device);
    }
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    const PortViews views{
        {padded,
         real, compact,
         compressed_topk.value_or(at::Tensor()),
         seq_to_rank_row.value_or(at::Tensor()),
         indices_out, lengths_out,
         physical_out, {padding_out, FTRAIN_NUMERIC_TYPE_UINT8},
         window_indices_out.value_or(at::Tensor())}
    };
    ThdAttentionIndicesCall(device).run(
        stream, [&](FTrainDSAThdAttentionIndices operation, FTrainDSAThdAttentionIndicesPlan* plan) {
            return ftrainDSAThdAttentionIndicesPlanCreate(
                operation, views.native[0], views.native[1], views.native[2], views.native[3], views.native[4],
                views.native[5], views.native[6], views.native[7], views.native[8], views.native[9], global_start,
                d_window, window_size, ratio, compressed_width, mapped_limit, compressed_rows, compressed_base,
                for_indexer_loss, compressed_is_sequence_major, compressed_topk_is_physical, mask_padding_rows, plan);
        });
    if (outputs) { return py::none(); }
    return py::make_tuple(indices_out, lengths_out, physical_out, padding_out);
}

}  // namespace

void bindDSA(py::module_& module) {
    py::module_ dsa = module.def_submodule(
        "dsa", "DeepSeek Sparse Attention. Every tensor may be non-contiguous: its strides are passed on.");
    dsa.def("indexer_fwd", &indexerFwd, py::arg("q"), py::arg("k"), py::arg("w"), py::arg("ratio") = 4,
            py::arg("sm_scale") = 1.0,
            "The indexer's logits for every key up to the compressed-KV causal limit, for a batch of sequences of "
            "equal length.\n\n"
            "q is [B,Sq,Hq,D], k is [B,Sk,1,D] and w the per-head weights [B,Sq,Hq], all FP32, FP16 or BF16; ratio, "
            "4 by default, is the compression ratio and sm_scale, 1.0 by default, the scale of the dot products. "
            "Returns the FP32 scores [B,Sq,Sk], whose entry [b,t,s] is the sum over heads of w[b,t,h] * "
            "relu(sm_scale * dot(q[b,t,h], k[b,s,0])) for the keys s < (t+1)//ratio, and -inf for the others.");
    dsa.def("indexer_fwd_thd", &indexerFwdThd, py::arg("q"), py::arg("k"), py::arg("w"), py::arg("cu_seqlens_q"),
            py::arg("cu_seqlens_kv"), py::arg("ratio") = 4, py::arg("sm_scale") = 1.0, py::arg("max_seqlen_kv") = 0,
            py::arg("q_causal_offsets") = py::none(),
            "The logits of indexer_fwd for sequences packed into one batch.\n\n"
            "q is [Tq,Hq,D], k is [Tk,1,D] and w is [Tq,Hq]; cu_seqlens_q and cu_seqlens_kv are the int32 [B+1] "
            "prefixes of the queries and of the keys; ratio and sm_scale are those of indexer_fwd. Returns the FP32 "
            "scores [Tq,max_seqlen_kv], max_seqlen_kv, which must be positive, being the width of a score row: a query "
            "at local position p of sequence b sees the keys s < min(len_kv_b, (offset+p+1)//ratio), where len_kv_b "
            "is the sequence's entry count in cu_seqlens_kv and offset its entry of the int32 q_causal_offsets [B], "
            "zero when q_causal_offsets is omitted; the other columns hold -inf.");
    dsa.def("dense_indexer_score", &denseIndexerScore, py::arg("q"), py::arg("k"), py::arg("w"),
            py::arg("ratio") = 4, py::arg("sm_scale") = 1.0,
            "The scores of indexer_fwd and, for every query, their log-sum-exp over the visible keys.\n\n"
            "The inputs are those of indexer_fwd. Returns the FP32 out [B,Sq,Sk] and the FP32 denom [B,Sq].");
    dsa.def("dense_indexer_score_thd", &denseIndexerScoreThd, py::arg("q"), py::arg("k"), py::arg("w"),
            py::arg("cu_seqlens_q"), py::arg("cu_seqlens_kv"), py::arg("ratio") = 4, py::arg("sm_scale") = 1.0,
            py::arg("max_seqlen_kv") = 0, py::arg("q_causal_offsets") = py::none(),
            "The scores of indexer_fwd_thd and, for every query, their log-sum-exp over the visible keys.\n\n"
            "The inputs are those of indexer_fwd_thd. Returns the FP32 out [Tq,max_seqlen_kv] and the FP32 denom "
            "[Tq].");
    dsa.def("dense_attn_score", &denseAttnScore, py::arg("q"), py::arg("k"), py::arg("lse"), py::arg("ratio") = 4,
            py::arg("softmax_scale") = 1.0,
            "The attention's weights over every key up to the compressed-KV causal limit, before their "
            "normalization, for a batch of sequences of equal length.\n\n"
            "q is [B,Sq,Hq,D] and k is [B,Sk,1,D], both FP32, FP16 or BF16; lse is the FP32 [B,Sq,Hq] log-sum-exp "
            "of the forward attention; ratio, 4 by default, and softmax_scale, 1.0 by default, are the forward's. "
            "Returns the FP32 out [B,Sq,Sk], whose entry [b,t,s] is the sum over heads of exp(softmax_scale * "
            "dot(q[b,t,h], k[b,s,0]) - lse[b,t,h]) for the keys s < (t+1)//ratio and -inf for the others; and the "
            "FP32 denom [B,Sq], each query's sum over its visible keys.");
    dsa.def("dense_attn_score_thd", &denseAttnScoreThd, py::arg("q"), py::arg("k"), py::arg("lse"),
            py::arg("cu_seqlens_q"), py::arg("cu_seqlens_kv"), py::arg("ratio") = 4, py::arg("softmax_scale") = 1.0,
            py::arg("max_seqlen_kv") = 0, py::arg("q_causal_offsets") = py::none(),
            "The attention's weights of dense_attn_score for sequences packed into one batch.\n\n"
            "q is [Tq,Hq,D] and k is [Tk,1,D]; lse is the FP32 [Tq,Hq] log-sum-exp of the forward attention; "
            "cu_seqlens_q, cu_seqlens_kv, max_seqlen_kv and q_causal_offsets are those of indexer_fwd_thd, and ratio "
            "and softmax_scale those of dense_attn_score. Returns the FP32 out [Tq,max_seqlen_kv] and the FP32 "
            "denom [Tq].");
    dsa.def("indexer_bwd_dense", &indexerBwdDense, py::arg("index_q"), py::arg("weights"), py::arg("index_k"),
            py::arg("attn_score"), py::arg("attn_l1norm"), py::arg("index_score"), py::arg("index_lse"),
            py::arg("sm_scale") = 1.0, py::arg("loss_coeff") = 1.0, py::arg("grad_loss") = 1.0,
            py::arg("ratio") = 1,
            "Backward of the KL divergence from the attention to the indexer over every visible key, for a batch of "
            "sequences of equal length.\n\n"
            "index_q is [B,Sq,H,D], weights [B,Sq,H] and index_k [B,Sk,D], all FP32, FP16 or BF16; attn_score and "
            "attn_l1norm are the outputs of dense_attn_score, index_score and index_lse those of "
            "dense_indexer_score, all FP32. The loss is the mean over the B*Sq queries of the KL divergence from "
            "attn_score/(attn_l1norm+1e-10) to the indexer's softmax of index_score, times loss_coeff. sm_scale, "
            "loss_coeff and ratio, 1.0, 1.0 and 1 by default, are those of the dense scores, the default ratio being "
            "the uncompressed attention. index_score is overwritten with its gradient and returned first; d_index_q, "
            "d_weights and d_index_k follow, shaped like their inputs. grad_loss, 1.0 by default, multiplies every "
            "gradient: a number, or a tensor holding one element. A tensor on the device of index_q goes to the SDK "
            "on the stream; a number, or a tensor in host memory, is read on the host.");
    dsa.def("indexer_bwd_dense_thd", &indexerBwdDenseThd, py::arg("index_q"), py::arg("weights"),
            py::arg("index_k"), py::arg("attn_score"), py::arg("attn_l1norm"), py::arg("index_score"),
            py::arg("index_lse"), py::arg("cu_seqlens_q"), py::arg("cu_seqlens_k"), py::arg("sm_scale") = 1.0,
            py::arg("loss_coeff") = 1.0, py::arg("grad_loss") = 1.0, py::arg("ratio") = 1,
            py::arg("q_causal_offsets") = py::none(),
            "Backward of the KL divergence from the attention to the indexer over every visible key, for a packed "
            "batch.\n\n"
            "index_q is [Tq,H,D], weights [Tq,H] and index_k [Tk,D]; attn_score and index_score are FP32 [Tq,W], "
            "attn_l1norm and index_lse FP32 [Tq], W being the width of a score row, the outputs of the packed dense "
            "scores; cu_seqlens_q and cu_seqlens_k are the int32 [B+1] prefixes of the queries and of the keys, and "
            "q_causal_offsets the int32 [B] offsets of indexer_fwd_thd, zero when omitted. The scalars, the loss and "
            "the returns are those of indexer_bwd_dense.");
    dsa.def("indexer_bwd_sparse", &indexerBwdSparse, py::arg("index_q"), py::arg("weights"), py::arg("index_k"),
            py::arg("attn_score"), py::arg("index_score"), py::arg("topk_idxs"), py::arg("sm_scale") = 1.0,
            py::arg("loss_coeff") = 1.0, py::arg("grad_loss") = 1.0, py::arg("topk_indices_global") = false,
            "Backward of the KL divergence from the attention to the indexer over the selected keys.\n\n"
            "index_q is [B,Sq,H,D], weights [B,Sq,H] and index_k [B,Sk,D], all FP32, FP16 or BF16; attn_score is "
            "the output of sparse_attn_target, index_score that of sparse_indexer_predict and topk_idxs the int32 "
            "[B,Sq,K] selection they share, the first two FP32. The loss is the mean over the B*Sq queries of the "
            "cross-entropy of predict under target, times loss_coeff. attn_score is overwritten with the gradient of "
            "that loss with respect to the indexer's logits and returned first; d_index_q, d_weights and d_index_k "
            "follow, shaped like their inputs. sm_scale, loss_coeff and grad_loss, 1.0 by default, are those of "
            "indexer_bwd_dense. topk_indices_global, False by default, is True when the indices are row ids of the "
            "flattened batch, not ids within the batch entry.");
    dsa.def("indexer_topk", &indexerTopK, py::arg("input_values"), py::arg("seq_lens"), py::arg("top_k"),
            py::arg("next_n") = 1, py::arg("order_values") = true,
            "The top_k largest scores of every row within the row's visible prefix.\n\n"
            "input_values is FP32 [rows,columns] and seq_lens the int32 vector whose entry row//next_n is the key "
            "count of the row's block of next_n rows, 1 by default; the row that is i-th in its block sees all but "
            "the last next_n - 1 - i of them. Returns the int32 indices [rows,top_k] and the FP32 values "
            "[rows,top_k] in descending order; a slot beyond the visible prefix is -1 and -inf. With order_values, "
            "True by default, set to False the values are None and the order within a row is unspecified.");
    dsa.def("compactify", &compactify, py::arg("indices"),
            "The valid entries of every row of indices, packed to the front.\n\n"
            "indices is int32 [rows,topk]; an entry is valid when it is at least zero. Returns the int32 output "
            "[rows,topk], whose first topk_length[row] entries are the row's valid entries in their order, and the "
            "int32 topk_length [rows]. The rest of output is not written.");
    dsa.def("sparse_indexer_predict", &sparseIndexerPredict, py::arg("q"), py::arg("k"), py::arg("w"),
            py::arg("topk_idxs"), py::arg("softmax_scale") = 1.0, py::arg("topk_indices_global") = false,
            "The indexer's distribution over the selected keys.\n\n"
            "q is [B,Sq,Hq,D], k is [B,Sk,D] and w is [B,Sq,Hq], all FP32, FP16 or BF16, and topk_idxs the int32 "
            "[B,Sq,K] selection; softmax_scale, 1.0 by default, is the scale of the dot products. Returns the FP32 "
            "predict [B,Sq,K]: for each query the softmax over its selected entries of the indexer logits, the sum "
            "over heads of w * relu(softmax_scale * dot(q, k)). topk_indices_global, False by default, is True when "
            "the indices are row ids of the flattened batch, not ids within the batch entry.");
    dsa.def("sparse_attn_target", &sparseAttnTarget, py::arg("q"), py::arg("k"), py::arg("lse"),
            py::arg("topk_idxs"), py::arg("softmax_scale") = 1.0, py::arg("topk_indices_global") = false,
            "The attention's distribution over the selected keys, recomputed from the forward's lse.\n\n"
            "q is [B,Sq,Hq,D] and k is [B,Sk,D], both FP32, FP16 or BF16; lse is the FP32 [B,Sq,Hq] log-sum-exp of "
            "the forward attention and topk_idxs the int32 [B,Sq,K] selection; softmax_scale, 1.0 by default, is the "
            "forward's. Returns the FP32 target [B,Sq,K]: for each query the sum over heads of exp(softmax_scale * "
            "dot(q, k) - lse) over each selected entry, normalized over the query's selected entries. "
            "topk_indices_global, False by default, is True when the indices are row ids of the flattened batch.");
    dsa.def("sparse_attn_fwd", &sparseAttnFwd, py::arg("q"), py::arg("kv"), py::arg("attn_sink"),
            py::arg("topk_idxs"), py::arg("softmax_scale") = 1.0, py::arg("topk_length") = py::none(),
            py::arg("d_v") = 512,
            "Forward of the sparse attention over the selected entries of a shared KV cache, the attention sink "
            "included.\n\n"
            "q is [Tq,Hq,D] and kv is [Tk,D] or [Tk,1,D], both FP32, FP16 or BF16; attn_sink is the FP32 [Hq] sink "
            "logit of each head; topk_idxs the int32 [Tq,K] selection, -1 for an unused slot; and topk_length the "
            "int32 [Tq] count of entries each row consumes, every entry of the row when omitted. softmax_scale, 1.0 "
            "by default, is the scale of the logits, and d_v, 512 by default, the width of out's last dimension. "
            "Returns out [Tq,Hq,d_v] in the dtype of q, and the FP32 lse [Tq,Hq], the log-sum-exp of the row's logits "
            "over its selected entries. Backward: sparse_attn_bwd.");
    dsa.def("sparse_attn_fwd_indexer", &sparseAttnFwdIndexer, py::arg("q"), py::arg("kv"), py::arg("attn_sink"),
            py::arg("topk_idxs"), py::arg("softmax_scale") = 1.0, py::arg("topk_length") = py::none(),
            py::arg("d_v") = 512, py::arg("indexer_topk") = 0,
            "The forward of sparse_attn_fwd with the statistics of the indexer's candidates.\n\n"
            "The ports are those of sparse_attn_fwd, the indexer's candidates being the first indexer_topk columns of "
            "each row of topk_idxs, -1 for a vacant column. indexer_topk, 0 by default and then refused, is that "
            "column count. Returns out [Tq,Hq,d_v] in the dtype of q; the FP32 max_logits and lse [Tq,Hq], the row's "
            "largest logit and log-sum-exp over its selected entries; and the FP32 lse_indexer [Tq,Hq], the "
            "log-sum-exp of the indexer's candidates and the sink.");
    dsa.def("sparse_attn_bwd", &sparseAttnBwd, py::arg("q"), py::arg("kv"), py::arg("out"), py::arg("dout"),
            py::arg("lse"), py::arg("attn_sink"), py::arg("topk_idxs"), py::arg("softmax_scale") = 1.0,
            py::arg("topk_length") = py::none(),
            "Backward of the sparse attention over the selected entries of a shared KV cache, the attention sink "
            "included.\n\n"
            "q is [Tq,Hq,D] and kv is [Tk,D] or [Tk,1,D]; out is the forward's output and dout the gradient of the "
            "loss with respect to it, both [Tq,Hq,512] or narrower in their last dimension; all four are FP32, FP16 "
            "or BF16. lse is the FP32 [Tq,Hq] log-sum-exp of the forward; attn_sink the FP32 [Hq] sink logit of each "
            "head; topk_idxs the int32 [Tq,K] selection, -1 for an unused slot; and topk_length the int32 [Tq] count "
            "of entries each row consumes, every entry of the row when omitted. softmax_scale, 1.0 by default, is "
            "the forward's. Returns dq shaped like q, dkv shaped like kv, and the FP32 dsink [Hq].");
    dsa.def("csa_compressor_fwd", &csaCompressorFwd, py::arg("kv"), py::arg("score"), py::arg("ape"),
            py::arg("cu_seqlens"), py::arg("cu_seqlens_comp"), py::arg("ratio"), py::arg("head_dim"),
            py::arg("coff"), py::arg("total_comp"),
            "Compresses each block of ratio tokens into one row, gated per column.\n\n"
            "kv and score are bf16 [T,coff*head_dim] and ape is fp32 [ratio,coff*head_dim], the position embedding "
            "that counts from the block's first token; cu_seqlens and cu_seqlens_comp are the int32 [B+1] prefixes "
            "of the tokens and of the blocks. For every complete block, the output row holds, per column, the "
            "block's kv weighted by the softmax over the block's tokens of score + ape; with coff=2 the previous "
            "block's tokens join the softmax, read from the first head_dim columns while the block's own come from "
            "the second. Returns the bf16 compressed [total_comp,head_dim], total_comp being the block count of "
            "every sequence; a block without its full window is zero.");
    dsa.def("csa_compressor_bwd", &csaCompressorBwd, py::arg("kv"), py::arg("score"), py::arg("ape"),
            py::arg("cu_seqlens"), py::arg("cu_seqlens_comp"), py::arg("grad_compressed"), py::arg("ratio"),
            py::arg("head_dim"), py::arg("coff"),
            "Backward of csa_compressor_fwd.\n\n"
            "grad_compressed is bf16 [total_comp,head_dim] and the other inputs are the forward's. Returns grad_kv, "
            "grad_score and grad_ape, shaped like kv, score and ape: every position is zeroed and then receives the "
            "gradients of the blocks that read it.");
    dsa.def("compressor_input_compact_forward", &compressorInputCompactForward, py::arg("hidden_local"),
            py::arg("boundary_hidden"), py::arg("cu_seqlens"), py::arg("outputs"), py::arg("global_start"),
            py::arg("ratio"), py::arg("d_comp"), py::arg("c_cap"), py::arg("rank_rows"), py::arg("cp_size"),
            py::pos_only(),
            "Gathers the compressed groups a rank's compressor reads from its own hidden rows and their left halo, "
            "for a packed batch under context parallelism, into the caller's buffers or into buffers the call "
            "allocates.\n\n"
            "hidden_local is [l_local,...] and boundary_hidden the rows of the same shape and dtype that precede it "
            "on the left neighbour, of which the compressor reads the last d_comp; cu_seqlens is the int32 or int64 "
            "[B+1] prefix of the padded sequences and local row 0 is global token global_start. Each complete group "
            "of ratio tokens within this rank, as far back as d_comp allows, takes the next of the c_cap slots. The "
            "arguments are taken by position alone. outputs holds six tensors, or is None: hidden_compact "
            "[c_cap*ratio,...], the groups' rows, an unused slot being zero; the int32 comp_ids [c_cap], each "
            "group's number within its sequence, -1 for an unused slot; the int32 position_ids [c_cap], each "
            "group's first token's position within its sequence; and three int32 prefixes shaped like cu_seqlens: "
            "local_cu_seqlens of the local rows the visible complete groups cover, local_cu_seqlens_comp of the "
            "groups the compressor reads and cu_seqlens_comp of every group of the sequences. With rank_rows, an "
            "int32 [l_local*cp_size//ratio] buffer, the call also fills it as compressor_rank_row does for cp_size; "
            "rank_rows and cp_size go together, None and 0 otherwise. With outputs None, cp_size must be positive: "
            "the six buffers and the rank rows are allocated, a rank_rows given is left alone, and the seven are "
            "returned as a tuple; otherwise the call returns None. hidden_local and boundary_hidden are BF16, FP16 or "
            "FP32.");
    dsa.def("compressor_input_compact_backward", &compressorInputCompactBackward, py::arg("grad_hidden_compact"),
            py::arg("cu_seqlens"), py::arg("outputs"), py::arg("global_start"), py::arg("l_local"),
            py::arg("d_window"), py::arg("ratio"), py::arg("d_comp"), py::pos_only(),
            "Backward of compressor_input_compact_forward, into the caller's two buffers or into buffers the call "
            "allocates.\n\n"
            "grad_hidden_compact is [c_cap*ratio,...], the gradient of hidden_compact; cu_seqlens, global_start, "
            "ratio and d_comp are the forward's. l_local and d_window are the row counts of the forward's "
            "hidden_local and boundary_hidden. The arguments are taken by position alone. outputs holds "
            "grad_hidden_local [l_local,...] and grad_boundary_hidden [d_window,...], or is None; they receive the "
            "gradients of hidden_local and boundary_hidden, zero outside the gathered rows. With outputs None the "
            "two buffers are allocated and returned as a tuple.");
    dsa.def("compressor_rank_row", &compressorRankRow, py::arg("cu_seqlens"), py::arg("cu_seqlens_comp"),
            py::arg("seq_to_rank_row"), py::arg("l_local"), py::arg("cp_size"), py::arg("ratio"),
            py::arg("d_comp"), py::arg("c_cap"), py::pos_only(),
            "Maps every sequence-major compressed group to the row of the rank that holds it, into the caller's "
            "buffer.\n\n"
            "cu_seqlens and cu_seqlens_comp are the int32 or int64 [B+1] prefixes of the padded tokens and of their "
            "compressed groups; each of the cp_size ranks holds l_local tokens and c_cap compressed groups, and the "
            "compressor reads d_comp halo rows. The arguments are taken by position alone. The int32 seq_to_rank_row "
            "[l_local*cp_size//ratio] receives, for a sequence's group, c_cap times the rank that holds the group's "
            "last token plus the group's slot there, as the compressor sees it given ratio and d_comp; -1 when no "
            "rank's c_cap holds it.");
    dsa.def("build_attention_indices", &buildAttentionIndices, py::arg("cu_seqlens"), py::arg("global_start"),
            py::arg("l_local"), py::arg("d_window"), py::arg("window_size"), py::arg("ratio"),
            py::arg("compressed_width"), py::arg("compressed_topk"), py::arg("cu_seqlens_compressed"),
            py::arg("seq_to_rank_row"), py::arg("for_indexer_loss"), py::arg("compressed_base"),
            py::arg("compressed_rows"), py::arg("compressed_is_sequence_major"), py::arg("cu_seqlens_unpadded"),
            py::arg("compressed_topk_is_physical"), py::arg("mask_padding_rows"), py::arg("window_indices_out"),
            py::arg("outputs"), py::arg("total_width"), py::arg("seq_major_rows"), py::pos_only(),
            "Builds every local query's attention candidates in the block of halo rows, local rows and compressed "
            "rows of a packed batch under context parallelism, into the caller's buffers or into buffers the call "
            "allocates.\n\n"
            "cu_seqlens is the [B+1] prefix of the padded sequences; local row 0 is global token global_start, and "
            "the block holds d_window halo rows, l_local local rows and compressed_rows compressed rows. A query "
            "takes its previous window_size tokens, whose rows start at d_window + row - count + 1, then, when "
            "compressed_width > 0, compressed keys: the first compressed_width columns of the int32 compressed_topk "
            "[l_local,compressed_width], or every visible one when compressed_topk is None. cu_seqlens_compressed is "
            "the [B+1] prefix of the compressed keys. A key ends up as compressed_base + its physical row, -1 "
            "filling the rest of the row; ratio is the compression ratio.\n\n"
            "How a key's number within its sequence becomes its physical row: with compressed_is_sequence_major it "
            "is the row itself; otherwise it is read through the int32 seq_to_rank_row, the map of "
            "compressor_rank_row, as far as seq_major_rows, which defaults to compressed_rows with "
            "compressed_is_sequence_major and to the map's length otherwise. With compressed_topk_is_physical the "
            "entries of compressed_topk are rows of a sequence-major block already, clipped to the query's visible "
            "groups.\n\n"
            "The prefixes cu_seqlens, cu_seqlens_compressed and cu_seqlens_unpadded are each int32 or int64, cast "
            "to int64 when one of them is int64. The arguments are taken by position alone. outputs holds four "
            "tensors, None where the call leaves one out, or is None itself: then the four buffers are allocated and "
            "returned as a tuple, None where the call leaves one out. topk_idxs, the int32 [l_local,total_width]: a "
            "row's window, then its compressed keys, then -1. topk_length, the int32 [l_local] count of a row's "
            "candidates, None with for_indexer_loss, which puts the compressed keys first and takes "
            "indexer_physical_rows instead: the int32 [l_local,compressed_width] physical row of every selection, "
            "-1 for an invalid one. q_padding_mask, the bool [l_local] mask, True for a padding row, goes with "
            "cu_seqlens_unpadded, the [B+1] prefix of the real lengths; both are left out together otherwise. With "
            "mask_padding_rows a padding row gets -1 throughout and length 0 instead of the single index 0. "
            "window_indices_out, int32 [l_local,window_size], receives the window part alone when given.");
}
