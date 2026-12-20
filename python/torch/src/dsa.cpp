// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

#include <flash_train/flash_train.h>

#include "flash_train_torch/flash_train_torch.hpp"

// The SDK header does not declare the DSA operators of the refactor yet; remove this block once it
// does. A plan's ports follow the contract that common.h states for the operator's
// ftrainPatternAdd<Op> function. A plan's primitives start with the generic one at index 0; the
// optimized one is at index 1 when the plan has it.

extern "C" {

typedef struct FTrainDSAIndexerFwdPlanStruct* FTrainDSAIndexerFwdPlan;

typedef struct {
    FTrainTensor q;
    FTrainTensor k;
    FTrainTensor w;
    FTrainTensor scores;
    int64_t ratio;
    float sm_scale;
} FTrainDSAIndexerFwdArgs;

FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanCreate(FTrainDSAIndexerFwdPlan* plan,
                                                      const FTrainDSAIndexerFwdArgs* args);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanDestroy(FTrainDSAIndexerFwdPlan plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanGetPrimsCount(FTrainDSAIndexerFwdPlan plan, uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanGetPrimName(FTrainDSAIndexerFwdPlan plan, uint32_t index,
                                                           const char** name);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanGetPrimWs(FTrainDSAIndexerFwdPlan plan, uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanExecutePrim(FTrainDSAIndexerFwdPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           FTrainStream stream);

typedef struct FTrainDSAIndexerFwdThdPlanStruct* FTrainDSAIndexerFwdThdPlan;

typedef struct {
    FTrainTensor q;
    FTrainTensor k;
    FTrainTensor w;
    FTrainTensor cu_seqlens_q;
    FTrainTensor cu_seqlens_kv;
    const FTrainTensor* q_causal_offsets;
    FTrainTensor scores;
    int64_t ratio;
    float sm_scale;
    int64_t max_seqlen_kv;
} FTrainDSAIndexerFwdThdArgs;

FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanCreate(FTrainDSAIndexerFwdThdPlan* plan,
                                                         const FTrainDSAIndexerFwdThdArgs* args);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanDestroy(FTrainDSAIndexerFwdThdPlan plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanGetPrimsCount(FTrainDSAIndexerFwdThdPlan plan, uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanGetPrimName(FTrainDSAIndexerFwdThdPlan plan, uint32_t index,
                                                              const char** name);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanGetPrimWs(FTrainDSAIndexerFwdThdPlan plan, uint32_t index,
                                                            uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanExecutePrim(FTrainDSAIndexerFwdThdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              FTrainStream stream);

typedef struct FTrainDSADenseIndexerScorePlanStruct* FTrainDSADenseIndexerScorePlan;

typedef struct {
    FTrainTensor q;
    FTrainTensor k;
    FTrainTensor w;
    FTrainTensor out;
    FTrainTensor denom;
    int64_t ratio;
    float sm_scale;
} FTrainDSADenseIndexerScoreArgs;

FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanCreate(FTrainDSADenseIndexerScorePlan* plan,
                                                             const FTrainDSADenseIndexerScoreArgs* args);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanDestroy(FTrainDSADenseIndexerScorePlan plan);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanGetPrimsCount(FTrainDSADenseIndexerScorePlan plan,
                                                                    uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanGetPrimName(FTrainDSADenseIndexerScorePlan plan, uint32_t index,
                                                                  const char** name);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanGetPrimWs(FTrainDSADenseIndexerScorePlan plan, uint32_t index,
                                                                uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanExecutePrim(FTrainDSADenseIndexerScorePlan plan, uint32_t index,
                                                                  void* workspace, uint64_t workspace_bytes,
                                                                  FTrainStream stream);

typedef struct FTrainDSADenseIndexerScoreThdPlanStruct* FTrainDSADenseIndexerScoreThdPlan;

typedef struct {
    FTrainTensor q;
    FTrainTensor k;
    FTrainTensor w;
    FTrainTensor cu_seqlens_q;
    FTrainTensor cu_seqlens_kv;
    const FTrainTensor* q_causal_offsets;
    FTrainTensor out;
    FTrainTensor denom;
    int64_t ratio;
    float sm_scale;
    int64_t max_seqlen_kv;
} FTrainDSADenseIndexerScoreThdArgs;

FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanCreate(FTrainDSADenseIndexerScoreThdPlan* plan,
                                                                const FTrainDSADenseIndexerScoreThdArgs* args);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanDestroy(FTrainDSADenseIndexerScoreThdPlan plan);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanGetPrimsCount(FTrainDSADenseIndexerScoreThdPlan plan,
                                                                       uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanGetPrimName(FTrainDSADenseIndexerScoreThdPlan plan,
                                                                     uint32_t index, const char** name);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanGetPrimWs(FTrainDSADenseIndexerScoreThdPlan plan,
                                                                   uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanExecutePrim(FTrainDSADenseIndexerScoreThdPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, FTrainStream stream);

typedef struct FTrainDSADenseAttnScorePlanStruct* FTrainDSADenseAttnScorePlan;

typedef struct {
    FTrainTensor q;
    FTrainTensor k;
    FTrainTensor lse;
    FTrainTensor out;
    FTrainTensor denom;
    int64_t ratio;
    float softmax_scale;
} FTrainDSADenseAttnScoreArgs;

FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanCreate(FTrainDSADenseAttnScorePlan* plan,
                                                          const FTrainDSADenseAttnScoreArgs* args);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanDestroy(FTrainDSADenseAttnScorePlan plan);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanGetPrimsCount(FTrainDSADenseAttnScorePlan plan, uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanGetPrimName(FTrainDSADenseAttnScorePlan plan, uint32_t index,
                                                               const char** name);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanGetPrimWs(FTrainDSADenseAttnScorePlan plan, uint32_t index,
                                                             uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanExecutePrim(FTrainDSADenseAttnScorePlan plan, uint32_t index,
                                                               void* workspace, uint64_t workspace_bytes,
                                                               FTrainStream stream);

typedef struct FTrainDSADenseAttnScoreThdPlanStruct* FTrainDSADenseAttnScoreThdPlan;

typedef struct {
    FTrainTensor q;
    FTrainTensor k;
    FTrainTensor lse;
    FTrainTensor cu_seqlens_q;
    FTrainTensor cu_seqlens_kv;
    const FTrainTensor* q_causal_offsets;
    FTrainTensor out;
    FTrainTensor denom;
    int64_t ratio;
    float softmax_scale;
    int64_t max_seqlen_kv;
} FTrainDSADenseAttnScoreThdArgs;

FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanCreate(FTrainDSADenseAttnScoreThdPlan* plan,
                                                             const FTrainDSADenseAttnScoreThdArgs* args);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanDestroy(FTrainDSADenseAttnScoreThdPlan plan);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanGetPrimsCount(FTrainDSADenseAttnScoreThdPlan plan,
                                                                    uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanGetPrimName(FTrainDSADenseAttnScoreThdPlan plan, uint32_t index,
                                                                  const char** name);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanGetPrimWs(FTrainDSADenseAttnScoreThdPlan plan, uint32_t index,
                                                                uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanExecutePrim(FTrainDSADenseAttnScoreThdPlan plan, uint32_t index,
                                                                  void* workspace, uint64_t workspace_bytes,
                                                                  FTrainStream stream);

typedef struct FTrainDSASparseIndexerPredictPlanStruct* FTrainDSASparseIndexerPredictPlan;

typedef struct {
    FTrainTensor q;
    FTrainTensor k;
    FTrainTensor w;
    FTrainTensor topk_indices;
    FTrainTensor predict;
    float sm_scale;
    bool topk_indices_global;
} FTrainDSASparseIndexerPredictArgs;

FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanCreate(FTrainDSASparseIndexerPredictPlan* plan,
                                                                const FTrainDSASparseIndexerPredictArgs* args);
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanDestroy(FTrainDSASparseIndexerPredictPlan plan);
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanGetPrimsCount(FTrainDSASparseIndexerPredictPlan plan,
                                                                       uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanGetPrimName(FTrainDSASparseIndexerPredictPlan plan,
                                                                     uint32_t index, const char** name);
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanGetPrimWs(FTrainDSASparseIndexerPredictPlan plan,
                                                                   uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanExecutePrim(FTrainDSASparseIndexerPredictPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, FTrainStream stream);

typedef struct FTrainDSASparseAttnTargetPlanStruct* FTrainDSASparseAttnTargetPlan;

typedef struct {
    FTrainTensor q;
    FTrainTensor k;
    FTrainTensor lse;
    FTrainTensor topk_indices;
    FTrainTensor target;
    float softmax_scale;
    bool topk_indices_global;
    const FTrainTensor* topk_length;
} FTrainDSASparseAttnTargetArgs;

FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanCreate(FTrainDSASparseAttnTargetPlan* plan,
                                                            const FTrainDSASparseAttnTargetArgs* args);
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanDestroy(FTrainDSASparseAttnTargetPlan plan);
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanGetPrimsCount(FTrainDSASparseAttnTargetPlan plan, uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanGetPrimName(FTrainDSASparseAttnTargetPlan plan, uint32_t index,
                                                                 const char** name);
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanGetPrimWs(FTrainDSASparseAttnTargetPlan plan, uint32_t index,
                                                               uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanExecutePrim(FTrainDSASparseAttnTargetPlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 FTrainStream stream);

typedef struct FTrainDSASparseAttnFwdPlanStruct* FTrainDSASparseAttnFwdPlan;

typedef struct {
    FTrainTensor q;
    FTrainTensor kv;
    FTrainTensor attn_sink;
    FTrainTensor topk_indices;
    const FTrainTensor* topk_length;
    FTrainTensor out;
    FTrainTensor lse;
    float softmax_scale;
} FTrainDSASparseAttnFwdArgs;

FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanCreate(FTrainDSASparseAttnFwdPlan* plan,
                                                         const FTrainDSASparseAttnFwdArgs* args);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanDestroy(FTrainDSASparseAttnFwdPlan plan);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanGetPrimsCount(FTrainDSASparseAttnFwdPlan plan, uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanGetPrimName(FTrainDSASparseAttnFwdPlan plan, uint32_t index,
                                                              const char** name);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanGetPrimWs(FTrainDSASparseAttnFwdPlan plan, uint32_t index,
                                                            uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanExecutePrim(FTrainDSASparseAttnFwdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              FTrainStream stream);

typedef struct FTrainDSASparseAttnFwdIndexerPlanStruct* FTrainDSASparseAttnFwdIndexerPlan;

typedef struct {
    FTrainTensor q;
    FTrainTensor kv;
    FTrainTensor attn_sink;
    FTrainTensor topk_indices;
    const FTrainTensor* topk_length;
    FTrainTensor out;
    FTrainTensor max_logits;
    FTrainTensor lse;
    FTrainTensor lse_indexer;
    float softmax_scale;
    int64_t indexer_topk;
} FTrainDSASparseAttnFwdIndexerArgs;

FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanCreate(FTrainDSASparseAttnFwdIndexerPlan* plan,
                                                                const FTrainDSASparseAttnFwdIndexerArgs* args);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanDestroy(FTrainDSASparseAttnFwdIndexerPlan plan);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanGetPrimsCount(FTrainDSASparseAttnFwdIndexerPlan plan,
                                                                       uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanGetPrimName(FTrainDSASparseAttnFwdIndexerPlan plan,
                                                                     uint32_t index, const char** name);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanGetPrimWs(FTrainDSASparseAttnFwdIndexerPlan plan,
                                                                   uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanExecutePrim(FTrainDSASparseAttnFwdIndexerPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, FTrainStream stream);

typedef struct FTrainDSASparseAttnBwdPlanStruct* FTrainDSASparseAttnBwdPlan;

typedef struct {
    FTrainTensor q;
    FTrainTensor kv;
    FTrainTensor out;
    FTrainTensor dout;
    FTrainTensor lse;
    FTrainTensor attn_sink;
    FTrainTensor topk_indices;
    const FTrainTensor* topk_length;
    FTrainTensor dq;
    FTrainTensor dkv;
    FTrainTensor dsink;
    float softmax_scale;
} FTrainDSASparseAttnBwdArgs;

FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanCreate(FTrainDSASparseAttnBwdPlan* plan,
                                                         const FTrainDSASparseAttnBwdArgs* args);
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanDestroy(FTrainDSASparseAttnBwdPlan plan);
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanGetPrimsCount(FTrainDSASparseAttnBwdPlan plan, uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanGetPrimName(FTrainDSASparseAttnBwdPlan plan, uint32_t index,
                                                              const char** name);
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanGetPrimWs(FTrainDSASparseAttnBwdPlan plan, uint32_t index,
                                                            uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanExecutePrim(FTrainDSASparseAttnBwdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              FTrainStream stream);

typedef struct FTrainDSAIndexerBwdSparsePlanStruct* FTrainDSAIndexerBwdSparsePlan;

typedef struct {
    FTrainTensor index_q;
    FTrainTensor weights;
    FTrainTensor index_k;
    FTrainTensor attn_score;
    FTrainTensor index_score;
    FTrainTensor topk_indices;
    FTrainTensor grad_attn_score;
    FTrainTensor dq;
    FTrainTensor dw;
    FTrainTensor dk;
    float sm_scale;
    float loss_coeff;
    FTrainTensor grad_loss;
    bool topk_indices_global;
} FTrainDSAIndexerBwdSparseArgs;

FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanCreate(FTrainDSAIndexerBwdSparsePlan* plan,
                                                            const FTrainDSAIndexerBwdSparseArgs* args);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanDestroy(FTrainDSAIndexerBwdSparsePlan plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanGetPrimsCount(FTrainDSAIndexerBwdSparsePlan plan, uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanGetPrimName(FTrainDSAIndexerBwdSparsePlan plan, uint32_t index,
                                                                 const char** name);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanGetPrimWs(FTrainDSAIndexerBwdSparsePlan plan, uint32_t index,
                                                               uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanExecutePrim(FTrainDSAIndexerBwdSparsePlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 FTrainStream stream);

typedef struct FTrainDSAIndexerBwdDensePlanStruct* FTrainDSAIndexerBwdDensePlan;

typedef struct {
    FTrainTensor index_q;
    FTrainTensor weights;
    FTrainTensor index_k;
    FTrainTensor attn_score;
    FTrainTensor attn_l1norm;
    FTrainTensor index_score;
    FTrainTensor index_lse;
    FTrainTensor grad_index_score;
    FTrainTensor dq;
    FTrainTensor dw;
    FTrainTensor dk;
    float sm_scale;
    float loss_coeff;
    FTrainTensor grad_loss;
    int64_t ratio;
} FTrainDSAIndexerBwdDenseArgs;

FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanCreate(FTrainDSAIndexerBwdDensePlan* plan,
                                                           const FTrainDSAIndexerBwdDenseArgs* args);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanDestroy(FTrainDSAIndexerBwdDensePlan plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanGetPrimsCount(FTrainDSAIndexerBwdDensePlan plan, uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanGetPrimName(FTrainDSAIndexerBwdDensePlan plan, uint32_t index,
                                                                const char** name);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanGetPrimWs(FTrainDSAIndexerBwdDensePlan plan, uint32_t index,
                                                              uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanExecutePrim(FTrainDSAIndexerBwdDensePlan plan, uint32_t index,
                                                                void* workspace, uint64_t workspace_bytes,
                                                                FTrainStream stream);

typedef struct FTrainDSAIndexerBwdDenseThdPlanStruct* FTrainDSAIndexerBwdDenseThdPlan;

typedef struct {
    FTrainTensor index_q;
    FTrainTensor weights;
    FTrainTensor index_k;
    FTrainTensor attn_score;
    FTrainTensor attn_l1norm;
    FTrainTensor index_score;
    FTrainTensor index_lse;
    FTrainTensor cu_seqlens_q;
    FTrainTensor cu_seqlens_k;
    const FTrainTensor* q_causal_offsets;
    FTrainTensor grad_index_score;
    FTrainTensor dq;
    FTrainTensor dw;
    FTrainTensor dk;
    float sm_scale;
    float loss_coeff;
    FTrainTensor grad_loss;
    int64_t ratio;
} FTrainDSAIndexerBwdDenseThdArgs;

FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanCreate(FTrainDSAIndexerBwdDenseThdPlan* plan,
                                                              const FTrainDSAIndexerBwdDenseThdArgs* args);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanDestroy(FTrainDSAIndexerBwdDenseThdPlan plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanGetPrimsCount(FTrainDSAIndexerBwdDenseThdPlan plan,
                                                                     uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanGetPrimName(FTrainDSAIndexerBwdDenseThdPlan plan, uint32_t index,
                                                                   const char** name);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanGetPrimWs(FTrainDSAIndexerBwdDenseThdPlan plan, uint32_t index,
                                                                 uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanExecutePrim(FTrainDSAIndexerBwdDenseThdPlan plan, uint32_t index,
                                                                   void* workspace, uint64_t workspace_bytes,
                                                                   FTrainStream stream);

typedef struct FTrainDSAIndexerTopKPlanStruct* FTrainDSAIndexerTopKPlan;

typedef struct {
    FTrainTensor input_values;
    FTrainTensor seq_lens;
    FTrainTensor out_indices;
    const FTrainTensor* out_values;
    int64_t top_k;
    int64_t next_n;
    bool order_values;
} FTrainDSAIndexerTopKArgs;

FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanCreate(FTrainDSAIndexerTopKPlan* plan,
                                                       const FTrainDSAIndexerTopKArgs* args);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanDestroy(FTrainDSAIndexerTopKPlan plan);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanGetPrimsCount(FTrainDSAIndexerTopKPlan plan, uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanGetPrimName(FTrainDSAIndexerTopKPlan plan, uint32_t index,
                                                            const char** name);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanGetPrimWs(FTrainDSAIndexerTopKPlan plan, uint32_t index,
                                                          uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanExecutePrim(FTrainDSAIndexerTopKPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            FTrainStream stream);

typedef struct FTrainDSAThdCompressorCompactFwdPlanStruct* FTrainDSAThdCompressorCompactFwdPlan;

typedef struct {
    FTrainTensor hidden;
    FTrainTensor halo;
    FTrainTensor cu_seqlens;
    FTrainTensor compact;
    FTrainTensor group_ids;
    FTrainTensor positions;
    FTrainTensor local_cu;
    FTrainTensor local_cu_comp;
    FTrainTensor global_cu_comp;
    int64_t global_start;
    int64_t ratio;
    int64_t compressor_halo;
} FTrainDSAThdCompressorCompactFwdArgs;

FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanCreate(FTrainDSAThdCompressorCompactFwdPlan* plan,
                                                                   const FTrainDSAThdCompressorCompactFwdArgs* args);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanDestroy(FTrainDSAThdCompressorCompactFwdPlan plan);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanGetPrimsCount(FTrainDSAThdCompressorCompactFwdPlan plan,
                                                                          uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanGetPrimName(FTrainDSAThdCompressorCompactFwdPlan plan,
                                                                        uint32_t index, const char** name);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanGetPrimWs(FTrainDSAThdCompressorCompactFwdPlan plan,
                                                                      uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanExecutePrim(FTrainDSAThdCompressorCompactFwdPlan plan,
                                                                        uint32_t index, void* workspace,
                                                                        uint64_t workspace_bytes, FTrainStream stream);

typedef struct FTrainDSAThdCompressorCompactBwdPlanStruct* FTrainDSAThdCompressorCompactBwdPlan;

typedef struct {
    FTrainTensor grad_compact;
    FTrainTensor cu_seqlens;
    FTrainTensor grad_hidden;
    FTrainTensor grad_halo;
    int64_t global_start;
    int64_t ratio;
    int64_t compressor_halo;
} FTrainDSAThdCompressorCompactBwdArgs;

FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanCreate(FTrainDSAThdCompressorCompactBwdPlan* plan,
                                                                   const FTrainDSAThdCompressorCompactBwdArgs* args);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanDestroy(FTrainDSAThdCompressorCompactBwdPlan plan);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanGetPrimsCount(FTrainDSAThdCompressorCompactBwdPlan plan,
                                                                          uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanGetPrimName(FTrainDSAThdCompressorCompactBwdPlan plan,
                                                                        uint32_t index, const char** name);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanGetPrimWs(FTrainDSAThdCompressorCompactBwdPlan plan,
                                                                      uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanExecutePrim(FTrainDSAThdCompressorCompactBwdPlan plan,
                                                                        uint32_t index, void* workspace,
                                                                        uint64_t workspace_bytes, FTrainStream stream);

typedef struct FTrainDSAThdCompressorRankRowPlanStruct* FTrainDSAThdCompressorRankRowPlan;

typedef struct {
    FTrainTensor cu_seqlens;
    FTrainTensor cu_seqlens_comp;
    FTrainTensor rank_rows;
    int64_t local_rows;
    int64_t cp_size;
    int64_t ratio;
    int64_t compressor_halo;
    int64_t capacity;
} FTrainDSAThdCompressorRankRowArgs;

FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanCreate(FTrainDSAThdCompressorRankRowPlan* plan,
                                                                const FTrainDSAThdCompressorRankRowArgs* args);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanDestroy(FTrainDSAThdCompressorRankRowPlan plan);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanGetPrimsCount(FTrainDSAThdCompressorRankRowPlan plan,
                                                                       uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanGetPrimName(FTrainDSAThdCompressorRankRowPlan plan,
                                                                     uint32_t index, const char** name);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanGetPrimWs(FTrainDSAThdCompressorRankRowPlan plan,
                                                                   uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanExecutePrim(FTrainDSAThdCompressorRankRowPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, FTrainStream stream);

typedef struct FTrainDSAThdAttentionIndicesPlanStruct* FTrainDSAThdAttentionIndicesPlan;

typedef struct {
    FTrainTensor cu_seqlens;
    const FTrainTensor* cu_unpadded;
    const FTrainTensor* cu_compressed;
    const FTrainTensor* compressed_topk;
    const FTrainTensor* seq_to_rank_row;
    FTrainTensor indices;
    const FTrainTensor* topk_length;
    const FTrainTensor* physical_rows;
    const FTrainTensor* padding_mask;
    const FTrainTensor* window_indices;
    int64_t global_start;
    int64_t window_halo;
    int64_t window_size;
    int64_t ratio;
    int64_t compressed_width;
    int64_t sequence_major_rows;
    int64_t compressed_rows;
    int64_t compressed_base;
    bool for_indexer_loss;
    bool compressed_is_sequence_major;
    bool compressed_topk_is_physical;
    bool mask_padding_rows;
} FTrainDSAThdAttentionIndicesArgs;

FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanCreate(FTrainDSAThdAttentionIndicesPlan* plan,
                                                               const FTrainDSAThdAttentionIndicesArgs* args);
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanDestroy(FTrainDSAThdAttentionIndicesPlan plan);
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanGetPrimsCount(FTrainDSAThdAttentionIndicesPlan plan,
                                                                      uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanGetPrimName(FTrainDSAThdAttentionIndicesPlan plan,
                                                                    uint32_t index, const char** name);
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanGetPrimWs(FTrainDSAThdAttentionIndicesPlan plan, uint32_t index,
                                                                  uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanExecutePrim(FTrainDSAThdAttentionIndicesPlan plan,
                                                                    uint32_t index, void* workspace,
                                                                    uint64_t workspace_bytes, FTrainStream stream);

typedef struct FTrainDSACompactifyPlanStruct* FTrainDSACompactifyPlan;

typedef struct {
    FTrainTensor indices;
    FTrainTensor output;
    FTrainTensor topk_length;
} FTrainDSACompactifyArgs;

FTRAIN_API FTrainStatus ftrainDSACompactifyPlanCreate(FTrainDSACompactifyPlan* plan,
                                                      const FTrainDSACompactifyArgs* args);
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanDestroy(FTrainDSACompactifyPlan plan);
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanGetPrimsCount(FTrainDSACompactifyPlan plan, uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanGetPrimName(FTrainDSACompactifyPlan plan, uint32_t index,
                                                           const char** name);
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanGetPrimWs(FTrainDSACompactifyPlan plan, uint32_t index, uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanExecutePrim(FTrainDSACompactifyPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           FTrainStream stream);

typedef struct FTrainDSACSACompressorFwdPlanStruct* FTrainDSACSACompressorFwdPlan;

typedef struct {
    FTrainTensor kv;
    FTrainTensor score;
    FTrainTensor ape;
    FTrainTensor cu_seqlens;
    FTrainTensor cu_seqlens_comp;
    FTrainTensor compressed;
    int64_t ratio;
    int64_t head_dim;
    int64_t coff;
    int64_t total_comp;
} FTrainDSACSACompressorFwdArgs;

FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanCreate(FTrainDSACSACompressorFwdPlan* plan,
                                                            const FTrainDSACSACompressorFwdArgs* args);
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanDestroy(FTrainDSACSACompressorFwdPlan plan);
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanGetPrimsCount(FTrainDSACSACompressorFwdPlan plan, uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanGetPrimName(FTrainDSACSACompressorFwdPlan plan, uint32_t index,
                                                                 const char** name);
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanGetPrimWs(FTrainDSACSACompressorFwdPlan plan, uint32_t index,
                                                               uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanExecutePrim(FTrainDSACSACompressorFwdPlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 FTrainStream stream);

typedef struct FTrainDSACSACompressorBwdPlanStruct* FTrainDSACSACompressorBwdPlan;

typedef struct {
    FTrainTensor kv;
    FTrainTensor score;
    FTrainTensor ape;
    FTrainTensor cu_seqlens;
    FTrainTensor cu_seqlens_comp;
    FTrainTensor grad_compressed;
    FTrainTensor grad_kv;
    FTrainTensor grad_score;
    FTrainTensor grad_ape;
    int64_t ratio;
    int64_t head_dim;
    int64_t coff;
} FTrainDSACSACompressorBwdArgs;

FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanCreate(FTrainDSACSACompressorBwdPlan* plan,
                                                            const FTrainDSACSACompressorBwdArgs* args);
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanDestroy(FTrainDSACSACompressorBwdPlan plan);
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanGetPrimsCount(FTrainDSACSACompressorBwdPlan plan, uint32_t* count);
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanGetPrimName(FTrainDSACSACompressorBwdPlan plan, uint32_t index,
                                                                 const char** name);
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanGetPrimWs(FTrainDSACSACompressorBwdPlan plan, uint32_t index,
                                                               uint64_t* bytes);
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanExecutePrim(FTrainDSACSACompressorBwdPlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 FTrainStream stream);

}  // extern "C"

using namespace ftrain_torch;

namespace {

using IndexerFwdPlan    = Plan<FTrainDSAIndexerFwdPlan, FTrainDSAIndexerFwdArgs, ftrainDSAIndexerFwdPlanCreate,
                               ftrainDSAIndexerFwdPlanDestroy>;
using IndexerFwdThdPlan = Plan<FTrainDSAIndexerFwdThdPlan, FTrainDSAIndexerFwdThdArgs, ftrainDSAIndexerFwdThdPlanCreate,
                               ftrainDSAIndexerFwdThdPlanDestroy>;
using DenseIndexerScorePlan = Plan<FTrainDSADenseIndexerScorePlan, FTrainDSADenseIndexerScoreArgs,
                                   ftrainDSADenseIndexerScorePlanCreate, ftrainDSADenseIndexerScorePlanDestroy>;
using DenseIndexerScoreThdPlan =
    Plan<FTrainDSADenseIndexerScoreThdPlan, FTrainDSADenseIndexerScoreThdArgs, ftrainDSADenseIndexerScoreThdPlanCreate,
         ftrainDSADenseIndexerScoreThdPlanDestroy>;
using DenseAttnScorePlan    = Plan<FTrainDSADenseAttnScorePlan, FTrainDSADenseAttnScoreArgs,
                                   ftrainDSADenseAttnScorePlanCreate, ftrainDSADenseAttnScorePlanDestroy>;
using DenseAttnScoreThdPlan = Plan<FTrainDSADenseAttnScoreThdPlan, FTrainDSADenseAttnScoreThdArgs,
                                   ftrainDSADenseAttnScoreThdPlanCreate, ftrainDSADenseAttnScoreThdPlanDestroy>;
using SparseIndexerPredictPlan =
    Plan<FTrainDSASparseIndexerPredictPlan, FTrainDSASparseIndexerPredictArgs, ftrainDSASparseIndexerPredictPlanCreate,
         ftrainDSASparseIndexerPredictPlanDestroy>;
using SparseAttnTargetPlan = Plan<FTrainDSASparseAttnTargetPlan, FTrainDSASparseAttnTargetArgs,
                                  ftrainDSASparseAttnTargetPlanCreate, ftrainDSASparseAttnTargetPlanDestroy>;
using SparseAttnFwdPlan = Plan<FTrainDSASparseAttnFwdPlan, FTrainDSASparseAttnFwdArgs, ftrainDSASparseAttnFwdPlanCreate,
                               ftrainDSASparseAttnFwdPlanDestroy>;
using SparseAttnFwdIndexerPlan =
    Plan<FTrainDSASparseAttnFwdIndexerPlan, FTrainDSASparseAttnFwdIndexerArgs, ftrainDSASparseAttnFwdIndexerPlanCreate,
         ftrainDSASparseAttnFwdIndexerPlanDestroy>;
using SparseAttnBwdPlan = Plan<FTrainDSASparseAttnBwdPlan, FTrainDSASparseAttnBwdArgs, ftrainDSASparseAttnBwdPlanCreate,
                               ftrainDSASparseAttnBwdPlanDestroy>;
using IndexerBwdSparsePlan   = Plan<FTrainDSAIndexerBwdSparsePlan, FTrainDSAIndexerBwdSparseArgs,
                                    ftrainDSAIndexerBwdSparsePlanCreate, ftrainDSAIndexerBwdSparsePlanDestroy>;
using IndexerBwdDensePlan    = Plan<FTrainDSAIndexerBwdDensePlan, FTrainDSAIndexerBwdDenseArgs,
                                    ftrainDSAIndexerBwdDensePlanCreate, ftrainDSAIndexerBwdDensePlanDestroy>;
using IndexerBwdDenseThdPlan = Plan<FTrainDSAIndexerBwdDenseThdPlan, FTrainDSAIndexerBwdDenseThdArgs,
                                    ftrainDSAIndexerBwdDenseThdPlanCreate, ftrainDSAIndexerBwdDenseThdPlanDestroy>;
using IndexerTopKPlan        = Plan<FTrainDSAIndexerTopKPlan, FTrainDSAIndexerTopKArgs, ftrainDSAIndexerTopKPlanCreate,
                                    ftrainDSAIndexerTopKPlanDestroy>;
using ThdCompressorCompactFwdPlan =
    Plan<FTrainDSAThdCompressorCompactFwdPlan, FTrainDSAThdCompressorCompactFwdArgs,
         ftrainDSAThdCompressorCompactFwdPlanCreate, ftrainDSAThdCompressorCompactFwdPlanDestroy>;
using ThdCompressorCompactBwdPlan =
    Plan<FTrainDSAThdCompressorCompactBwdPlan, FTrainDSAThdCompressorCompactBwdArgs,
         ftrainDSAThdCompressorCompactBwdPlanCreate, ftrainDSAThdCompressorCompactBwdPlanDestroy>;
using ThdCompressorRankRowPlan =
    Plan<FTrainDSAThdCompressorRankRowPlan, FTrainDSAThdCompressorRankRowArgs, ftrainDSAThdCompressorRankRowPlanCreate,
         ftrainDSAThdCompressorRankRowPlanDestroy>;
using ThdAttentionIndicesPlan = Plan<FTrainDSAThdAttentionIndicesPlan, FTrainDSAThdAttentionIndicesArgs,
                                     ftrainDSAThdAttentionIndicesPlanCreate, ftrainDSAThdAttentionIndicesPlanDestroy>;
using CompactifyPlan          = Plan<FTrainDSACompactifyPlan, FTrainDSACompactifyArgs, ftrainDSACompactifyPlanCreate,
                                     ftrainDSACompactifyPlanDestroy>;
using CSACompressorFwdPlan    = Plan<FTrainDSACSACompressorFwdPlan, FTrainDSACSACompressorFwdArgs,
                                     ftrainDSACSACompressorFwdPlanCreate, ftrainDSACSACompressorFwdPlanDestroy>;
using CSACompressorBwdPlan    = Plan<FTrainDSACSACompressorBwdPlan, FTrainDSACSACompressorBwdArgs,
                                     ftrainDSACSACompressorBwdPlanCreate, ftrainDSACSACompressorBwdPlanDestroy>;

FTrainTensor asFTrainTensor(const at::Tensor& tensor) {
    FTRAIN_TORCH_REQUIRE(!tensor.is_nested(), "DSA bindings met a nested tensor");
    FTRAIN_TORCH_REQUIRE(tensor.layout() == at::kStrided, "DSA bindings met a tensor whose layout is not strided");
    FTRAIN_TORCH_REQUIRE(tensor.is_contiguous(), "DSA bindings met a non-contiguous tensor");
    FTRAIN_TORCH_REQUIRE(tensor.dim() <= FTRAIN_TENSOR_MAX_DIMS,
                         "DSA bindings met a tensor of rank %ld above %d, of shape %s",
                         tensor.dim(),
                         FTRAIN_TENSOR_MAX_DIMS,
                         tensor.sizes());
    FTrainTensor result{};
    result.memory    = tensor.data_ptr();
    result.num_dims  = static_cast<uint8_t>(tensor.dim());
    result.data_type = asFTrainDataType(tensor.scalar_type());
    for (int64_t index = 0; index < tensor.dim(); ++index) {
        FTRAIN_TORCH_REQUIRE(tensor.size(index) <= std::numeric_limits<uint32_t>::max(),
                             "DSA bindings met a tensor with an extent above %u, of shape %s",
                             std::numeric_limits<uint32_t>::max(),
                             tensor.sizes());
        result.dims[index] = static_cast<uint32_t>(tensor.size(index));
    }
    return result;
}
at::Tensor indexerFwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w, int64_t ratio, double sm_scale) {
    FTRAIN_TORCH_REQUIRE(q.is_cuda(), "indexer_fwd: q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(k.is_cuda(), "indexer_fwd: k must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(w.is_cuda(), "indexer_fwd: w must be a tensor on a cuda device");

    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor scores = emptyOnCurrentDevice({q.size(0), q.size(1), k.size(1)}, at::kFloat);

    const FTrainDSAIndexerFwdArgs args{asFTrainTensor(q),
                                       asFTrainTensor(k),
                                       asFTrainTensor(w),
                                       asFTrainTensor(scores),
                                       ratio,
                                       static_cast<float>(sm_scale)};

    IndexerFwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerFwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "indexer_fwd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerFwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerFwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return scores;
}

at::Tensor indexerFwdThd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w, const at::Tensor& cu_seqlens_q,
                         const at::Tensor& cu_seqlens_kv, int64_t ratio, double sm_scale, int64_t max_seqlen_kv,
                         const std::optional<at::Tensor>& q_causal_offsets) {
    FTRAIN_TORCH_REQUIRE(q.is_cuda(), "indexer_fwd_thd: q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(k.is_cuda(), "indexer_fwd_thd: k must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(w.is_cuda(), "indexer_fwd_thd: w must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens_q.is_cuda(), "indexer_fwd_thd: cu_seqlens_q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens_kv.is_cuda(), "indexer_fwd_thd: cu_seqlens_kv must be a tensor on a cuda device");
    if (q_causal_offsets) {
        FTRAIN_TORCH_REQUIRE(q_causal_offsets->is_cuda(),
                             "indexer_fwd_thd: q_causal_offsets must be a tensor on a cuda device");
    }
    FTRAIN_TORCH_REQUIRE(max_seqlen_kv > 0, "indexer_fwd_thd: max_seqlen_kv must be positive; got %ld", max_seqlen_kv);

    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor scores = emptyOnCurrentDevice({q.size(0), max_seqlen_kv}, at::kFloat);

    const std::optional<FTrainTensor> offsets =
        q_causal_offsets ? std::optional(asFTrainTensor(*q_causal_offsets)) : std::nullopt;
    const FTrainDSAIndexerFwdThdArgs args{asFTrainTensor(q),
                                          asFTrainTensor(k),
                                          asFTrainTensor(w),
                                          asFTrainTensor(cu_seqlens_q),
                                          asFTrainTensor(cu_seqlens_kv),
                                          offsets ? &*offsets : nullptr,
                                          asFTrainTensor(scores),
                                          ratio,
                                          static_cast<float>(sm_scale),
                                          max_seqlen_kv};

    IndexerFwdThdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerFwdThdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "indexer_fwd_thd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerFwdThdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerFwdThdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return scores;
}

std::vector<at::Tensor> denseIndexerScore(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w, int64_t ratio,
                                          double sm_scale) {
    FTRAIN_TORCH_REQUIRE(q.is_cuda(), "dense_indexer_score: q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(k.is_cuda(), "dense_indexer_score: k must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(w.is_cuda(), "dense_indexer_score: w must be a tensor on a cuda device");

    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor out   = emptyOnCurrentDevice({q.size(0), q.size(1), k.size(1)}, at::kFloat);
    at::Tensor denom = emptyOnCurrentDevice({q.size(0), q.size(1)}, at::kFloat);

    const FTrainDSADenseIndexerScoreArgs args{asFTrainTensor(q),
                                              asFTrainTensor(k),
                                              asFTrainTensor(w),
                                              asFTrainTensor(out),
                                              asFTrainTensor(denom),
                                              ratio,
                                              static_cast<float>(sm_scale)};

    DenseIndexerScorePlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSADenseIndexerScorePlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "dense_indexer_score: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSADenseIndexerScorePlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSADenseIndexerScorePlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return {out, denom};
}

std::vector<at::Tensor> denseIndexerScoreThd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w,
                                             const at::Tensor& cu_seqlens_q, const at::Tensor& cu_seqlens_kv,
                                             int64_t ratio, double sm_scale, int64_t max_seqlen_kv,
                                             const std::optional<at::Tensor>& q_causal_offsets) {
    FTRAIN_TORCH_REQUIRE(q.is_cuda(), "dense_indexer_score_thd: q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(k.is_cuda(), "dense_indexer_score_thd: k must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(w.is_cuda(), "dense_indexer_score_thd: w must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens_q.is_cuda(),
                         "dense_indexer_score_thd: cu_seqlens_q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens_kv.is_cuda(),
                         "dense_indexer_score_thd: cu_seqlens_kv must be a tensor on a cuda device");
    if (q_causal_offsets) {
        FTRAIN_TORCH_REQUIRE(q_causal_offsets->is_cuda(),
                             "dense_indexer_score_thd: q_causal_offsets must be a tensor on a cuda device");
    }
    FTRAIN_TORCH_REQUIRE(
        max_seqlen_kv > 0, "dense_indexer_score_thd: max_seqlen_kv must be positive; got %ld", max_seqlen_kv);

    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor out   = emptyOnCurrentDevice({q.size(0), max_seqlen_kv}, at::kFloat);
    at::Tensor denom = emptyOnCurrentDevice({q.size(0)}, at::kFloat);

    const std::optional<FTrainTensor> offsets =
        q_causal_offsets ? std::optional(asFTrainTensor(*q_causal_offsets)) : std::nullopt;
    const FTrainDSADenseIndexerScoreThdArgs args{asFTrainTensor(q),
                                                 asFTrainTensor(k),
                                                 asFTrainTensor(w),
                                                 asFTrainTensor(cu_seqlens_q),
                                                 asFTrainTensor(cu_seqlens_kv),
                                                 offsets ? &*offsets : nullptr,
                                                 asFTrainTensor(out),
                                                 asFTrainTensor(denom),
                                                 ratio,
                                                 static_cast<float>(sm_scale),
                                                 max_seqlen_kv};

    DenseIndexerScoreThdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSADenseIndexerScoreThdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "dense_indexer_score_thd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSADenseIndexerScoreThdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSADenseIndexerScoreThdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return {out, denom};
}

std::vector<at::Tensor> denseAttnScore(const at::Tensor& q, const at::Tensor& k, const at::Tensor& lse, int64_t ratio,
                                       double softmax_scale) {
    FTRAIN_TORCH_REQUIRE(q.is_cuda(), "dense_attn_score: q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(k.is_cuda(), "dense_attn_score: k must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(lse.is_cuda(), "dense_attn_score: lse must be a tensor on a cuda device");

    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor out   = emptyOnCurrentDevice({q.size(0), q.size(1), k.size(1)}, at::kFloat);
    at::Tensor denom = emptyOnCurrentDevice({q.size(0), q.size(1)}, at::kFloat);

    const FTrainDSADenseAttnScoreArgs args{asFTrainTensor(q),
                                           asFTrainTensor(k),
                                           asFTrainTensor(lse),
                                           asFTrainTensor(out),
                                           asFTrainTensor(denom),
                                           ratio,
                                           static_cast<float>(softmax_scale)};

    DenseAttnScorePlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSADenseAttnScorePlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "dense_attn_score: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSADenseAttnScorePlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSADenseAttnScorePlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return {out, denom};
}

std::vector<at::Tensor> denseAttnScoreThd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& lse,
                                          const at::Tensor& cu_seqlens_q, const at::Tensor& cu_seqlens_kv,
                                          int64_t ratio, double softmax_scale, int64_t max_seqlen_kv,
                                          const std::optional<at::Tensor>& q_causal_offsets) {
    FTRAIN_TORCH_REQUIRE(q.is_cuda(), "dense_attn_score_thd: q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(k.is_cuda(), "dense_attn_score_thd: k must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(lse.is_cuda(), "dense_attn_score_thd: lse must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens_q.is_cuda(),
                         "dense_attn_score_thd: cu_seqlens_q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens_kv.is_cuda(),
                         "dense_attn_score_thd: cu_seqlens_kv must be a tensor on a cuda device");
    if (q_causal_offsets) {
        FTRAIN_TORCH_REQUIRE(q_causal_offsets->is_cuda(),
                             "dense_attn_score_thd: q_causal_offsets must be a tensor on a cuda device");
    }
    FTRAIN_TORCH_REQUIRE(
        max_seqlen_kv > 0, "dense_attn_score_thd: max_seqlen_kv must be positive; got %ld", max_seqlen_kv);

    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor out   = emptyOnCurrentDevice({q.size(0), max_seqlen_kv}, at::kFloat);
    at::Tensor denom = emptyOnCurrentDevice({q.size(0)}, at::kFloat);

    const std::optional<FTrainTensor> offsets =
        q_causal_offsets ? std::optional(asFTrainTensor(*q_causal_offsets)) : std::nullopt;
    const FTrainDSADenseAttnScoreThdArgs args{asFTrainTensor(q),
                                              asFTrainTensor(k),
                                              asFTrainTensor(lse),
                                              asFTrainTensor(cu_seqlens_q),
                                              asFTrainTensor(cu_seqlens_kv),
                                              offsets ? &*offsets : nullptr,
                                              asFTrainTensor(out),
                                              asFTrainTensor(denom),
                                              ratio,
                                              static_cast<float>(softmax_scale),
                                              max_seqlen_kv};

    DenseAttnScoreThdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSADenseAttnScoreThdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "dense_attn_score_thd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSADenseAttnScoreThdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSADenseAttnScoreThdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return {out, denom};
}

// The index_score the dense backward overwrites with its gradient is passed to the SDK twice: as the
// score it reads and as the gradient it writes.
std::vector<at::Tensor> indexerBwdDense(const at::Tensor& index_q, const at::Tensor& weights, const at::Tensor& index_k,
                                        const at::Tensor& attn_score, const at::Tensor& attn_l1norm,
                                        const at::Tensor& index_score, const at::Tensor& index_lse, double sm_scale,
                                        double loss_coeff, const at::Tensor& grad_loss, int64_t ratio) {
    FTRAIN_TORCH_REQUIRE(index_q.is_cuda(), "indexer_bwd_dense: index_q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(weights.is_cuda(), "indexer_bwd_dense: weights must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(index_k.is_cuda(), "indexer_bwd_dense: index_k must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(attn_score.is_cuda(), "indexer_bwd_dense: attn_score must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(attn_l1norm.is_cuda(), "indexer_bwd_dense: attn_l1norm must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(index_score.is_cuda(), "indexer_bwd_dense: index_score must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(index_lse.is_cuda(), "indexer_bwd_dense: index_lse must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(grad_loss.is_cuda(), "indexer_bwd_dense: grad_loss must be a tensor on a cuda device");

    const at::Device device  = index_q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor dq = at::empty_like(index_q);
    at::Tensor dw = at::empty_like(weights);
    at::Tensor dk = at::empty_like(index_k);

    const FTrainDSAIndexerBwdDenseArgs args{asFTrainTensor(index_q),
                                            asFTrainTensor(weights),
                                            asFTrainTensor(index_k),
                                            asFTrainTensor(attn_score),
                                            asFTrainTensor(attn_l1norm),
                                            asFTrainTensor(index_score),
                                            asFTrainTensor(index_lse),
                                            asFTrainTensor(index_score),
                                            asFTrainTensor(dq),
                                            asFTrainTensor(dw),
                                            asFTrainTensor(dk),
                                            static_cast<float>(sm_scale),
                                            static_cast<float>(loss_coeff),
                                            asFTrainTensor(grad_loss),
                                            ratio};

    IndexerBwdDensePlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerBwdDensePlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "indexer_bwd_dense: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerBwdDensePlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerBwdDensePlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return {index_score, dq, dw, dk};
}

std::vector<at::Tensor> indexerBwdDenseThd(const at::Tensor& index_q, const at::Tensor& weights,
                                           const at::Tensor& index_k, const at::Tensor& attn_score,
                                           const at::Tensor& attn_l1norm, const at::Tensor& index_score,
                                           const at::Tensor& index_lse, const at::Tensor& cu_seqlens_q,
                                           const at::Tensor& cu_seqlens_k, double sm_scale, double loss_coeff,
                                           const at::Tensor& grad_loss, int64_t ratio,
                                           const std::optional<at::Tensor>& q_causal_offsets) {
    FTRAIN_TORCH_REQUIRE(index_q.is_cuda(), "indexer_bwd_dense_thd: index_q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(weights.is_cuda(), "indexer_bwd_dense_thd: weights must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(index_k.is_cuda(), "indexer_bwd_dense_thd: index_k must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(attn_score.is_cuda(), "indexer_bwd_dense_thd: attn_score must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(attn_l1norm.is_cuda(), "indexer_bwd_dense_thd: attn_l1norm must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(index_score.is_cuda(), "indexer_bwd_dense_thd: index_score must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(index_lse.is_cuda(), "indexer_bwd_dense_thd: index_lse must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens_q.is_cuda(),
                         "indexer_bwd_dense_thd: cu_seqlens_q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens_k.is_cuda(),
                         "indexer_bwd_dense_thd: cu_seqlens_k must be a tensor on a cuda device");
    if (q_causal_offsets) {
        FTRAIN_TORCH_REQUIRE(q_causal_offsets->is_cuda(),
                             "indexer_bwd_dense_thd: q_causal_offsets must be a tensor on a cuda device");
    }
    FTRAIN_TORCH_REQUIRE(grad_loss.is_cuda(), "indexer_bwd_dense_thd: grad_loss must be a tensor on a cuda device");

    const at::Device device  = index_q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor dq = at::empty_like(index_q);
    at::Tensor dw = at::empty_like(weights);
    at::Tensor dk = at::empty_like(index_k);

    const std::optional<FTrainTensor> offsets =
        q_causal_offsets ? std::optional(asFTrainTensor(*q_causal_offsets)) : std::nullopt;
    const FTrainDSAIndexerBwdDenseThdArgs args{asFTrainTensor(index_q),
                                               asFTrainTensor(weights),
                                               asFTrainTensor(index_k),
                                               asFTrainTensor(attn_score),
                                               asFTrainTensor(attn_l1norm),
                                               asFTrainTensor(index_score),
                                               asFTrainTensor(index_lse),
                                               asFTrainTensor(cu_seqlens_q),
                                               asFTrainTensor(cu_seqlens_k),
                                               offsets ? &*offsets : nullptr,
                                               asFTrainTensor(index_score),
                                               asFTrainTensor(dq),
                                               asFTrainTensor(dw),
                                               asFTrainTensor(dk),
                                               static_cast<float>(sm_scale),
                                               static_cast<float>(loss_coeff),
                                               asFTrainTensor(grad_loss),
                                               ratio};

    IndexerBwdDenseThdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerBwdDenseThdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "indexer_bwd_dense_thd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerBwdDenseThdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerBwdDenseThdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return {index_score, dq, dw, dk};
}

// The attn_score the sparse backward overwrites with its gradient is passed to the SDK twice, as
// index_score above.
std::vector<at::Tensor> indexerBwdSparse(const at::Tensor& index_q, const at::Tensor& weights,
                                         const at::Tensor& index_k, const at::Tensor& attn_score,
                                         const at::Tensor& index_score, const at::Tensor& topk_idxs, double sm_scale,
                                         double loss_coeff, const at::Tensor& grad_loss, bool topk_indices_global) {
    FTRAIN_TORCH_REQUIRE(index_q.is_cuda(), "indexer_bwd_sparse: index_q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(weights.is_cuda(), "indexer_bwd_sparse: weights must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(index_k.is_cuda(), "indexer_bwd_sparse: index_k must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(attn_score.is_cuda(), "indexer_bwd_sparse: attn_score must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(index_score.is_cuda(), "indexer_bwd_sparse: index_score must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(topk_idxs.is_cuda(), "indexer_bwd_sparse: topk_idxs must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(grad_loss.is_cuda(), "indexer_bwd_sparse: grad_loss must be a tensor on a cuda device");

    const at::Device device  = index_q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor dq = at::empty_like(index_q);
    at::Tensor dw = at::empty_like(weights);
    at::Tensor dk = at::empty_like(index_k);

    const FTrainDSAIndexerBwdSparseArgs args{asFTrainTensor(index_q),
                                             asFTrainTensor(weights),
                                             asFTrainTensor(index_k),
                                             asFTrainTensor(attn_score),
                                             asFTrainTensor(index_score),
                                             asFTrainTensor(topk_idxs),
                                             asFTrainTensor(attn_score),
                                             asFTrainTensor(dq),
                                             asFTrainTensor(dw),
                                             asFTrainTensor(dk),
                                             static_cast<float>(sm_scale),
                                             static_cast<float>(loss_coeff),
                                             asFTrainTensor(grad_loss),
                                             topk_indices_global};

    IndexerBwdSparsePlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerBwdSparsePlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "indexer_bwd_sparse: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerBwdSparsePlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerBwdSparsePlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return {attn_score, dq, dw, dk};
}

std::vector<at::Tensor> indexerTopK(const at::Tensor& input_values, const at::Tensor& seq_lens, int64_t top_k,
                                    int64_t next_n, bool order_values) {
    FTRAIN_TORCH_REQUIRE(input_values.is_cuda(), "indexer_topk: input_values must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(seq_lens.is_cuda(), "indexer_topk: seq_lens must be a tensor on a cuda device");

    const at::Device device  = input_values.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor indices = emptyOnCurrentDevice({input_values.size(0), top_k}, at::kInt);
    at::Tensor values  = order_values ? emptyOnCurrentDevice({input_values.size(0), top_k}, at::kFloat) : at::Tensor();
    const std::optional<FTrainTensor> out_values =
        values.defined() ? std::optional(asFTrainTensor(values)) : std::nullopt;

    const FTrainDSAIndexerTopKArgs args{asFTrainTensor(input_values),
                                        asFTrainTensor(seq_lens),
                                        asFTrainTensor(indices),
                                        out_values ? &*out_values : nullptr,
                                        top_k,
                                        next_n,
                                        order_values};

    IndexerTopKPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerTopKPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "indexer_topk: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerTopKPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSAIndexerTopKPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return {indices, values};
}

std::vector<at::Tensor> compactify(const at::Tensor& indices) {
    FTRAIN_TORCH_REQUIRE(indices.is_cuda(), "compactify: indices must be a tensor on a cuda device");

    const at::Device device  = indices.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor output      = at::empty_like(indices);
    at::Tensor topk_length = emptyOnCurrentDevice({indices.size(0)}, at::kInt);

    const FTrainDSACompactifyArgs args{asFTrainTensor(indices), asFTrainTensor(output), asFTrainTensor(topk_length)};

    CompactifyPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSACompactifyPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "compactify: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSACompactifyPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSACompactifyPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return {output, topk_length};
}

at::Tensor sparseIndexerPredict(const at::Tensor& q, const at::Tensor& k, const at::Tensor& w,
                                const at::Tensor& topk_idxs, double softmax_scale, bool topk_indices_global) {
    FTRAIN_TORCH_REQUIRE(q.is_cuda(), "sparse_indexer_predict: q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(k.is_cuda(), "sparse_indexer_predict: k must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(w.is_cuda(), "sparse_indexer_predict: w must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(topk_idxs.is_cuda(), "sparse_indexer_predict: topk_idxs must be a tensor on a cuda device");

    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor predict = emptyOnCurrentDevice({q.size(0), q.size(1), topk_idxs.size(2)}, at::kFloat);

    const FTrainDSASparseIndexerPredictArgs args{asFTrainTensor(q),
                                                 asFTrainTensor(k),
                                                 asFTrainTensor(w),
                                                 asFTrainTensor(topk_idxs),
                                                 asFTrainTensor(predict),
                                                 static_cast<float>(softmax_scale),
                                                 topk_indices_global};

    SparseIndexerPredictPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSASparseIndexerPredictPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "sparse_indexer_predict: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSASparseIndexerPredictPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSASparseIndexerPredictPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return predict;
}

at::Tensor sparseAttnTarget(const at::Tensor& q, const at::Tensor& k, const at::Tensor& lse,
                            const at::Tensor& topk_idxs, double softmax_scale, bool topk_indices_global,
                            const std::optional<at::Tensor>& topk_length) {
    FTRAIN_TORCH_REQUIRE(q.is_cuda(), "sparse_attn_target: q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(k.is_cuda(), "sparse_attn_target: k must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(lse.is_cuda(), "sparse_attn_target: lse must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(topk_idxs.is_cuda(), "sparse_attn_target: topk_idxs must be a tensor on a cuda device");
    if (topk_length) {
        FTRAIN_TORCH_REQUIRE(topk_length->is_cuda(),
                             "sparse_attn_target: topk_length must be a tensor on a cuda device");
    }

    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor target = emptyOnCurrentDevice({q.size(0), q.size(1), topk_idxs.size(2)}, at::kFloat);

    const std::optional<FTrainTensor> lengths =
        topk_length ? std::optional(asFTrainTensor(*topk_length)) : std::nullopt;
    const FTrainDSASparseAttnTargetArgs args{asFTrainTensor(q),
                                             asFTrainTensor(k),
                                             asFTrainTensor(lse),
                                             asFTrainTensor(topk_idxs),
                                             asFTrainTensor(target),
                                             static_cast<float>(softmax_scale),
                                             topk_indices_global,
                                             lengths ? &*lengths : nullptr};

    SparseAttnTargetPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSASparseAttnTargetPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "sparse_attn_target: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSASparseAttnTargetPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSASparseAttnTargetPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return target;
}

std::vector<at::Tensor> sparseAttnFwd(const at::Tensor& q, const at::Tensor& kv, const at::Tensor& attn_sink,
                                      const at::Tensor& topk_idxs, double softmax_scale,
                                      const std::optional<at::Tensor>& topk_length, int64_t d_v) {
    FTRAIN_TORCH_REQUIRE(q.is_cuda(), "sparse_attn_fwd: q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(kv.is_cuda(), "sparse_attn_fwd: kv must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(attn_sink.is_cuda(), "sparse_attn_fwd: attn_sink must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(topk_idxs.is_cuda(), "sparse_attn_fwd: topk_idxs must be a tensor on a cuda device");
    if (topk_length) {
        FTRAIN_TORCH_REQUIRE(topk_length->is_cuda(), "sparse_attn_fwd: topk_length must be a tensor on a cuda device");
    }
    FTRAIN_TORCH_REQUIRE(d_v > 0, "sparse_attn_fwd: d_v must be positive; got %ld", d_v);

    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor out = emptyOnCurrentDevice({q.size(0), q.size(1), d_v}, q.scalar_type());
    at::Tensor lse = emptyOnCurrentDevice({q.size(0), q.size(1)}, at::kFloat);

    const std::optional<FTrainTensor> lengths =
        topk_length ? std::optional(asFTrainTensor(*topk_length)) : std::nullopt;
    const FTrainDSASparseAttnFwdArgs args{asFTrainTensor(q),
                                          asFTrainTensor(kv),
                                          asFTrainTensor(attn_sink),
                                          asFTrainTensor(topk_idxs),
                                          lengths ? &*lengths : nullptr,
                                          asFTrainTensor(out),
                                          asFTrainTensor(lse),
                                          static_cast<float>(softmax_scale)};

    SparseAttnFwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSASparseAttnFwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "sparse_attn_fwd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSASparseAttnFwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSASparseAttnFwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return {out, lse};
}

std::vector<at::Tensor> sparseAttnFwdIndexer(const at::Tensor& q, const at::Tensor& kv, const at::Tensor& attn_sink,
                                             const at::Tensor& topk_idxs, double softmax_scale,
                                             const std::optional<at::Tensor>& topk_length, int64_t d_v,
                                             int64_t indexer_topk) {
    FTRAIN_TORCH_REQUIRE(q.is_cuda(), "sparse_attn_fwd_indexer: q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(kv.is_cuda(), "sparse_attn_fwd_indexer: kv must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(attn_sink.is_cuda(), "sparse_attn_fwd_indexer: attn_sink must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(topk_idxs.is_cuda(), "sparse_attn_fwd_indexer: topk_idxs must be a tensor on a cuda device");
    if (topk_length) {
        FTRAIN_TORCH_REQUIRE(topk_length->is_cuda(),
                             "sparse_attn_fwd_indexer: topk_length must be a tensor on a cuda device");
    }
    FTRAIN_TORCH_REQUIRE(d_v > 0, "sparse_attn_fwd_indexer: d_v must be positive; got %ld", d_v);

    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor out         = emptyOnCurrentDevice({q.size(0), q.size(1), d_v}, q.scalar_type());
    at::Tensor max_logits  = emptyOnCurrentDevice({q.size(0), q.size(1)}, at::kFloat);
    at::Tensor lse         = emptyOnCurrentDevice({q.size(0), q.size(1)}, at::kFloat);
    at::Tensor lse_indexer = emptyOnCurrentDevice({q.size(0), q.size(1)}, at::kFloat);

    const std::optional<FTrainTensor> lengths =
        topk_length ? std::optional(asFTrainTensor(*topk_length)) : std::nullopt;
    const FTrainDSASparseAttnFwdIndexerArgs args{asFTrainTensor(q),
                                                 asFTrainTensor(kv),
                                                 asFTrainTensor(attn_sink),
                                                 asFTrainTensor(topk_idxs),
                                                 lengths ? &*lengths : nullptr,
                                                 asFTrainTensor(out),
                                                 asFTrainTensor(max_logits),
                                                 asFTrainTensor(lse),
                                                 asFTrainTensor(lse_indexer),
                                                 static_cast<float>(softmax_scale),
                                                 indexer_topk};

    SparseAttnFwdIndexerPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSASparseAttnFwdIndexerPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "sparse_attn_fwd_indexer: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSASparseAttnFwdIndexerPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSASparseAttnFwdIndexerPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return {out, max_logits, lse, lse_indexer};
}

std::vector<at::Tensor> sparseAttnBwd(const at::Tensor& q, const at::Tensor& kv, const at::Tensor& out,
                                      const at::Tensor& dout, const at::Tensor& lse, const at::Tensor& attn_sink,
                                      const at::Tensor& topk_idxs, double softmax_scale,
                                      const std::optional<at::Tensor>& topk_length) {
    FTRAIN_TORCH_REQUIRE(q.is_cuda(), "sparse_attn_bwd: q must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(kv.is_cuda(), "sparse_attn_bwd: kv must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(out.is_cuda(), "sparse_attn_bwd: out must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(dout.is_cuda(), "sparse_attn_bwd: dout must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(lse.is_cuda(), "sparse_attn_bwd: lse must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(attn_sink.is_cuda(), "sparse_attn_bwd: attn_sink must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(topk_idxs.is_cuda(), "sparse_attn_bwd: topk_idxs must be a tensor on a cuda device");
    if (topk_length) {
        FTRAIN_TORCH_REQUIRE(topk_length->is_cuda(), "sparse_attn_bwd: topk_length must be a tensor on a cuda device");
    }

    const at::Device device  = q.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor dq    = at::empty_like(q);
    at::Tensor dkv   = at::empty_like(kv);
    at::Tensor dsink = at::empty_like(attn_sink);

    const std::optional<FTrainTensor> lengths =
        topk_length ? std::optional(asFTrainTensor(*topk_length)) : std::nullopt;
    const FTrainDSASparseAttnBwdArgs args{asFTrainTensor(q),
                                          asFTrainTensor(kv),
                                          asFTrainTensor(out),
                                          asFTrainTensor(dout),
                                          asFTrainTensor(lse),
                                          asFTrainTensor(attn_sink),
                                          asFTrainTensor(topk_idxs),
                                          lengths ? &*lengths : nullptr,
                                          asFTrainTensor(dq),
                                          asFTrainTensor(dkv),
                                          asFTrainTensor(dsink),
                                          static_cast<float>(softmax_scale)};

    SparseAttnBwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSASparseAttnBwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "sparse_attn_bwd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSASparseAttnBwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSASparseAttnBwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return {dq, dkv, dsink};
}

at::Tensor csaCompressorFwd(const at::Tensor& kv, const at::Tensor& score, const at::Tensor& ape,
                            const at::Tensor& cu_seqlens, const at::Tensor& cu_seqlens_comp, int64_t ratio,
                            int64_t head_dim, int64_t coff, int64_t total_comp) {
    FTRAIN_TORCH_REQUIRE(kv.is_cuda(), "csa_compressor_fwd: kv must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(score.is_cuda(), "csa_compressor_fwd: score must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(ape.is_cuda(), "csa_compressor_fwd: ape must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens.is_cuda(), "csa_compressor_fwd: cu_seqlens must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens_comp.is_cuda(),
                         "csa_compressor_fwd: cu_seqlens_comp must be a tensor on a cuda device");

    const at::Device device  = kv.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor compressed = emptyOnCurrentDevice({total_comp, head_dim}, kv.scalar_type());

    const FTrainDSACSACompressorFwdArgs args{asFTrainTensor(kv),
                                             asFTrainTensor(score),
                                             asFTrainTensor(ape),
                                             asFTrainTensor(cu_seqlens),
                                             asFTrainTensor(cu_seqlens_comp),
                                             asFTrainTensor(compressed),
                                             ratio,
                                             head_dim,
                                             coff,
                                             total_comp};

    CSACompressorFwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSACSACompressorFwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "csa_compressor_fwd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSACSACompressorFwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSACSACompressorFwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return compressed;
}

std::vector<at::Tensor> csaCompressorBwd(const at::Tensor& kv, const at::Tensor& score, const at::Tensor& ape,
                                         const at::Tensor& cu_seqlens, const at::Tensor& cu_seqlens_comp,
                                         const at::Tensor& grad_compressed, int64_t ratio, int64_t head_dim,
                                         int64_t coff) {
    FTRAIN_TORCH_REQUIRE(kv.is_cuda(), "csa_compressor_bwd: kv must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(score.is_cuda(), "csa_compressor_bwd: score must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(ape.is_cuda(), "csa_compressor_bwd: ape must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens.is_cuda(), "csa_compressor_bwd: cu_seqlens must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens_comp.is_cuda(),
                         "csa_compressor_bwd: cu_seqlens_comp must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(grad_compressed.is_cuda(),
                         "csa_compressor_bwd: grad_compressed must be a tensor on a cuda device");

    const at::Device device  = kv.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    at::Tensor grad_kv    = at::empty_like(kv);
    at::Tensor grad_score = at::empty_like(score);
    at::Tensor grad_ape   = at::empty_like(ape);

    const FTrainDSACSACompressorBwdArgs args{asFTrainTensor(kv),
                                             asFTrainTensor(score),
                                             asFTrainTensor(ape),
                                             asFTrainTensor(cu_seqlens),
                                             asFTrainTensor(cu_seqlens_comp),
                                             asFTrainTensor(grad_compressed),
                                             asFTrainTensor(grad_kv),
                                             asFTrainTensor(grad_score),
                                             asFTrainTensor(grad_ape),
                                             ratio,
                                             head_dim,
                                             coff};

    CSACompressorBwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSACSACompressorBwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "csa_compressor_bwd: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSACSACompressorBwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSACSACompressorBwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
    return {grad_kv, grad_score, grad_ape};
}

void compressorInputCompactForward(const at::Tensor& hidden_local, const at::Tensor& boundary_hidden,
                                   const at::Tensor& cu_seqlens, const at::Tensor& hidden_compact,
                                   const at::Tensor& comp_ids, const at::Tensor& position_ids,
                                   const at::Tensor& local_cu_seqlens, const at::Tensor& local_cu_seqlens_comp,
                                   const at::Tensor& cu_seqlens_comp, int64_t global_start, int ratio, int d_comp) {
    FTRAIN_TORCH_REQUIRE(hidden_local.is_cuda(),
                         "compressor_input_compact_forward: hidden_local must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(boundary_hidden.is_cuda(),
                         "compressor_input_compact_forward: boundary_hidden must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens.is_cuda(),
                         "compressor_input_compact_forward: cu_seqlens must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(hidden_compact.is_cuda(),
                         "compressor_input_compact_forward: hidden_compact must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(comp_ids.is_cuda(),
                         "compressor_input_compact_forward: comp_ids must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(position_ids.is_cuda(),
                         "compressor_input_compact_forward: position_ids must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(local_cu_seqlens.is_cuda(),
                         "compressor_input_compact_forward: local_cu_seqlens must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(local_cu_seqlens_comp.is_cuda(),
                         "compressor_input_compact_forward: local_cu_seqlens_comp must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens_comp.is_cuda(),
                         "compressor_input_compact_forward: cu_seqlens_comp must be a tensor on a cuda device");

    const at::Device device  = hidden_local.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    const FTrainDSAThdCompressorCompactFwdArgs args{asFTrainTensor(hidden_local),
                                                    asFTrainTensor(boundary_hidden),
                                                    asFTrainTensor(cu_seqlens),
                                                    asFTrainTensor(hidden_compact),
                                                    asFTrainTensor(comp_ids),
                                                    asFTrainTensor(position_ids),
                                                    asFTrainTensor(local_cu_seqlens),
                                                    asFTrainTensor(local_cu_seqlens_comp),
                                                    asFTrainTensor(cu_seqlens_comp),
                                                    global_start,
                                                    ratio,
                                                    d_comp};

    ThdCompressorCompactFwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAThdCompressorCompactFwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "compressor_input_compact_forward: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAThdCompressorCompactFwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSAThdCompressorCompactFwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
}

void compressorInputCompactBackward(const at::Tensor& grad_hidden_compact, const at::Tensor& cu_seqlens,
                                    const at::Tensor& grad_hidden_local, const at::Tensor& grad_boundary_hidden,
                                    int64_t global_start, int ratio, int d_comp) {
    FTRAIN_TORCH_REQUIRE(grad_hidden_compact.is_cuda(),
                         "compressor_input_compact_backward: grad_hidden_compact must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens.is_cuda(),
                         "compressor_input_compact_backward: cu_seqlens must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(grad_hidden_local.is_cuda(),
                         "compressor_input_compact_backward: grad_hidden_local must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(grad_boundary_hidden.is_cuda(),
                         "compressor_input_compact_backward: grad_boundary_hidden must be a tensor on a cuda device");

    const at::Device device  = grad_hidden_compact.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    const FTrainDSAThdCompressorCompactBwdArgs args{asFTrainTensor(grad_hidden_compact),
                                                    asFTrainTensor(cu_seqlens),
                                                    asFTrainTensor(grad_hidden_local),
                                                    asFTrainTensor(grad_boundary_hidden),
                                                    global_start,
                                                    ratio,
                                                    d_comp};

    ThdCompressorCompactBwdPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAThdCompressorCompactBwdPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "compressor_input_compact_backward: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAThdCompressorCompactBwdPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSAThdCompressorCompactBwdPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
}

void compressorRankRow(const at::Tensor& cu_seqlens, const at::Tensor& cu_seqlens_comp,
                       const at::Tensor& seq_to_rank_row, int64_t l_local, int cp_size, int ratio, int d_comp,
                       int c_cap) {
    FTRAIN_TORCH_REQUIRE(cu_seqlens.is_cuda(), "compressor_rank_row: cu_seqlens must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(cu_seqlens_comp.is_cuda(),
                         "compressor_rank_row: cu_seqlens_comp must be a tensor on a cuda device");
    FTRAIN_TORCH_REQUIRE(seq_to_rank_row.is_cuda(),
                         "compressor_rank_row: seq_to_rank_row must be a tensor on a cuda device");

    const at::Device device  = cu_seqlens.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    const FTrainDSAThdCompressorRankRowArgs args{asFTrainTensor(cu_seqlens),
                                                 asFTrainTensor(cu_seqlens_comp),
                                                 asFTrainTensor(seq_to_rank_row),
                                                 l_local,
                                                 cp_size,
                                                 ratio,
                                                 d_comp,
                                                 c_cap};

    ThdCompressorRankRowPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAThdCompressorRankRowPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "compressor_rank_row: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAThdCompressorRankRowPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSAThdCompressorRankRowPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
}

void buildAttentionIndices(const at::Tensor& cu_seqlens, const std::optional<at::Tensor>& cu_seqlens_unpadded,
                           const std::optional<at::Tensor>& cu_seqlens_compressed,
                           const std::optional<at::Tensor>& compressed_topk,
                           const std::optional<at::Tensor>& seq_to_rank_row, const at::Tensor& topk_idxs,
                           const std::optional<at::Tensor>& topk_length,
                           const std::optional<at::Tensor>& indexer_physical_rows,
                           const std::optional<at::Tensor>& q_padding_mask, int64_t global_start, int d_window,
                           int window_size, int ratio, int compressed_width, int compressed_rows, int compressed_base,
                           bool compressed_is_sequence_major) {
    FTRAIN_TORCH_REQUIRE(cu_seqlens.is_cuda(), "build_attention_indices: cu_seqlens must be a tensor on a cuda device");
    if (cu_seqlens_unpadded) {
        FTRAIN_TORCH_REQUIRE(cu_seqlens_unpadded->is_cuda(),
                             "build_attention_indices: cu_seqlens_unpadded must be a tensor on a cuda device");
    }
    if (cu_seqlens_compressed) {
        FTRAIN_TORCH_REQUIRE(cu_seqlens_compressed->is_cuda(),
                             "build_attention_indices: cu_seqlens_compressed must be a tensor on a cuda device");
    }
    if (compressed_topk) {
        FTRAIN_TORCH_REQUIRE(compressed_topk->is_cuda(),
                             "build_attention_indices: compressed_topk must be a tensor on a cuda device");
    }
    if (seq_to_rank_row) {
        FTRAIN_TORCH_REQUIRE(seq_to_rank_row->is_cuda(),
                             "build_attention_indices: seq_to_rank_row must be a tensor on a cuda device");
    }
    FTRAIN_TORCH_REQUIRE(topk_idxs.is_cuda(), "build_attention_indices: topk_idxs must be a tensor on a cuda device");
    if (topk_length) {
        FTRAIN_TORCH_REQUIRE(topk_length->is_cuda(),
                             "build_attention_indices: topk_length must be a tensor on a cuda device");
    }
    if (indexer_physical_rows) {
        FTRAIN_TORCH_REQUIRE(indexer_physical_rows->is_cuda(),
                             "build_attention_indices: indexer_physical_rows must be a tensor on a cuda device");
    }
    if (q_padding_mask) {
        FTRAIN_TORCH_REQUIRE(q_padding_mask->is_cuda(),
                             "build_attention_indices: q_padding_mask must be a tensor on a cuda device");
    }

    const at::Device device  = cu_seqlens.device();
    const c10::Stream stream = c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    DeviceGuard device_guard(device.index());

    const std::optional<FTrainTensor> cu_unpadded =
        cu_seqlens_unpadded ? std::optional(asFTrainTensor(*cu_seqlens_unpadded)) : std::nullopt;
    const std::optional<FTrainTensor> cu_compressed =
        cu_seqlens_compressed ? std::optional(asFTrainTensor(*cu_seqlens_compressed)) : std::nullopt;
    const std::optional<FTrainTensor> topk =
        compressed_topk ? std::optional(asFTrainTensor(*compressed_topk)) : std::nullopt;
    const std::optional<FTrainTensor> rank_row =
        seq_to_rank_row ? std::optional(asFTrainTensor(*seq_to_rank_row)) : std::nullopt;
    const std::optional<FTrainTensor> lengths =
        topk_length ? std::optional(asFTrainTensor(*topk_length)) : std::nullopt;
    const std::optional<FTrainTensor> physical_rows =
        indexer_physical_rows ? std::optional(asFTrainTensor(*indexer_physical_rows)) : std::nullopt;
    const std::optional<FTrainTensor> padding_mask =
        q_padding_mask ? std::optional(asFTrainTensor(*q_padding_mask)) : std::nullopt;
    const bool for_indexer_loss  = indexer_physical_rows.has_value();
    const int64_t seq_major_rows = compressed_is_sequence_major ? static_cast<int64_t>(compressed_rows)
                                                                : (seq_to_rank_row ? seq_to_rank_row->numel() : 0);

    const FTrainDSAThdAttentionIndicesArgs args{asFTrainTensor(cu_seqlens),
                                                cu_unpadded ? &*cu_unpadded : nullptr,
                                                cu_compressed ? &*cu_compressed : nullptr,
                                                topk ? &*topk : nullptr,
                                                rank_row ? &*rank_row : nullptr,
                                                asFTrainTensor(topk_idxs),
                                                lengths ? &*lengths : nullptr,
                                                physical_rows ? &*physical_rows : nullptr,
                                                padding_mask ? &*padding_mask : nullptr,
                                                nullptr,  // window_indices
                                                global_start,
                                                d_window,
                                                window_size,
                                                ratio,
                                                compressed_width,
                                                seq_major_rows,
                                                compressed_rows,
                                                compressed_base,
                                                for_indexer_loss,
                                                compressed_is_sequence_major,
                                                false,   // compressed_topk_is_physical
                                                false};  // mask_padding_rows

    ThdAttentionIndicesPlan plan(args);

    uint32_t count = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAThdAttentionIndicesPlanGetPrimsCount, plan.get(), &count);
    FTRAIN_TORCH_REQUIRE(count != 0, "build_attention_indices: no primitive supports this call");
    uint32_t index    = count > 1 ? 1 : 0;
    uint64_t ws_bytes = 0;
    FTRAIN_TORCH_CHECK_API(ftrainDSAThdAttentionIndicesPlanGetPrimWs, plan.get(), index, &ws_bytes);

    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (ws_bytes != 0) {
        workspace     = emptyOnCurrentDevice({static_cast<int64_t>(ws_bytes)}, at::kByte);
        workspace_ptr = workspace.data_ptr();
    }

    FTRAIN_TORCH_CHECK_API(ftrainDSAThdAttentionIndicesPlanExecutePrim,
                           plan.get(),
                           index,
                           workspace_ptr,
                           ws_bytes,
                           reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream()));
}

}  // namespace

void bindDSA(py::module_& module) {
    py::module_ dsa = module.def_submodule("dsa", "DeepSeek Sparse Attention.");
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
            py::arg("sm_scale") = 1.0, py::arg("loss_coeff") = 1.0, py::arg("grad_loss"),
            py::arg("ratio") = 1,
            "Backward of the KL divergence from the attention to the indexer over every visible key, for a batch of "
            "sequences of equal length.\n\n"
            "index_q is [B,Sq,H,D], weights [B,Sq,H] and index_k [B,Sk,D], all FP32, FP16 or BF16; attn_score and "
            "attn_l1norm are the outputs of dense_attn_score, index_score and index_lse those of "
            "dense_indexer_score, all FP32. The loss is the mean over the B*Sq queries of the KL divergence from "
            "attn_score/(attn_l1norm+1e-10) to the indexer's softmax of index_score, times loss_coeff. sm_scale, "
            "loss_coeff and ratio, 1.0, 1.0 and 1 by default, are those of the dense scores, the default ratio being "
            "the uncompressed attention. index_score is overwritten with its gradient and returned first; d_index_q, "
            "d_weights and d_index_k follow, shaped like their inputs. grad_loss is the FP32 tensor holding one "
            "element that multiplies every gradient; it goes to the SDK on the stream.");
    dsa.def("indexer_bwd_dense_thd", &indexerBwdDenseThd, py::arg("index_q"), py::arg("weights"),
            py::arg("index_k"), py::arg("attn_score"), py::arg("attn_l1norm"), py::arg("index_score"),
            py::arg("index_lse"), py::arg("cu_seqlens_q"), py::arg("cu_seqlens_k"), py::arg("sm_scale") = 1.0,
            py::arg("loss_coeff") = 1.0, py::arg("grad_loss"), py::arg("ratio") = 1,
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
            py::arg("loss_coeff") = 1.0, py::arg("grad_loss"), py::arg("topk_indices_global") = false,
            "Backward of the KL divergence from the attention to the indexer over the selected keys.\n\n"
            "index_q is [B,Sq,H,D], weights [B,Sq,H] and index_k [B,Sk,D], all FP32, FP16 or BF16; attn_score is "
            "the output of sparse_attn_target, index_score that of sparse_indexer_predict and topk_idxs the int32 "
            "[B,Sq,K] selection they share, the first two FP32. The loss is the mean over the B*Sq queries of the "
            "cross-entropy of predict under target, times loss_coeff. attn_score is overwritten with the gradient of "
            "that loss with respect to the indexer's logits and returned first; d_index_q, d_weights and d_index_k "
            "follow, shaped like their inputs. sm_scale and loss_coeff, 1.0 by default, and grad_loss are those of "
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
            py::arg("topk_length") = py::none(),
            "The attention's distribution over the selected keys, recomputed from the forward's lse.\n\n"
            "q is [B,Sq,Hq,D] and k is [B,Sk,D], both FP32, FP16 or BF16; lse is the FP32 [B,Sq,Hq] log-sum-exp of "
            "the forward attention and topk_idxs the int32 [B,Sq,K] selection; and topk_length the int32 [B,Sq] count "
            "of entries each row consumes, every entry of the row when omitted. softmax_scale, 1.0 by default, is the "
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
            py::arg("boundary_hidden"), py::arg("cu_seqlens"), py::arg("hidden_compact"), py::arg("comp_ids"),
            py::arg("position_ids"), py::arg("local_cu_seqlens"), py::arg("local_cu_seqlens_comp"),
            py::arg("cu_seqlens_comp"), py::arg("global_start"), py::arg("ratio"), py::arg("d_comp"), py::pos_only(),
            "Gathers the compressed groups a rank's compressor reads from its own hidden rows and their left halo, "
            "for a packed batch under context parallelism, into the caller's buffers.\n\n"
            "hidden_local is [l_local,...] and boundary_hidden the rows of the same shape and dtype that precede it "
            "on the left neighbour, of which the compressor reads the last d_comp; cu_seqlens is the [B+1] prefix of "
            "the padded sequences and local row 0 is global token global_start. Each complete group "
            "of ratio tokens within this rank, as far back as d_comp allows, takes the next of the c_cap slots. The "
            "arguments are taken by position alone. hidden_compact [c_cap*ratio,...] holds the groups' rows, an "
            "unused slot being zero; the int32 comp_ids [c_cap], each group's number within its sequence, -1 for an "
            "unused slot; the int32 position_ids [c_cap], each group's first token's position within its sequence; "
            "and three int32 prefixes shaped like cu_seqlens: local_cu_seqlens of the local rows the visible "
            "complete groups cover, local_cu_seqlens_comp of the groups the compressor reads and cu_seqlens_comp of "
            "every group of the sequences. hidden_local and boundary_hidden are BF16, FP16 or FP32.");
    dsa.def("compressor_input_compact_backward", &compressorInputCompactBackward, py::arg("grad_hidden_compact"),
            py::arg("cu_seqlens"), py::arg("grad_hidden_local"), py::arg("grad_boundary_hidden"),
            py::arg("global_start"), py::arg("ratio"), py::arg("d_comp"), py::pos_only(),
            "Backward of compressor_input_compact_forward, into the caller's two buffers.\n\n"
            "grad_hidden_compact is [c_cap*ratio,...], the gradient of hidden_compact; cu_seqlens, global_start, "
            "ratio and d_comp are the forward's. grad_hidden_local [l_local,...] and grad_boundary_hidden "
            "[d_window,...] receive the gradients of hidden_local and boundary_hidden, zero outside the gathered "
            "rows. The arguments are taken by position alone.");
    dsa.def("compressor_rank_row", &compressorRankRow, py::arg("cu_seqlens"), py::arg("cu_seqlens_comp"),
            py::arg("seq_to_rank_row"), py::arg("l_local"), py::arg("cp_size"), py::arg("ratio"),
            py::arg("d_comp"), py::arg("c_cap"), py::pos_only(),
            "Maps every sequence-major compressed group to the row of the rank that holds it, into the caller's "
            "buffer.\n\n"
            "cu_seqlens and cu_seqlens_comp are the [B+1] prefixes of the padded tokens and of their compressed "
            "groups; each of the cp_size ranks holds l_local tokens and c_cap compressed groups, and the "
            "compressor reads d_comp halo rows. The arguments are taken by position alone. The int32 seq_to_rank_row "
            "[l_local*cp_size//ratio] receives, for a sequence's group, c_cap times the rank that holds the group's "
            "last token plus the group's slot there, as the compressor sees it given ratio and d_comp; -1 when no "
            "rank's c_cap holds it.");
    dsa.def("build_attention_indices", &buildAttentionIndices, py::arg("cu_seqlens"),
            py::arg("cu_seqlens_unpadded"), py::arg("cu_seqlens_compressed"), py::arg("compressed_topk"),
            py::arg("seq_to_rank_row"), py::arg("topk_idxs"), py::arg("topk_length"),
            py::arg("indexer_physical_rows"), py::arg("q_padding_mask"), py::arg("global_start"),
            py::arg("d_window"), py::arg("window_size"), py::arg("ratio"), py::arg("compressed_width"),
            py::arg("compressed_rows"), py::arg("compressed_base"),
            py::arg("compressed_is_sequence_major"), py::pos_only(),
            "Builds every local query's attention candidates in the block of halo rows, local rows and compressed "
            "rows of a packed batch under context parallelism, into the caller's topk_idxs.\n\n"
            "cu_seqlens is the [B+1] prefix of the padded sequences; local row 0 is global token global_start, and "
            "the block holds d_window halo rows, l_local local rows and compressed_rows compressed rows. A query "
            "takes its previous window_size tokens, whose rows start at d_window + row - count + 1, then, when "
            "compressed_width > 0, compressed keys: the first compressed_width columns of the int32 compressed_topk "
            "[l_local,compressed_width], or every visible one when compressed_topk is None. cu_seqlens_compressed is "
            "the [B+1] prefix of the compressed keys, cu_seqlens when None. A key ends up as compressed_base + its "
            "physical row, -1 filling the rest of the row; ratio is the compression ratio.\n\n"
            "How a key's number within its sequence becomes its physical row: with compressed_is_sequence_major it "
            "is the row itself, as far as compressed_rows; otherwise it is read through the int32 seq_to_rank_row, "
            "the map of compressor_rank_row, as far as the map is long.\n\n"
            "The arguments are taken by position alone. topk_idxs, the int32 [l_local,total_width]: a row's window, "
            "then its compressed keys, then -1, or the compressed keys first when indexer_physical_rows is given. "
            "topk_length, the int32 [l_local] count of a row's candidates, or in its place with "
            "indexer_physical_rows the int32 [l_local,compressed_width] physical row of every selection, -1 for an "
            "invalid one. Outside indexer_physical_rows a row in no sequence gets the single index 0 and length 1. "
            "q_padding_mask, the uint8 [l_local] mask, 1 for a padding row, goes with cu_seqlens_unpadded, the [B+1] "
            "prefix of the real lengths; both are left out together otherwise.");
}
