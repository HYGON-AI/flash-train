// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_H_
#define FTRAIN_DSA_H_

#include <stdbool.h>

#include <flash_train/common.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Parameters of one Indexer forward call.
 *
 * Every Tensor is contiguous row-major and has a non-null memory. q, k and w produce scores.
 */
typedef struct {
    /** (B,Sq,Hq,D). */
    FTrainTensor q;
    /** (B,Sk,1,D). */
    FTrainTensor k;
    /** (B,Sq,Hq). */
    FTrainTensor w;
    /** (B,Sq,Sk) in FP32. */
    FTrainTensor scores;
    /** At least 1. */
    int64_t ratio;
    /** Finite. */
    float sm_scale;
} FTrainDSAIndexerFwdArgs;

typedef struct FTrainDSAIndexerFwdPlanStruct* FTrainDSAIndexerFwdPlan;

/**
 * @brief Creates an Indexer forward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSAIndexerFwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanCreate(FTrainDSAIndexerFwdPlan* plan,
                                                      const FTrainDSAIndexerFwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanDestroy(FTrainDSAIndexerFwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanGetPrimsCount(FTrainDSAIndexerFwdPlan plan, uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanGetPrimName(FTrainDSAIndexerFwdPlan plan, uint32_t index,
                                                           const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanGetPrimWs(FTrainDSAIndexerFwdPlan plan, uint32_t index, uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSAIndexerFwdPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdPlanExecutePrim(FTrainDSAIndexerFwdPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           hipStream_t stream);

/**
 * @brief Parameters of one THD Indexer forward call.
 *
 * Every Tensor is contiguous row-major. q, k and w produce scores.
 */
typedef struct {
    /** (Tq,Hq,D). */
    FTrainTensor q;
    /** (Tk,1,D). */
    FTrainTensor k;
    /** (Tq,Hq). */
    FTrainTensor w;
    /** INT32 (B+1), a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens_q;
    /** INT32 (B+1), a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens_kv;
    /** INT32 (B); null uses local query positions. */
    const FTrainTensor* q_causal_offsets;
    /** (Tq,max_seqlen_kv) in FP32. */
    FTrainTensor scores;
    /** At least 1. */
    int64_t ratio;
    /** Finite. */
    float sm_scale;
    /** At least 1. */
    int64_t max_seqlen_kv;
} FTrainDSAIndexerFwdThdArgs;

typedef struct FTrainDSAIndexerFwdThdPlanStruct* FTrainDSAIndexerFwdThdPlan;

/**
 * @brief Creates a THD Indexer forward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSAIndexerFwdThdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanCreate(FTrainDSAIndexerFwdThdPlan* plan,
                                                         const FTrainDSAIndexerFwdThdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanDestroy(FTrainDSAIndexerFwdThdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanGetPrimsCount(FTrainDSAIndexerFwdThdPlan plan, uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanGetPrimName(FTrainDSAIndexerFwdThdPlan plan, uint32_t index,
                                                              const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanGetPrimWs(FTrainDSAIndexerFwdThdPlan plan, uint32_t index,
                                                            uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSAIndexerFwdThdPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerFwdThdPlanExecutePrim(FTrainDSAIndexerFwdThdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              hipStream_t stream);

/**
 * @brief Parameters of one dense indexer score call.
 *
 * Every Tensor is contiguous row-major. q, k and w produce out and denom.
 */
typedef struct {
    /** (B,Sq,Hq,D). */
    FTrainTensor q;
    /** (B,Sk,1,D). */
    FTrainTensor k;
    /** (B,Sq,Hq). */
    FTrainTensor w;
    /** (B,Sq,Sk) in FP32. */
    FTrainTensor out;
    /** (B,Sq) in FP32. */
    FTrainTensor denom;
    /** At least 1. */
    int64_t ratio;
    /** Finite. */
    float sm_scale;
} FTrainDSADenseIndexerScoreArgs;

typedef struct FTrainDSADenseIndexerScorePlanStruct* FTrainDSADenseIndexerScorePlan;

/**
 * @brief Creates a dense indexer score Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSADenseIndexerScorePlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanCreate(FTrainDSADenseIndexerScorePlan* plan,
                                                             const FTrainDSADenseIndexerScoreArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanDestroy(FTrainDSADenseIndexerScorePlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanGetPrimsCount(FTrainDSADenseIndexerScorePlan plan,
                                                                    uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanGetPrimName(FTrainDSADenseIndexerScorePlan plan, uint32_t index,
                                                                  const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanGetPrimWs(FTrainDSADenseIndexerScorePlan plan, uint32_t index,
                                                                uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSADenseIndexerScorePlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScorePlanExecutePrim(FTrainDSADenseIndexerScorePlan plan, uint32_t index,
                                                                  void* workspace, uint64_t workspace_bytes,
                                                                  hipStream_t stream);

/**
 * @brief Parameters of one THD dense indexer score call.
 *
 * Every Tensor is contiguous row-major. q, k and w produce out and denom.
 */
typedef struct {
    /** (Tq,Hq,D). */
    FTrainTensor q;
    /** (Tk,1,D). */
    FTrainTensor k;
    /** (Tq,Hq). */
    FTrainTensor w;
    /** INT32 (B+1), a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens_q;
    /** INT32 (B+1), a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens_kv;
    /** INT32 (B); null uses local query positions. */
    const FTrainTensor* q_causal_offsets;
    /** (Tq,max_seqlen_kv) in FP32. */
    FTrainTensor out;
    /** (Tq) in FP32. */
    FTrainTensor denom;
    /** At least 1. */
    int64_t ratio;
    /** Finite. */
    float sm_scale;
    /** At least 1. */
    int64_t max_seqlen_kv;
} FTrainDSADenseIndexerScoreThdArgs;

typedef struct FTrainDSADenseIndexerScoreThdPlanStruct* FTrainDSADenseIndexerScoreThdPlan;

/**
 * @brief Creates a THD dense indexer score Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSADenseIndexerScoreThdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanCreate(FTrainDSADenseIndexerScoreThdPlan* plan,
                                                                const FTrainDSADenseIndexerScoreThdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanDestroy(FTrainDSADenseIndexerScoreThdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanGetPrimsCount(FTrainDSADenseIndexerScoreThdPlan plan,
                                                                       uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanGetPrimName(FTrainDSADenseIndexerScoreThdPlan plan,
                                                                     uint32_t index, const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanGetPrimWs(FTrainDSADenseIndexerScoreThdPlan plan,
                                                                   uint32_t index, uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSADenseIndexerScoreThdPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseIndexerScoreThdPlanExecutePrim(FTrainDSADenseIndexerScoreThdPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, hipStream_t stream);

/**
 * @brief Parameters of one dense attention score call.
 *
 * Every Tensor is contiguous row-major. q, k and lse produce out and denom.
 */
typedef struct {
    /** (B,Sq,Hq,D). */
    FTrainTensor q;
    /** (B,Sk,1,D). */
    FTrainTensor k;
    /** (B,Sq,Hq) in FP32. */
    FTrainTensor lse;
    /** (B,Sq,Sk) in FP32. */
    FTrainTensor out;
    /** (B,Sq) in FP32. */
    FTrainTensor denom;
    /** At least 1. */
    int64_t ratio;
    /** Finite. */
    float softmax_scale;
} FTrainDSADenseAttnScoreArgs;

typedef struct FTrainDSADenseAttnScorePlanStruct* FTrainDSADenseAttnScorePlan;

/**
 * @brief Creates a dense attention score Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSADenseAttnScorePlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanCreate(FTrainDSADenseAttnScorePlan* plan,
                                                          const FTrainDSADenseAttnScoreArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanDestroy(FTrainDSADenseAttnScorePlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanGetPrimsCount(FTrainDSADenseAttnScorePlan plan, uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanGetPrimName(FTrainDSADenseAttnScorePlan plan, uint32_t index,
                                                               const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanGetPrimWs(FTrainDSADenseAttnScorePlan plan, uint32_t index,
                                                             uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSADenseAttnScorePlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseAttnScorePlanExecutePrim(FTrainDSADenseAttnScorePlan plan, uint32_t index,
                                                               void* workspace, uint64_t workspace_bytes,
                                                               hipStream_t stream);

/**
 * @brief Parameters of one THD dense attention score call.
 *
 * Every Tensor is contiguous row-major. q, k and lse produce out and denom.
 */
typedef struct {
    /** (Tq,Hq,D). */
    FTrainTensor q;
    /** (Tk,1,D). */
    FTrainTensor k;
    /** (Tq,Hq) in FP32. */
    FTrainTensor lse;
    /** INT32 (B+1), a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens_q;
    /** INT32 (B+1), a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens_kv;
    /** INT32 (B); null uses local query positions. */
    const FTrainTensor* q_causal_offsets;
    /** (Tq,max_seqlen_kv) in FP32. */
    FTrainTensor out;
    /** (Tq) in FP32. */
    FTrainTensor denom;
    /** At least 1. */
    int64_t ratio;
    /** Finite. */
    float softmax_scale;
    /** At least 1. */
    int64_t max_seqlen_kv;
} FTrainDSADenseAttnScoreThdArgs;

typedef struct FTrainDSADenseAttnScoreThdPlanStruct* FTrainDSADenseAttnScoreThdPlan;

/**
 * @brief Creates a THD dense attention score Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSADenseAttnScoreThdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanCreate(FTrainDSADenseAttnScoreThdPlan* plan,
                                                             const FTrainDSADenseAttnScoreThdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanDestroy(FTrainDSADenseAttnScoreThdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanGetPrimsCount(FTrainDSADenseAttnScoreThdPlan plan,
                                                                    uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanGetPrimName(FTrainDSADenseAttnScoreThdPlan plan, uint32_t index,
                                                                  const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanGetPrimWs(FTrainDSADenseAttnScoreThdPlan plan, uint32_t index,
                                                                uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSADenseAttnScoreThdPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSADenseAttnScoreThdPlanExecutePrim(FTrainDSADenseAttnScoreThdPlan plan, uint32_t index,
                                                                  void* workspace, uint64_t workspace_bytes,
                                                                  hipStream_t stream);

/**
 * @brief Parameters of one sparse indexer predict call.
 *
 * Every Tensor is contiguous row-major. q, k, w and topk_indices produce predict.
 */
typedef struct {
    /** (B,Sq,Hq,D). */
    FTrainTensor q;
    /** (B,Sk,1,D). */
    FTrainTensor k;
    /** (B,Sq,Hq). */
    FTrainTensor w;
    /** (B,Sq,topk) in INT32. */
    FTrainTensor topk_indices;
    /** (B,Sq,topk) in FP32. */
    FTrainTensor predict;
    /** Finite. */
    float sm_scale;
    /** Whether topk_indices index the keys of the whole batch rather than of each batch entry. */
    bool topk_indices_global;
} FTrainDSASparseIndexerPredictArgs;

typedef struct FTrainDSASparseIndexerPredictPlanStruct* FTrainDSASparseIndexerPredictPlan;

/**
 * @brief Creates a sparse indexer predict Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSASparseIndexerPredictPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanCreate(FTrainDSASparseIndexerPredictPlan* plan,
                                                                const FTrainDSASparseIndexerPredictArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanDestroy(FTrainDSASparseIndexerPredictPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanGetPrimsCount(FTrainDSASparseIndexerPredictPlan plan,
                                                                       uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanGetPrimName(FTrainDSASparseIndexerPredictPlan plan,
                                                                     uint32_t index, const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanGetPrimWs(FTrainDSASparseIndexerPredictPlan plan,
                                                                   uint32_t index, uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSASparseIndexerPredictPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseIndexerPredictPlanExecutePrim(FTrainDSASparseIndexerPredictPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, hipStream_t stream);

/**
 * @brief Parameters of one sparse attention target call.
 *
 * Every Tensor is contiguous row-major. q, k, lse and topk_indices produce target.
 */
typedef struct {
    /** (B,Sq,Hq,D). */
    FTrainTensor q;
    /** (B,Sk,1,D). */
    FTrainTensor k;
    /** (B,Sq,Hq) in FP32. */
    FTrainTensor lse;
    /** (B,Sq,topk) in INT32. */
    FTrainTensor topk_indices;
    /** (B,Sq,topk) in FP32. */
    FTrainTensor target;
    /** Finite. */
    float softmax_scale;
    /** Whether topk_indices index the keys of the whole batch rather than of each batch entry. */
    bool topk_indices_global;
} FTrainDSASparseAttnTargetArgs;

typedef struct FTrainDSASparseAttnTargetPlanStruct* FTrainDSASparseAttnTargetPlan;

/**
 * @brief Creates a sparse attention target Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSASparseAttnTargetPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanCreate(FTrainDSASparseAttnTargetPlan* plan,
                                                            const FTrainDSASparseAttnTargetArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanDestroy(FTrainDSASparseAttnTargetPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanGetPrimsCount(FTrainDSASparseAttnTargetPlan plan, uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanGetPrimName(FTrainDSASparseAttnTargetPlan plan, uint32_t index,
                                                                 const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanGetPrimWs(FTrainDSASparseAttnTargetPlan plan, uint32_t index,
                                                               uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSASparseAttnTargetPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnTargetPlanExecutePrim(FTrainDSASparseAttnTargetPlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 hipStream_t stream);

/**
 * @brief Parameters of one sparse attention forward call.
 *
 * Every Tensor is contiguous row-major. Invalid or padded candidates do not contribute.
 */
typedef struct {
    /** (Tq,Hq,D). */
    FTrainTensor q;
    /** (Tk,D) or (Tk,1,D). */
    FTrainTensor kv;
    /** (Hq) in FP32. */
    FTrainTensor attn_sink;
    /** (Tq,K) in INT32. */
    FTrainTensor topk_indices;
    /** (Tq) in INT32; optional. */
    const FTrainTensor* topk_length;
    /** (Tq,Hq,Dv). */
    FTrainTensor out;
    /** (Tq,Hq) in FP32. */
    FTrainTensor lse;
    /** Finite. */
    float softmax_scale;
} FTrainDSASparseAttnFwdArgs;

typedef struct FTrainDSASparseAttnFwdPlanStruct* FTrainDSASparseAttnFwdPlan;

/**
 * @brief Creates a sparse attention forward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSASparseAttnFwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanCreate(FTrainDSASparseAttnFwdPlan* plan,
                                                         const FTrainDSASparseAttnFwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanDestroy(FTrainDSASparseAttnFwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanGetPrimsCount(FTrainDSASparseAttnFwdPlan plan, uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanGetPrimName(FTrainDSASparseAttnFwdPlan plan, uint32_t index,
                                                              const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanGetPrimWs(FTrainDSASparseAttnFwdPlan plan, uint32_t index,
                                                            uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSASparseAttnFwdPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdPlanExecutePrim(FTrainDSASparseAttnFwdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              hipStream_t stream);

/**
 * @brief Parameters of one sparse attention forward call with indexer outputs call.
 *
 * Every Tensor is contiguous row-major. Invalid or padded candidates do not contribute.
 */
typedef struct {
    /** (Tq,Hq,D). */
    FTrainTensor q;
    /** (Tk,D) or (Tk,1,D). */
    FTrainTensor kv;
    /** (Hq) in FP32. */
    FTrainTensor attn_sink;
    /** (Tq,K) in INT32. */
    FTrainTensor topk_indices;
    /** (Tq) in INT32; optional. */
    const FTrainTensor* topk_length;
    /** (Tq,Hq,Dv). */
    FTrainTensor out;
    /** (Tq,Hq) in FP32. */
    FTrainTensor max_logits;
    /** (Tq,Hq) in FP32. */
    FTrainTensor lse;
    /** (Tq,Hq) in FP32. */
    FTrainTensor lse_indexer;
    /** Finite. */
    float softmax_scale;
    /** At least 1.; the size of the indexer region. */
    int64_t indexer_topk;
} FTrainDSASparseAttnFwdIndexerArgs;

typedef struct FTrainDSASparseAttnFwdIndexerPlanStruct* FTrainDSASparseAttnFwdIndexerPlan;

/**
 * @brief Creates a sparse attention forward with indexer outputs Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSASparseAttnFwdIndexerPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanCreate(FTrainDSASparseAttnFwdIndexerPlan* plan,
                                                                const FTrainDSASparseAttnFwdIndexerArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanDestroy(FTrainDSASparseAttnFwdIndexerPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanGetPrimsCount(FTrainDSASparseAttnFwdIndexerPlan plan,
                                                                       uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanGetPrimName(FTrainDSASparseAttnFwdIndexerPlan plan,
                                                                     uint32_t index, const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanGetPrimWs(FTrainDSASparseAttnFwdIndexerPlan plan,
                                                                   uint32_t index, uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSASparseAttnFwdIndexerPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnFwdIndexerPlanExecutePrim(FTrainDSASparseAttnFwdIndexerPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, hipStream_t stream);

/**
 * @brief Parameters of one sparse attention backward call.
 *
 * Every Tensor is contiguous row-major. out, dout, lse and the topk Tensors come from the forward call.
 */
typedef struct {
    /** (Tq,Hq,D). */
    FTrainTensor q;
    /** (Tk,D) or (Tk,1,D). */
    FTrainTensor kv;
    /** (Tq,Hq,Dv). */
    FTrainTensor out;
    /** (Tq,Hq,Dv). */
    FTrainTensor dout;
    /** (Tq,Hq) in FP32. */
    FTrainTensor lse;
    /** (Hq) in FP32. */
    FTrainTensor attn_sink;
    /** (Tq,K) in INT32. */
    FTrainTensor topk_indices;
    /** (Tq) in INT32; optional. */
    const FTrainTensor* topk_length;
    /** (Tq,Hq,D). */
    FTrainTensor dq;
    /** (Tk,D) or (Tk,1,D). */
    FTrainTensor dkv;
    /** (Hq) in FP32. */
    FTrainTensor dsink;
    /** Finite. */
    float softmax_scale;
} FTrainDSASparseAttnBwdArgs;

typedef struct FTrainDSASparseAttnBwdPlanStruct* FTrainDSASparseAttnBwdPlan;

/**
 * @brief Creates a sparse attention backward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSASparseAttnBwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanCreate(FTrainDSASparseAttnBwdPlan* plan,
                                                         const FTrainDSASparseAttnBwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanDestroy(FTrainDSASparseAttnBwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanGetPrimsCount(FTrainDSASparseAttnBwdPlan plan, uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanGetPrimName(FTrainDSASparseAttnBwdPlan plan, uint32_t index,
                                                              const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanGetPrimWs(FTrainDSASparseAttnBwdPlan plan, uint32_t index,
                                                            uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSASparseAttnBwdPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSASparseAttnBwdPlanExecutePrim(FTrainDSASparseAttnBwdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              hipStream_t stream);

/**
 * @brief Parameters of one sparse indexer backward call.
 *
 * Every Tensor is contiguous row-major.
 */
typedef struct {
    /** (B,Sq,H,D). */
    FTrainTensor index_q;
    /** (B,Sq,H). */
    FTrainTensor weights;
    /** (B,Sk,D). */
    FTrainTensor index_k;
    /** (B,Sq,K) in FP32. */
    FTrainTensor attn_score;
    /** (B,Sq,K) in FP32. */
    FTrainTensor index_score;
    /** (B,Sq,K) in INT32. */
    FTrainTensor topk_indices;
    /** (B,Sq,K) in FP32, the attn_score buffer. */
    FTrainTensor grad_attn_score;
    /** (B,Sq,H,D). */
    FTrainTensor dq;
    /** (B,Sq,H). */
    FTrainTensor dw;
    /** (B,Sk,D). */
    FTrainTensor dk;
    /** Finite. */
    float sm_scale;
    /** Finite. */
    float loss_coeff;
    /** A scalar on the device, in FP32 or BF16; in BF16 only the generic implementation supports the call. */
    FTrainTensor grad_loss;
    /** Whether topk_indices index the keys of the whole batch rather than of each batch entry. */
    bool topk_indices_global;
} FTrainDSAIndexerBwdSparseArgs;

typedef struct FTrainDSAIndexerBwdSparsePlanStruct* FTrainDSAIndexerBwdSparsePlan;

/**
 * @brief Creates a sparse indexer backward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSAIndexerBwdSparsePlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanCreate(FTrainDSAIndexerBwdSparsePlan* plan,
                                                            const FTrainDSAIndexerBwdSparseArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanDestroy(FTrainDSAIndexerBwdSparsePlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanGetPrimsCount(FTrainDSAIndexerBwdSparsePlan plan, uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanGetPrimName(FTrainDSAIndexerBwdSparsePlan plan, uint32_t index,
                                                                 const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanGetPrimWs(FTrainDSAIndexerBwdSparsePlan plan, uint32_t index,
                                                               uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSAIndexerBwdSparsePlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdSparsePlanExecutePrim(FTrainDSAIndexerBwdSparsePlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 hipStream_t stream);

/**
 * @brief Parameters of one dense indexer backward call.
 *
 * Every Tensor is contiguous row-major.
 */
typedef struct {
    /** (B,Sq,H,D). */
    FTrainTensor index_q;
    /** (B,Sq,H). */
    FTrainTensor weights;
    /** (B,Sk,D). */
    FTrainTensor index_k;
    /** (B,Sq,Sk) in FP32. */
    FTrainTensor attn_score;
    /** (B,Sq) in FP32. */
    FTrainTensor attn_l1norm;
    /** (B,Sq,Sk) in FP32. */
    FTrainTensor index_score;
    /** (B,Sq) in FP32. */
    FTrainTensor index_lse;
    /** (B,Sq,Sk) in FP32, the index_score buffer. */
    FTrainTensor grad_index_score;
    /** (B,Sq,H,D). */
    FTrainTensor dq;
    /** (B,Sq,H). */
    FTrainTensor dw;
    /** (B,Sk,D). */
    FTrainTensor dk;
    /** Finite. */
    float sm_scale;
    /** Finite. */
    float loss_coeff;
    /** A scalar on the device, in FP32 or BF16; in BF16 only the generic implementation supports the call. */
    FTrainTensor grad_loss;
    /** At least 1. */
    int64_t ratio;
} FTrainDSAIndexerBwdDenseArgs;

typedef struct FTrainDSAIndexerBwdDensePlanStruct* FTrainDSAIndexerBwdDensePlan;

/**
 * @brief Creates a dense indexer backward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSAIndexerBwdDensePlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanCreate(FTrainDSAIndexerBwdDensePlan* plan,
                                                           const FTrainDSAIndexerBwdDenseArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanDestroy(FTrainDSAIndexerBwdDensePlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanGetPrimsCount(FTrainDSAIndexerBwdDensePlan plan, uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanGetPrimName(FTrainDSAIndexerBwdDensePlan plan, uint32_t index,
                                                                const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanGetPrimWs(FTrainDSAIndexerBwdDensePlan plan, uint32_t index,
                                                              uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSAIndexerBwdDensePlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDensePlanExecutePrim(FTrainDSAIndexerBwdDensePlan plan, uint32_t index,
                                                                void* workspace, uint64_t workspace_bytes,
                                                                hipStream_t stream);

/**
 * @brief Parameters of one THD dense indexer backward call.
 *
 * Every Tensor is contiguous row-major.
 */
typedef struct {
    /** (Tq,H,D). */
    FTrainTensor index_q;
    /** (Tq,H). */
    FTrainTensor weights;
    /** (Tk,D). */
    FTrainTensor index_k;
    /** (Tq,max_seqlen_kv) in FP32. */
    FTrainTensor attn_score;
    /** (Tq) in FP32. */
    FTrainTensor attn_l1norm;
    /** (Tq,max_seqlen_kv) in FP32. */
    FTrainTensor index_score;
    /** (Tq) in FP32. */
    FTrainTensor index_lse;
    /** INT32 (B+1), a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens_q;
    /** INT32 (B+1), a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens_k;
    /** INT32 (B); null uses local query positions. */
    const FTrainTensor* q_causal_offsets;
    /** (Tq,max_seqlen_kv) in FP32, the index_score buffer. */
    FTrainTensor grad_index_score;
    /** (Tq,H,D). */
    FTrainTensor dq;
    /** (Tq,H). */
    FTrainTensor dw;
    /** (Tk,D). */
    FTrainTensor dk;
    /** Finite. */
    float sm_scale;
    /** Finite. */
    float loss_coeff;
    /** A scalar on the device, in FP32 or BF16; in BF16 only the generic implementation supports the call. */
    FTrainTensor grad_loss;
    /** At least 1. */
    int64_t ratio;
} FTrainDSAIndexerBwdDenseThdArgs;

typedef struct FTrainDSAIndexerBwdDenseThdPlanStruct* FTrainDSAIndexerBwdDenseThdPlan;

/**
 * @brief Creates a THD dense indexer backward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSAIndexerBwdDenseThdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanCreate(FTrainDSAIndexerBwdDenseThdPlan* plan,
                                                              const FTrainDSAIndexerBwdDenseThdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanDestroy(FTrainDSAIndexerBwdDenseThdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanGetPrimsCount(FTrainDSAIndexerBwdDenseThdPlan plan,
                                                                     uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanGetPrimName(FTrainDSAIndexerBwdDenseThdPlan plan, uint32_t index,
                                                                   const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanGetPrimWs(FTrainDSAIndexerBwdDenseThdPlan plan, uint32_t index,
                                                                 uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSAIndexerBwdDenseThdPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerBwdDenseThdPlanExecutePrim(FTrainDSAIndexerBwdDenseThdPlan plan, uint32_t index,
                                                                   void* workspace, uint64_t workspace_bytes,
                                                                   hipStream_t stream);

/**
 * @brief Parameters of one Indexer top-k call.
 *
 * Every Tensor is contiguous row-major.
 */
typedef struct {
    /** (R,C) in FP32, C at least 1. */
    FTrainTensor input_values;
    /** Rank one, in INT32, with at least ceil(R / next_n) entries. */
    FTrainTensor seq_lens;
    /** (R,top_k) in INT32. */
    FTrainTensor out_indices;
    /** (R,top_k) in FP32; null when order_values is false. */
    const FTrainTensor* out_values;
    /** At least 1. */
    int64_t top_k;
    /** At least 1. */
    int64_t next_n;
    /** When false, out_values may be null and the index order is unspecified. */
    bool order_values;
} FTrainDSAIndexerTopKArgs;

typedef struct FTrainDSAIndexerTopKPlanStruct* FTrainDSAIndexerTopKPlan;

/**
 * @brief Creates an Indexer top-k Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSAIndexerTopKPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanCreate(FTrainDSAIndexerTopKPlan* plan,
                                                       const FTrainDSAIndexerTopKArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanDestroy(FTrainDSAIndexerTopKPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanGetPrimsCount(FTrainDSAIndexerTopKPlan plan, uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanGetPrimName(FTrainDSAIndexerTopKPlan plan, uint32_t index,
                                                            const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanGetPrimWs(FTrainDSAIndexerTopKPlan plan, uint32_t index,
                                                          uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSAIndexerTopKPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAIndexerTopKPlanExecutePrim(FTrainDSAIndexerTopKPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream);

/**
 * @brief Parameters of one THD compressor compact forward call.
 *
 * Every Tensor is contiguous row-major. Outputs must not overlap inputs or one another.
 */
typedef struct {
    /** The local rows, in the same BF16, FP16 or FP32 dtype and trailing dimensions as halo and compact. */
    FTrainTensor hidden;
    /** The halo rows, as hidden. */
    FTrainTensor halo;
    /** Rank one, in INT32; a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens;
    /** As hidden, with capacity * ratio rows. */
    FTrainTensor compact;
    /** INT32 (capacity); -1 marks an unused slot. */
    FTrainTensor group_ids;
    /** INT32 (capacity). */
    FTrainTensor positions;
    /** INT32, shaped as cu_seqlens. */
    FTrainTensor local_cu;
    /** INT32, shaped as cu_seqlens. */
    FTrainTensor local_cu_comp;
    /** INT32, shaped as cu_seqlens. */
    FTrainTensor global_cu_comp;
    /** Non-negative. */
    int64_t global_start;
    /** At least 1. */
    int64_t ratio;
    /** Within the supplied halo rows. */
    int64_t compressor_halo;
} FTrainDSAThdCompressorCompactFwdArgs;

typedef struct FTrainDSAThdCompressorCompactFwdPlanStruct* FTrainDSAThdCompressorCompactFwdPlan;

/**
 * @brief Creates a THD compressor compact forward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSAThdCompressorCompactFwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanCreate(FTrainDSAThdCompressorCompactFwdPlan* plan,
                                                                   const FTrainDSAThdCompressorCompactFwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanDestroy(FTrainDSAThdCompressorCompactFwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanGetPrimsCount(FTrainDSAThdCompressorCompactFwdPlan plan,
                                                                          uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanGetPrimName(FTrainDSAThdCompressorCompactFwdPlan plan,
                                                                        uint32_t index, const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanGetPrimWs(FTrainDSAThdCompressorCompactFwdPlan plan,
                                                                      uint32_t index, uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSAThdCompressorCompactFwdPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactFwdPlanExecutePrim(FTrainDSAThdCompressorCompactFwdPlan plan,
                                                                        uint32_t index, void* workspace,
                                                                        uint64_t workspace_bytes, hipStream_t stream);

/**
 * @brief Parameters of one THD compressor compact backward call.
 *
 * Every Tensor is contiguous row-major. Outputs must not overlap inputs or one another.
 */
typedef struct {
    /** As the forward call's compact. */
    FTrainTensor grad_compact;
    /** Rank one, in INT32; a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens;
    /** As the forward call's hidden. */
    FTrainTensor grad_hidden;
    /** As the forward call's halo. */
    FTrainTensor grad_halo;
    /** Non-negative. */
    int64_t global_start;
    /** At least 1. */
    int64_t ratio;
    /** Within the supplied halo rows. */
    int64_t compressor_halo;
} FTrainDSAThdCompressorCompactBwdArgs;

typedef struct FTrainDSAThdCompressorCompactBwdPlanStruct* FTrainDSAThdCompressorCompactBwdPlan;

/**
 * @brief Creates a THD compressor compact backward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSAThdCompressorCompactBwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanCreate(FTrainDSAThdCompressorCompactBwdPlan* plan,
                                                                   const FTrainDSAThdCompressorCompactBwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanDestroy(FTrainDSAThdCompressorCompactBwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanGetPrimsCount(FTrainDSAThdCompressorCompactBwdPlan plan,
                                                                          uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanGetPrimName(FTrainDSAThdCompressorCompactBwdPlan plan,
                                                                        uint32_t index, const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanGetPrimWs(FTrainDSAThdCompressorCompactBwdPlan plan,
                                                                      uint32_t index, uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSAThdCompressorCompactBwdPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorCompactBwdPlanExecutePrim(FTrainDSAThdCompressorCompactBwdPlan plan,
                                                                        uint32_t index, void* workspace,
                                                                        uint64_t workspace_bytes, hipStream_t stream);

/**
 * @brief Parameters of one THD compressor rank-row call.
 *
 * Every Tensor is contiguous row-major. Outputs must not overlap inputs.
 */
typedef struct {
    /** Rank one, in INT32; a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens;
    /** Rank one, in INT32, with as many entries as cu_seqlens. */
    FTrainTensor cu_seqlens_comp;
    /** Rank one, in INT32; -1 marks an unmapped entry. */
    FTrainTensor rank_rows;
    /** At least 1 when rank_rows is not empty. */
    int64_t local_rows;
    /** At least 1. */
    int64_t cp_size;
    /** At least 1. */
    int64_t ratio;
    /** Non-negative. */
    int64_t compressor_halo;
    /** At least 1. */
    int64_t capacity;
} FTrainDSAThdCompressorRankRowArgs;

typedef struct FTrainDSAThdCompressorRankRowPlanStruct* FTrainDSAThdCompressorRankRowPlan;

/**
 * @brief Creates a THD compressor rank-row Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSAThdCompressorRankRowPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanCreate(FTrainDSAThdCompressorRankRowPlan* plan,
                                                                const FTrainDSAThdCompressorRankRowArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanDestroy(FTrainDSAThdCompressorRankRowPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanGetPrimsCount(FTrainDSAThdCompressorRankRowPlan plan,
                                                                       uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanGetPrimName(FTrainDSAThdCompressorRankRowPlan plan,
                                                                     uint32_t index, const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanGetPrimWs(FTrainDSAThdCompressorRankRowPlan plan,
                                                                   uint32_t index, uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSAThdCompressorRankRowPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdCompressorRankRowPlanExecutePrim(FTrainDSAThdCompressorRankRowPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, hipStream_t stream);

/**
 * @brief Parameters of one THD attention indices call.
 *
 * Every Tensor is contiguous row-major. Outputs must not overlap inputs or one another.
 */
typedef struct {
    /** Rank one, in INT32 or INT64; a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens;
    /** As cu_seqlens; null when absent. */
    const FTrainTensor* cu_unpadded;
    /** As cu_seqlens; null when absent, which uses cu_seqlens where the mode permits. */
    const FTrainTensor* cu_compressed;
    /** INT32 (rows,compressed_width); null when absent. */
    const FTrainTensor* compressed_topk;
    /** Rank one, in INT32; null when absent. */
    const FTrainTensor* seq_to_rank_row;
    /** INT32 (rows,total_width), holding window_size + compressed_width entries per row. */
    FTrainTensor indices;
    /** INT32 (rows); null in indexer-loss mode. */
    const FTrainTensor* topk_length;
    /** INT32 (rows,compressed_width); null in ordinary mode. */
    const FTrainTensor* physical_rows;
    /** UINT8 (rows); null when cu_unpadded is null. */
    const FTrainTensor* padding_mask;
    /** The global index of the first local row. */
    int64_t global_start;
    /** The window's halo, in rows. */
    int64_t window_halo;
    /** The causal window's size, in rows. */
    int64_t window_size;
    /** The compression ratio. */
    int64_t ratio;
    /** The compressed region's width per row. */
    int64_t compressed_width;
    /** The number of compressed rows. */
    int64_t compressed_rows;
    /** The index of the first compressed row. */
    int64_t compressed_base;
    /** Whether the compressed rows are addressed sequence-major. */
    bool compressed_is_sequence_major;
} FTrainDSAThdAttentionIndicesArgs;

typedef struct FTrainDSAThdAttentionIndicesPlanStruct* FTrainDSAThdAttentionIndicesPlan;

/**
 * @brief Creates a THD attention indices Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSAThdAttentionIndicesPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanCreate(FTrainDSAThdAttentionIndicesPlan* plan,
                                                               const FTrainDSAThdAttentionIndicesArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanDestroy(FTrainDSAThdAttentionIndicesPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanGetPrimsCount(FTrainDSAThdAttentionIndicesPlan plan,
                                                                      uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanGetPrimName(FTrainDSAThdAttentionIndicesPlan plan,
                                                                    uint32_t index, const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanGetPrimWs(FTrainDSAThdAttentionIndicesPlan plan, uint32_t index,
                                                                  uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSAThdAttentionIndicesPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSAThdAttentionIndicesPlanExecutePrim(FTrainDSAThdAttentionIndicesPlan plan,
                                                                    uint32_t index, void* workspace,
                                                                    uint64_t workspace_bytes, hipStream_t stream);

/**
 * @brief Parameters of one compactify call.
 *
 * Every Tensor is contiguous row-major. The three Tensors must not overlap.
 */
typedef struct {
    /** (n_rows,topk) in INT32. */
    FTrainTensor indices;
    /** (n_rows,topk) in INT32. */
    FTrainTensor output;
    /** (n_rows) in INT32. */
    FTrainTensor topk_length;
} FTrainDSACompactifyArgs;

typedef struct FTrainDSACompactifyPlanStruct* FTrainDSACompactifyPlan;

/**
 * @brief Creates a compactify Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSACompactifyPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanCreate(FTrainDSACompactifyPlan* plan,
                                                      const FTrainDSACompactifyArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanDestroy(FTrainDSACompactifyPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanGetPrimsCount(FTrainDSACompactifyPlan plan, uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanGetPrimName(FTrainDSACompactifyPlan plan, uint32_t index,
                                                           const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanGetPrimWs(FTrainDSACompactifyPlan plan, uint32_t index, uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSACompactifyPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACompactifyPlanExecutePrim(FTrainDSACompactifyPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           hipStream_t stream);

/**
 * @brief Parameters of one CSA compressor forward call.
 *
 * Every Tensor is contiguous row-major.
 */
typedef struct {
    /** (T,coff*head_dim) in BF16. */
    FTrainTensor kv;
    /** (T,coff*head_dim) in BF16. */
    FTrainTensor score;
    /** (ratio,coff*head_dim) in FP32. */
    FTrainTensor ape;
    /** INT32 (B+1), a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens;
    /** INT32 (B+1), a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens_comp;
    /** (total_comp,head_dim) in BF16. */
    FTrainTensor compressed;
    /** At least 1. */
    int64_t ratio;
    /** At least 1. */
    int64_t head_dim;
    /** At least 1. */
    int64_t coff;
    /** Non-negative. */
    int64_t total_comp;
} FTrainDSACSACompressorFwdArgs;

typedef struct FTrainDSACSACompressorFwdPlanStruct* FTrainDSACSACompressorFwdPlan;

/**
 * @brief Creates a CSA compressor forward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSACSACompressorFwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanCreate(FTrainDSACSACompressorFwdPlan* plan,
                                                            const FTrainDSACSACompressorFwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanDestroy(FTrainDSACSACompressorFwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanGetPrimsCount(FTrainDSACSACompressorFwdPlan plan, uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanGetPrimName(FTrainDSACSACompressorFwdPlan plan, uint32_t index,
                                                                 const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanGetPrimWs(FTrainDSACSACompressorFwdPlan plan, uint32_t index,
                                                               uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSACSACompressorFwdPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACSACompressorFwdPlanExecutePrim(FTrainDSACSACompressorFwdPlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 hipStream_t stream);

/**
 * @brief Parameters of one CSA compressor backward call.
 *
 * Every Tensor is contiguous row-major.
 */
typedef struct {
    /** (T,coff*head_dim) in BF16. */
    FTrainTensor kv;
    /** (T,coff*head_dim) in BF16. */
    FTrainTensor score;
    /** (ratio,coff*head_dim) in FP32. */
    FTrainTensor ape;
    /** INT32 (B+1), a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens;
    /** INT32 (B+1), a cumulative prefix with both endpoints. */
    FTrainTensor cu_seqlens_comp;
    /** As the forward call's compressed. */
    FTrainTensor grad_compressed;
    /** As kv. */
    FTrainTensor grad_kv;
    /** As score. */
    FTrainTensor grad_score;
    /** As ape. */
    FTrainTensor grad_ape;
    /** At least 1. */
    int64_t ratio;
    /** At least 1. */
    int64_t head_dim;
    /** At least 1. */
    int64_t coff;
} FTrainDSACSACompressorBwdArgs;

typedef struct FTrainDSACSACompressorBwdPlanStruct* FTrainDSACSACompressorBwdPlan;

/**
 * @brief Creates a CSA compressor backward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainDSACSACompressorBwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanCreate(FTrainDSACSACompressorBwdPlan* plan,
                                                            const FTrainDSACSACompressorBwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanDestroy(FTrainDSACSACompressorBwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanGetPrimsCount(FTrainDSACSACompressorBwdPlan plan, uint32_t* count);

/**
 * @brief Returns the name of one Primitive of a Plan.
 *
 * The name identifies the implementation. The returned pointer is owned by
 * the Plan and stays valid until the Plan is destroyed.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param name Non-null output pointer that receives the name. It is
 * unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanGetPrimName(FTrainDSACSACompressorBwdPlan plan, uint32_t index,
                                                                 const char** name);

/**
 * @brief Returns the workspace one Primitive of a Plan requires.
 *
 * @param plan Plan to query.
 * @param index Index of the Primitive within the Plan.
 * @param bytes Non-null output pointer that receives the required size in
 * bytes. It is unchanged on failure.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range;
 * otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanGetPrimWs(FTrainDSACSACompressorBwdPlan plan, uint32_t index,
                                                               uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainDSACSACompressorBwdPlanGetPrimWs() for the same index. A non-null workspace
 * is required when that value is nonzero.
 *
 * This function does not synchronize stream. Any submitted work is
 * asynchronous. The Plan, every referenced Tensor memory region, and the
 * workspace must remain valid until that work completes. The caller must
 * externally synchronize concurrent executions of the same Plan.
 *
 * @param plan Plan to execute.
 * @param index Index of the Primitive to execute.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when index is out of range or the
 * workspace is insufficient; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainDSACSACompressorBwdPlanExecutePrim(FTrainDSACSACompressorBwdPlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif
