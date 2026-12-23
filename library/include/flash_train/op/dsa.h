// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_H_
#define FTRAIN_DSA_H_

#include <flash_train/common.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Parameters of one Indexer forward call.
 *
 * Every Tensor is contiguous row-major. q, k and w produce scores.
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
 * support the parameters: the generic one comes first, at index 0, and the
 * optimized one, when the Plan has it, is at index 1.
 * ftrainDSAIndexerFwdPlanGetPrimsCount() reports how many there are, which
 * may be none.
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

#ifdef __cplusplus
}
#endif

#endif
