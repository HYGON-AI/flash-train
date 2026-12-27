// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_H_
#define FTRAIN_MHC_H_

#include <stdbool.h>

#include <flash_train/common.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Parameters of one H-aggregate forward call.
 *
 * Every Tensor is contiguous row-major. x and h_pre produce aggregated.
 */
typedef struct {
    /** (S,B,N,C). */
    FTrainTensor x;
    /** (S,B,N). */
    FTrainTensor h_pre;
    /** (S,B,C). */
    FTrainTensor aggregated;
} FTrainMHCHAggregateFwdArgs;

typedef struct FTrainMHCHAggregateFwdPlanStruct* FTrainMHCHAggregateFwdPlan;

/**
 * @brief Creates an H-aggregate forward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainMHCHAggregateFwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCHAggregateFwdPlanCreate(FTrainMHCHAggregateFwdPlan* plan,
                                                         const FTrainMHCHAggregateFwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCHAggregateFwdPlanDestroy(FTrainMHCHAggregateFwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCHAggregateFwdPlanGetPrimsCount(FTrainMHCHAggregateFwdPlan plan, uint32_t* count);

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
FTRAIN_API FTrainStatus ftrainMHCHAggregateFwdPlanGetPrimName(FTrainMHCHAggregateFwdPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainMHCHAggregateFwdPlanGetPrimWs(FTrainMHCHAggregateFwdPlan plan, uint32_t index,
                                                            uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainMHCHAggregateFwdPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainMHCHAggregateFwdPlanExecutePrim(FTrainMHCHAggregateFwdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              hipStream_t stream);

/**
 * @brief Parameters of one H-aggregate backward call.
 *
 * Every Tensor is contiguous row-major. grad_aggregated, x and h_pre produce grad_x and grad_h_pre.
 */
typedef struct {
    /** (S,B,C). */
    FTrainTensor grad_aggregated;
    /** (S,B,N,C). */
    FTrainTensor x;
    /** (S,B,N). */
    FTrainTensor h_pre;
    /** (S,B,N,C). */
    FTrainTensor grad_x;
    /** (S,B,N). */
    FTrainTensor grad_h_pre;
} FTrainMHCHAggregateBwdArgs;

typedef struct FTrainMHCHAggregateBwdPlanStruct* FTrainMHCHAggregateBwdPlan;

/**
 * @brief Creates an H-aggregate backward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainMHCHAggregateBwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCHAggregateBwdPlanCreate(FTrainMHCHAggregateBwdPlan* plan,
                                                         const FTrainMHCHAggregateBwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCHAggregateBwdPlanDestroy(FTrainMHCHAggregateBwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCHAggregateBwdPlanGetPrimsCount(FTrainMHCHAggregateBwdPlan plan, uint32_t* count);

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
FTRAIN_API FTrainStatus ftrainMHCHAggregateBwdPlanGetPrimName(FTrainMHCHAggregateBwdPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainMHCHAggregateBwdPlanGetPrimWs(FTrainMHCHAggregateBwdPlan plan, uint32_t index,
                                                            uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainMHCHAggregateBwdPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainMHCHAggregateBwdPlanExecutePrim(FTrainMHCHAggregateBwdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              hipStream_t stream);

/**
 * @brief Parameters of one H-post BDA forward call.
 *
 * Every Tensor is contiguous row-major. h_res, residual, h_post, x and bias produce output.
 */
typedef struct {
    /** (S,B,N,N). */
    FTrainTensor h_res;
    /** (S,B,N,C). */
    FTrainTensor residual;
    /** (S,B,N). */
    FTrainTensor h_post;
    /** (S,B,C). */
    FTrainTensor x;
    /** (C) in FP32; null when the call has no bias. */
    const FTrainTensor* bias;
    /** (S,B,N,C). */
    FTrainTensor output;
} FTrainMHCHPostBdaFwdArgs;

typedef struct FTrainMHCHPostBdaFwdPlanStruct* FTrainMHCHPostBdaFwdPlan;

/**
 * @brief Creates an H-post BDA forward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainMHCHPostBdaFwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCHPostBdaFwdPlanCreate(FTrainMHCHPostBdaFwdPlan* plan,
                                                       const FTrainMHCHPostBdaFwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCHPostBdaFwdPlanDestroy(FTrainMHCHPostBdaFwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCHPostBdaFwdPlanGetPrimsCount(FTrainMHCHPostBdaFwdPlan plan, uint32_t* count);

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
FTRAIN_API FTrainStatus ftrainMHCHPostBdaFwdPlanGetPrimName(FTrainMHCHPostBdaFwdPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainMHCHPostBdaFwdPlanGetPrimWs(FTrainMHCHPostBdaFwdPlan plan, uint32_t index,
                                                          uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainMHCHPostBdaFwdPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainMHCHPostBdaFwdPlanExecutePrim(FTrainMHCHPostBdaFwdPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream);

/**
 * @brief Parameters of one H-post BDA backward call.
 *
 * Every Tensor is contiguous row-major. grad_output, residual, x, bias, h_res and h_post produce the gradients.
 */
typedef struct {
    /** (S,B,N,C). */
    FTrainTensor grad_output;
    /** (S,B,N,C). */
    FTrainTensor residual;
    /** (S,B,C). */
    FTrainTensor x;
    /** (C) in FP32; null when the call has no bias. */
    const FTrainTensor* bias;
    /** (S,B,N,N). */
    FTrainTensor h_res;
    /** (S,B,N). */
    FTrainTensor h_post;
    /** (S,B,N,C). */
    FTrainTensor grad_residual;
    /** (S,B,C). */
    FTrainTensor grad_x;
    /** (S,B,N,N). */
    FTrainTensor grad_h_res;
    /** (S,B,N). */
    FTrainTensor grad_h_post;
    /** (C); null when the call does not produce it. */
    const FTrainTensor* grad_bias;
} FTrainMHCHPostBdaBwdArgs;

typedef struct FTrainMHCHPostBdaBwdPlanStruct* FTrainMHCHPostBdaBwdPlan;

/**
 * @brief Creates an H-post BDA backward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainMHCHPostBdaBwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCHPostBdaBwdPlanCreate(FTrainMHCHPostBdaBwdPlan* plan,
                                                       const FTrainMHCHPostBdaBwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCHPostBdaBwdPlanDestroy(FTrainMHCHPostBdaBwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCHPostBdaBwdPlanGetPrimsCount(FTrainMHCHPostBdaBwdPlan plan, uint32_t* count);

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
FTRAIN_API FTrainStatus ftrainMHCHPostBdaBwdPlanGetPrimName(FTrainMHCHPostBdaBwdPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainMHCHPostBdaBwdPlanGetPrimWs(FTrainMHCHPostBdaBwdPlan plan, uint32_t index,
                                                          uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainMHCHPostBdaBwdPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainMHCHPostBdaBwdPlanExecutePrim(FTrainMHCHPostBdaBwdPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream);

/**
 * @brief Parameters of one projection RMS forward call.
 *
 * Every Tensor is contiguous row-major. x and weight produce proj and r.
 */
typedef struct {
    /** (M,K). */
    FTrainTensor x;
    /** (N,K). */
    FTrainTensor weight;
    /** (M,N). */
    FTrainTensor proj;
    /** (M,1). */
    FTrainTensor r;
    /** Finite and positive. */
    float eps;
} FTrainMHCProjRmsFwdArgs;

typedef struct FTrainMHCProjRmsFwdPlanStruct* FTrainMHCProjRmsFwdPlan;

/**
 * @brief Creates a projection RMS forward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainMHCProjRmsFwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCProjRmsFwdPlanCreate(FTrainMHCProjRmsFwdPlan* plan,
                                                      const FTrainMHCProjRmsFwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCProjRmsFwdPlanDestroy(FTrainMHCProjRmsFwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCProjRmsFwdPlanGetPrimsCount(FTrainMHCProjRmsFwdPlan plan, uint32_t* count);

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
FTRAIN_API FTrainStatus ftrainMHCProjRmsFwdPlanGetPrimName(FTrainMHCProjRmsFwdPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainMHCProjRmsFwdPlanGetPrimWs(FTrainMHCProjRmsFwdPlan plan, uint32_t index, uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainMHCProjRmsFwdPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainMHCProjRmsFwdPlanExecutePrim(FTrainMHCProjRmsFwdPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           hipStream_t stream);

/**
 * @brief Parameters of one projection RMS backward call.
 *
 * Every Tensor is contiguous row-major. the gradients of x and weight from grad_proj and grad_r.
 */
typedef struct {
    /** (M,N). */
    FTrainTensor grad_proj;
    /** (M,1). */
    FTrainTensor grad_r;
    /** (M,K). */
    FTrainTensor x;
    /** (N,K). */
    FTrainTensor weight;
    /** (M,1). */
    FTrainTensor r;
    /** (M,K). */
    FTrainTensor grad_x;
    /** (N,K). */
    FTrainTensor grad_weight;
    /** Finite and positive. */
    float eps;
} FTrainMHCProjRmsBwdArgs;

typedef struct FTrainMHCProjRmsBwdPlanStruct* FTrainMHCProjRmsBwdPlan;

/**
 * @brief Creates a projection RMS backward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainMHCProjRmsBwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCProjRmsBwdPlanCreate(FTrainMHCProjRmsBwdPlan* plan,
                                                      const FTrainMHCProjRmsBwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCProjRmsBwdPlanDestroy(FTrainMHCProjRmsBwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCProjRmsBwdPlanGetPrimsCount(FTrainMHCProjRmsBwdPlan plan, uint32_t* count);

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
FTRAIN_API FTrainStatus ftrainMHCProjRmsBwdPlanGetPrimName(FTrainMHCProjRmsBwdPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainMHCProjRmsBwdPlanGetPrimWs(FTrainMHCProjRmsBwdPlan plan, uint32_t index, uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainMHCProjRmsBwdPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainMHCProjRmsBwdPlanExecutePrim(FTrainMHCProjRmsBwdPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           hipStream_t stream);

/**
 * @brief Parameters of one projection RMS and compute-H forward call.
 *
 * Every Tensor is contiguous row-major. x, weight, the alphas and bias produce h_pre, h_post, h_res, r and proj.
 */
typedef struct {
    /** (M,K). */
    FTrainTensor x;
    /** (N,K). */
    FTrainTensor weight;
    /** (1): a scalar in FP32. */
    FTrainTensor alpha_pre;
    /** (1): a scalar in FP32. */
    FTrainTensor alpha_post;
    /** (1): a scalar in FP32. */
    FTrainTensor alpha_res;
    /** (N) in FP32. */
    FTrainTensor bias;
    /** (M,n). */
    FTrainTensor h_pre;
    /** (M,n). */
    FTrainTensor h_post;
    /** (M,N-2n). */
    FTrainTensor h_res;
    /** (M,1). */
    FTrainTensor r;
    /** (M,N). */
    FTrainTensor proj;
    /** At least 1, with 2*n below weight's first dimension. */
    int64_t n;
    /** Finite and positive. */
    float eps;
    /** Finite and non-negative. */
    float compute_h_eps;
} FTrainMHCProjRmsComputeHFwdArgs;

typedef struct FTrainMHCProjRmsComputeHFwdPlanStruct* FTrainMHCProjRmsComputeHFwdPlan;

/**
 * @brief Creates a projection RMS and compute-H forward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainMHCProjRmsComputeHFwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCProjRmsComputeHFwdPlanCreate(FTrainMHCProjRmsComputeHFwdPlan* plan,
                                                              const FTrainMHCProjRmsComputeHFwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCProjRmsComputeHFwdPlanDestroy(FTrainMHCProjRmsComputeHFwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCProjRmsComputeHFwdPlanGetPrimsCount(FTrainMHCProjRmsComputeHFwdPlan plan,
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
FTRAIN_API FTrainStatus ftrainMHCProjRmsComputeHFwdPlanGetPrimName(FTrainMHCProjRmsComputeHFwdPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainMHCProjRmsComputeHFwdPlanGetPrimWs(FTrainMHCProjRmsComputeHFwdPlan plan, uint32_t index,
                                                                 uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainMHCProjRmsComputeHFwdPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainMHCProjRmsComputeHFwdPlanExecutePrim(FTrainMHCProjRmsComputeHFwdPlan plan, uint32_t index,
                                                                   void* workspace, uint64_t workspace_bytes,
                                                                   hipStream_t stream);

/**
 * @brief Parameters of one projection RMS and compute-H backward call.
 *
 * Every Tensor is contiguous row-major. the gradients of x, weight, the alphas and bias from the h gradients and grad_r.
 */
typedef struct {
    /** (M,n). */
    FTrainTensor grad_h_pre;
    /** (M,n). */
    FTrainTensor grad_h_post;
    /** (M,N-2n). */
    FTrainTensor grad_h_res;
    /** (M,1). */
    FTrainTensor grad_r;
    /** (M,n). */
    FTrainTensor h_pre;
    /** (M,n). */
    FTrainTensor h_post;
    /** (M,N). */
    FTrainTensor proj;
    /** (M,1). */
    FTrainTensor r;
    /** (M,K). */
    FTrainTensor x;
    /** (N,K). */
    FTrainTensor weight;
    /** (1): a scalar in FP32. */
    FTrainTensor alpha_pre;
    /** (1): a scalar in FP32. */
    FTrainTensor alpha_post;
    /** (1): a scalar in FP32. */
    FTrainTensor alpha_res;
    /** (M,K). */
    FTrainTensor grad_x;
    /** (N,K). */
    FTrainTensor grad_weight;
    /** (3) in FP32. */
    FTrainTensor grad_alpha;
    /** (N) in FP32. */
    FTrainTensor grad_bias;
    /** At least 1, with 2*n below weight's first dimension. */
    int64_t n;
    /** Finite and positive. */
    float eps;
    /** Finite and non-negative. */
    float compute_h_eps;
} FTrainMHCProjRmsComputeHBwdArgs;

typedef struct FTrainMHCProjRmsComputeHBwdPlanStruct* FTrainMHCProjRmsComputeHBwdPlan;

/**
 * @brief Creates a projection RMS and compute-H backward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainMHCProjRmsComputeHBwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCProjRmsComputeHBwdPlanCreate(FTrainMHCProjRmsComputeHBwdPlan* plan,
                                                              const FTrainMHCProjRmsComputeHBwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCProjRmsComputeHBwdPlanDestroy(FTrainMHCProjRmsComputeHBwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCProjRmsComputeHBwdPlanGetPrimsCount(FTrainMHCProjRmsComputeHBwdPlan plan,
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
FTRAIN_API FTrainStatus ftrainMHCProjRmsComputeHBwdPlanGetPrimName(FTrainMHCProjRmsComputeHBwdPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainMHCProjRmsComputeHBwdPlanGetPrimWs(FTrainMHCProjRmsComputeHBwdPlan plan, uint32_t index,
                                                                 uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainMHCProjRmsComputeHBwdPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainMHCProjRmsComputeHBwdPlanExecutePrim(FTrainMHCProjRmsComputeHBwdPlan plan, uint32_t index,
                                                                   void* workspace, uint64_t workspace_bytes,
                                                                   hipStream_t stream);

/**
 * @brief Parameters of one Sinkhorn forward call.
 *
 * Every Tensor is contiguous row-major. logits produce output and m_init.
 */
typedef struct {
    /** (*,size,size): square matrices, of rank two or more. */
    FTrainTensor logits;
    /** As logits. */
    FTrainTensor output;
    /** (batch,size,size) in FP32: one matrix per logit matrix. */
    FTrainTensor m_init;
    /** Non-negative. */
    int64_t num_iterations;
    /** Finite and positive. */
    float eps;
} FTrainMHCSinkhornFwdArgs;

typedef struct FTrainMHCSinkhornFwdPlanStruct* FTrainMHCSinkhornFwdPlan;

/**
 * @brief Creates a Sinkhorn forward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainMHCSinkhornFwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCSinkhornFwdPlanCreate(FTrainMHCSinkhornFwdPlan* plan,
                                                       const FTrainMHCSinkhornFwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCSinkhornFwdPlanDestroy(FTrainMHCSinkhornFwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCSinkhornFwdPlanGetPrimsCount(FTrainMHCSinkhornFwdPlan plan, uint32_t* count);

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
FTRAIN_API FTrainStatus ftrainMHCSinkhornFwdPlanGetPrimName(FTrainMHCSinkhornFwdPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainMHCSinkhornFwdPlanGetPrimWs(FTrainMHCSinkhornFwdPlan plan, uint32_t index,
                                                          uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainMHCSinkhornFwdPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainMHCSinkhornFwdPlanExecutePrim(FTrainMHCSinkhornFwdPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream);

/**
 * @brief Parameters of one Sinkhorn backward call.
 *
 * Every Tensor is contiguous row-major. grad_output and m_init produce grad_logits.
 */
typedef struct {
    /** (*,size,size): square matrices, of rank two or more. */
    FTrainTensor grad_output;
    /** (batch,size,size) in FP32: one matrix per gradient matrix. */
    FTrainTensor m_init;
    /** As grad_output. */
    FTrainTensor grad_logits;
    /** Non-negative. */
    int64_t num_iterations;
    /** Finite and positive. */
    float eps;
} FTrainMHCSinkhornBwdArgs;

typedef struct FTrainMHCSinkhornBwdPlanStruct* FTrainMHCSinkhornBwdPlan;

/**
 * @brief Creates a Sinkhorn backward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainMHCSinkhornBwdPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCSinkhornBwdPlanCreate(FTrainMHCSinkhornBwdPlan* plan,
                                                       const FTrainMHCSinkhornBwdArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCSinkhornBwdPlanDestroy(FTrainMHCSinkhornBwdPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainMHCSinkhornBwdPlanGetPrimsCount(FTrainMHCSinkhornBwdPlan plan, uint32_t* count);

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
FTRAIN_API FTrainStatus ftrainMHCSinkhornBwdPlanGetPrimName(FTrainMHCSinkhornBwdPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainMHCSinkhornBwdPlanGetPrimWs(FTrainMHCSinkhornBwdPlan plan, uint32_t index,
                                                          uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainMHCSinkhornBwdPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainMHCSinkhornBwdPlanExecutePrim(FTrainMHCSinkhornBwdPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif
