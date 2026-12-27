// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_GDN_H_
#define FTRAIN_GDN_H_

#include <stdbool.h>

#include <flash_train/common.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Parameters of one GDN forward call.
 *
 * Every Tensor is contiguous row-major. q, k, v, g and beta produce out, and the final state ht when the call asks for it.
 */
typedef struct {
    /** (B,S,H,K). */
    FTrainTensor q;
    /** (B,S,H,K). */
    FTrainTensor k;
    /** (B,S,HV,V). */
    FTrainTensor v;
    /** (B,S,HV) in FP32: each token's log decay. */
    FTrainTensor g;
    /** (B,S,HV) in FP32. */
    FTrainTensor beta;
    /** (B,HV,K,V) in FP32; null when the call has no initial state. */
    const FTrainTensor* h0;
    /** (B,S,HV,V). */
    FTrainTensor out;
    /** (B,HV,K,V) in FP32; null when the call does not produce the final state. */
    const FTrainTensor* ht;
    /** Finite and positive. */
    float scale;
} FTrainGDNGdnForwardArgs;

typedef struct FTrainGDNGdnForwardPlanStruct* FTrainGDNGdnForwardPlan;

/**
 * @brief Creates a GDN forward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainGDNGdnForwardPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainGDNGdnForwardPlanCreate(FTrainGDNGdnForwardPlan* plan,
                                                      const FTrainGDNGdnForwardArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainGDNGdnForwardPlanDestroy(FTrainGDNGdnForwardPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainGDNGdnForwardPlanGetPrimsCount(FTrainGDNGdnForwardPlan plan, uint32_t* count);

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
FTRAIN_API FTrainStatus ftrainGDNGdnForwardPlanGetPrimName(FTrainGDNGdnForwardPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainGDNGdnForwardPlanGetPrimWs(FTrainGDNGdnForwardPlan plan, uint32_t index, uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainGDNGdnForwardPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainGDNGdnForwardPlanExecutePrim(FTrainGDNGdnForwardPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           hipStream_t stream);

/**
 * @brief Parameters of one GDN backward call.
 *
 * Every Tensor is contiguous row-major. grad_output, q, k, v, g and beta produce the gradients, and dh0 when the call asks for it.
 */
typedef struct {
    /** (B,S,H,K). */
    FTrainTensor q;
    /** (B,S,H,K). */
    FTrainTensor k;
    /** (B,S,HV,V). */
    FTrainTensor v;
    /** (B,S,HV) in FP32. */
    FTrainTensor g;
    /** (B,S,HV) in FP32. */
    FTrainTensor beta;
    /** (B,S,HV,V). */
    FTrainTensor grad_output;
    /** (B,HV,K,V) in FP32; null when the forward had no initial state. */
    const FTrainTensor* h0;
    /** (B,HV,K,V) in FP32; null when the final state takes no gradient. */
    const FTrainTensor* dht;
    /** (B,S,H,K). */
    FTrainTensor dq;
    /** (B,S,H,K). */
    FTrainTensor dk;
    /** (B,S,HV,V). */
    FTrainTensor dv;
    /** (B,S,HV) in FP32. */
    FTrainTensor dg;
    /** (B,S,HV) in FP32. */
    FTrainTensor dbeta;
    /** (B,HV,K,V) in FP32; null when the call does not produce it. */
    const FTrainTensor* dh0;
    /** Finite and positive. */
    float scale;
} FTrainGDNGdnBackwardArgs;

typedef struct FTrainGDNGdnBackwardPlanStruct* FTrainGDNGdnBackwardPlan;

/**
 * @brief Creates a GDN backward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainGDNGdnBackwardPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainGDNGdnBackwardPlanCreate(FTrainGDNGdnBackwardPlan* plan,
                                                       const FTrainGDNGdnBackwardArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainGDNGdnBackwardPlanDestroy(FTrainGDNGdnBackwardPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainGDNGdnBackwardPlanGetPrimsCount(FTrainGDNGdnBackwardPlan plan, uint32_t* count);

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
FTRAIN_API FTrainStatus ftrainGDNGdnBackwardPlanGetPrimName(FTrainGDNGdnBackwardPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainGDNGdnBackwardPlanGetPrimWs(FTrainGDNGdnBackwardPlan plan, uint32_t index,
                                                          uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainGDNGdnBackwardPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainGDNGdnBackwardPlanExecutePrim(FTrainGDNGdnBackwardPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream);

/**
 * @brief Parameters of one GDN2 forward call.
 *
 * Every Tensor is contiguous row-major. q, k, v, g, b and w produce out, without state ports.
 */
typedef struct {
    /** (B,S,H,K). */
    FTrainTensor q;
    /** (B,S,H,K). */
    FTrainTensor k;
    /** (B,S,HV,V). */
    FTrainTensor v;
    /** (B,S,HV,K) in FP32: each channel's log decay. */
    FTrainTensor g;
    /** (B,S,HV,K) in FP32: the erase gate. */
    FTrainTensor b;
    /** (B,S,HV,V) in FP32: the write gate. */
    FTrainTensor w;
    /** (B,S,HV,V). */
    FTrainTensor out;
    /** Finite and positive. */
    float scale;
} FTrainGDNGdn2ForwardArgs;

typedef struct FTrainGDNGdn2ForwardPlanStruct* FTrainGDNGdn2ForwardPlan;

/**
 * @brief Creates a GDN2 forward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainGDNGdn2ForwardPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainGDNGdn2ForwardPlanCreate(FTrainGDNGdn2ForwardPlan* plan,
                                                       const FTrainGDNGdn2ForwardArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainGDNGdn2ForwardPlanDestroy(FTrainGDNGdn2ForwardPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainGDNGdn2ForwardPlanGetPrimsCount(FTrainGDNGdn2ForwardPlan plan, uint32_t* count);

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
FTRAIN_API FTrainStatus ftrainGDNGdn2ForwardPlanGetPrimName(FTrainGDNGdn2ForwardPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainGDNGdn2ForwardPlanGetPrimWs(FTrainGDNGdn2ForwardPlan plan, uint32_t index,
                                                          uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainGDNGdn2ForwardPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainGDNGdn2ForwardPlanExecutePrim(FTrainGDNGdn2ForwardPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream);

/**
 * @brief Parameters of one GDN2 backward call.
 *
 * Every Tensor is contiguous row-major. grad_output, q, k, v, g, b and w produce the gradients, without state ports.
 */
typedef struct {
    /** (B,S,H,K). */
    FTrainTensor q;
    /** (B,S,H,K). */
    FTrainTensor k;
    /** (B,S,HV,V). */
    FTrainTensor v;
    /** (B,S,HV,K) in FP32. */
    FTrainTensor g;
    /** (B,S,HV,K) in FP32. */
    FTrainTensor b;
    /** (B,S,HV,V) in FP32. */
    FTrainTensor w;
    /** (B,S,HV,V). */
    FTrainTensor grad_output;
    /** (B,S,H,K). */
    FTrainTensor dq;
    /** (B,S,H,K). */
    FTrainTensor dk;
    /** (B,S,HV,V). */
    FTrainTensor dv;
    /** (B,S,HV,K) in FP32. */
    FTrainTensor dg;
    /** (B,S,HV,K). */
    FTrainTensor db;
    /** (B,S,HV,V). */
    FTrainTensor dw;
    /** Finite and positive. */
    float scale;
} FTrainGDNGdn2BackwardArgs;

typedef struct FTrainGDNGdn2BackwardPlanStruct* FTrainGDNGdn2BackwardPlan;

/**
 * @brief Creates a GDN2 backward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainGDNGdn2BackwardPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainGDNGdn2BackwardPlanCreate(FTrainGDNGdn2BackwardPlan* plan,
                                                        const FTrainGDNGdn2BackwardArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainGDNGdn2BackwardPlanDestroy(FTrainGDNGdn2BackwardPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainGDNGdn2BackwardPlanGetPrimsCount(FTrainGDNGdn2BackwardPlan plan, uint32_t* count);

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
FTRAIN_API FTrainStatus ftrainGDNGdn2BackwardPlanGetPrimName(FTrainGDNGdn2BackwardPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainGDNGdn2BackwardPlanGetPrimWs(FTrainGDNGdn2BackwardPlan plan, uint32_t index,
                                                           uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainGDNGdn2BackwardPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainGDNGdn2BackwardPlanExecutePrim(FTrainGDNGdn2BackwardPlan plan, uint32_t index,
                                                             void* workspace, uint64_t workspace_bytes,
                                                             hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif
