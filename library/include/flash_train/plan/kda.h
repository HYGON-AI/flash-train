// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_KDA_H_
#define FTRAIN_KDA_H_

#include <stdbool.h>

#include <flash_train/common.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief The attributes of one KDA call.
 */
typedef struct {
    /** Finite and positive. */
    float scale;
    /** Negative with gate_in_kernel: the activated log decay's lower bound. */
    float lower_bound;
    /** Nonzero: g is the raw gate, activated inside as
     * lower_bound * sigmoid(exp(a_log) * (g + dt_bias)); zero: g is the per-token log decay. */
    int32_t gate_in_kernel;
    /** Nonzero: q and k are l2-normalized inside, with eps 1e-6. */
    int32_t l2norm_qk;
    /** The chunkwise context-parallel phase: 0 the whole call; 1 the preprocessing and a state-only
     * recurrence, without o; 2 that recurrence again with the value term zeroed, the transition matrix;
     * 3 the whole call again on the preprocessing the earlier phases left; 4 the preprocessing alone;
     * 6 phase 1 carrying the transition matrix as well, final_state holding [S_loc; M] as two states.
     * The phases that reuse a preprocessing read what the earlier phase left in the workspace and in
     * the outputs, so the caller keeps them alive and unchanged in between. */
    int32_t cp_phase;
} FTrainKDAAttributes;

/**
 * @brief Parameters of one KDA forward call.
 *
 * Packed THD layout: q, k, v, g and o are [T, H, K] and [T, H, V], with cu_seqlens splitting the T rows into
 * N independent sequences. KDA runs the delta rule on a state S [K, V] per head and sequence: S is scaled by
 * exp(g_t) per key channel, then updated by beta_t * k_t (v_t - S^T k_t)^T on the decayed state; o_t is
 * S^T (scale * q_t). Chunks are 64 rows each; every sequence starts on a chunk of its own.
 */
typedef struct {
    /** [T,H,K]. */
    FTrainTensor q;
    /** [T,H,K]. */
    FTrainTensor k;
    /** [T,H,V]. */
    FTrainTensor v;
    /** [T,H,K]: the raw gate in bf16 with gate_in_kernel, else the per-token log decay in FP32. */
    FTrainTensor g;
    /** [T,H] in FP32: the write weight, after its activation. */
    FTrainTensor beta;
    /** [H] in FP32; null without gate_in_kernel. */
    const FTrainTensor* a_log;
    /** H * K elements in FP32; null without gate_in_kernel. */
    const FTrainTensor* dt_bias;
    /** [N+1] in int32; null when the T rows are one sequence. */
    const FTrainTensor* cu_seqlens;
    /** [T,H,V]. */
    FTrainTensor o;
    /** [T,H] in FP32; null without l2norm_qk. */
    const FTrainTensor* q_rstd;
    /** [T,H] in FP32; null without l2norm_qk. */
    const FTrainTensor* k_rstd;
    /** [T,H,64] in bf16: each token's scores against its chunk, saved for the backward. */
    FTrainTensor aqk;
    /** [T,H,64] in bf16: each token's row of its chunk's inverse, saved for the backward. */
    FTrainTensor akk;
    /** [T,H,K] in bf16; null unless l2norm_qk and the call saves the normalized q. */
    const FTrainTensor* qn;
    /** [T,H,K] in bf16; null unless l2norm_qk and the call saves the normalized k. */
    const FTrainTensor* kn;
    /** ftrainKdaSavedHElements(T, H, N, cu_seqlens) elements in bf16; null when the call saves no recurrent state. Opaque: only the implementation that wrote it reads it. */
    const FTrainTensor* h;
    /** ftrainKdaStateElements(T, H, N, cu_seqlens) elements in bf16; null when the call saves no recurrent state, and never together with h. Opaque as h. */
    const FTrainTensor* state;
    /** [N,H,K,V] in FP32; null when every sequence starts from zero. */
    const FTrainTensor* initial_state;
    /** [N,H,K,V] in FP32, [2N,H,K,V] with cp_phase 6; null when the call produces no final state. */
    const FTrainTensor* final_state;
    /** The call's scale, gate, normalization and phase. */
    FTrainKDAAttributes attributes;
} FTrainKDAKdaForwardArgs;

typedef struct FTrainKDAKdaForwardPlanStruct* FTrainKDAKdaForwardPlan;

/**
 * @brief Creates a KDA forward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainKDAKdaForwardPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainKDAKdaForwardPlanCreate(FTrainKDAKdaForwardPlan* plan,
                                                      const FTrainKDAKdaForwardArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainKDAKdaForwardPlanDestroy(FTrainKDAKdaForwardPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainKDAKdaForwardPlanGetPrimsCount(FTrainKDAKdaForwardPlan plan, uint32_t* count);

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
FTRAIN_API FTrainStatus ftrainKDAKdaForwardPlanGetPrimName(FTrainKDAKdaForwardPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainKDAKdaForwardPlanGetPrimWs(FTrainKDAKdaForwardPlan plan, uint32_t index, uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainKDAKdaForwardPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainKDAKdaForwardPlanExecutePrim(FTrainKDAKdaForwardPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           hipStream_t stream);

/**
 * @brief Parameters of one KDA backward call.
 *
 * Packed THD layout, as the forward's. The gradients come out of the whole recurrence, whether or not the
 * forward's optional saved tensors qn, kn, h and state are given; q and k may be null only when qn and kn
 * are. dq, dk and dg also serve as scratch during the call and must not alias any input.
 */
typedef struct {
    /** [T,H,V]. */
    FTrainTensor grad_output;
    /** [T,H,K]; null when qn and kn are given. */
    const FTrainTensor* q;
    /** [T,H,K]; null when qn and kn are given. */
    const FTrainTensor* k;
    /** [T,H,V]. */
    FTrainTensor v;
    /** [T,H,K]: the forward's g. */
    FTrainTensor g;
    /** [T,H] in FP32. */
    FTrainTensor beta;
    /** [H] in FP32; null without gate_in_kernel. */
    const FTrainTensor* a_log;
    /** H * K elements in FP32; null without gate_in_kernel. */
    const FTrainTensor* dt_bias;
    /** [N+1] in int32; null when the T rows are one sequence. */
    const FTrainTensor* cu_seqlens;
    /** [T,H] in FP32; null without l2norm_qk. */
    const FTrainTensor* q_rstd;
    /** [T,H] in FP32; null without l2norm_qk. */
    const FTrainTensor* k_rstd;
    /** [T,H,64]: the forward's saved scores. */
    FTrainTensor aqk;
    /** [T,H,64]: the forward's saved inverse rows. */
    FTrainTensor akk;
    /** [T,H,K]; null unless the forward saved the normalized q. */
    const FTrainTensor* qn;
    /** [T,H,K]; null unless the forward saved the normalized k. */
    const FTrainTensor* kn;
    /** [T,H,K]. */
    FTrainTensor dq;
    /** [T,H,K]. */
    FTrainTensor dk;
    /** [T,H,V]. */
    FTrainTensor dv;
    /** [T,H,K], the forward's g's gradient in its dtype. */
    FTrainTensor dg;
    /** [T,H] in FP32. */
    FTrainTensor dbeta;
    /** [H] in FP32; null without gate_in_kernel. */
    const FTrainTensor* da_log;
    /** H * K elements in FP32; null without gate_in_kernel. */
    const FTrainTensor* ddt_bias;
    /** The forward's saved h; null when it saved none. */
    const FTrainTensor* h;
    /** The forward's saved state; null when it saved none, never with h. */
    const FTrainTensor* state;
    /** [N,H,K,V] in FP32: the forward's initial state; null when it started from zero. */
    const FTrainTensor* initial_state;
    /** [N,H,K,V] in FP32; null when the final state takes no gradient. */
    const FTrainTensor* dht;
    /** [N,H,K,V] in FP32; null when the call does not produce it. */
    const FTrainTensor* dh0;
    /** The call's scale, gate, normalization and phase. */
    FTrainKDAAttributes attributes;
} FTrainKDAKdaBackwardArgs;

typedef struct FTrainKDAKdaBackwardPlanStruct* FTrainKDAKdaBackwardPlan;

/**
 * @brief Creates a KDA backward Plan for one set of parameters.
 *
 * The Plan copies the parameters and does not own the Tensor memory, which
 * must stay valid until execution completes. It holds the Primitives that
 * support the parameters: the generic implementation comes first, at index 0,
 * and the others follow in their preference order.
 * ftrainKDAKdaBackwardPlanGetPrimsCount() reports how many there
 * are: at least one, since the generic implementation is always there.
 *
 * @param plan Non-null output pointer. On success, receives the created Plan.
 * It is unchanged on failure.
 * @param args Parameters of the call.
 * @return FTRAIN_STATUS_INVALID_ARGUMENT when plan or args is null, or the
 * parameters are inconsistent; otherwise, the status of the operation.
 */
FTRAIN_API FTrainStatus ftrainKDAKdaBackwardPlanCreate(FTrainKDAKdaBackwardPlan* plan,
                                                       const FTrainKDAKdaBackwardArgs* args);

/**
 * @brief Destroys a Plan.
 *
 * A null Plan is accepted and does nothing.
 *
 * @param plan Plan to destroy.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainKDAKdaBackwardPlanDestroy(FTrainKDAKdaBackwardPlan plan);

/**
 * @brief Returns the number of Primitives a Plan holds.
 *
 * @param plan Plan to query.
 * @param count Non-null output pointer that receives the count. It is
 * unchanged on failure.
 * @return Status of the operation.
 */
FTRAIN_API FTrainStatus ftrainKDAKdaBackwardPlanGetPrimsCount(FTrainKDAKdaBackwardPlan plan, uint32_t* count);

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
FTRAIN_API FTrainStatus ftrainKDAKdaBackwardPlanGetPrimName(FTrainKDAKdaBackwardPlan plan, uint32_t index,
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
FTRAIN_API FTrainStatus ftrainKDAKdaBackwardPlanGetPrimWs(FTrainKDAKdaBackwardPlan plan, uint32_t index,
                                                          uint64_t* bytes);

/**
 * @brief Executes one Primitive of a Plan on a stream.
 *
 * The workspace size must be at least the value returned by
 * ftrainKDAKdaBackwardPlanGetPrimWs() for the same index. A non-null workspace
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
FTRAIN_API FTrainStatus ftrainKDAKdaBackwardPlanExecutePrim(FTrainKDAKdaBackwardPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream);

/** @brief Chunks of the packed layout for T tokens and N sequences: T / 64 for one sequence of
 * T % 64 == 0 rows, else ceil(T / 64) + N.
 */
static inline int64_t ftrainKdaChunks(int64_t tokens, int64_t seqs, int has_cu_seqlens) {
    return (!has_cu_seqlens && tokens % 64 == 0) ? tokens / 64 : (tokens + 63) / 64 + (has_cu_seqlens ? seqs : 1);
}

/** @brief Element count of the optional KDA state port: H * ftrainKdaChunks(T, N) * 32768. */
static inline uint64_t ftrainKdaStateElements(int64_t tokens, int64_t heads, int64_t seqs, int has_cu_seqlens) {
    return (uint64_t)heads * (uint64_t)ftrainKdaChunks(tokens, seqs, has_cu_seqlens) * 32768u;
}

/** @brief Element count of the optional KDA h port: H * ftrainKdaChunks(T, N) * 16384. */
static inline uint64_t ftrainKdaSavedHElements(int64_t tokens, int64_t heads, int64_t seqs, int has_cu_seqlens) {
    return (uint64_t)heads * (uint64_t)ftrainKdaChunks(tokens, seqs, has_cu_seqlens) * 16384u;
}

#ifdef __cplusplus
}
#endif

#endif
