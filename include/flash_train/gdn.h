// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FLASH_TRAIN_GDN_H_
#define FTRAIN_FLASH_TRAIN_GDN_H_

#include <flash_train/common.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Executes one GDN forward with the recommended Primitive.
 *
 * State views are [B,HV,K,V] fp32 when present, or rank-four zero-element
 * views when absent: any single dimension being zero is sufficient to signal
 * absence (the total element count is what is checked), so the other three
 * dimensions of an absent view carry no meaning and are never read or
 * validated -- callers may put any values there.
 *
 * @param q Device [B,S,H,K] bf16 input Tensor.
 * @param k Device [B,S,H,K] bf16 input Tensor.
 * @param v Device [B,S,HV,V] bf16 input Tensor.
 * @param g Device [B,S,HV] fp32 per-token log-decay Tensor.
 * @param beta Device [B,S,HV] fp32 Tensor.
 * @param h0 Device [B,HV,K,V] fp32 initial-state Tensor; its memory may be null.
 * @param out Device [B,S,HV,V] bf16 output Tensor.
 * @param ht Device [B,HV,K,V] fp32 final-state Tensor; its memory may be null.
 * @param scale Scaling factor applied to the output.
 * @param workspace Workspace address.
 * @param workspace_bytes Size of workspace in bytes.
 * @param stream Stream used for execution.
 * @return The status of the operation.
 */
FTRAIN_API FTrainStatus ftrainGdnForward(FTrainStorageView q, FTrainStorageView k, FTrainStorageView v,
                                        FTrainStorageView g, FTrainStorageView beta, FTrainStorageView h0,
                                        FTrainStorageView out, FTrainStorageView ht, float scale, void* workspace,
                                        uint64_t workspace_bytes, FTrainStream stream);
/** @brief Executes one GDN backward. h0, dht and dh0 follow the same external state layout. */
FTRAIN_API FTrainStatus ftrainGdnBackward(FTrainStorageView q, FTrainStorageView k, FTrainStorageView v,
                                         FTrainStorageView g, FTrainStorageView beta, FTrainStorageView do_,
                                         FTrainStorageView h0, FTrainStorageView dht, FTrainStorageView dq,
                                         FTrainStorageView dk, FTrainStorageView dv, FTrainStorageView dg,
                                         FTrainStorageView dbeta, FTrainStorageView dh0, float scale, void* workspace,
                                         uint64_t workspace_bytes, FTrainStream stream);
/** @brief Executes one GDN2 forward, without state ports. The public chunk length is fixed to 64. */
FTRAIN_API FTrainStatus ftrainGdn2Forward(FTrainStorageView q, FTrainStorageView k, FTrainStorageView v,
                                         FTrainStorageView g, FTrainStorageView b, FTrainStorageView w,
                                         FTrainStorageView out, float scale, void* workspace,
                                         uint64_t workspace_bytes, FTrainStream stream);
/** @brief Executes one GDN2 backward, without state ports. The public chunk length is fixed to 64. */
FTRAIN_API FTrainStatus ftrainGdn2Backward(FTrainStorageView q, FTrainStorageView k, FTrainStorageView v,
                                          FTrainStorageView g, FTrainStorageView b, FTrainStorageView w,
                                          FTrainStorageView do_, FTrainStorageView dq, FTrainStorageView dk,
                                          FTrainStorageView dv, FTrainStorageView dg, FTrainStorageView db,
                                          FTrainStorageView dw, float scale, void* workspace,
                                          uint64_t workspace_bytes, FTrainStream stream);

/** @brief Returns the workspace bytes the recommended GDN forward Primitive needs. The scale
 * and the tensor contents do not affect the size. */
FTRAIN_API FTrainStatus ftrainGdnForwardGetWorkspaceBytes(FTrainStorageView q, FTrainStorageView k,
                                                          FTrainStorageView v, FTrainStorageView g,
                                                          FTrainStorageView beta, FTrainStorageView h0,
                                                          FTrainStorageView out, FTrainStorageView ht,
                                                          float scale, uint64_t* workspace_bytes);

/** @brief Returns the workspace bytes the recommended GDN backward Primitive needs. */
FTRAIN_API FTrainStatus ftrainGdnBackwardGetWorkspaceBytes(FTrainStorageView q, FTrainStorageView k,
                                                           FTrainStorageView v, FTrainStorageView g,
                                                           FTrainStorageView beta, FTrainStorageView do_,
                                                           FTrainStorageView h0, FTrainStorageView dht,
                                                           FTrainStorageView dq, FTrainStorageView dk,
                                                           FTrainStorageView dv, FTrainStorageView dg,
                                                           FTrainStorageView dbeta, FTrainStorageView dh0,
                                                           float scale, uint64_t* workspace_bytes);

/** @brief Returns the workspace bytes the recommended GDN2 forward Primitive needs. */
FTRAIN_API FTrainStatus ftrainGdn2ForwardGetWorkspaceBytes(FTrainStorageView q, FTrainStorageView k,
                                                           FTrainStorageView v, FTrainStorageView g,
                                                           FTrainStorageView b, FTrainStorageView w,
                                                           FTrainStorageView out, float scale,
                                                           uint64_t* workspace_bytes);

/** @brief Returns the workspace bytes the recommended GDN2 backward Primitive needs. */
FTRAIN_API FTrainStatus ftrainGdn2BackwardGetWorkspaceBytes(FTrainStorageView q, FTrainStorageView k,
                                                            FTrainStorageView v, FTrainStorageView g,
                                                            FTrainStorageView b, FTrainStorageView w,
                                                            FTrainStorageView do_, FTrainStorageView dq,
                                                            FTrainStorageView dk, FTrainStorageView dv,
                                                            FTrainStorageView dg, FTrainStorageView db,
                                                            FTrainStorageView dw, float scale,
                                                            uint64_t* workspace_bytes);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // FTRAIN_FLASH_TRAIN_GDN_H_
