// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include "flash_train/logging.hpp"
#include "flash_train/common.hpp"
#include "flash_train/dsa/indexer_fwd.hpp"
#include "flash_train/dsa/indexer_fwd_thd.hpp"
#include "flash_train/dsa/dense_indexer_score.hpp"
#include "flash_train/dsa/dense_indexer_score_thd.hpp"
#include "flash_train/dsa/dense_attn_score.hpp"
#include "flash_train/dsa/dense_attn_score_thd.hpp"
#include "flash_train/dsa/sparse_indexer_predict.hpp"
#include "flash_train/dsa/sparse_attn_target.hpp"
#include "flash_train/dsa/sparse_attn_fwd.hpp"
#include "flash_train/dsa/sparse_attn_fwd_indexer.hpp"
#include "flash_train/dsa/sparse_attn_bwd.hpp"
#include "flash_train/dsa/indexer_bwd_sparse.hpp"
#include "flash_train/dsa/indexer_bwd_dense.hpp"
#include "flash_train/dsa/indexer_bwd_dense_thd.hpp"
#include "flash_train/dsa/indexer_topk.hpp"
#include "flash_train/dsa/thd_compressor_compact_fwd.hpp"
#include "flash_train/dsa/thd_compressor_compact_bwd.hpp"
#include "flash_train/dsa/thd_compressor_rank_row.hpp"
#include "flash_train/dsa/thd_attention_indices.hpp"
#include "flash_train/dsa/compactify.hpp"
#include "flash_train/dsa/csa_compressor_fwd.hpp"
#include "flash_train/dsa/csa_compressor_bwd.hpp"

namespace {

// The Primitive at index of a non-null Plan; throws when index is out of range.
template<typename Plan>
ftrain::Primitive& primitiveAt(Plan plan, uint32_t index, const char* function) {
    const auto& primitives = plan->getPrimitives();
    FTRAIN_REQUIRE(index < primitives.size(),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: index %u is out of range for %u primitives",
                   function,
                   index,
                   static_cast<unsigned>(primitives.size()));
    return *primitives[index];
}

}  // namespace

extern "C" FTrainStatus ftrainDSAIndexerFwdPlanCreate(FTrainDSAIndexerFwdPlan* plan,
                                                      const FTrainDSAIndexerFwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainDSAIndexerFwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSAIndexerFwdPlanCreate: q {%s} k {%s} w {%s} scores {%s} ratio %lld sm_scale %g",
                   args->q,
                   args->k,
                   args->w,
                   args->scores,
                   static_cast<long long>(args->ratio),
                   static_cast<double>(args->sm_scale));
        *plan = std::make_unique<FTrainDSAIndexerFwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdPlanDestroy(FTrainDSAIndexerFwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdPlanGetPrimsCount(FTrainDSAIndexerFwdPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdPlanGetPrimName(FTrainDSAIndexerFwdPlan plan, uint32_t index,
                                                           const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSAIndexerFwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdPlanGetPrimWs(FTrainDSAIndexerFwdPlan plan, uint32_t index,
                                                         uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(
            plan != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainDSAIndexerFwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSAIndexerFwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdPlanExecutePrim(FTrainDSAIndexerFwdPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSAIndexerFwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdThdPlanCreate(FTrainDSAIndexerFwdThdPlan* plan,
                                                         const FTrainDSAIndexerFwdThdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdThdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainDSAIndexerFwdThdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSAIndexerFwdThdPlanCreate: q {%s} k {%s} w {%s} cu_seqlens_q {%s} cu_seqlens_kv {%s} "
                   "q_causal_offsets {%s} scores {%s} ratio %lld sm_scale %g max_seqlen_kv %lld",
                   args->q,
                   args->k,
                   args->w,
                   args->cu_seqlens_q,
                   args->cu_seqlens_kv,
                   args->q_causal_offsets != nullptr ? *args->q_causal_offsets : FTrainTensor{},
                   args->scores,
                   static_cast<long long>(args->ratio),
                   static_cast<double>(args->sm_scale),
                   static_cast<long long>(args->max_seqlen_kv));
        *plan = std::make_unique<FTrainDSAIndexerFwdThdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdThdPlanDestroy(FTrainDSAIndexerFwdThdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdThdPlanGetPrimsCount(FTrainDSAIndexerFwdThdPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdThdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdThdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdThdPlanGetPrimName(FTrainDSAIndexerFwdThdPlan plan, uint32_t index,
                                                              const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdThdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdThdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSAIndexerFwdThdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdThdPlanGetPrimWs(FTrainDSAIndexerFwdThdPlan plan, uint32_t index,
                                                            uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdThdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdThdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSAIndexerFwdThdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerFwdThdPlanExecutePrim(FTrainDSAIndexerFwdThdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdThdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSAIndexerFwdThdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerFwdThdPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSADenseIndexerScorePlanCreate(FTrainDSADenseIndexerScorePlan* plan,
                                                             const FTrainDSADenseIndexerScoreArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScorePlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScorePlanCreate: args must not be null");
        FTRAIN_LOG(
            ftrain::log::Level::kInfo,
            "ftrainDSADenseIndexerScorePlanCreate: q {%s} k {%s} w {%s} out {%s} denom {%s} ratio %lld sm_scale %g",
            args->q,
            args->k,
            args->w,
            args->out,
            args->denom,
            static_cast<long long>(args->ratio),
            static_cast<double>(args->sm_scale));
        *plan = std::make_unique<FTrainDSADenseIndexerScorePlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSADenseIndexerScorePlanDestroy(FTrainDSADenseIndexerScorePlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSADenseIndexerScorePlanGetPrimsCount(FTrainDSADenseIndexerScorePlan plan,
                                                                    uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScorePlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScorePlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSADenseIndexerScorePlanGetPrimName(FTrainDSADenseIndexerScorePlan plan, uint32_t index,
                                                                  const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScorePlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScorePlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSADenseIndexerScorePlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSADenseIndexerScorePlanGetPrimWs(FTrainDSADenseIndexerScorePlan plan, uint32_t index,
                                                                uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScorePlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScorePlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSADenseIndexerScorePlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSADenseIndexerScorePlanExecutePrim(FTrainDSADenseIndexerScorePlan plan, uint32_t index,
                                                                  void* workspace, uint64_t workspace_bytes,
                                                                  hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScorePlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSADenseIndexerScorePlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScorePlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSADenseIndexerScoreThdPlanCreate(FTrainDSADenseIndexerScoreThdPlan* plan,
                                                                const FTrainDSADenseIndexerScoreThdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScoreThdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScoreThdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSADenseIndexerScoreThdPlanCreate: q {%s} k {%s} w {%s} cu_seqlens_q {%s} cu_seqlens_kv {%s} "
                   "q_causal_offsets {%s} out {%s} denom {%s} ratio %lld sm_scale %g max_seqlen_kv %lld",
                   args->q,
                   args->k,
                   args->w,
                   args->cu_seqlens_q,
                   args->cu_seqlens_kv,
                   args->q_causal_offsets != nullptr ? *args->q_causal_offsets : FTrainTensor{},
                   args->out,
                   args->denom,
                   static_cast<long long>(args->ratio),
                   static_cast<double>(args->sm_scale),
                   static_cast<long long>(args->max_seqlen_kv));
        *plan = std::make_unique<FTrainDSADenseIndexerScoreThdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSADenseIndexerScoreThdPlanDestroy(FTrainDSADenseIndexerScoreThdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSADenseIndexerScoreThdPlanGetPrimsCount(FTrainDSADenseIndexerScoreThdPlan plan,
                                                                       uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScoreThdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScoreThdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSADenseIndexerScoreThdPlanGetPrimName(FTrainDSADenseIndexerScoreThdPlan plan,
                                                                     uint32_t index, const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScoreThdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScoreThdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSADenseIndexerScoreThdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSADenseIndexerScoreThdPlanGetPrimWs(FTrainDSADenseIndexerScoreThdPlan plan,
                                                                   uint32_t index, uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScoreThdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScoreThdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSADenseIndexerScoreThdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSADenseIndexerScoreThdPlanExecutePrim(FTrainDSADenseIndexerScoreThdPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScoreThdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSADenseIndexerScoreThdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseIndexerScoreThdPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSADenseAttnScorePlanCreate(FTrainDSADenseAttnScorePlan* plan,
                                                          const FTrainDSADenseAttnScoreArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScorePlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScorePlanCreate: args must not be null");
        FTRAIN_LOG(
            ftrain::log::Level::kInfo,
            "ftrainDSADenseAttnScorePlanCreate: q {%s} k {%s} lse {%s} out {%s} denom {%s} ratio %lld softmax_scale %g",
            args->q,
            args->k,
            args->lse,
            args->out,
            args->denom,
            static_cast<long long>(args->ratio),
            static_cast<double>(args->softmax_scale));
        *plan = std::make_unique<FTrainDSADenseAttnScorePlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSADenseAttnScorePlanDestroy(FTrainDSADenseAttnScorePlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSADenseAttnScorePlanGetPrimsCount(FTrainDSADenseAttnScorePlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScorePlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScorePlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSADenseAttnScorePlanGetPrimName(FTrainDSADenseAttnScorePlan plan, uint32_t index,
                                                               const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScorePlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScorePlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSADenseAttnScorePlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSADenseAttnScorePlanGetPrimWs(FTrainDSADenseAttnScorePlan plan, uint32_t index,
                                                             uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScorePlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScorePlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSADenseAttnScorePlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSADenseAttnScorePlanExecutePrim(FTrainDSADenseAttnScorePlan plan, uint32_t index,
                                                               void* workspace, uint64_t workspace_bytes,
                                                               hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScorePlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSADenseAttnScorePlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScorePlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSADenseAttnScoreThdPlanCreate(FTrainDSADenseAttnScoreThdPlan* plan,
                                                             const FTrainDSADenseAttnScoreThdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScoreThdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScoreThdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSADenseAttnScoreThdPlanCreate: q {%s} k {%s} lse {%s} cu_seqlens_q {%s} cu_seqlens_kv {%s} "
                   "q_causal_offsets {%s} out {%s} denom {%s} ratio %lld softmax_scale %g max_seqlen_kv %lld",
                   args->q,
                   args->k,
                   args->lse,
                   args->cu_seqlens_q,
                   args->cu_seqlens_kv,
                   args->q_causal_offsets != nullptr ? *args->q_causal_offsets : FTrainTensor{},
                   args->out,
                   args->denom,
                   static_cast<long long>(args->ratio),
                   static_cast<double>(args->softmax_scale),
                   static_cast<long long>(args->max_seqlen_kv));
        *plan = std::make_unique<FTrainDSADenseAttnScoreThdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSADenseAttnScoreThdPlanDestroy(FTrainDSADenseAttnScoreThdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSADenseAttnScoreThdPlanGetPrimsCount(FTrainDSADenseAttnScoreThdPlan plan,
                                                                    uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScoreThdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScoreThdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSADenseAttnScoreThdPlanGetPrimName(FTrainDSADenseAttnScoreThdPlan plan, uint32_t index,
                                                                  const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScoreThdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScoreThdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSADenseAttnScoreThdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSADenseAttnScoreThdPlanGetPrimWs(FTrainDSADenseAttnScoreThdPlan plan, uint32_t index,
                                                                uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScoreThdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScoreThdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSADenseAttnScoreThdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSADenseAttnScoreThdPlanExecutePrim(FTrainDSADenseAttnScoreThdPlan plan, uint32_t index,
                                                                  void* workspace, uint64_t workspace_bytes,
                                                                  hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScoreThdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSADenseAttnScoreThdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSADenseAttnScoreThdPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSASparseIndexerPredictPlanCreate(FTrainDSASparseIndexerPredictPlan* plan,
                                                                const FTrainDSASparseIndexerPredictArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseIndexerPredictPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseIndexerPredictPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSASparseIndexerPredictPlanCreate: q {%s} k {%s} w {%s} topk_indices {%s} predict {%s} "
                   "sm_scale %g topk_indices_global %d",
                   args->q,
                   args->k,
                   args->w,
                   args->topk_indices,
                   args->predict,
                   static_cast<double>(args->sm_scale),
                   args->topk_indices_global ? 1 : 0);
        *plan = std::make_unique<FTrainDSASparseIndexerPredictPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSASparseIndexerPredictPlanDestroy(FTrainDSASparseIndexerPredictPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSASparseIndexerPredictPlanGetPrimsCount(FTrainDSASparseIndexerPredictPlan plan,
                                                                       uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseIndexerPredictPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseIndexerPredictPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSASparseIndexerPredictPlanGetPrimName(FTrainDSASparseIndexerPredictPlan plan,
                                                                     uint32_t index, const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseIndexerPredictPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseIndexerPredictPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSASparseIndexerPredictPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSASparseIndexerPredictPlanGetPrimWs(FTrainDSASparseIndexerPredictPlan plan,
                                                                   uint32_t index, uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseIndexerPredictPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseIndexerPredictPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSASparseIndexerPredictPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSASparseIndexerPredictPlanExecutePrim(FTrainDSASparseIndexerPredictPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseIndexerPredictPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSASparseIndexerPredictPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseIndexerPredictPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnTargetPlanCreate(FTrainDSASparseAttnTargetPlan* plan,
                                                            const FTrainDSASparseAttnTargetArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnTargetPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnTargetPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSASparseAttnTargetPlanCreate: q {%s} k {%s} lse {%s} topk_indices {%s} target {%s} "
                   "softmax_scale %g topk_indices_global %d topk_length {%s}",
                   args->q,
                   args->k,
                   args->lse,
                   args->topk_indices,
                   args->target,
                   static_cast<double>(args->softmax_scale),
                   args->topk_indices_global ? 1 : 0,
                   args->topk_length != nullptr ? *args->topk_length : FTrainTensor{});
        *plan = std::make_unique<FTrainDSASparseAttnTargetPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnTargetPlanDestroy(FTrainDSASparseAttnTargetPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSASparseAttnTargetPlanGetPrimsCount(FTrainDSASparseAttnTargetPlan plan,
                                                                   uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnTargetPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnTargetPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnTargetPlanGetPrimName(FTrainDSASparseAttnTargetPlan plan, uint32_t index,
                                                                 const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnTargetPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnTargetPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSASparseAttnTargetPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnTargetPlanGetPrimWs(FTrainDSASparseAttnTargetPlan plan, uint32_t index,
                                                               uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnTargetPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnTargetPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSASparseAttnTargetPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnTargetPlanExecutePrim(FTrainDSASparseAttnTargetPlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnTargetPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSASparseAttnTargetPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnTargetPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnFwdPlanCreate(FTrainDSASparseAttnFwdPlan* plan,
                                                         const FTrainDSASparseAttnFwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainDSASparseAttnFwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSASparseAttnFwdPlanCreate: q {%s} kv {%s} attn_sink {%s} topk_indices {%s} topk_length {%s} "
                   "out {%s} lse {%s} softmax_scale %g",
                   args->q,
                   args->kv,
                   args->attn_sink,
                   args->topk_indices,
                   args->topk_length != nullptr ? *args->topk_length : FTrainTensor{},
                   args->out,
                   args->lse,
                   static_cast<double>(args->softmax_scale));
        *plan = std::make_unique<FTrainDSASparseAttnFwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnFwdPlanDestroy(FTrainDSASparseAttnFwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSASparseAttnFwdPlanGetPrimsCount(FTrainDSASparseAttnFwdPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnFwdPlanGetPrimName(FTrainDSASparseAttnFwdPlan plan, uint32_t index,
                                                              const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSASparseAttnFwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnFwdPlanGetPrimWs(FTrainDSASparseAttnFwdPlan plan, uint32_t index,
                                                            uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSASparseAttnFwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnFwdPlanExecutePrim(FTrainDSASparseAttnFwdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSASparseAttnFwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnFwdIndexerPlanCreate(FTrainDSASparseAttnFwdIndexerPlan* plan,
                                                                const FTrainDSASparseAttnFwdIndexerArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdIndexerPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdIndexerPlanCreate: args must not be null");
        FTRAIN_LOG(
            ftrain::log::Level::kInfo,
            "ftrainDSASparseAttnFwdIndexerPlanCreate: q {%s} kv {%s} attn_sink {%s} topk_indices {%s} topk_length {%s} "
            "out {%s} max_logits {%s} lse {%s} lse_indexer {%s} softmax_scale %g indexer_topk %lld",
            args->q,
            args->kv,
            args->attn_sink,
            args->topk_indices,
            args->topk_length != nullptr ? *args->topk_length : FTrainTensor{},
            args->out,
            args->max_logits,
            args->lse,
            args->lse_indexer,
            static_cast<double>(args->softmax_scale),
            static_cast<long long>(args->indexer_topk));
        *plan = std::make_unique<FTrainDSASparseAttnFwdIndexerPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnFwdIndexerPlanDestroy(FTrainDSASparseAttnFwdIndexerPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSASparseAttnFwdIndexerPlanGetPrimsCount(FTrainDSASparseAttnFwdIndexerPlan plan,
                                                                       uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdIndexerPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdIndexerPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnFwdIndexerPlanGetPrimName(FTrainDSASparseAttnFwdIndexerPlan plan,
                                                                     uint32_t index, const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdIndexerPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdIndexerPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSASparseAttnFwdIndexerPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnFwdIndexerPlanGetPrimWs(FTrainDSASparseAttnFwdIndexerPlan plan,
                                                                   uint32_t index, uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdIndexerPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdIndexerPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSASparseAttnFwdIndexerPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnFwdIndexerPlanExecutePrim(FTrainDSASparseAttnFwdIndexerPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdIndexerPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSASparseAttnFwdIndexerPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnFwdIndexerPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnBwdPlanCreate(FTrainDSASparseAttnBwdPlan* plan,
                                                         const FTrainDSASparseAttnBwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnBwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainDSASparseAttnBwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSASparseAttnBwdPlanCreate: q {%s} kv {%s} out {%s} dout {%s} lse {%s} attn_sink {%s} "
                   "topk_indices {%s} topk_length {%s} dq {%s} dkv {%s} dsink {%s} softmax_scale %g",
                   args->q,
                   args->kv,
                   args->out,
                   args->dout,
                   args->lse,
                   args->attn_sink,
                   args->topk_indices,
                   args->topk_length != nullptr ? *args->topk_length : FTrainTensor{},
                   args->dq,
                   args->dkv,
                   args->dsink,
                   static_cast<double>(args->softmax_scale));
        *plan = std::make_unique<FTrainDSASparseAttnBwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnBwdPlanDestroy(FTrainDSASparseAttnBwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSASparseAttnBwdPlanGetPrimsCount(FTrainDSASparseAttnBwdPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnBwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnBwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnBwdPlanGetPrimName(FTrainDSASparseAttnBwdPlan plan, uint32_t index,
                                                              const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnBwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnBwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSASparseAttnBwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnBwdPlanGetPrimWs(FTrainDSASparseAttnBwdPlan plan, uint32_t index,
                                                            uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnBwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnBwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSASparseAttnBwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSASparseAttnBwdPlanExecutePrim(FTrainDSASparseAttnBwdPlan plan, uint32_t index,
                                                              void* workspace, uint64_t workspace_bytes,
                                                              hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnBwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSASparseAttnBwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSASparseAttnBwdPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdSparsePlanCreate(FTrainDSAIndexerBwdSparsePlan* plan,
                                                            const FTrainDSAIndexerBwdSparseArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdSparsePlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdSparsePlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSAIndexerBwdSparsePlanCreate: index_q {%s} weights {%s} index_k {%s} attn_score {%s} "
                   "index_score {%s} topk_indices {%s} grad_attn_score {%s} dq {%s} dw {%s} dk {%s} sm_scale %g "
                   "loss_coeff %g grad_loss {%s} topk_indices_global %d",
                   args->index_q,
                   args->weights,
                   args->index_k,
                   args->attn_score,
                   args->index_score,
                   args->topk_indices,
                   args->grad_attn_score,
                   args->dq,
                   args->dw,
                   args->dk,
                   static_cast<double>(args->sm_scale),
                   static_cast<double>(args->loss_coeff),
                   args->grad_loss,
                   args->topk_indices_global ? 1 : 0);
        *plan = std::make_unique<FTrainDSAIndexerBwdSparsePlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdSparsePlanDestroy(FTrainDSAIndexerBwdSparsePlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdSparsePlanGetPrimsCount(FTrainDSAIndexerBwdSparsePlan plan,
                                                                   uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdSparsePlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdSparsePlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdSparsePlanGetPrimName(FTrainDSAIndexerBwdSparsePlan plan, uint32_t index,
                                                                 const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdSparsePlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdSparsePlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSAIndexerBwdSparsePlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdSparsePlanGetPrimWs(FTrainDSAIndexerBwdSparsePlan plan, uint32_t index,
                                                               uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdSparsePlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdSparsePlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSAIndexerBwdSparsePlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdSparsePlanExecutePrim(FTrainDSAIndexerBwdSparsePlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdSparsePlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSAIndexerBwdSparsePlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdSparsePlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdDensePlanCreate(FTrainDSAIndexerBwdDensePlan* plan,
                                                           const FTrainDSAIndexerBwdDenseArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDensePlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDensePlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSAIndexerBwdDensePlanCreate: index_q {%s} weights {%s} index_k {%s} attn_score {%s} "
                   "attn_l1norm {%s} index_score {%s} index_lse {%s} grad_index_score {%s} dq {%s} dw {%s} dk {%s} "
                   "sm_scale %g loss_coeff %g grad_loss {%s} ratio %lld",
                   args->index_q,
                   args->weights,
                   args->index_k,
                   args->attn_score,
                   args->attn_l1norm,
                   args->index_score,
                   args->index_lse,
                   args->grad_index_score,
                   args->dq,
                   args->dw,
                   args->dk,
                   static_cast<double>(args->sm_scale),
                   static_cast<double>(args->loss_coeff),
                   args->grad_loss,
                   static_cast<long long>(args->ratio));
        *plan = std::make_unique<FTrainDSAIndexerBwdDensePlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdDensePlanDestroy(FTrainDSAIndexerBwdDensePlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdDensePlanGetPrimsCount(FTrainDSAIndexerBwdDensePlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDensePlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDensePlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdDensePlanGetPrimName(FTrainDSAIndexerBwdDensePlan plan, uint32_t index,
                                                                const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDensePlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDensePlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSAIndexerBwdDensePlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdDensePlanGetPrimWs(FTrainDSAIndexerBwdDensePlan plan, uint32_t index,
                                                              uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDensePlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDensePlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSAIndexerBwdDensePlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdDensePlanExecutePrim(FTrainDSAIndexerBwdDensePlan plan, uint32_t index,
                                                                void* workspace, uint64_t workspace_bytes,
                                                                hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDensePlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSAIndexerBwdDensePlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDensePlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdDenseThdPlanCreate(FTrainDSAIndexerBwdDenseThdPlan* plan,
                                                              const FTrainDSAIndexerBwdDenseThdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDenseThdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDenseThdPlanCreate: args must not be null");
        FTRAIN_LOG(
            ftrain::log::Level::kInfo,
            "ftrainDSAIndexerBwdDenseThdPlanCreate: index_q {%s} weights {%s} index_k {%s} attn_score {%s} attn_l1norm "
            "{%s} index_score {%s} index_lse {%s} cu_seqlens_q {%s} cu_seqlens_k {%s} q_causal_offsets {%s} "
            "grad_index_score {%s} dq {%s} dw {%s} dk {%s} sm_scale %g loss_coeff %g grad_loss {%s} ratio %lld",
            args->index_q,
            args->weights,
            args->index_k,
            args->attn_score,
            args->attn_l1norm,
            args->index_score,
            args->index_lse,
            args->cu_seqlens_q,
            args->cu_seqlens_k,
            args->q_causal_offsets != nullptr ? *args->q_causal_offsets : FTrainTensor{},
            args->grad_index_score,
            args->dq,
            args->dw,
            args->dk,
            static_cast<double>(args->sm_scale),
            static_cast<double>(args->loss_coeff),
            args->grad_loss,
            static_cast<long long>(args->ratio));
        *plan = std::make_unique<FTrainDSAIndexerBwdDenseThdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdDenseThdPlanDestroy(FTrainDSAIndexerBwdDenseThdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdDenseThdPlanGetPrimsCount(FTrainDSAIndexerBwdDenseThdPlan plan,
                                                                     uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDenseThdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDenseThdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdDenseThdPlanGetPrimName(FTrainDSAIndexerBwdDenseThdPlan plan, uint32_t index,
                                                                   const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDenseThdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDenseThdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSAIndexerBwdDenseThdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdDenseThdPlanGetPrimWs(FTrainDSAIndexerBwdDenseThdPlan plan, uint32_t index,
                                                                 uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDenseThdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDenseThdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSAIndexerBwdDenseThdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerBwdDenseThdPlanExecutePrim(FTrainDSAIndexerBwdDenseThdPlan plan, uint32_t index,
                                                                   void* workspace, uint64_t workspace_bytes,
                                                                   hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDenseThdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSAIndexerBwdDenseThdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerBwdDenseThdPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSAIndexerTopKPlanCreate(FTrainDSAIndexerTopKPlan* plan,
                                                       const FTrainDSAIndexerTopKArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerTopKPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainDSAIndexerTopKPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSAIndexerTopKPlanCreate: input_values {%s} seq_lens {%s} out_indices {%s} out_values {%s} "
                   "top_k %lld next_n %lld order_values %d",
                   args->input_values,
                   args->seq_lens,
                   args->out_indices,
                   args->out_values != nullptr ? *args->out_values : FTrainTensor{},
                   static_cast<long long>(args->top_k),
                   static_cast<long long>(args->next_n),
                   args->order_values ? 1 : 0);
        *plan = std::make_unique<FTrainDSAIndexerTopKPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerTopKPlanDestroy(FTrainDSAIndexerTopKPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSAIndexerTopKPlanGetPrimsCount(FTrainDSAIndexerTopKPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerTopKPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerTopKPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSAIndexerTopKPlanGetPrimName(FTrainDSAIndexerTopKPlan plan, uint32_t index,
                                                            const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerTopKPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerTopKPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSAIndexerTopKPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSAIndexerTopKPlanGetPrimWs(FTrainDSAIndexerTopKPlan plan, uint32_t index,
                                                          uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerTopKPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerTopKPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSAIndexerTopKPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSAIndexerTopKPlanExecutePrim(FTrainDSAIndexerTopKPlan plan, uint32_t index,
                                                            void* workspace, uint64_t workspace_bytes,
                                                            hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerTopKPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSAIndexerTopKPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAIndexerTopKPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorCompactFwdPlanCreate(FTrainDSAThdCompressorCompactFwdPlan* plan,
                                                                   const FTrainDSAThdCompressorCompactFwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactFwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactFwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSAThdCompressorCompactFwdPlanCreate: hidden {%s} halo {%s} cu_seqlens {%s} compact {%s} "
                   "group_ids {%s} positions {%s} local_cu {%s} local_cu_comp {%s} global_cu_comp {%s} global_start "
                   "%lld ratio %lld compressor_halo %lld",
                   args->hidden,
                   args->halo,
                   args->cu_seqlens,
                   args->compact,
                   args->group_ids,
                   args->positions,
                   args->local_cu,
                   args->local_cu_comp,
                   args->global_cu_comp,
                   static_cast<long long>(args->global_start),
                   static_cast<long long>(args->ratio),
                   static_cast<long long>(args->compressor_halo));
        *plan = std::make_unique<FTrainDSAThdCompressorCompactFwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorCompactFwdPlanDestroy(FTrainDSAThdCompressorCompactFwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSAThdCompressorCompactFwdPlanGetPrimsCount(FTrainDSAThdCompressorCompactFwdPlan plan,
                                                                          uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactFwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactFwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorCompactFwdPlanGetPrimName(FTrainDSAThdCompressorCompactFwdPlan plan,
                                                                        uint32_t index, const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactFwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactFwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSAThdCompressorCompactFwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorCompactFwdPlanGetPrimWs(FTrainDSAThdCompressorCompactFwdPlan plan,
                                                                      uint32_t index, uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactFwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactFwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSAThdCompressorCompactFwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorCompactFwdPlanExecutePrim(FTrainDSAThdCompressorCompactFwdPlan plan,
                                                                        uint32_t index, void* workspace,
                                                                        uint64_t workspace_bytes, hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactFwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSAThdCompressorCompactFwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactFwdPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorCompactBwdPlanCreate(FTrainDSAThdCompressorCompactBwdPlan* plan,
                                                                   const FTrainDSAThdCompressorCompactBwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactBwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactBwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSAThdCompressorCompactBwdPlanCreate: grad_compact {%s} cu_seqlens {%s} grad_hidden {%s} "
                   "grad_halo {%s} global_start %lld ratio %lld compressor_halo %lld",
                   args->grad_compact,
                   args->cu_seqlens,
                   args->grad_hidden,
                   args->grad_halo,
                   static_cast<long long>(args->global_start),
                   static_cast<long long>(args->ratio),
                   static_cast<long long>(args->compressor_halo));
        *plan = std::make_unique<FTrainDSAThdCompressorCompactBwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorCompactBwdPlanDestroy(FTrainDSAThdCompressorCompactBwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSAThdCompressorCompactBwdPlanGetPrimsCount(FTrainDSAThdCompressorCompactBwdPlan plan,
                                                                          uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactBwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactBwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorCompactBwdPlanGetPrimName(FTrainDSAThdCompressorCompactBwdPlan plan,
                                                                        uint32_t index, const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactBwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactBwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSAThdCompressorCompactBwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorCompactBwdPlanGetPrimWs(FTrainDSAThdCompressorCompactBwdPlan plan,
                                                                      uint32_t index, uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactBwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactBwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSAThdCompressorCompactBwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorCompactBwdPlanExecutePrim(FTrainDSAThdCompressorCompactBwdPlan plan,
                                                                        uint32_t index, void* workspace,
                                                                        uint64_t workspace_bytes, hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactBwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSAThdCompressorCompactBwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorCompactBwdPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorRankRowPlanCreate(FTrainDSAThdCompressorRankRowPlan* plan,
                                                                const FTrainDSAThdCompressorRankRowArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorRankRowPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorRankRowPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSAThdCompressorRankRowPlanCreate: cu_seqlens {%s} cu_seqlens_comp {%s} rank_rows {%s} "
                   "local_rows %lld cp_size %lld ratio %lld compressor_halo %lld capacity %lld",
                   args->cu_seqlens,
                   args->cu_seqlens_comp,
                   args->rank_rows,
                   static_cast<long long>(args->local_rows),
                   static_cast<long long>(args->cp_size),
                   static_cast<long long>(args->ratio),
                   static_cast<long long>(args->compressor_halo),
                   static_cast<long long>(args->capacity));
        *plan = std::make_unique<FTrainDSAThdCompressorRankRowPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorRankRowPlanDestroy(FTrainDSAThdCompressorRankRowPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSAThdCompressorRankRowPlanGetPrimsCount(FTrainDSAThdCompressorRankRowPlan plan,
                                                                       uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorRankRowPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorRankRowPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorRankRowPlanGetPrimName(FTrainDSAThdCompressorRankRowPlan plan,
                                                                     uint32_t index, const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorRankRowPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorRankRowPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSAThdCompressorRankRowPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorRankRowPlanGetPrimWs(FTrainDSAThdCompressorRankRowPlan plan,
                                                                   uint32_t index, uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorRankRowPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorRankRowPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSAThdCompressorRankRowPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSAThdCompressorRankRowPlanExecutePrim(FTrainDSAThdCompressorRankRowPlan plan,
                                                                     uint32_t index, void* workspace,
                                                                     uint64_t workspace_bytes, hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorRankRowPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSAThdCompressorRankRowPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdCompressorRankRowPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSAThdAttentionIndicesPlanCreate(FTrainDSAThdAttentionIndicesPlan* plan,
                                                               const FTrainDSAThdAttentionIndicesArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdAttentionIndicesPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdAttentionIndicesPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSAThdAttentionIndicesPlanCreate: cu_seqlens {%s} cu_unpadded {%s} cu_compressed {%s} "
                   "compressed_topk {%s} seq_to_rank_row {%s} indices {%s} topk_length {%s} physical_rows {%s} "
                   "padding_mask {%s} global_start %lld window_halo %lld window_size %lld ratio %lld compressed_width "
                   "%lld compressed_rows %lld compressed_base %lld compressed_is_sequence_major %d",
                   args->cu_seqlens,
                   args->cu_unpadded != nullptr ? *args->cu_unpadded : FTrainTensor{},
                   args->cu_compressed != nullptr ? *args->cu_compressed : FTrainTensor{},
                   args->compressed_topk != nullptr ? *args->compressed_topk : FTrainTensor{},
                   args->seq_to_rank_row != nullptr ? *args->seq_to_rank_row : FTrainTensor{},
                   args->indices,
                   args->topk_length != nullptr ? *args->topk_length : FTrainTensor{},
                   args->physical_rows != nullptr ? *args->physical_rows : FTrainTensor{},
                   args->padding_mask != nullptr ? *args->padding_mask : FTrainTensor{},
                   static_cast<long long>(args->global_start),
                   static_cast<long long>(args->window_halo),
                   static_cast<long long>(args->window_size),
                   static_cast<long long>(args->ratio),
                   static_cast<long long>(args->compressed_width),
                   static_cast<long long>(args->compressed_rows),
                   static_cast<long long>(args->compressed_base),
                   args->compressed_is_sequence_major ? 1 : 0);
        *plan = std::make_unique<FTrainDSAThdAttentionIndicesPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSAThdAttentionIndicesPlanDestroy(FTrainDSAThdAttentionIndicesPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSAThdAttentionIndicesPlanGetPrimsCount(FTrainDSAThdAttentionIndicesPlan plan,
                                                                      uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdAttentionIndicesPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdAttentionIndicesPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSAThdAttentionIndicesPlanGetPrimName(FTrainDSAThdAttentionIndicesPlan plan,
                                                                    uint32_t index, const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdAttentionIndicesPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdAttentionIndicesPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSAThdAttentionIndicesPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSAThdAttentionIndicesPlanGetPrimWs(FTrainDSAThdAttentionIndicesPlan plan, uint32_t index,
                                                                  uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdAttentionIndicesPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdAttentionIndicesPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSAThdAttentionIndicesPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSAThdAttentionIndicesPlanExecutePrim(FTrainDSAThdAttentionIndicesPlan plan,
                                                                    uint32_t index, void* workspace,
                                                                    uint64_t workspace_bytes, hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdAttentionIndicesPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSAThdAttentionIndicesPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSAThdAttentionIndicesPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSACompactifyPlanCreate(FTrainDSACompactifyPlan* plan,
                                                      const FTrainDSACompactifyArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACompactifyPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(
            args != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainDSACompactifyPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSACompactifyPlanCreate: indices {%s} output {%s} topk_length {%s}",
                   args->indices,
                   args->output,
                   args->topk_length);
        *plan = std::make_unique<FTrainDSACompactifyPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSACompactifyPlanDestroy(FTrainDSACompactifyPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSACompactifyPlanGetPrimsCount(FTrainDSACompactifyPlan plan, uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACompactifyPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACompactifyPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSACompactifyPlanGetPrimName(FTrainDSACompactifyPlan plan, uint32_t index,
                                                           const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACompactifyPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACompactifyPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSACompactifyPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSACompactifyPlanGetPrimWs(FTrainDSACompactifyPlan plan, uint32_t index,
                                                         uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(
            plan != nullptr, FTRAIN_STATUS_INVALID_ARGUMENT, "ftrainDSACompactifyPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACompactifyPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSACompactifyPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSACompactifyPlanExecutePrim(FTrainDSACompactifyPlan plan, uint32_t index,
                                                           void* workspace, uint64_t workspace_bytes,
                                                           hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACompactifyPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSACompactifyPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACompactifyPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSACSACompressorFwdPlanCreate(FTrainDSACSACompressorFwdPlan* plan,
                                                            const FTrainDSACSACompressorFwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorFwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorFwdPlanCreate: args must not be null");
        FTRAIN_LOG(ftrain::log::Level::kInfo,
                   "ftrainDSACSACompressorFwdPlanCreate: kv {%s} score {%s} ape {%s} cu_seqlens {%s} cu_seqlens_comp "
                   "{%s} compressed {%s} ratio %lld head_dim %lld coff %lld total_comp %lld",
                   args->kv,
                   args->score,
                   args->ape,
                   args->cu_seqlens,
                   args->cu_seqlens_comp,
                   args->compressed,
                   static_cast<long long>(args->ratio),
                   static_cast<long long>(args->head_dim),
                   static_cast<long long>(args->coff),
                   static_cast<long long>(args->total_comp));
        *plan = std::make_unique<FTrainDSACSACompressorFwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSACSACompressorFwdPlanDestroy(FTrainDSACSACompressorFwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSACSACompressorFwdPlanGetPrimsCount(FTrainDSACSACompressorFwdPlan plan,
                                                                   uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorFwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorFwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSACSACompressorFwdPlanGetPrimName(FTrainDSACSACompressorFwdPlan plan, uint32_t index,
                                                                 const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorFwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorFwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSACSACompressorFwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSACSACompressorFwdPlanGetPrimWs(FTrainDSACSACompressorFwdPlan plan, uint32_t index,
                                                               uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorFwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorFwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSACSACompressorFwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSACSACompressorFwdPlanExecutePrim(FTrainDSACSACompressorFwdPlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorFwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSACSACompressorFwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorFwdPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}

extern "C" FTrainStatus ftrainDSACSACompressorBwdPlanCreate(FTrainDSACSACompressorBwdPlan* plan,
                                                            const FTrainDSACSACompressorBwdArgs* args) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorBwdPlanCreate: plan output must not be null");
        FTRAIN_REQUIRE(args != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorBwdPlanCreate: args must not be null");
        FTRAIN_LOG(
            ftrain::log::Level::kInfo,
            "ftrainDSACSACompressorBwdPlanCreate: kv {%s} score {%s} ape {%s} cu_seqlens {%s} cu_seqlens_comp {%s} "
            "grad_compressed {%s} grad_kv {%s} grad_score {%s} grad_ape {%s} ratio %lld head_dim %lld coff %lld",
            args->kv,
            args->score,
            args->ape,
            args->cu_seqlens,
            args->cu_seqlens_comp,
            args->grad_compressed,
            args->grad_kv,
            args->grad_score,
            args->grad_ape,
            static_cast<long long>(args->ratio),
            static_cast<long long>(args->head_dim),
            static_cast<long long>(args->coff));
        *plan = std::make_unique<FTrainDSACSACompressorBwdPlanStruct>(*args).release();
    });
}

extern "C" FTrainStatus ftrainDSACSACompressorBwdPlanDestroy(FTrainDSACSACompressorBwdPlan plan) {
    return ftrain::invokeApi([&] { delete plan; });
}

extern "C" FTrainStatus ftrainDSACSACompressorBwdPlanGetPrimsCount(FTrainDSACSACompressorBwdPlan plan,
                                                                   uint32_t* count) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorBwdPlanGetPrimsCount: plan must not be null");
        FTRAIN_REQUIRE(count != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorBwdPlanGetPrimsCount: count output must not be null");
        *count = static_cast<uint32_t>(plan->getPrimitives().size());
    });
}

extern "C" FTrainStatus ftrainDSACSACompressorBwdPlanGetPrimName(FTrainDSACSACompressorBwdPlan plan, uint32_t index,
                                                                 const char** name) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorBwdPlanGetPrimName: plan must not be null");
        FTRAIN_REQUIRE(name != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorBwdPlanGetPrimName: name output must not be null");
        // The range check covers the names too: the Plan keeps one per Primitive.
        (void)primitiveAt(plan, index, "ftrainDSACSACompressorBwdPlanGetPrimName");
        *name = plan->getPrimitiveName(index);
    });
}

extern "C" FTrainStatus ftrainDSACSACompressorBwdPlanGetPrimWs(FTrainDSACSACompressorBwdPlan plan, uint32_t index,
                                                               uint64_t* bytes) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorBwdPlanGetPrimWs: plan must not be null");
        FTRAIN_REQUIRE(bytes != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorBwdPlanGetPrimWs: bytes output must not be null");
        *bytes = primitiveAt(plan, index, "ftrainDSACSACompressorBwdPlanGetPrimWs").getRequiredWorkspaceBytes();
    });
}

extern "C" FTrainStatus ftrainDSACSACompressorBwdPlanExecutePrim(FTrainDSACSACompressorBwdPlan plan, uint32_t index,
                                                                 void* workspace, uint64_t workspace_bytes,
                                                                 hipStream_t stream) {
    return ftrain::invokeApi([&] {
        FTRAIN_REQUIRE(plan != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorBwdPlanExecutePrim: plan must not be null");
        ftrain::Primitive& primitive = primitiveAt(plan, index, "ftrainDSACSACompressorBwdPlanExecutePrim");
        const uint64_t required      = primitive.getRequiredWorkspaceBytes();
        FTRAIN_REQUIRE(workspace_bytes >= required && (required == 0 || workspace != nullptr), FTRAIN_STATUS_INVALID_ARGUMENT,
                       "ftrainDSACSACompressorBwdPlanExecutePrim: primitive %u needs %llu workspace bytes "
                       "and a non-null workspace when that is nonzero, got %llu bytes at %p",
                       index, static_cast<unsigned long long>(required),
                       static_cast<unsigned long long>(workspace_bytes), workspace);
        primitive.execute(workspace, workspace_bytes, stream);
    });
}
