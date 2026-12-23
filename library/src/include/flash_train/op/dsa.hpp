// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_HPP_
#define FTRAIN_DSA_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "flash_train/handle.hpp"
#include "flash_train/op/dsa.h"
#include "flash_train/primitive.hpp"

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSAIndexerFwdPlanStruct final {
    // Converts args into the Problem of one Indexer forward call, then takes the
    // Primitives that support it, each configured for that Problem: the generic one
    // first, the optimized one after it when there is one, none when no
    // implementation supports it, and never a null one. The selection is cached
    // under the Problem's key, so a later Plan with that key skips it. Throws
    // Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent.
    explicit FTrainDSAIndexerFwdPlanStruct(const FTrainDSAIndexerFwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

namespace ftrain {
namespace dsa {

// The Indexer forward's implementations by the numbers its selections carry.
constexpr uint32_t kIndexerFwdGeneric   = 0;
constexpr uint32_t kIndexerFwdOptimized = 1;

// One Indexer forward call's parameters as a support checklist: walking the getters is the whole
// list of properties an implementation needs to decide whether it supports the call. Throws
// Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent and with
// FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit in uint64_t.
class IndexerFwdProblem final {
  public:
    explicit IndexerFwdProblem(const FTrainDSAIndexerFwdArgs& args);

    const FTrainTensor& getQ() const noexcept { return q_; }
    const FTrainTensor& getK() const noexcept { return k_; }
    const FTrainTensor& getW() const noexcept { return w_; }
    const FTrainTensor& getScores() const noexcept { return scores_; }

    uint32_t getBatch() const noexcept { return q_.dims[0]; }
    // Sq.
    uint32_t getQueryLength() const noexcept { return q_.dims[1]; }
    uint32_t getQueryHeads() const noexcept { return q_.dims[2]; }
    uint32_t getHeadDim() const noexcept { return q_.dims[3]; }
    // Sk.
    uint32_t getKeyLength() const noexcept { return k_.dims[1]; }

    int64_t getRatio() const noexcept { return ratio_; }
    float getSmScale() const noexcept { return sm_scale_; }

    // Identifies the call for the selection cache as text, with every property a selection reads
    // and no address: calls with equal keys select the same implementations.
    std::string getKey() const;

  private:
    FTrainTensor q_{};
    FTrainTensor k_{};
    FTrainTensor w_{};
    FTrainTensor scores_{};
    int64_t ratio_{};
    float sm_scale_{};
};

// The generic implementation of the Indexer forward. supports() is its whole support rule and the
// only input selectIndexerFwd() needs from it; the constructor configures the Primitive for one
// call, whose memory must stay valid until execution completes.
class GenericIndexerFwd final : public Primitive {
  public:
    static bool supports(const IndexerFwdProblem& problem) noexcept;

    explicit GenericIndexerFwd(const IndexerFwdProblem& problem);

    const char* getName() const noexcept override;
    uint64_t getRequiredWorkspaceBytes() const noexcept override;
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
};

// The optimized implementation of the Indexer forward, with the same contract.
class OptimizedIndexerFwd final : public Primitive {
  public:
    static bool supports(const IndexerFwdProblem& problem) noexcept;

    explicit OptimizedIndexerFwd(const IndexerFwdProblem& problem);

    const char* getName() const noexcept override;
    uint64_t getRequiredWorkspaceBytes() const noexcept override;
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
};

// The implementations that support problem, the generic one first and the optimized one after it;
// empty when none does.
Handle::Selection selectIndexerFwd(const IndexerFwdProblem& problem);

// The implementation, one of the numbers above, configured for problem. Throws Exception with
// FTRAIN_STATUS_INTERNAL_ERROR for any other number.
std::unique_ptr<Primitive> makeIndexerFwd(uint32_t implementation, const IndexerFwdProblem& problem);

}  // namespace dsa
}  // namespace ftrain

#endif
