// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INDEXER_FWD_HPP_
#define FTRAIN_DSA_INDEXER_FWD_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/plan/dsa.h"
#include "flash_train/primitive.hpp"

namespace ftrain {
namespace dsa {

// One Indexer forward call's parameters as a support checklist: walking the getters is the whole
// list of properties an implementation needs to decide whether it supports the call. Throws
// Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
// FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit in uint64_t, and with
// FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
class IndexerFwdProblem final {
  public:
    // The calling thread's current device goes with the parameters.
    explicit IndexerFwdProblem(const FTrainDSAIndexerFwdArgs& args);

    // With device in place of the calling thread's current one.
    IndexerFwdProblem(const FTrainDSAIndexerFwdArgs& args, ftrain::Device device);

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

    // The device the call runs on and what the support rules read of it.
    const ftrain::Device& getDevice() const noexcept { return device_; }

    // Whether a kernel can index every operand with signed 32-bit integers: ratio and each
    // operand's element count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    // Identifies the call for the selection cache as text: every property a selection reads, ending
    // with the device's architecture and shared memory per block, and no address. Calls with equal
    // keys select the same implementations.
    std::string getKey() const;

  private:
    FTrainTensor q_{};
    FTrainTensor k_{};
    FTrainTensor w_{};
    FTrainTensor scores_{};
    int64_t ratio_{};
    float sm_scale_{};
    ftrain::Device device_;
};

// One implementation of the Indexer forward as the op's table keeps it: its name and the entry
// points of its PrimitiveMeta.
struct IndexerFwdMeta final {
    const char* name;
    bool (*isApplicable)(const IndexerFwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const IndexerFwdProblem& problem);
};

// The Indexer forward's implementations by name; a name is registered once.
class IndexerFwdMetaTable final {
  public:
    // Registers TImpl under TImpl::getName(), after those registered before it. Throws Exception
    // with FTRAIN_STATUS_INVALID_ARGUMENT when the name is registered already.
    template<typename TImpl>
    void add();

    // The implementation registered under name, or nullptr.
    const IndexerFwdMeta* find(std::string_view name) const noexcept;

    // Every implementation, in registration order.
    const std::vector<IndexerFwdMeta>& all() const noexcept { return metas_; }

  private:
    std::vector<IndexerFwdMeta> metas_;
};

template<typename TImpl>
void IndexerFwdMetaTable::add() {
    using Meta       = PrimitiveMeta<TImpl, IndexerFwdProblem>;
    const char* name = Meta{}.getName();
    if (find(name) != nullptr) {
        FTRAIN_THROW(FTRAIN_STATUS_INVALID_ARGUMENT, "two Indexer forward implementations are named %s", name);
    }
    metas_.push_back(IndexerFwdMeta{name,
                                    [](const IndexerFwdProblem& problem) { return Meta{}.isApplicable(problem); },
                                    [](const IndexerFwdProblem& problem) { return Meta{}.makePrimitive(problem); }});
}

// The op's table, registered in the process-wide Handle: every implementation, in registration
// order.
const IndexerFwdMetaTable& indexerFwdMetas();

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSAIndexerFwdPlanStruct final {
    // Converts args into the Problem of one Indexer forward call, then takes the
    // Primitives that support it, each configured for that Problem: the generic
    // implementation first, then the MMAC ones in their preference order, none when
    // no implementation supports it, and never a null one. Throws
    // Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainDSAIndexerFwdPlanStruct(const FTrainDSAIndexerFwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return names[index]; }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
    std::vector<const char*> names;
};

#endif
