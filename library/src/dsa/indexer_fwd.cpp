// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstddef>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "flash_train/common.hpp"
#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/restrict.hpp"
#include "flash_train/dsa/indexer_fwd.hpp"
#include "flash_train/dsa/indexer_fwd/generic_indexer_fwd.hpp"

namespace ftrain {
namespace dsa {

// One implementation of the Indexer forward as all_prims keeps it: its name and the entry points a
// Plan takes it through.
struct IndexerFwdMeta final {
    // The Meta of TImpl, an implementation of the Indexer forward: it has a static name(), a static
    // isApplicable(const IndexerFwdProblem&) and a constructor from const IndexerFwdProblem&.
    template<typename TImpl>
    explicit IndexerFwdMeta(std::in_place_type_t<TImpl>)
        : name(TImpl::name()),
          isApplicable([](const IndexerFwdProblem& problem) { return TImpl::isApplicable(problem); }),
          makePrimitive([](const IndexerFwdProblem& problem) -> std::unique_ptr<Primitive> {
              return std::make_unique<TImpl>(problem);
          }) {}

    const char* name;
    bool (*isApplicable)(const IndexerFwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const IndexerFwdProblem& problem);
};

// Implementations of the Indexer forward by name, in registration order.
class AllPrims final {
  public:
    // Registers TImpl, an implementation of the Indexer forward, after those registered before it.
    template<typename TImpl>
    void add() {
        metas_.push_back(IndexerFwdMeta{std::in_place_type<TImpl>});
    }

    // The implementation registered under name, or nullptr.
    const IndexerFwdMeta* find(const char* name) const noexcept {
        for (const IndexerFwdMeta& meta : metas_) {
            if (std::strcmp(meta.name, name) == 0) { return &meta; }
        }
        return nullptr;
    }

    // Every registered implementation, in registration order.
    const std::vector<IndexerFwdMeta>& all() const noexcept { return metas_; }

  private:
    std::vector<IndexerFwdMeta> metas_;
};

namespace {

// Whether left and right hold the same text.
constexpr bool sameText(const char* left, const char* right) noexcept {
    while (*left != '\0' && *left == *right) {
        ++left;
        ++right;
    }
    return *left == *right;
}

// Whether no two of count names are equal.
constexpr bool distinctNames(const char* const* names, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t j = i + 1; j < count; ++j) {
            if (sameText(names[i], names[j])) { return false; }
        }
    }
    return true;
}

}  // namespace

// An AllPrims of the implementations, each with a constexpr name(), in the order given; two of them
// share no name.
template<typename... TImpls>
AllPrims makeAllPrims() {
    constexpr std::array<const char*, sizeof...(TImpls)> names{TImpls::name()...};
    static_assert(distinctNames(names.data(), names.size()),
                  "flash-train: two Indexer forward implementations share a name");
    AllPrims all;
    (all.add<TImpls>(), ...);
    return all;
}

// Every registered implementation of the Indexer forward in registration order; the generic one is not
// registered.
const AllPrims all_prims = makeAllPrims();

}  // namespace dsa
}  // namespace ftrain

FTrainDSAIndexerFwdPlanStruct::FTrainDSAIndexerFwdPlanStruct(const FTrainDSAIndexerFwdArgs& args) {
    const ftrain::dsa::IndexerFwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericIndexerFwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSAIndexerFwd: generic implementation %s does not support problem, tell develop to update generic "
                   "implementation",
                   ftrain::dsa::GenericIndexerFwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) {
        ftrain::dsa::findHandSelectedPrims(names, problem);
        if (names.empty()) { ftrain::dsa::findAnyPrims(names, problem); }
    }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericIndexerFwd>(problem));
    for (const char* name : names) {
        const ftrain::dsa::IndexerFwdMeta* meta = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(
            meta != nullptr, FTRAIN_STATUS_INTERNAL_ERROR, "DSAIndexerFwd: no implementation is named %s", name);
        primitives.push_back(meta->makePrimitive(problem));
    }
}
