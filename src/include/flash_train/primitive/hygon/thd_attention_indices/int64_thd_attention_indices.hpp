// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_PRIMITIVE_HYGON_INT64_THD_ATTENTION_INDICES_HPP_
#define FTRAIN_PRIMITIVE_HYGON_INT64_THD_ATTENTION_INDICES_HPP_

#include <optional>

#include "flash_train/primitive/hygon/thd_attention_indices/int32_thd_attention_indices.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

void launchInt64ThdAttentionIndices(const ThdAttentionIndicesLaunchArgs& args, FTrainStream stream);

class Int64ThdAttentionIndices final : public Primitive<ThdAttentionIndicesProblem> {
  public:
    const char* getName() const noexcept override;
    std::unique_ptr<PrimitiveBase> clone() const override;
    Result isApplicable(const ThdAttentionIndicesProblem& problem, const Constraints& constraints) const override;
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;
    void configure(const ThdAttentionIndicesProblem& problem) override;

  private:
    void executeImpl(const Resources& resources) override;
    std::optional<ThdAttentionIndicesLaunchArgs> args_;
};

}  // namespace ftrain

#endif
