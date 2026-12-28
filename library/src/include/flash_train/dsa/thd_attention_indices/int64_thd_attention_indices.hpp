// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_INT64_THD_ATTENTION_INDICES_HPP_
#define FTRAIN_DSA_INT64_THD_ATTENTION_INDICES_HPP_

#include <optional>

#include "flash_train/dsa/thd_attention_indices.hpp"
#include "flash_train/dsa/thd_attention_indices/int32_thd_attention_indices.hpp"

namespace ftrain {
namespace dsa {

void launchInt64ThdAttentionIndices(const ThdAttentionIndicesLaunchArgs& args, hipStream_t stream);

class Int64ThdAttentionIndices final : public Primitive {
  public:
    static const char* name() noexcept { return "Int64ThdAttentionIndices"; }

    static bool isApplicable(const ThdAttentionIndicesProblem& problem);
    std::uint64_t getRequiredWorkspaceBytes() const noexcept override;

    explicit Int64ThdAttentionIndices(const ThdAttentionIndicesProblem& problem);

    const char* getName() const noexcept override { return name(); }

  private:
    void execute(void* workspace, uint64_t workspace_bytes, hipStream_t stream) const override;
    std::optional<ThdAttentionIndicesLaunchArgs> args_;
};

}  // namespace dsa
}  // namespace ftrain

#endif
