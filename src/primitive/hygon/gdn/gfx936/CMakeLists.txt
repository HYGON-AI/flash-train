# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

ftrain_add_hygon_operator_target(
  ftrain_gdn_${FTRAIN_OPERATOR_ARCH} ${FTRAIN_OPERATOR_ARCH}
  common/flash_train_gdn_chunk.hip)
ftrain_add_hygon_operator_target(
  ftrain_gdn_four_${FTRAIN_OPERATOR_ARCH} ${FTRAIN_OPERATOR_ARCH}
  common/flash_train_gdn_chunk_parallel.hip
  common/flash_train_gdn_state_h.hip)
ftrain_add_hygon_operator_target(
  ftrain_gdn_bwd_${FTRAIN_OPERATOR_ARCH} ${FTRAIN_OPERATOR_ARCH}
  bf16/flash_train_gdn_bwd_entry.hip
  bf16/flash_train_gdn_bwd_dhu.hip
  bf16/flash_train_gdn_bwd_dqkwg.hip
  bf16/flash_train_gdn_bwd_parallel.hip
  bf16/flash_train_gdn_bwd_wy.hip
  bf16/state_transpose.hip)

# Host-side wrappers for this architecture (live in the parent gdn/
# directory and in the sibling gdn2/ directory), plus the generic
# per-architecture availability macro consumed by family registration
# (src/family/gdn/family.cpp) and the public Finder (finder.hpp).
target_sources(
  flash_train_impl PRIVATE
  ../fused_forward.cpp
  ../four_forward.cpp
  ../chunk_backward.cpp
  ../../gdn2/chunk_forward.cpp
  ../../gdn2/chunk_backward.cpp)
target_compile_definitions(flash_train_impl PUBLIC FTRAIN_HAS_GFX936=1)
