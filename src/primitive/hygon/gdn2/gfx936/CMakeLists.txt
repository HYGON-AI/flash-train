# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

ftrain_add_hygon_operator_target(
  ftrain_gdn2_${FTRAIN_OPERATOR_ARCH} ${FTRAIN_OPERATOR_ARCH}
  bf16/flash_train_gdn2_chunk.hip)
ftrain_add_hygon_operator_target(
  ftrain_gdn2_bwd_${FTRAIN_OPERATOR_ARCH} ${FTRAIN_OPERATOR_ARCH}
  bf16/flash_train_gdn2_bwd_entry.hip
  bf16/flash_train_gdn2_bwd_dhu.hip
  bf16/flash_train_gdn2_bwd_intra.hip
  bf16/flash_train_gdn2_bwd_parallel.hip
  bf16/flash_train_gdn2_bwd_wy_dqkg.hip)

# Host-side wrappers for this architecture (live in the parent gdn2/
# directory and in the sibling gdn/ directory), plus the generic
# per-architecture availability macro.
target_sources(
  flash_train_impl PRIVATE
  ../chunk_forward.cpp
  ../chunk_backward.cpp
  ../../gdn/fused_forward.cpp
  ../../gdn/four_forward.cpp
  ../../gdn/chunk_backward.cpp)
target_compile_definitions(flash_train_impl PUBLIC FTRAIN_HAS_GFX936=1)
