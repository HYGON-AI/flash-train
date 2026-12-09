# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# GDN gfx938 device sources, migrated from the linear_atten GDN archive
# 13_gfx938_aicc_port.  The architecture list is owned by the top-level
# CMake configuration (FTRAIN_HYGON_HIP_ARCHS); this file only registers the
# sources this architecture actually provides.
#
# The fused forward target mirrors the archive's gdn_chunk build set: the
# chunked entry dispatches its fused / four-kernel / padded routes itself,
# so FlashTrain exposes a single forward candidate for this architecture and
# keeps no separate four-kernel primitive.  The backward stages mirror the
# archive's gdn_bwd build set, plus the FT-side state transpose glue (its
# entry point lives in ftrain::gfx938 to stay link-unique against gfx936).
ftrain_add_hygon_operator_target(
  ftrain_gdn_gfx938 gfx938
  common/flash_train_gdn_chunk.hip
  common/flash_train_gdn_split.hip
  common/flash_train_gdn_chunk_parallel.hip
  common/flash_train_gdn_state_h.hip
  common/flash_train_gdn_bwd_pad.hip)
ftrain_add_hygon_operator_target(
  ftrain_gdn_bwd_gfx938 gfx938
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
  ../fused_forward_gfx938.cpp
  ../chunk_backward_gfx938.cpp
  ../../gdn2/chunk_forward_gfx938.cpp
  ../../gdn2/chunk_backward_gfx938.cpp)
target_compile_definitions(flash_train_impl PUBLIC FTRAIN_HAS_GFX938=1)
