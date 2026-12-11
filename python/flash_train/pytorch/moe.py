# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""MoE experts: AllGather + grouped GEMM, and grouped GEMM + weighted combine + ReduceScatter."""

from flash_train.flash_train_torch.moe import (
    InputLayout,
    OutputLayout,
    WeightLayout,
    ag_group_gemm,
    group_gemm_combine_rs,
)

__all__ = ["InputLayout", "OutputLayout", "WeightLayout", "ag_group_gemm", "group_gemm_combine_rs"]
