# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""flash-train PyTorch bindings."""

import ctypes
import os
import sys

import torch

_package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if sys.platform == "linux":
    _native_library = os.path.join(_package_root, "libflash_train.so")
    if os.path.exists(_native_library):
        ctypes.CDLL(_native_library)
else:
    raise RuntimeError(
        f"flash_train.pytorch loads libflash_train on Linux only, not on {sys.platform}; "
        "add the loading rule for this platform in flash_train/pytorch/__init__.py"
    )

from .flash_train_torch import TensorLayout
from .flash_train_torch import ag_group_gemm, group_gemm_combine_rs

