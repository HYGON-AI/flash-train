#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Build entry point: the SDK into build/, the wheel into dist/; CI calls the same script directly.
exec bash "$(dirname "${BASH_SOURCE[0]}")/.github/scripts/_build_hcu_wheel.sh" "$@"
