#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$WHEEL_OUTPUT"
"$PYTHON" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('ERROR: No visible HCU; refusing to skip all correctness tests')
print(f'Visible HCU devices: {torch.cuda.device_count()}')
PY
# The SDK's tests, the executables the build job archived beside the library they load.
export LD_LIBRARY_PATH="$GITHUB_WORKSPACE/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cpp_rc=0
if [[ "${CPP_TESTS:-false}" == true ]]; then
  mkdir -p "$WHEEL_OUTPUT/cpp_tests"
  shopt -s nullglob
  test_binaries=("$GITHUB_WORKSPACE"/build/bin/flash_train_test_*)
  if [[ ${#test_binaries[@]} -eq 0 ]]; then
    echo "No SDK test executable under $GITHUB_WORKSPACE/build/bin" >&2
    exit 1
  fi
  for test_binary in "${test_binaries[@]}"; do
    "$test_binary" --gtest_brief=1 --gtest_shuffle \
      --gtest_output="xml:$WHEEL_OUTPUT/cpp_tests/$(basename "$test_binary").xml" || cpp_rc=$?
  done
fi
shopt -s nullglob
wheels=("$WHEEL_OUTPUT"/*.whl)
[[ ${#wheels[@]} == 1 ]] || { echo 'Expected exactly one repaired wheel' >&2; exit 1; }
"$PYTHON" -m pip install --no-deps --force-reinstall "${wheels[0]}"
cd /tmp
python_rc=0
"$PYTHON" -m pytest "$GITHUB_WORKSPACE/python/tests/pytorch" --junitxml="$WHEEL_OUTPUT/python_tests.xml" || python_rc=$?
if ((cpp_rc != 0 || python_rc != 0)); then
  echo "Tests failed: C++ exit=$cpp_rc; Python exit=$python_rc" >&2
  exit 1
fi
