#!/usr/bin/env bash
set -eo pipefail
export DTK_ROOT="${DTK_ROOT:-/opt/dtk}"
source "${DTK_ROOT}/env.sh"
set -u
cd "${GITHUB_WORKSPACE:?}"
export PYTHON="${PYTHON:-python3}"
export CI_WORK_DIR="${RUNNER_TEMP:?}/flash-train-${GITHUB_RUN_ID:?}-${GITHUB_RUN_ATTEMPT:?}-${DTK_VER:?}-${PYTHON_VERSION:?}-${TORCH_VERSION:?}"
export WHEEL_OUTPUT="${GITHUB_WORKSPACE}/output/dtk${DTK_VER}/py${PYTHON_VERSION}/torch${TORCH_VERSION}"
export PIP_DEFAULT_TIMEOUT=600 PIP_RETRIES=10 PIP_RESUME_RETRIES=10
: "${PYPI_URL:?Set PYPI_URL}"
export PIP_INDEX_URL="${PYPI_URL%/}/nightly/dtk${DTK_VER}/+simple/"
export PIP_TRUSTED_HOST
PIP_TRUSTED_HOST=$("$PYTHON" -c 'import os,urllib.parse; print(urllib.parse.urlparse(os.environ["PYPI_URL"]).hostname)')
# Give Torch's LoadHIP.cmake explicit targets on the CPU-only runner; the SDK builds its own sources for
# FTRAIN_HCU_ARCHS (library/CMakeLists.txt).
case "$DTK_VER" in
  2610)
    export AICC_MAJOR_VERSION=2.0.0
    export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx936;gfx938}"
    # DTK 26.10 has no device library for gfx946, which the SDK's default names.
    export FTRAIN_HCU_ARCHS="${FTRAIN_HCU_ARCHS:-gfx936;gfx938}"
    ;;
  2704)
    # The installer selects the AICC version for DTK 27.04.
    export AICC_MAJOR_VERSION=''
    # gfx946 alongside the existing targets for Torch and, by the SDK's default, for the SDK.
    export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx936;gfx938;gfx946}"
    ;;
  *) echo "Unsupported DTK: $DTK_VER" >&2; exit 1 ;;
esac
# Torch's LoadHIP.cmake re-enables HIP with ${HIP_CLANG_PATH}/dcc, and a
# CMAKE_HIP_COMPILER that differs from it makes CMake discard the cache:
# give both the same dcc wrapper around aicc. aicc reads HIP_CLANG_PATH
# to locate clang++, so the variable is not exported here:
# _build_hcu_wheel.sh hands it to the CMake configure alone, and the
# wrapper drops it.
aicc_exe="${FTRAIN_AICC:-$(command -v aicc || echo "$DTK_ROOT/bin/aicc")}"
aicc_dcc_dir="${RUNNER_TEMP:?}/flash-train-aicc-dcc-${GITHUB_RUN_ID:?}-${GITHUB_RUN_ATTEMPT:?}"
mkdir -p "$aicc_dcc_dir"
printf '#!/bin/sh\nexec env -u HIP_CLANG_PATH "%s" "$@"\n' "$aicc_exe" > "$aicc_dcc_dir/dcc"
chmod +x "$aicc_dcc_dir/dcc"
ln -sf "$aicc_dcc_dir/dcc" "$aicc_dcc_dir/clang++"
export FTRAIN_HIP_CLANG_PATH="$aicc_dcc_dir"
export FTRAIN_HIP_COMPILER="$aicc_dcc_dir/dcc"
mkdir -p "$CI_WORK_DIR" "$WHEEL_OUTPUT"
