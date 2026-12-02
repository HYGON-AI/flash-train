#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Build entry point for local development, CI tests and nightly publication.
set -eo pipefail
usage() {
  cat <<'HELP'
Usage: bash .github/scripts/_build_hcu_wheel.sh [--out-dir DIR] [--build-tests] [--check-only] [--help]
Requires Python >=3.10, importable HCU Torch, DTK and an executable aicc.
Environment: PYTHON (default python), DTK_ROOT (default /opt/dtk),
             FTRAIN_AICC (optional aicc executable path for validation).
The environment must already be installed. This script does not install DTK/Torch/AICC.
HELP
}
out_dir=dist
check_only=0
build_tests=OFF
while [ "$#" -gt 0 ]; do
  case "$1" in
    --out-dir)
      if [ "$#" -lt 2 ] || [ -z "$2" ]; then echo "ERROR: --out-dir requires a directory" >&2; exit 2; fi
      out_dir="$2"; shift 2 ;;
    --build-tests) build_tests=ON; shift ;;
    --check-only) check_only=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
export DTK_ROOT="${DTK_ROOT:-/opt/dtk}"
if [ ! -f "${DTK_ROOT}/env.sh" ]; then
  echo "ERROR: DTK is missing: ${DTK_ROOT}/env.sh. Install/source DTK first." >&2
  exit 1
fi
# Vendor env.sh may refer to unset variables; load it before set -u.
source "${DTK_ROOT}/env.sh"
set -u
python_bin="${PYTHON:-python}"
if ! command -v "$python_bin" >/dev/null 2>&1; then
  echo "ERROR: Python not found: ${python_bin}. Set PYTHON to its executable." >&2
  exit 1
fi
"$python_bin" - <<'PY'
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

def fail(message):
    raise SystemExit(f"ERROR: {message}")

if sys.version_info < (3, 10):
    fail(f"Python >=3.10 is required; found {sys.version.split()[0]}")
try:
    import torch
except Exception as exc:
    fail(f"Torch cannot be imported in {sys.executable}: {exc}. Install a matching HCU Torch wheel.")
if not getattr(torch.version, 'hip', None):
    fail("Torch is not an HCU/HIP build. Install the Torch wheel matching your DTK.")
for module in ('pip', 'scikit_build_core', 'pybind11', 'cmake', 'ninja'):
    if importlib.util.find_spec(module) is None:
        fail(f"Missing build dependency: {module} in {sys.executable}")
if not Path(sysconfig.get_path('include'), 'Python.h').is_file():
    fail('Python development header Python.h is missing')
configured = os.environ.get('FTRAIN_AICC')
candidates = [configured] if configured else [shutil.which('aicc'), str(Path(os.environ['DTK_ROOT']) / 'bin/aicc')]
compiler = next((shutil.which(c) for c in candidates if c and shutil.which(c)), None)
if not compiler:
    fail("AICC is missing. Install AICC, or set FTRAIN_AICC to the aicc executable.")
try:
    result = subprocess.run([compiler, '--version'], check=True, capture_output=True, text=True, timeout=30)
except (OSError, subprocess.SubprocessError) as exc:
    fail(f"AICC cannot run: {compiler}: {exc}")
print(f"Python: {sys.executable} ({sys.version.split()[0]})")
print(f"DTK: {os.environ['DTK_ROOT']}")
print(f"Torch: {torch.__version__}; HIP: {torch.version.hip}")
print(f"AICC: {compiler}\n{result.stdout.strip()}")
print("Environment checks passed (GPU availability is checked by tests, not packaging).")
PY
# Select the HIP compiler before the first CMake configure.
if [[ -n "${FTRAIN_HIP_COMPILER:-}" ]]; then
  hip_compiler="$FTRAIN_HIP_COMPILER"
  if [ ! -x "$hip_compiler" ]; then
    echo "ERROR: DTK HIP compiler is missing or not executable: $hip_compiler" >&2
    exit 1
  fi
  printf 'HIP compiler: %s\n' "$hip_compiler"
  "$hip_compiler" --version
fi
if [ "$check_only" -eq 1 ]; then exit 0; fi
# Interpret relative output paths from the repository root, not the caller's cwd.
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"
if [ ! -f pyproject.toml ]; then
  echo "ERROR: Project configuration not found: ${repo_dir}/pyproject.toml" >&2
  exit 1
fi
# Clear CMake state when switching Torch versions or test options.
rm -rf -- build-wheel
mkdir -p "$out_dir"
staging_dir=$(mktemp -d)
trap 'rm -rf -- "$staging_dir"' EXIT
pybind11_dir=$("$python_bin" -m pybind11 --cmakedir)
torch_dir=$("$python_bin" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent / "share/cmake/Torch")')
arch_args=()
if [[ -n "${FTRAIN_HYGON_HIP_ARCHS:-}" ]]; then
  arch_args+=(--config-settings="cmake.define.FTRAIN_HYGON_HIP_ARCHS=$FTRAIN_HYGON_HIP_ARCHS")
fi
# Torch's LoadHIP.cmake finds its dcc through HIP_CLANG_PATH, but aicc finds
# clang++ through the same variable, so it is scoped to the configure here
# (FTRAIN_HIP_CLANG_PATH comes from common.sh next to the dcc wrapper).
configure_env=()
if [[ -n "${FTRAIN_HIP_CLANG_PATH:-}" ]]; then
  configure_env+=("HIP_CLANG_PATH=$FTRAIN_HIP_CLANG_PATH")
fi
if [[ -z "${FTRAIN_HIP_COMPILER:-}" ]]; then
  aicc_exe="${FTRAIN_AICC:-$(command -v aicc || echo "$DTK_ROOT/bin/aicc")}"
  printf '#!/bin/sh\nexec env -u HIP_CLANG_PATH "%s" "$@"\n' "$aicc_exe" > "$staging_dir/dcc"
  chmod +x "$staging_dir/dcc"
  ln -sf "$staging_dir/dcc" "$staging_dir/clang++"
  hip_compiler="$staging_dir/dcc"
  configure_env=("HIP_CLANG_PATH=$staging_dir")
  printf 'HIP compiler: %s\n' "$hip_compiler"
  "$hip_compiler" --version
fi
env "${configure_env[@]}" "$python_bin" -m pip wheel . --no-deps --no-build-isolation --wheel-dir "$staging_dir" \
  "${arch_args[@]}" \
  --config-settings="cmake.define.CMAKE_HIP_COMPILER=$hip_compiler" \
  --config-settings="cmake.define.FTRAIN_BUILD_TESTS=$build_tests" \
  --config-settings="cmake.define.pybind11_DIR=$pybind11_dir" \
  --config-settings="cmake.define.Torch_DIR=$torch_dir" \
  --config-settings="cmake.define.amd_comgr_DIR=$DTK_ROOT/dcc/comgr/lib64/cmake/amd_comgr"
shopt -s nullglob
wheels=("$staging_dir"/*.whl)
if [ "${#wheels[@]}" -ne 1 ]; then
  echo "ERROR: Expected one wheel, found ${#wheels[@]}" >&2
  exit 1
fi
cp -- "${wheels[0]}" "$out_dir/"
echo "Wheel output: ${out_dir}/$(basename "${wheels[0]}")"
