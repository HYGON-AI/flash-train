#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Build entry point for local development, CI tests and nightly publication: the C SDK into build/, the torch
# binding's wheel out of python/ with build-python/ as its build directory.
set -eo pipefail
usage() {
  cat <<'HELP'
Usage: bash build_wheel.sh [options]
       (.github/scripts/_build_hcu_wheel.sh takes the same options; CI runs it.)

Builds the C SDK (library/) into build/, then the wheel of the torch binding (python/) into the
output directory as flash_train-<version>.whl, both steps from the repository root. build/ and
build-python/ are cleared first, so Torch versions, architectures and test options never mix.

Options:
  --out-dir DIR        The wheel's directory (default: dist). A relative path is taken from the
                       repository root.
  --arch LIST          The HCU architectures the SDK builds for, ';'- or ','-separated, for example
                       gfx936,gfx938: overrides FTRAIN_HCU_ARCHS.
  --build-tests        Also build the SDK's tests, build/bin/flash_train_test_*; run them on a
                       machine with an HCU: ctest --test-dir build. googletest comes from the
                       environment's GTest package, else is fetched from GitHub.
  --check-only         Check the environment and exit without building.
  --help, -h           Print this help.

Environment:
  PYTHON               The Python the wheel is built for (default: python): version 3.10 or later
                       with its development headers, an importable HCU (HIP) build of Torch, and
                       pip, scikit-build-core, cmake, ninja and pybind11 installed in it. It
                       selects the wheel's Torch version.
  DTK_ROOT             The DTK installation (default: /opt/dtk): its env.sh is sourced, and its
                       aicc is the compiler unless FTRAIN_AICC or PATH names one.
  MAX_JOBS             The parallelism of the SDK's build (default: nproc).
  FTRAIN_AICC          The aicc executable. Default: aicc on PATH, else $DTK_ROOT/bin/aicc.
  FTRAIN_HCU_ARCHS     The HCU architectures of the SDK's sources, ';'-separated (default:
                       gfx936;gfx938;gfx946) unless --arch says otherwise. gfx946 needs a DTK with
                       its device library, which 26.10 is not: there, name gfx936;gfx938. Kernels
                       in a gfx936/ or gfx938/ directory build for their own architecture.
  FTRAIN_HIP_COMPILER  The HIP compiler of the wheel's configure (optional). Default: a wrapper
                       of aicc: Torch's CMake re-enables HIP with $HIP_CLANG_PATH/dcc and
                       discards a configure whose compiler differs from it, so one given here
                       has to be that dcc.
  FTRAIN_ROOT          Read by the wheel's configure, not by this script (optional). When set,
                       the wheel binds to the SDK at that installed prefix or build tree
                       instead of build/.

The SDK builds Release as a shared library; the wheel's build type is scikit-build-core's
cmake.build-type setting (Release). Exit status 2 is a wrong invocation, 1 a missing
prerequisite. The environment must already be installed: nothing here installs or replaces
DTK, Torch or AICC.
HELP
}
out_dir=dist
check_only=0
build_tests=OFF
# The architectures: --arch's list, else FTRAIN_HCU_ARCHS, else the SDK's default.
archs="${FTRAIN_HCU_ARCHS:-}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --out-dir)
      if [ "$#" -lt 2 ] || [ -z "$2" ]; then echo "ERROR: --out-dir requires a directory" >&2; exit 2; fi
      out_dir="$2"; shift 2 ;;
    --arch)
      if [ "$#" -lt 2 ] || [ -z "$2" ]; then echo "ERROR: --arch requires a list of architectures" >&2; exit 2; fi
      archs="$2"; shift 2 ;;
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
# The HIP compiler of the wheel's configure: Torch's LoadHIP.cmake re-enables HIP with
# ${HIP_CLANG_PATH}/dcc, and a CMAKE_HIP_COMPILER that differs from it makes CMake discard
# the cache, so both get the same compiler unless one is given.
if [[ -n "${FTRAIN_HIP_COMPILER:-}" ]]; then
  hip_compiler="$FTRAIN_HIP_COMPILER"
  if [ ! -x "$hip_compiler" ]; then
    echo "ERROR: DTK HIP compiler is missing or not executable: $hip_compiler" >&2
    exit 1
  fi
fi
if [ "$check_only" -eq 1 ]; then exit 0; fi
# Interpret relative output paths from the repository root, not the caller's cwd.
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"
if [ ! -f python/pyproject.toml ]; then
  echo "ERROR: Project configuration not found: ${repo_dir}/python/pyproject.toml" >&2
  exit 1
fi
# Clear CMake state when switching Torch versions, test options or architectures.
rm -rf -- build build-python
mkdir -p "$out_dir"
staging_dir=$(mktemp -d)
trap 'rm -rf -- "$staging_dir"' EXIT
aicc_exe="${FTRAIN_AICC:-$(command -v aicc || echo "$DTK_ROOT/bin/aicc")}"
archs="${archs//,/;}"
arch_args=()
if [[ -n "$archs" ]]; then
  arch_args+=("-DFTRAIN_HCU_ARCHS=$archs")
fi
# The SDK: aicc compiles its HIP sources as CMake's HIP compiler, with no Torch in the configure.
printf 'SDK architectures: %s\n' "${archs:-gfx936;gfx938;gfx946}"
cmake -S library -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="$aicc_exe" -DFTRAIN_BUILD_TESTS="$build_tests" "${arch_args[@]}"
cmake --build build --parallel "${MAX_JOBS:-$(nproc)}"
# The wheel: Torch's CMake finds its dcc through HIP_CLANG_PATH, but aicc finds clang++
# through the same variable, so it is scoped to the configure here: the wrapper drops it.
configure_env=()
if [[ -z "${FTRAIN_HIP_COMPILER:-}" ]]; then
  printf '#!/bin/sh\nexec env -u HIP_CLANG_PATH "%s" "$@"\n' "$aicc_exe" > "$staging_dir/dcc"
  chmod +x "$staging_dir/dcc"
  ln -sf "$staging_dir/dcc" "$staging_dir/clang++"
  hip_compiler="$staging_dir/dcc"
  configure_env=("HIP_CLANG_PATH=$staging_dir")
  printf 'Wheel HIP compiler: %s\n' "$hip_compiler"
  "$hip_compiler" --version
fi
pybind11_dir=$("$python_bin" -m pybind11 --cmakedir)
torch_dir=$("$python_bin" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent / "share/cmake/Torch")')
env "${configure_env[@]}" "$python_bin" -m pip wheel python/ --no-deps --no-build-isolation --wheel-dir "$staging_dir" \
  --config-settings="cmake.define.CMAKE_HIP_COMPILER=$hip_compiler" \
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
if [ "$build_tests" = ON ]; then
  echo "C++ tests: $(ls build/bin/flash_train_test_* | wc -l) executables under build/bin"
fi
