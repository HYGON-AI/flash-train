"""Offline regression checks for selecting and verifying the AICC compiler."""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "_build_hcu_wheel.sh"
BLOCKS = re.findall(r"<<'PY'\n(.*?)\nPY", SCRIPT.read_text(), re.DOTALL)
SELECT_COMPILER, VERIFY_CACHE = (compile(block, str(SCRIPT), "exec") for block in BLOCKS)


class AiccCompilerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.dtk = self.root / "dtk with spaces"
        self.external = self.root / "other-aicc"
        self.make_installation(self.dtk)
        self.make_installation(self.external)
        (self.root / "Python.h").touch()

    def make_installation(self, root):
        for name in ("bin/aicc", "aillvm/bin/clang++"):
            executable = root / name
            executable.parent.mkdir(parents=True, exist_ok=True)
            executable.touch()
            executable.chmod(0o755)

    def which(self, name):
        path = self.external / "bin/aicc" if name == "aicc" else Path(name)
        return str(path) if path.is_file() else None

    def select(self, configured=None, version_error=False):
        stdout = io.StringIO()
        stderr = io.StringIO()
        env = {"DTK_ROOT": str(self.dtk)}
        if configured:
            env["FTRAIN_AICC"] = str(configured)
        version = subprocess.CompletedProcess([], 0, stdout="AICC test version\n", stderr="")
        failure = subprocess.CalledProcessError(1, ["clang++", "--version"])
        with (patch.dict(os.environ, env, clear=True),
              patch.dict(sys.modules, torch=SimpleNamespace(
                  __version__="2.13.0+dtk2610.test", version=SimpleNamespace(hip="test"))),
              patch("importlib.util.find_spec", return_value=object()),
              patch("sysconfig.get_path", return_value=str(self.root)),
              patch("shutil.which", side_effect=self.which),
              patch("subprocess.run", side_effect=[version, failure] if version_error else None,
                    return_value=version) as run,
              redirect_stdout(stdout), redirect_stderr(stderr)):
            exec(SELECT_COMPILER, {})
        return stdout.getvalue().strip(), stderr.getvalue(), run.call_args_list

    def test_dtk_installation_takes_precedence_over_path(self):
        compiler, logs, calls = self.select()
        expected = self.dtk / "aillvm/bin/clang++"
        self.assertEqual(compiler, str(expected))
        self.assertEqual(calls[0].args[0], [str(self.dtk / "bin/aicc"), "--version"])
        self.assertEqual(calls[1].args[0], [str(expected), "--version"])
        self.assertIn("AICC Clang:", logs)

    def test_explicit_installation_selects_its_own_clang(self):
        compiler, _, _ = self.select(self.external / "bin/aicc")
        self.assertEqual(compiler, str(self.external / "aillvm/bin/clang++"))

    def test_missing_explicit_aicc_does_not_fall_back(self):
        with self.assertRaisesRegex(SystemExit, "AICC is missing"):
            self.select(self.root / "missing/aicc")

    def test_missing_aicc_clang_does_not_use_legacy_dtk_clang(self):
        (self.dtk / "aillvm/bin/clang++").unlink()
        legacy = self.dtk / "llvm/bin/clang++"
        legacy.parent.mkdir(parents=True)
        legacy.touch()
        with self.assertRaisesRegex(SystemExit, "AICC Clang is missing"):
            self.select()

    def test_clang_version_failure_stops_selection(self):
        with self.assertRaisesRegex(SystemExit, "AICC Clang cannot run"):
            self.select(version_error=True)

    def verify_cache(self, cxx, hip):
        build = self.root / "build-wheel"
        build.mkdir(exist_ok=True)
        (build / "CMakeCache.txt").write_text(
            f"CMAKE_CXX_COMPILER:FILEPATH={cxx}\nCMAKE_HIP_COMPILER:STRING={hip}\n")
        with (patch("pathlib.Path.read_text", return_value=(build / "CMakeCache.txt").read_text()),
              patch.object(sys, "argv", ["-", str(self.dtk / "aillvm/bin/clang++")]),
              redirect_stdout(io.StringIO())):
            exec(VERIFY_CACHE, {})

    def test_cache_accepts_the_selected_compiler(self):
        compiler = self.dtk / "aillvm/bin/clang++"
        self.verify_cache(compiler, compiler)

    def test_cache_rejects_a_switched_cxx_or_hip_compiler(self):
        expected = self.dtk / "aillvm/bin/clang++"
        other = self.external / "aillvm/bin/clang++"
        for cxx, hip in [(other, expected), (expected, other), (expected, "")]:
            with self.subTest(cxx=cxx, hip=hip):
                with self.assertRaisesRegex(SystemExit, "expected AICC Clang"):
                    self.verify_cache(cxx, hip)


if __name__ == "__main__":
    unittest.main()
