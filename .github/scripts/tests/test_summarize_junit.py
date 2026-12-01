# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Tests for summarize-junit.py."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "summarize-junit.py"
SPEC = importlib.util.spec_from_file_location("summarize_junit", SCRIPT_PATH)
SUMMARIZE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules[SPEC.name] = SUMMARIZE
SPEC.loader.exec_module(SUMMARIZE)


class SummarizeJunitTests(unittest.TestCase):
    def test_renders_pytest_and_gtest_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cpp_tests.xml").write_text(
                '<testsuites tests="5" failures="0" disabled="1" errors="0" time="1.25">'
                '<testsuite name="All" tests="5" failures="0" disabled="1" errors="0" time="1.25">'
                '<testcase name="Run" classname="GemmTest" time="1.25"/>'
                '</testsuite></testsuites>',
                encoding="utf-8",
            )
            (root / "python_tests.xml").write_text(
                '<testsuites><testsuite name="pytest" tests="4" failures="1" errors="0" skipped="1" time="2.5">'
                '<testcase classname="test_op" name="test_fail" time="0.5">'
                '<failure message="AssertionError: mismatch">trace</failure></testcase>'
                '</testsuite></testsuites>',
                encoding="utf-8",
            )

            md = SUMMARIZE.render_markdown("DTK 26.10 / torch 2.11.0", root)
            self.assertIn("| `cpp_tests` | 4 | 0 | 0 | 1 | 5 | 1.25s |", md)
            self.assertIn("| `python_tests` | 2 | 1 | 0 | 1 | 4 | 2.50s |", md)
            self.assertIn("`test_op.test_fail`: AssertionError: mismatch", md)

    def test_empty_directory_is_non_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = SUMMARIZE.render_markdown("DTK 26.10 / torch 2.13.0", Path(tmp))
            self.assertIn("No JUnit XML reports found", md)

    def test_main_appends_to_summary_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = root / "summary.md"
            rc = SUMMARIZE.main(["--title", "EmptyRun", "--report-dir", str(root), "--summary-file", str(summary)])
            self.assertEqual(rc, 0)
            self.assertIn("### Test Summary: EmptyRun", summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
