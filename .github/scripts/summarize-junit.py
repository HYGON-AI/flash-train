#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Render JUnit XML test reports (GoogleTest / pytest) into Markdown."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


@dataclass
class SuiteStats:
    """Aggregated statistics for a single JUnit XML report."""

    label: str
    tests: int = 0
    failures: int = 0
    errors: int = 0
    skipped: int = 0
    duration: float = 0.0
    failed_cases: list[tuple[str, str]] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return max(0, self.tests - self.failures - self.errors - self.skipped)


def _int_attr(elem: ET.Element, name: str) -> int:
    raw = elem.attrib.get(name, "0")
    try:
        return int(float(raw))
    except ValueError:
        return 0


def _float_attr(elem: ET.Element, name: str) -> float:
    raw = elem.attrib.get(name, "0")
    try:
        return float(raw)
    except ValueError:
        return 0.0


def parse_junit_xml(path: Path) -> SuiteStats:
    """Parse one JUnit XML file into SuiteStats."""
    tree = ET.parse(path)
    root = tree.getroot()
    if root.tag == "testsuites":
        suites = list(root.findall("testsuite"))
        if not suites:
            suites = [root]
    elif root.tag == "testsuite":
        suites = [root]
    else:
        suites = list(root.findall(".//testsuite"))

    stats = SuiteStats(label=path.stem)
    if root.tag == "testsuites" and "tests" in root.attrib:
        stats.tests = _int_attr(root, "tests")
        stats.failures = _int_attr(root, "failures")
        stats.errors = _int_attr(root, "errors")
        stats.skipped = _int_attr(root, "skipped") + _int_attr(root, "disabled")
        stats.duration = _float_attr(root, "time")
    else:
        for suite in suites:
            stats.tests += _int_attr(suite, "tests")
            stats.failures += _int_attr(suite, "failures")
            stats.errors += _int_attr(suite, "errors")
            stats.skipped += _int_attr(suite, "skipped") + _int_attr(suite, "disabled")
            stats.duration += _float_attr(suite, "time")

    for case in root.iter("testcase"):
        failure = case.find("failure")
        if failure is None:
            failure = case.find("error")
        if failure is None:
            continue
        classname = case.attrib.get("classname", "").strip()
        name = case.attrib.get("name", "unknown").strip()
        full_name = f"{classname}.{name}" if classname else name
        message = (failure.attrib.get("message") or (failure.text or "")).strip()
        first_line = message.splitlines()[0] if message else ""
        stats.failed_cases.append((full_name, first_line[:160]))

    return stats


def render_markdown(title: str, report_dir: Path) -> str:
    """Render all *.xml reports under report_dir as a Markdown summary."""
    xml_files = sorted(report_dir.glob("**/*.xml")) if report_dir.exists() else []
    lines = [f"### Test Summary: {title}", ""]
    if not xml_files:
        lines.append("_No JUnit XML reports found._")
        lines.append("")
        return "\n".join(lines)

    lines.extend([
        "| Suite | Passed | Failed | Errors | Skipped | Total | Duration |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    failed_entries: list[tuple[str, str]] = []
    for xml_path in xml_files:
        try:
            stats = parse_junit_xml(xml_path)
        except ET.ParseError as exc:
            lines.append(f"| `{xml_path.name}` | - | - | - | - | - | parse error: {exc} |")
            continue
        lines.append(
            f"| `{stats.label}` | {stats.passed} | {stats.failures} | "
            f"{stats.errors} | {stats.skipped} | {stats.tests} | {stats.duration:.2f}s |"
        )
        failed_entries.extend(stats.failed_cases)

    if failed_entries:
        lines.extend(["", "**Failed / Errored Cases:**", ""])
        for name, msg in failed_entries[:10]:
            detail = f": {msg}" if msg else ""
            lines.append(f"- `{name}`{detail}")
        if len(failed_entries) > 10:
            lines.append(f"- ... and {len(failed_entries) - 10} more")

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", required=True, help="Heading for the test summary")
    parser.add_argument("--report-dir", default="output", help="Directory to scan for JUnit XML files")
    parser.add_argument(
        "--summary-file",
        default=os.environ.get("GITHUB_STEP_SUMMARY", ""),
        help="File to append Markdown summary to (defaults to $GITHUB_STEP_SUMMARY)",
    )
    args = parser.parse_args(argv)

    markdown = render_markdown(args.title, Path(args.report_dir))
    if args.summary_file:
        summary_path = Path(args.summary_file)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("a", encoding="utf-8") as fh:
            fh.write(markdown + "\n")
    else:
        sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
