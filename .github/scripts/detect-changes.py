#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Classify changed PR files to skip builds on docs-only changes."""

from __future__ import annotations

import sys


def is_docs_only(path: str) -> bool:
    """Return True if a repository-relative path is documentation/metadata only."""
    lower = path.strip().lower()
    if not lower:
        return True
    if lower.endswith(".md") or lower.startswith("library/docs/"):
        return True
    if lower == "mkdocs.yml" or lower == "license" or lower.startswith("license."):
        return True
    if (
        lower == ".github/codeowners"
        or lower.startswith(".github/issue_template/")
        or lower.startswith(".github/pull_request_template")
    ):
        return True
    return False


def has_code_changes(paths: list[str]) -> bool:
    """Return True when builds should run (any non-docs file or empty list)."""
    cleaned = [p.strip() for p in paths if p.strip()]
    if not cleaned:
        return True
    return not all(is_docs_only(p) for p in cleaned)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    paths = args if args else sys.stdin.read().splitlines()
    print("true" if has_code_changes(paths) else "false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
