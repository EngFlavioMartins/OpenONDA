#!/usr/bin/env python3
"""Count style-guide violations in the tracked files and fail when a count is too high.

Each pattern that CONTRIBUTING.md forbids is a regular expression run with ``git grep`` over the
tracked files. ``scripts/style_limits.json`` holds the highest count allowed for each. After a
clean-up, ``--update`` lowers the limits to the new counts; it never raises one.

Lines that match a pattern but are correct (an installer default path, a GPU model in a table)
go in ``scripts/style_allow.txt`` as ``path:text``, with ``text`` a part of the matching line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
LIMITS_FILE = ROOT / "scripts" / "style_limits.json"
ALLOW_FILE = ROOT / "scripts" / "style_allow.txt"

ALL = ["openonda", "tutorials", "docs"]
CODE = ["openonda", "tutorials"]

PATTERNS: dict[str, tuple[str, str, list[str]]] = {
    "dates": (
        "-E",
        r"\b[0-9]{1,2} (Nov|Dec|Oct|Sep)\b|\b(Nov|Dec|Oct)[a-z]* 20[0-9]{2}\b",
        ALL,
    ),
    "machines": (
        "-E",
        r"\b(DelftBlue|Workstation|workstation|laptop|MacBook|XPS|Syncthing|Nextcloud|RTX|A100)\b",
        ALL,
    ),
    "personal_paths": ("-E", r"~/[A-Za-z]|/home/[a-z]", ALL),
    "people": ("-E", r"\b(Flavio, |user chose|supervising session|worktree)\b", ALL),
    "papers": ("-iE", r"\b(paper ?[12]|thesis)\b", CODE),
    "case_references": ("-E", r"\bcase 0[0-9]\b", CODE),
    "commit_hashes": ("-E", r"`[0-9a-f]{7,9}`", ["tutorials", "docs"]),
    "incidents": (
        "-E",
        r"\b(spin-up tests?|pre-run|first runs? of|stopped the coupling|the run stopped|decision run)\b",
        ALL,
    ),
    "history_words": (
        "-E",
        r"#.*\b(previously|no longer|used to|before the fix|superseded)\b",
        ["*.py"],
    ),
    "non_ascii_python": ("-P", r"[^\x00-\x7F]", ["*.py"]),
    "banners": ("-E", r"^\s*# ?[-=#*]{4,}", ["*.py"]),
    "object_type": ("-E", r"^\s+\w+ : object", ["*.py"]),
    "broad_excepts": ("-E", r"except (Exception|BaseException)", ["openonda"]),
}
"""Options of ``git grep``, pattern and paths of each check."""


def read_allow() -> list[tuple[str, str]]:
    """Return the path and the text of every line that is allowed to match."""
    if not ALLOW_FILE.exists():
        return []
    entries = []
    for line in ALLOW_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            path, _, text = line.partition(":")
            entries.append((path, text))
    return entries


def grep(options: str, pattern: str, paths: list[str]) -> list[str]:
    """Return the matching lines of the tracked files as ``path:line:text``."""
    result = subprocess.run(
        ["git", "grep", "-nI", options, pattern, "--", *paths],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode not in (0, 1):
        sys.exit(result.stderr)
    return result.stdout.splitlines()


def long_comment_blocks() -> list[str]:
    """Return runs of four or more comment lines in tutorial setup.py files."""
    files = subprocess.run(
        ["git", "ls-files", "tutorials/**/setup.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.split()
    hits = []
    for name in files:
        run = 0
        for number, line in enumerate((ROOT / name).read_text().splitlines(), 1):
            if re.match(r"\s*#", line):
                run += 1
                if run == 4:
                    hits.append(f"{name}:{number - 3}:")
            else:
                run = 0
    return hits


def counts(show: str | None) -> dict[str, int]:
    """Return the number of hits of every check, and print those of the check ``show``."""
    allow = read_allow()
    result = {}
    for name, (options, pattern, paths) in PATTERNS.items():
        hits = [
            hit
            for hit in grep(options, pattern, paths)
            if not any(hit.startswith(p + ":") and t in hit for p, t in allow)
        ]
        result[name] = len(hits)
        if show == name:
            print("\n".join(hits))
    hits = long_comment_blocks()
    result["long_comment_blocks"] = len(hits)
    if show == "long_comment_blocks":
        print("\n".join(hits))
    return result


def main() -> None:
    """Print the count and the limit of every check; exit with 1 if a count is above it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help="lower the stored limits")
    parser.add_argument("--show", metavar="NAME", help="print the hits of one pattern")
    args = parser.parse_args()

    found = counts(args.show)
    limits = json.loads(LIMITS_FILE.read_text()) if LIMITS_FILE.exists() else {}

    failed = False
    for name, count in found.items():
        limit = limits.get(name, count)
        status = "ok" if count <= limit else "FAIL"
        failed |= count > limit
        print(f"{name:22s} {count:5d}  limit {limit:5d}  {status}")

    if args.update:
        new = {name: min(count, limits.get(name, count)) for name, count in found.items()}
        LIMITS_FILE.write_text(json.dumps(new, indent=2) + "\n")
        print(f"limits written to {LIMITS_FILE.relative_to(ROOT)}")
    elif failed:
        print("\nA count rose above its limit. Run with --show NAME to see the lines.")
        sys.exit(1)


if __name__ == "__main__":
    main()
