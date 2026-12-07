"""
Pre-Pandoc Markdown table and caption linter.
Checks for:
  1. Literal '|' inside Table/Figure captions (which Pandoc misparses as a 2-column pipe table)
  2. Blank lines inside Markdown pipe tables
  3. Column-count mismatches across rows within a Markdown pipe table

Usage:
    python3 scripts/lint_md_tables.py manuscript/Nature_Climate_Change_Manuscript.md manuscript/Supplementary_Information.md
"""

import re
import sys


def lint_file(path: str) -> list[str]:
    issues: list[str] = []
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()

    in_table = False
    expected_pipes = 0
    for i, line in enumerate(lines, 1):
        s = line.strip()
        # 1. Flag captions/headings with literal pipes
        if re.match(r"^#{0,4}\s*\*{0,2}(Table|Figure)\s+S?\d+[a-z0-9.]*\s*\|", s):
            issues.append(f"[CAPTION PIPE] {path}:{i}: {s[:90]}")
        # 2. Flag pipe rows followed by a blank line and another pipe row
        if s.startswith("|") and i < len(lines):
            if lines[i].strip() == "" and (i + 1 < len(lines) and lines[i + 1].strip().startswith("|")):
                issues.append(f"[BLANK LINE IN TABLE] {path}:{i}")
        # 3. Check consistent column counts inside pipe tables
        if s.startswith("|"):
            # Strip escaped pipes \| before counting
            n_pipes = s.replace(r"\|", "").count("|")
            if not in_table:
                in_table = True
                expected_pipes = n_pipes
            elif n_pipes != expected_pipes:
                issues.append(
                    f"[PIPE COUNT MISMATCH] {path}:{i}: expected {expected_pipes}, got {n_pipes}: {s[:80]}"
                )
        else:
            in_table = False
            expected_pipes = 0

    return issues


def main() -> None:
    paths = sys.argv[1:]
    if not paths:
        print("Usage: python3 scripts/lint_md_tables.py <file1.md> [file2.md ...]")
        sys.exit(1)
    all_issues: list[str] = []
    for p in paths:
        file_issues = lint_file(p)
        for msg in file_issues:
            print(msg)
        all_issues.extend(file_issues)
    if all_issues:
        print(f"\n[FAIL] Found {len(all_issues)} Markdown table/caption issue(s).")
        sys.exit(1)
    print(f"[✓] Linted {len(paths)} Markdown file(s): 0 table/caption issues.")


if __name__ == "__main__":
    main()
