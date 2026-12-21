"""One-click Gate 1-6 preflight check script for ChemChat.

Checks:
  1. Full headless unit tests (count >= 473, all green)
  2. docs/ is neither tracked nor staged in git
  3. len(agent.TOOLS) <= 15
  4. Local compact prompt + tools JSON < 15000 chars (and < 0.5 * full)
  5. docs/AI_HANDOFF.md <= 150 lines (when present locally)
  6. Golden benchmark & RDKit layout guard (tests/test_golden_benchmark.py + tests/test_layout_guard.py)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import os
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent


def _ensure_repo_on_path(repo_root: Path = REPO_ROOT) -> None:
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def check_unittests(repo_root: Path = REPO_ROOT, min_tests: int = 473) -> tuple[bool, str]:
    """Run full headless unit tests and verify pass + minimum count."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    env["CHEMCHAT_DISABLE_FILE_LOG"] = "1"
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(repo_root / "tests")]
    proc = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m = re.search(r"Ran\s+(\d+)\s+tests?\b", combined)
    ran = int(m.group(1)) if m else 0
    if proc.returncode != 0:
        tail = "\n".join(combined.strip().splitlines()[-12:])
        return False, f"unittest failed (rc={proc.returncode}, ran={ran}):\n{tail}"
    if ran < min_tests:
        return False, f"unittest count {ran} < minimum {min_tests}"
    return True, f"Ran {ran} tests (>= {min_tests}), all OK"


def check_golden_benchmark(repo_root: Path = REPO_ROOT) -> tuple[bool, str]:
    """Gate 6: run independent golden benchmark and RDKit layout guard suites."""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{repo_root / 'tests'}"
    env["CHEMCHAT_DISABLE_FILE_LOG"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "unittest",
        "test_golden_benchmark",
        "test_layout_guard",
    ]
    proc = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m = re.search(r"Ran\s+(\d+)\s+tests?\b", combined)
    ran = int(m.group(1)) if m else 0
    if proc.returncode != 0 or ran == 0:
        tail = "\n".join(combined.strip().splitlines()[-12:])
        return False, f"golden benchmark failed (rc={proc.returncode}, ran={ran}):\n{tail}"
    return True, f"Ran {ran} Gate 6 golden & layout-guard tests, all OK"


def check_docs_untracked(repo_root: Path = REPO_ROOT) -> tuple[bool, str]:
    """Ensure docs/ has no tracked or staged files."""
    ls_proc = subprocess.run(
        ["git", "ls-files", "docs"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    if ls_proc.returncode != 0:
        return False, f"git ls-files failed: {ls_proc.stderr.strip()}"
    staged_proc = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--", "docs"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    if staged_proc.returncode != 0:
        return False, f"git diff --cached failed: {staged_proc.stderr.strip()}"
    tracked = [line.strip() for line in ls_proc.stdout.splitlines() if line.strip()]
    staged = [line.strip() for line in staged_proc.stdout.splitlines() if line.strip()]
    if tracked or staged:
        return False, f"docs/ must not be tracked or staged (tracked={tracked}, staged={staged})"
    return True, "docs/ untracked and unstaged"


def check_tools_limit(max_tools: int = 15, repo_root: Path = REPO_ROOT) -> tuple[bool, str]:
    """Ensure len(agent.TOOLS) <= max_tools."""
    _ensure_repo_on_path(repo_root)
    from chemchat import agent

    count = len(agent.TOOLS)
    if count > max_tools:
        return False, f"len(TOOLS)={count} exceeds max {max_tools}"
    return True, f"len(TOOLS)={count} <= {max_tools}"


def check_compact_budget(max_chars: int = 15000, repo_root: Path = REPO_ROOT) -> tuple[bool, str]:
    """Ensure local compact protocol fits within max_chars and < 50% of full protocol."""
    _ensure_repo_on_path(repo_root)
    from chemchat import agent

    full_tools = agent._tools_openai(compact=False)
    compact_tools = agent._tools_openai(compact=True)
    full_chars = len(agent.SYSTEM) + len(json.dumps(full_tools, ensure_ascii=False))
    compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(compact_tools, ensure_ascii=False))
    if compact_chars >= max_chars:
        return False, f"compact_chars={compact_chars} >= {max_chars}"
    if compact_chars * 2 >= full_chars:
        return False, f"compact_chars={compact_chars} is not < 0.5 * full_chars ({full_chars})"
    return True, f"compact_chars={compact_chars} < {max_chars} (full={full_chars})"


def check_handoff_lines(repo_root: Path = REPO_ROOT, max_lines: int = 150) -> tuple[bool, str]:
    """Ensure docs/AI_HANDOFF.md does not exceed max_lines when present."""
    handoff = repo_root / "docs" / "AI_HANDOFF.md"
    if not handoff.exists():
        return True, "docs/AI_HANDOFF.md not present locally (skipped)"
    lines = handoff.read_text(encoding="utf-8").splitlines()
    if len(lines) > max_lines:
        return False, f"docs/AI_HANDOFF.md has {len(lines)} lines > {max_lines}"
    return True, f"docs/AI_HANDOFF.md {len(lines)} <= {max_lines} lines"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChemChat Gate preflight checks")
    parser.add_argument("--skip-tests", action="store_true", help="Skip running unittest suite")
    args = parser.parse_args(argv)

    checks: list[tuple[str, callable]] = []
    if not args.skip_tests:
        checks.append(("unittests", lambda: check_unittests(REPO_ROOT)))
    checks.extend([
        ("docs_untracked", lambda: check_docs_untracked(REPO_ROOT)),
        ("tools_limit", lambda: check_tools_limit(15, REPO_ROOT)),
        ("compact_budget", lambda: check_compact_budget(15000, REPO_ROOT)),
        ("handoff_lines", lambda: check_handoff_lines(REPO_ROOT, 150)),
    ])
    if not args.skip_tests:
        checks.append(("golden_benchmark", lambda: check_golden_benchmark(REPO_ROOT)))

    all_ok = True
    for name, fn in checks:
        ok, msg = fn()
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {msg}")
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
