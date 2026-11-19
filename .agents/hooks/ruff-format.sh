#!/bin/sh
# Antigravity PostToolUse hook matching .claude/settings.json ruff auto-format/fix.
# Reads camelCase hook payload on stdin; always writes {} on stdout.

python3 -c '
import json
import shutil
import subprocess
import sys
from pathlib import Path

try:
    payload = json.load(sys.stdin)
except Exception:
    sys.exit(0)

if payload.get("error"):
    sys.exit(0)

tool_call = payload.get("toolCall") or {}
args = tool_call.get("args") or {}
raw_path = args.get("Path") or args.get("TargetFile") or ""
if not raw_path or not raw_path.endswith(".py"):
    sys.exit(0)

cwd = payload.get("cwd") or ""
repo_root = Path(cwd).resolve() if cwd else Path.cwd().parent
target = Path(raw_path)
if not target.is_absolute():
    target = (repo_root / target).resolve()

if not target.is_file() or not (repo_root / "pyproject.toml").is_file():
    sys.exit(0)

uv = shutil.which("uv")
if not uv:
    sys.exit(0)

for cmd in (
    [uv, "run", "--quiet", "ruff", "format", str(target)],
    [uv, "run", "--quiet", "ruff", "check", "--fix", str(target)],
):
    subprocess.run(
        cmd,
        cwd=str(repo_root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
' >/dev/null 2>&1 || true

printf '{}\n'
exit 0
