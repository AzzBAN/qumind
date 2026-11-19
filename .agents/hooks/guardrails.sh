#!/bin/sh
# Antigravity PreToolUse guardrails matching .claude/settings.json deny rules.
# Reads camelCase hook payload on stdin; writes {"decision": "ask"|"deny", ...} on stdout.

exec python3 -c '
import fnmatch
import json
import os
import re
import sys
from pathlib import Path


def allow_default() -> None:
    print(json.dumps({"decision": "ask"}))
    sys.exit(0)


def deny(reason: str) -> None:
    print(json.dumps({"decision": "deny", "reason": reason}))
    sys.exit(0)


try:
    payload = json.load(sys.stdin)
except Exception:
    allow_default()

tool_call = payload.get("toolCall") or {}
tool_name = tool_call.get("name") or ""
args = tool_call.get("args") or {}
cwd = payload.get("cwd") or ""

repo_root = Path(__file__).resolve().parent.parent.parent if "__file__" in globals() else Path.cwd().parent
if cwd:
    repo_root = Path(cwd).resolve()

if tool_name in ("read_file", "view_file"):
    raw_path = args.get("Path") or args.get("AbsolutePath") or ""
    if raw_path:
        p = Path(raw_path)
        if not p.is_absolute():
            p = (repo_root / p).resolve()
        else:
            p = p.resolve()
        try:
            rel = p.relative_to(repo_root).as_posix()
        except ValueError:
            rel = p.as_posix()

        name = p.name
        blocked_env_patterns = (
            ".env",
            ".env.local",
            ".env.*.local",
            ".env.development",
            ".env.test",
            ".env.production",
            ".env.prod",
            ".env.staging",
        )
        if name != ".env.example" and any(fnmatch.fnmatch(name, pat) for pat in blocked_env_patterns):
            deny(f"Reading secret environment file ({name}) is blocked by Qumind guardrails.")
        if rel == "secrets" or rel.startswith("secrets/") or "/secrets/" in f"/{rel}/":
            deny(f"Reading files under secrets/ ({rel}) is blocked by Qumind guardrails.")

elif tool_name == "run_command":
    cmd = args.get("CommandLine") or ""
    # Check shell segments separated by &&, ||, ;, |, or newlines
    segments = [s.strip() for s in re.split(r"(?:&&|\|\||[;|\n])", cmd) if s.strip()]
    forbidden_sdks = (
        "anthropic",
        "google-genai",
        "cohere",
        "voyageai",
        "mistralai",
        "langchain",
        "llama-index",
    )
    for seg in segments:
        if re.match(r"^(?:sudo\s+)?pip3?\s+install\b", seg):
            deny("Use uv instead of pip/pip3 (Qumind uses uv exclusively).")
        if re.match(r"^(?:sudo\s+)?poetry\b", seg):
            deny("Use uv instead of poetry (Qumind uses uv exclusively).")
        if re.match(r"^uv\s+add\b", seg):
            tokens = seg.split()
            for tok in tokens[2:]:
                pkg = re.split(r"[<>=!~;\[]", tok, maxsplit=1)[0].lower()
                if any(pkg == bad or pkg.startswith(f"{bad}-") for bad in forbidden_sdks):
                    deny(f"Adding forbidden dependency ({pkg}) is blocked by Qumind policy (local models only; no hosted-model SDKs or heavyweight orchestration frameworks).")
        if re.match(r"^git\s+push\b", seg) and re.search(r"(?:^|\s)(?:-f|--force)(?:\s|$|=)", seg):
            deny("Force-pushing (git push -f/--force) is blocked by Qumind guardrails.")

allow_default()
'
