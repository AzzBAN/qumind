---
trigger: always_on
---

@[CLAUDE.md](../../CLAUDE.md)

## Antigravity (`agy`) Notes

- **Authoritative rules:** `CLAUDE.md` (inlined above) is the single source of truth; `.agents/rules/*.md` pulls in the topic rules from `.claude/rules/**` on demand via glob and model-decision triggers.
- **Workspace subagents:** All 6 project specialists (`qumind-architect`, `python-coder`, `rag-engineer`, `db-migration-specialist`, `qa-gatekeeper`, `devops-ci`) are registered for this workspace in `.agents/agents/*.md` and can be dispatched directly via `invoke_subagent` (`TypeName` = agent name) or run directly with `agy --agent <name>`.
