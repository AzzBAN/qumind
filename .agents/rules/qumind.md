---
trigger: always_on
---

@[CLAUDE.md](../../CLAUDE.md)

## Antigravity (`agy`) Notes

- **Authoritative rules:** `CLAUDE.md` (inlined above) is the single source of truth; `.agents/rules/*.md` pulls in the topic rules from `.claude/rules/**` on demand via glob and model-decision triggers.
- **Project subagents:** `agy` does not auto-load `.claude/agents/*.md`. When delegating work that `CLAUDE.md` assigns to a named project agent (`qumind-architect`, `python-coder`, `rag-engineer`, `db-migration-specialist`, `qa-gatekeeper`, `devops-ci`), read `.claude/agents/<name>.md` and register it with `define_subagent` (with `EnableWriteTools: true` for implementers, migration, QA, and devops) before calling `invoke_subagent`.
