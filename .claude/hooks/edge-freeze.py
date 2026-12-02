#!/usr/bin/env python3
"""Claude Code PreToolUse guard: the Edge pricing engine is frozen for the experiments of 2026-12-01
(backend/docs/superpowers/specs/2026-12-01-*-experiment.md) through 2027-01-31. Samir's rule, set 2026-12-01.
Blocks edits to the frozen files, shell commands that write them, and Railway EDGE_ variable changes.
To lift it before then, Samir removes this hook himself."""
import json, re, sys
from datetime import date
END = date(2027, 1, 31)
FROZEN = re.compile(r"backend/src/edge/(engine|config|opportunities|quotes)\.py|backend/src/config\.py|src/edge/(engine|config|opportunities|quotes)\.py")
WRITES = re.compile(r"sed\s+-i|>|\btee\b|\bmv\b|\bcp\b|\brm\b|git\s+(checkout|restore|apply|am|cherry-pick|revert|reset|stash|merge|rebase|pull)|patch\b|perl\s+-[a-z]*i|\.write|open\(")
if date.today() > END:
    sys.exit(0)
d = json.load(sys.stdin)
tool, inp = d.get("tool_name", ""), d.get("tool_input", {}) or {}
why = None
if tool in ("Edit", "Write", "MultiEdit", "NotebookEdit") and FROZEN.search(str(inp.get("file_path", ""))):
    why = "edits to a frozen Edge pricing file"
elif tool == "Bash":
    c = str(inp.get("command", ""))
    if FROZEN.search(c) and WRITES.search(c):
        why = "a shell command that may write a frozen Edge pricing file"
    elif re.search(r"git\s+commit", c) and re.search(r"--no-verify|\s-[a-zA-Z]*n", c):
        why = "skipping the freeze check"
    elif re.search(r"railway\s+variables\s+.*--set", c) and re.search(r"EDGE_", c, re.I):
        why = "changing an EDGE_ setting on Railway"
elif "set-variables" in tool and re.search(r"edge_", json.dumps(inp), re.I):
    why = "changing an EDGE_ setting on Railway"
if why:
    print(f"BLOCKED: {why}. Samir froze the Edge pricing engine, thresholds and book weights through {END} "
          "for the 2026-12-01 experiments. Do not change them or work around this; tell Samir what you wanted to change.", file=sys.stderr)
    sys.exit(2)
sys.exit(0)
