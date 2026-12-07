#!/usr/bin/env python3
"""Lightweight, progressive-disclosure task-specific context compiler for Elodin Workbench.

Prepares a compact, complete briefing (~1.5k-2.5k tokens) for any task ID from .harness/
artifacts so every fresh subagent has 100% of the context it needs with zero context bloat.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / ".harness"


def git_revision() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "uncommitted"


def _read_bounded(path: Path, max_lines: int = 80) -> str:
    if not path.exists():
        return f"(missing: {path.name})"
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    return "\n".join(lines[:max_lines]) + f"\n... [truncated {len(lines) - max_lines} more lines; read `{path.relative_to(ROOT)}` if needed]"


def compile_briefing(task_id: str) -> str:
    tasks = json.loads((HARNESS / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    reqs = json.loads((HARNESS / "requirements.json").read_text(encoding="utf-8"))["requirements"]
    ledger = json.loads((HARNESS / "ledger.json").read_text(encoding="utf-8"))
    current_state = _read_bounded(HARNESS / "CURRENT_STATE.md", max_lines=35)

    task = next((t for t in tasks if t["id"] == task_id), None)
    if task is None:
        available = ", ".join(t["id"] for t in tasks)
        raise SystemExit(f"Unknown task_id '{task_id}'. Available: {available}")

    # Include ONLY pending/in_progress requirements plus a compact count of done ones
    open_reqs = [r for r in reqs if r["status"] != "done"]
    done_count = len(reqs) - len(open_reqs)
    req_lines = "\n".join(
        f"- [{r['id']}] ({r['status']}) {r['title']}: {r['criteria']}" for r in open_reqs
    ) or f"- All {done_count} registered requirements currently marked done."

    # Load ONLY the task-specified wiki pages (progressive disclosure!)
    wiki_pages = task.get("wiki_pages") or ["failed-approaches.md"]
    wiki_sections = []
    for wp in wiki_pages:
        wiki_sections.append(f"### Wiki: `{wp}`\n{_read_bounded(HARNESS / 'wiki' / wp, max_lines=70)}")
    wiki_blob = "\n\n".join(wiki_sections)

    scope_files = task.get("scope_files") or []
    scope_lines = "\n".join(f"- `{p}`" for p in scope_files) or "- (see task description)"
    acceptance = task.get("acceptance") or "Verify with targeted pytest tests and update evidence."

    briefing = f"""# Task Briefing: {task['id']} — {task['title']}

## 1. Mission & Open Requirements ({done_count} prior reqs done)
{req_lines}

## 2. Task Contract & Ownership
- **Stage**: {task['stage']} | **Task ID**: `{task['id']}` | **Status**: `{task['status']}` | **Deps**: {task['deps']}
- **Git HEAD**: `{git_revision()}`
- **API Ledger**: `${ledger['total_spent_usd']:.6f}` / `${ledger['authorized_ceiling_usd']:.2f}` USD spent (remaining: `${ledger['authorized_ceiling_usd'] - ledger['total_spent_usd']:.4f}`)
- **Owned Files (stay strictly within scope to avoid parallel conflicts)**:
{scope_lines}
- **Acceptance Criteria**: {acceptance}

## 3. Hard Invariants (NEVER Violate)
1. **Secret Hygiene**: NEVER read `.env.elodin-eval`, print API keys, or stage `.env*`.
2. **Real Elodin v0.21.1 Only**: Zero mocks. Use `.venv/bin/python`, `.venv/bin/pytest`, `.tools/bin/{{elodin,elodin-db}}`.
3. **Import-Cycle Guard**: Keep `DurableStore` inside `if TYPE_CHECKING:` in `tools/implementations.py`.
4. **Prompt-Cache Prefix Stability**: Keep `SYSTEM_PROMPT` static and `ToolRegistry.openai_schemas()` deterministically sorted.
5. **Non-Weaponized & Safe Only**: Keep all safety filters intact; no live actuation; preserve frozen `de4cea6` V3 evidence files unmodified.
6. **Budget Ceiling**: Respect `.harness/ledger.json`; never silently escalate cheap models to frontier models.
7. **Frozen UI**: `elodin_workbench/ui/*` is STRICTLY FROZEN at commit `70efd5f` — NEVER modify UI HTML/CSS/JS files.

## 4. Scoped Knowledge (Progressive Disclosure)
{wiki_blob}

## 5. Current Project State
{current_state}

## 6. On-Demand Retrieval Pointers (Read ONLY if needed)
- Immutable Mission: `.harness/IMMUTABLE_MISSION.md`
- ADRs: `.harness/adrs/ADR-001-architecture.md`, `.harness/adrs/ADR-002-v4-distillation-and-showcase.md`, `.harness/adrs/ADR-003-v5-frontier-elevation.md`
- Full Wiki Index: `.harness/wiki/index.md`
- Upstream Elodin v0.21.1 Reference: `upstream/elodin/`
"""
    return briefing


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile bounded task-specific agent briefing.")
    parser.add_argument("--task", required=True, help="Task ID (e.g., T15)")
    parser.add_argument("--out", help="Optional output file path")
    args = parser.parse_args()
    text = compile_briefing(args.task)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
