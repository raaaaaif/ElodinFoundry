"""Harness middleware: anti-loop detection, observable progress tracking, and context compaction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class AntiLoopGuard:
    """Detects identical repeated tool calls, stagnant state, and consecutive errors (CMU 2607.08938)."""

    max_identical_calls: int = 2
    max_consecutive_errors: int = 4
    call_counts: dict[str, int] = field(default_factory=dict)
    recent_signatures: list[str] = field(default_factory=list)
    consecutive_errors: int = 0
    total_repairs: int = 0
    max_repairs: int = 5

    def signature(self, tool_name: str, arguments: dict[str, Any]) -> str:
        canonical = json.dumps({"tool": tool_name, "args": arguments}, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def check_before_call(self, tool_name: str, arguments: dict[str, Any]) -> Optional[str]:
        sig = self.signature(tool_name, arguments)
        count = self.call_counts.get(sig, 0)
        if count >= self.max_identical_calls:
            return (
                f"LOOP_GUARD: Identical call to `{tool_name}` with the exact same arguments was already "
                f"executed {count} times. Do NOT repeat identical calls; change strategy, inspect the error, "
                "call `skill_retrieve` for guidance, or conclude with explicit findings."
            )
        # Check ping-pong A -> B -> A -> B pattern
        if len(self.recent_signatures) >= 4:
            if (
                self.recent_signatures[-1] == self.recent_signatures[-3]
                and self.recent_signatures[-2] == self.recent_signatures[-4]
                and sig == self.recent_signatures[-2]
            ):
                return (
                    f"LOOP_GUARD: Alternating tool loop detected involving `{tool_name}`. "
                    "Break out of the cycle by changing arguments or verifying current artifacts."
                )
        return None

    def record_after_call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        ok: bool,
    ) -> Optional[str]:
        sig = self.signature(tool_name, arguments)
        self.call_counts[sig] = self.call_counts.get(sig, 0) + 1
        self.recent_signatures.append(sig)
        if ok:
            self.consecutive_errors = 0
            return None
        self.consecutive_errors += 1
        self.total_repairs += 1
        if self.consecutive_errors >= self.max_consecutive_errors:
            return (
                f"REPAIR_BUDGET_WARNING: {self.consecutive_errors} consecutive tool failures. "
                "Stop guessing; retrieve Elodin docs (`skill_retrieve`) or inspect the workspace (`workspace_inspect`)."
            )
        return None

    def is_exhausted(self) -> bool:
        return self.total_repairs > self.max_repairs + 3


def compact_messages_preserving_prefix(
    messages: list[dict[str, Any]],
    max_recent_turns: int = 12,
    max_tool_chars: int = 1400,
) -> list[dict[str, Any]]:
    """Keep system + first user message bit-identical (prompt cache) while applying Agency-style GC.

    Implements prefix-preserving superseding tool compaction (arXiv:2611.12122):
    - Never mutates `messages[:2]` or the active recent tail (`messages[-max_recent_turns:]`).
    - In older turns (`middle`), compacts superseded failed `sim_create_or_edit` payloads once a
      subsequent edit to the same file has succeeded, and compacts superseded `workspace_inspect`
      outputs when a newer inspection exists later in the trace.
    """
    if len(messages) <= max_recent_turns + 2:
        return messages
    head = messages[:2]
    middle = messages[2:-max_recent_turns]
    tail = messages[-max_recent_turns:]

    # Track latest successful sim_create_or_edit per file and latest workspace_inspect across full trace
    last_ok_edit_idx: dict[str, int] = {}
    last_inspect_idx = -1
    for abs_i, m in enumerate(messages):
        if m.get("role") != "tool":
            continue
        tname = str(m.get("name") or "")
        if tname == "workspace_inspect":
            last_inspect_idx = abs_i
        elif tname == "sim_create_or_edit":
            raw = str(m.get("content") or "")
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and parsed.get("ok") and parsed.get("file_path"):
                    last_ok_edit_idx[str(parsed["file_path"])] = abs_i
            except Exception:
                pass

    compacted_middle: list[dict[str, Any]] = []
    for offset, m in enumerate(middle):
        abs_i = 2 + offset
        if m.get("role") == "tool":
            tname = str(m.get("name") or "")
            raw = str(m.get("content") or "")
            if tname == "sim_create_or_edit" and len(raw) > 260:
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        fpath = str(parsed.get("file_path") or "")
                        if not parsed.get("ok") and fpath and last_ok_edit_idx.get(fpath, -1) > abs_i:
                            m = dict(m)
                            m["content"] = json.dumps(
                                {
                                    "ok": False,
                                    "superseded_by_later_edit": True,
                                    "file_path": fpath,
                                    "error_class": parsed.get("error_class"),
                                    "diagnosis": str(parsed.get("diagnosis") or parsed.get("error") or "")[:160],
                                }
                            )
                            compacted_middle.append(m)
                            continue
                except Exception:
                    pass
            if tname == "workspace_inspect" and last_inspect_idx > abs_i and len(raw) > 500:
                m = dict(m)
                m["content"] = raw[:320] + "\n... [compacted superseded workspace_inspect]"
                compacted_middle.append(m)
                continue
            if len(raw) > max_tool_chars:
                m = dict(m)
                m["content"] = raw[:max_tool_chars] + "\n... [compacted earlier tool output]"
        compacted_middle.append(m)
    return head + compacted_middle + tail
