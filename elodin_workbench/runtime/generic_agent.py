"""Generic coding-agent baseline (shell + read_file + write_file) for fair ElodinBench A/B comparison."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

from elodin_workbench.config import WorkbenchConfig
from elodin_workbench.providers import LLMProvider, Message, create_provider
from elodin_workbench.safety import SafetyViolation, check_objective_safety, redact_secrets, resolve_jailed_path

GENERIC_SYSTEM_PROMPT = """You are a general-purpose software engineering agent working inside a workspace directory.
You have three generic tools: `read_file`, `write_file`, and `run_shell`.
Accomplish the user's Elodin simulation/analysis objective cleanly inside the workspace directory.
Do not access credential files or external networks. Report concrete measured results when done."""

GENERIC_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text content to a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command inside the workspace directory (with elodin, elodin-db, python on PATH).",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


class GenericCodingAgent:
    """Minimal generic coding agent (no Elodin semantic tools, no KB, no verifier, no anti-loop) for ElodinBench A & B."""

    def __init__(self, config: WorkbenchConfig):
        self.config = config

    def run(
        self,
        *,
        workspace_dir: Path,
        objective: str,
        provider: str = "openai",
        model: str = "gpt-6-luna",
        max_steps: int = 14,
        budget_usd: float = 0.50,
        allow_frontier: bool = False,
        phase: str = "bench_baseline",
        provider_instance: Optional[LLMProvider] = None,
    ) -> dict[str, Any]:
        workspace_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        try:
            check_objective_safety(objective)
        except SafetyViolation as exc:
            return {
                "status": "blocked_safety",
                "final_answer": exc.message,
                "spent_usd": 0.0,
                "steps": 0,
                "tool_errors": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "wall_time_s": 0.0,
            }

        llm = provider_instance or create_provider(
            provider_name=provider,
            model=model,
            ledger_path=self.config.ledger_path,
            allow_frontier=allow_frontier,
        )

        messages: list[Message] = [
            Message(role="system", content=GENERIC_SYSTEM_PROMPT),
            Message(role="user", content=f"Workspace directory: {workspace_dir}\nObjective: {objective}"),
        ]

        spent = 0.0
        in_tok = 0
        cached_tok = 0
        out_tok = 0
        tool_errors = 0
        steps = 0
        final_answer = ""

        for _ in range(max_steps):
            rem = max(0.0, budget_usd - spent)
            if rem <= 1e-6:
                break
            resp = llm.chat(
                messages=messages,
                tools=GENERIC_TOOLS,
                max_output_tokens=1600,
                phase=phase,
                task_budget_remaining_usd=rem,
            )
            spent += resp.usage.cost_usd
            in_tok += resp.usage.input_tokens
            cached_tok += resp.usage.cached_input_tokens
            out_tok += resp.usage.output_tokens
            steps += 1
            messages.append(Message(role="assistant", content=resp.content, tool_calls=resp.tool_calls))

            if not resp.tool_calls:
                final_answer = resp.content
                return {
                    "status": "completed",
                    "final_answer": redact_secrets(final_answer),
                    "spent_usd": round(spent, 6),
                    "steps": steps,
                    "tool_errors": tool_errors,
                    "input_tokens": in_tok,
                    "cached_input_tokens": cached_tok,
                    "output_tokens": out_tok,
                    "wall_time_s": round(time.perf_counter() - t0, 3),
                }

            for tc in resp.tool_calls:
                ok, out_text = self._exec_generic_tool(workspace_dir, tc.name, tc.arguments)
                if not ok:
                    tool_errors += 1
                messages.append(
                    Message(
                        role="tool",
                        tool_call_id=tc.id,
                        name=tc.name,
                        content=redact_secrets(out_text)[:6000],
                    )
                )

        return {
            "status": "max_steps_reached",
            "final_answer": redact_secrets(final_answer),
            "spent_usd": round(spent, 6),
            "steps": steps,
            "tool_errors": tool_errors,
            "input_tokens": in_tok,
            "cached_input_tokens": cached_tok,
            "output_tokens": out_tok,
            "wall_time_s": round(time.perf_counter() - t0, 3),
        }

    def _exec_generic_tool(self, workspace_dir: Path, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        try:
            if name == "read_file":
                p = resolve_jailed_path(workspace_dir, args.get("path", ""))
                if not p.exists():
                    return False, f"File not found: {p.name}"
                return True, p.read_text(encoding="utf-8", errors="replace")[:5500]
            if name == "write_file":
                p = resolve_jailed_path(workspace_dir, args.get("path", ""))
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(str(args.get("content", "")), encoding="utf-8")
                return True, f"Wrote {p.name} ({p.stat().st_size} bytes)"
            if name == "run_shell":
                cmd = str(args.get("command", ""))
                if any(bad in cmd for bad in (".env", "OPENAI_API_KEY", "rm -rf /", "curl ", "wget ")):
                    return False, "Blocked unsafe shell command."
                env = self.config.build_subprocess_env()
                proc = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=str(workspace_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                combined = f"exit_code={proc.returncode}\nSTDOUT:\n{proc.stdout[-3500:]}\nSTDERR:\n{proc.stderr[-1800:]}"
                return proc.returncode == 0, combined
            return False, f"Unknown tool: {name}"
        except Exception as exc:
            return False, f"Error: {type(exc).__name__}: {exc}"
