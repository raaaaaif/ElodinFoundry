"""Explicit TaskContract and execution state models."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

TaskStatus = Literal[
    "pending",
    "planning",
    "executing",
    "verifying",
    "completed",
    "needs_clarification",
    "paused",
    "cancelled",
    "failed",
]


class TaskContract(BaseModel):
    """Explicit engineering contract governing an agent run."""

    task_id: str
    workspace_id: str
    objective: str
    assumptions: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    verification_checks: list[dict[str, Any]] = Field(default_factory=list)
    permissions: dict[str, bool] = Field(
        default_factory=lambda: {
            "write_workspace": True,
            "run_simulations": True,
            "render_native_editor": True,
            "destructive_actions": False,
            "external_network": False,
        }
    )
    provider: str = "openai"
    model: str = "gpt-6-luna"
    budget_usd: float = 0.25
    max_steps: int = 16
    allow_frontier_escalation: bool = False


class StepRecord(BaseModel):
    step_index: int
    kind: str  # "llm_turn" | "tool_call" | "verification" | "checkpoint" | "system"
    tool_name: Optional[str] = None
    arguments: Optional[dict[str, Any]] = None
    result_summary: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    timestamp: str = ""
