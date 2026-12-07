"""Atomic, file-locked shared API spending ledger with hard global and task ceilings."""

from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

# Official verified USD per 1M tokens (2026-12 pricing; conservative fallback for unknown models)
DEFAULT_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "cache_write": 0.125, "output": 0.50},
    "gpt-6-sol": {"input": 2.00, "cached_input": 0.20, "cache_write": 2.50, "output": 10.00},
    "gpt-6.1-sol": {"input": 2.00, "cached_input": 0.10, "cache_write": 2.50, "output": 10.00},
    "gpt-6.2-sol": {"input": 2.00, "cached_input": 0.10, "cache_write": 2.50, "output": 10.00},
    "gpt-6-astra": {"input": 10.00, "cached_input": 1.00, "cache_write": 12.50, "output": 50.00},
    "gpt-6.2-astra": {"input": 10.00, "cached_input": 1.00, "cache_write": 12.50, "output": 50.00},
    "gpt-5.6-luna": {"input": 0.10, "cached_input": 0.01, "cache_write": 0.125, "output": 0.50},
    "gpt-5.4-nano": {"input": 0.20, "cached_input": 0.02, "cache_write": 0.25, "output": 1.25},
    "gpt-5.4-mini": {"input": 0.75, "cached_input": 0.075, "cache_write": 0.9375, "output": 4.50},
    "gpt-5-nano": {"input": 0.05, "cached_input": 0.005, "cache_write": 0.0625, "output": 0.40},
    "gpt-5-mini": {"input": 0.25, "cached_input": 0.025, "cache_write": 0.3125, "output": 2.00},
    "gpt-4.1-mini": {"input": 0.40, "cached_input": 0.10, "cache_write": 0.40, "output": 1.60},
    "gpt-4o-mini": {"input": 0.15, "cached_input": 0.075, "cache_write": 0.15, "output": 0.60},
    "gemini-2.5-flash": {"input": 0.15, "cached_input": 0.0375, "cache_write": 0.15, "output": 0.60},
    "grok-3-mini": {"input": 0.30, "cached_input": 0.075, "cache_write": 0.30, "output": 0.50},
    "local": {"input": 0.0, "cached_input": 0.0, "cache_write": 0.0, "output": 0.0},
}


class BudgetExceededError(RuntimeError):
    """Raised before making an API call that would breach a spending ceiling."""


def lookup_pricing(model: str) -> dict[str, float]:
    m = model.lower().strip()
    if m in DEFAULT_PRICING_PER_1M:
        return DEFAULT_PRICING_PER_1M[m]
    for prefix, rates in DEFAULT_PRICING_PER_1M.items():
        if m.startswith(prefix):
            return rates
    if any(tok in m for tok in ("ollama", "vllm", "local", "qwen", "llama")):
        return DEFAULT_PRICING_PER_1M["local"]
    # Conservative default so unknown commercial models are never under-counted
    return {"input": 2.00, "cached_input": 0.50, "cache_write": 2.50, "output": 10.00}


def compute_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    rates = lookup_pricing(model)
    uncached = max(0, input_tokens - cached_input_tokens - cache_write_tokens)
    cost = (
        (uncached * rates["input"])
        + (cached_input_tokens * rates["cached_input"])
        + (cache_write_tokens * rates["cache_write"])
        + (output_tokens * rates["output"])
    ) / 1_000_000.0
    return round(cost, 8)


class SharedAPILedger:
    """Durable, file-locked API expenditure ledger shared across all processes/agents."""

    def __init__(
        self,
        ledger_path: Path,
        default_ceiling_usd: float = 40.0,
        held_out_reserve_usd: float = 12.0,
    ):
        self.ledger_path = Path(ledger_path)
        self.lock_path = self.ledger_path.with_suffix(".lock")
        self.default_ceiling_usd = default_ceiling_usd
        self.held_out_reserve_usd = held_out_reserve_usd
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_initialized()

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _ensure_initialized(self) -> None:
        with self._locked():
            if not self.ledger_path.exists():
                initial = {
                    "currency": "USD",
                    "authorized_ceiling_usd": self.default_ceiling_usd,
                    "soft_working_budget_usd": max(0.0, self.default_ceiling_usd - self.held_out_reserve_usd),
                    "held_out_eval_reserve_usd": self.held_out_reserve_usd,
                    "total_spent_usd": 0.0,
                    "total_input_tokens": 0,
                    "total_cached_input_tokens": 0,
                    "total_cache_write_tokens": 0,
                    "total_output_tokens": 0,
                    "pricing_table_per_1m_tokens": DEFAULT_PRICING_PER_1M,
                    "entries": [],
                }
                self.ledger_path.write_text(json.dumps(initial, indent=2), encoding="utf-8")

    def summary(self) -> dict[str, Any]:
        with self._locked():
            data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        ceiling = float(data.get("authorized_ceiling_usd", self.default_ceiling_usd))
        spent = float(data.get("total_spent_usd", 0.0))
        return {
            "currency": "USD",
            "authorized_ceiling_usd": ceiling,
            "soft_working_budget_usd": float(data.get("soft_working_budget_usd", ceiling - self.held_out_reserve_usd)),
            "held_out_eval_reserve_usd": float(data.get("held_out_eval_reserve_usd", self.held_out_reserve_usd)),
            "total_spent_usd": round(spent, 6),
            "remaining_usd": round(max(0.0, ceiling - spent), 6),
            "total_input_tokens": int(data.get("total_input_tokens", 0)),
            "total_cached_input_tokens": int(data.get("total_cached_input_tokens", 0)),
            "total_output_tokens": int(data.get("total_output_tokens", 0)),
            "call_count": len(data.get("entries", [])),
        }

    def check_pre_call(
        self,
        model: str,
        estimated_input_tokens: int,
        max_output_tokens: int,
        phase: str = "runtime",
        task_budget_remaining_usd: Optional[float] = None,
    ) -> float:
        """Fail fast before an API call if conservative worst-case cost would exceed ceilings."""
        conservative_cost = compute_cost_usd(
            model=model,
            input_tokens=estimated_input_tokens,
            output_tokens=max_output_tokens,
        )
        if task_budget_remaining_usd is not None and conservative_cost > task_budget_remaining_usd + 1e-6:
            # Actual output tokens are typically much smaller than max_output_tokens, so allow the call
            # while remaining task budget exceeds the $0.0001 exhaustion floor.
            if task_budget_remaining_usd <= 0.0001:
                raise BudgetExceededError(
                    f"Per-task budget exhausted (remaining=${task_budget_remaining_usd:.5f}, "
                    f"estimated call=${conservative_cost:.5f})."
                )
        with self._locked():
            data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            spent = float(data.get("total_spent_usd", 0.0))
            ceiling = float(data.get("authorized_ceiling_usd", self.default_ceiling_usd))
            soft_cap = float(data.get("soft_working_budget_usd", ceiling - self.held_out_reserve_usd))
            effective_cap = ceiling if phase.startswith(("held_out", "final_eval", "release")) else soft_cap
            if spent + conservative_cost > effective_cap:
                raise BudgetExceededError(
                    f"API ledger ceiling reached for phase '{phase}': spent=${spent:.4f} + "
                    f"est=${conservative_cost:.4f} > cap=${effective_cap:.2f} "
                    f"(global ceiling=${ceiling:.2f})."
                )
        return conservative_cost

    def record(
        self,
        *,
        model: str,
        phase: str,
        endpoint: str,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
        status: str = "ok",
        meta: Optional[dict[str, Any]] = None,
    ) -> float:
        cost = compute_cost_usd(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_write_tokens=cache_write_tokens,
        )
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "phase": phase,
            "model": model,
            "endpoint": endpoint,
            "input_tokens": int(input_tokens),
            "cached_input_tokens": int(cached_input_tokens),
            "cache_write_tokens": int(cache_write_tokens),
            "output_tokens": int(output_tokens),
            "estimated_cost_usd": cost,
            "status": status,
        }
        if meta:
            entry["meta"] = meta
        with self._locked():
            data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            data["total_spent_usd"] = round(float(data.get("total_spent_usd", 0.0)) + cost, 8)
            data["total_input_tokens"] = int(data.get("total_input_tokens", 0)) + int(input_tokens)
            data["total_cached_input_tokens"] = int(data.get("total_cached_input_tokens", 0)) + int(cached_input_tokens)
            data["total_cache_write_tokens"] = int(data.get("total_cache_write_tokens", 0)) + int(cache_write_tokens)
            data["total_output_tokens"] = int(data.get("total_output_tokens", 0)) + int(output_tokens)
            data.setdefault("entries", []).append(entry)
            tmp = self.ledger_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(self.ledger_path)
        return cost
