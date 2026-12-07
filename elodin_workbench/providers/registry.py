"""Provider factory and capability/pricing registry."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from elodin_workbench.config import DEFAULT_HARNESS_LEDGER, load_env_file_key
from elodin_workbench.providers.base import LLMProvider
from elodin_workbench.providers.ledger import (
    DEFAULT_PRICING_PER_1M,
    SharedAPILedger,
    compute_cost_usd,
)
from elodin_workbench.providers.openai_compat import OpenAICompatibleProvider

MODEL_PRICING = DEFAULT_PRICING_PER_1M

PROVIDER_ENDPOINTS: dict[str, tuple[str, Optional[str]]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "grok": ("https://api.x.ai/v1", "XAI_API_KEY"),
    "xai": ("https://api.x.ai/v1", "XAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "ollama": ("http://127.0.0.1:11434/v1", None),
    "vllm": ("http://127.0.0.1:8000/v1", None),
    "local": ("http://127.0.0.1:11434/v1", None),
}

MODEL_CAPABILITIES: dict[str, dict[str, object]] = {
    "gpt-6-luna": {
        "tier": "inexpensive",
        "context_window": 272_000,
        "supports_tools": True,
        "supports_prompt_caching": True,
        "pricing_per_1m": DEFAULT_PRICING_PER_1M["gpt-6-luna"],
    },
    "gpt-5.4-nano": {
        "tier": "inexpensive",
        "context_window": 272_000,
        "supports_tools": True,
        "supports_prompt_caching": True,
        "pricing_per_1m": DEFAULT_PRICING_PER_1M["gpt-5.4-nano"],
    },
    "gpt-4.1-mini": {
        "tier": "inexpensive",
        "context_window": 1_000_000,
        "supports_tools": True,
        "supports_prompt_caching": True,
        "pricing_per_1m": DEFAULT_PRICING_PER_1M["gpt-4.1-mini"],
    },
    "gpt-6-sol": {
        "tier": "balanced",
        "context_window": 272_000,
        "supports_tools": True,
        "supports_prompt_caching": True,
        "pricing_per_1m": DEFAULT_PRICING_PER_1M["gpt-6-sol"],
    },
    "gpt-6-astra": {
        "tier": "frontier",
        "context_window": 272_000,
        "supports_tools": True,
        "supports_prompt_caching": True,
        "pricing_per_1m": DEFAULT_PRICING_PER_1M["gpt-6-astra"],
    },
}


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    return compute_cost_usd(model, input_tokens, output_tokens, cached_input_tokens, cache_write_tokens)


def create_provider(
    provider_name: str = "openai",
    model: str = "gpt-6-luna",
    *,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    ledger_path: Optional[Path] = DEFAULT_HARNESS_LEDGER,
    allow_frontier: bool = False,
) -> LLMProvider:
    """Instantiate a configured LLM provider with ledger enforcement."""
    pname = provider_name.lower().strip()
    if not allow_frontier and model.lower().startswith(("gpt-6-astra", "gpt-6.2-astra", "gpt-5.5-pro", "gpt-5.4-pro")):
        raise PermissionError(
            f"Silent frontier escalation blocked: model '{model}' requires explicit frontier authorization "
            "(allow_frontier=True)."
        )

    default_url, env_var = PROVIDER_ENDPOINTS.get(pname, ("https://api.openai.com/v1", "OPENAI_API_KEY"))
    resolved_url = base_url or default_url
    resolved_key = api_key
    if resolved_key is None and env_var is not None:
        resolved_key = load_env_file_key(env_var)

    if env_var is not None and not resolved_key and pname not in ("local", "ollama", "vllm"):
        raise RuntimeError(
            f"Missing credential '{env_var}' for provider '{pname}'. "
            "Provide it via environment variable or local .env.elodin-eval."
        )

    ledger = SharedAPILedger(ledger_path) if ledger_path is not None else None
    return OpenAICompatibleProvider(
        provider_name=pname,
        model=model,
        base_url=resolved_url,
        api_key=resolved_key,
        ledger=ledger,
    )
