"""OpenAI-compatible provider supporting OpenAI Responses API (GPT-6/5 reasoning+tools) and Chat Completions (GPT-4, Grok, Gemini, Ollama, vLLM)."""

from __future__ import annotations

import json
import time
from typing import Any, Optional

import httpx

from elodin_workbench.providers.base import LLMResponse, Message, ToolCall, Usage
from elodin_workbench.providers.ledger import SharedAPILedger, compute_cost_usd


class OpenAICompatibleProvider:
    """Zero-lock-in HTTP client for OpenAI Responses API and Chat Completions compatible endpoints."""

    def __init__(
        self,
        *,
        provider_name: str,
        model: str,
        base_url: str,
        api_key: Optional[str],
        ledger: Optional[SharedAPILedger] = None,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        reasoning_effort: Optional[str] = "low",
    ):
        self.provider_name = provider_name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key or ""
        self.ledger = ledger
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.reasoning_effort = reasoning_effort
        self._client = httpx.Client(timeout=timeout_seconds)

    def _use_responses_api(self) -> bool:
        return self.provider_name == "openai" and self.model.startswith(("gpt-6", "gpt-5", "o3", "o4"))

    def _estimate_input_tokens(
        self, messages: list[Message], tools: Optional[list[dict[str, Any]]]
    ) -> int:
        chars = sum(len(m.content) + len(str(m.tool_calls)) for m in messages)
        if tools:
            chars += len(json.dumps(tools))
        return max(16, chars // 3)

    def _convert_messages_for_responses(self, messages: list[Message]) -> tuple[Optional[str], list[dict[str, Any]]]:
        instructions: Optional[str] = None
        items: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                instructions = m.content if instructions is None else f"{instructions}\n\n{m.content}"
            elif m.role == "user":
                items.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                if m.content:
                    items.append({"role": "assistant", "content": m.content})
                for tc in m.tool_calls:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": tc.id,
                            "name": tc.name,
                            "arguments": tc.raw_arguments or json.dumps(tc.arguments),
                        }
                    )
            elif m.role == "tool":
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": m.tool_call_id or "",
                        "output": m.content,
                    }
                )
        return instructions, items

    def _convert_tools_for_responses(self, tools: Optional[list[dict[str, Any]]]) -> Optional[list[dict[str, Any]]]:
        if not tools:
            return None
        out = []
        for t in tools:
            if t.get("type") == "function" and "function" in t:
                fn = t["function"]
                out.append(
                    {
                        "type": "function",
                        "name": fn["name"],
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )
            else:
                out.append(t)
        return out

    def chat(
        self,
        messages: list[Message],
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: float = 0.0,
        max_output_tokens: int = 1600,
        phase: str = "runtime",
        task_budget_remaining_usd: Optional[float] = None,
    ) -> LLMResponse:
        if self._use_responses_api():
            return self._chat_responses(
                messages=messages,
                tools=tools,
                max_output_tokens=max_output_tokens,
                phase=phase,
                task_budget_remaining_usd=task_budget_remaining_usd,
            )
        return self._chat_completions(
            messages=messages,
            tools=tools,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            phase=phase,
            task_budget_remaining_usd=task_budget_remaining_usd,
        )

    def _chat_responses(
        self,
        *,
        messages: list[Message],
        tools: Optional[list[dict[str, Any]]],
        max_output_tokens: int,
        phase: str,
        task_budget_remaining_usd: Optional[float],
    ) -> LLMResponse:
        est_in = self._estimate_input_tokens(messages, tools)
        if self.ledger is not None:
            self.ledger.check_pre_call(
                model=self.model,
                estimated_input_tokens=est_in,
                max_output_tokens=max_output_tokens,
                phase=phase,
                task_budget_remaining_usd=task_budget_remaining_usd,
            )

        instructions, input_items = self._convert_messages_for_responses(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "input": input_items,
            "max_output_tokens": max_output_tokens,
        }
        if instructions:
            payload["instructions"] = instructions
        resp_tools = self._convert_tools_for_responses(tools)
        if resp_tools:
            payload["tools"] = resp_tools
            payload["tool_choice"] = "auto"
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        url = f"{self.base_url}/responses"
        last_err: Optional[Exception] = None
        t0 = time.perf_counter()

        for attempt in range(self.max_retries):
            try:
                resp = self._client.post(url, headers=headers, json=payload)
                if resp.status_code == 400 and "reasoning" in resp.text and "reasoning" in payload:
                    payload.pop("reasoning", None)
                    resp = self._client.post(url, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(8.0, 1.0 * (2**attempt)))
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"Provider {self.provider_name} HTTP {resp.status_code}: {resp.text[:500]}")

                data = resp.json()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                text_parts: list[str] = []
                parsed_calls: list[ToolCall] = []

                for item in data.get("output") or []:
                    itype = item.get("type")
                    if itype == "message":
                        for c in item.get("content") or []:
                            if c.get("type") in ("output_text", "text") and c.get("text"):
                                text_parts.append(str(c["text"]))
                    elif itype == "function_call":
                        raw_args = item.get("arguments") or "{}"
                        try:
                            args_obj = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        except json.JSONDecodeError:
                            args_obj = {"_raw_parse_error": raw_args}
                        parsed_calls.append(
                            ToolCall(
                                id=str(item.get("call_id") or item.get("id") or f"call_{len(parsed_calls)}"),
                                name=str(item.get("name") or ""),
                                arguments=args_obj if isinstance(args_obj, dict) else {"value": args_obj},
                                raw_arguments=raw_args if isinstance(raw_args, str) else json.dumps(raw_args),
                            )
                        )

                content = "\n".join(text_parts).strip() or str(data.get("output_text") or "")
                raw_usage = data.get("usage") or {}
                in_toks = int(raw_usage.get("input_tokens") or 0)
                out_toks = int(raw_usage.get("output_tokens") or 0)
                in_details = raw_usage.get("input_tokens_details") or {}
                out_details = raw_usage.get("output_tokens_details") or {}
                cached_toks = int(in_details.get("cached_tokens") or 0)
                cache_write_toks = int(in_details.get("cache_write_tokens") or 0)
                reasoning_toks = int(out_details.get("reasoning_tokens") or 0)

                if self.ledger is not None:
                    cost = self.ledger.record(
                        model=self.model,
                        phase=phase,
                        endpoint=f"{self.provider_name}/responses",
                        input_tokens=in_toks,
                        output_tokens=out_toks,
                        cached_input_tokens=cached_toks,
                        cache_write_tokens=cache_write_toks,
                        status="ok",
                    )
                else:
                    cost = compute_cost_usd(
                        self.model, in_toks, out_toks, cached_toks, cache_write_toks
                    )

                usage = Usage(
                    input_tokens=in_toks,
                    cached_input_tokens=cached_toks,
                    cache_write_tokens=cache_write_toks,
                    output_tokens=out_toks,
                    reasoning_tokens=reasoning_toks,
                    cost_usd=cost,
                )
                return LLMResponse(
                    content=content,
                    tool_calls=parsed_calls,
                    usage=usage,
                    model=self.model,
                    finish_reason=str(data.get("status") or "completed"),
                    latency_ms=latency_ms,
                    raw_model_id=str(data.get("model") or self.model),
                )
            except httpx.HTTPError as exc:
                last_err = exc
                time.sleep(min(6.0, 1.0 * (2**attempt)))

        raise RuntimeError(f"Provider {self.provider_name} /responses failed after {self.max_retries} retries: {last_err}")

    def _chat_completions(
        self,
        *,
        messages: list[Message],
        tools: Optional[list[dict[str, Any]]],
        temperature: float,
        max_output_tokens: int,
        phase: str,
        task_budget_remaining_usd: Optional[float],
    ) -> LLMResponse:
        est_in = self._estimate_input_tokens(messages, tools)
        if self.ledger is not None:
            self.ledger.check_pre_call(
                model=self.model,
                estimated_input_tokens=est_in,
                max_output_tokens=max_output_tokens,
                phase=phase,
                task_budget_remaining_usd=task_budget_remaining_usd,
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_openai_dict() for m in messages],
            "max_completion_tokens": max_output_tokens,
        }
        if not self.model.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6")):
            payload["temperature"] = temperature
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        url = f"{self.base_url}/chat/completions"
        last_err: Optional[Exception] = None
        t0 = time.perf_counter()

        for attempt in range(self.max_retries):
            try:
                resp = self._client.post(url, headers=headers, json=payload)
                if resp.status_code == 400 and "max_completion_tokens" in resp.text:
                    payload.pop("max_completion_tokens", None)
                    payload["max_tokens"] = max_output_tokens
                    resp = self._client.post(url, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(8.0, 1.0 * (2**attempt)))
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"Provider {self.provider_name} HTTP {resp.status_code}: {resp.text[:400]}")

                data = resp.json()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                choice = data["choices"][0]
                msg = choice["message"]
                content = msg.get("content") or ""
                parsed_calls: list[ToolCall] = []
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        args_obj = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        args_obj = {"_raw_parse_error": raw_args}
                    parsed_calls.append(
                        ToolCall(
                            id=str(tc.get("id") or f"call_{len(parsed_calls)}"),
                            name=str(fn.get("name") or ""),
                            arguments=args_obj if isinstance(args_obj, dict) else {"value": args_obj},
                            raw_arguments=raw_args if isinstance(raw_args, str) else json.dumps(raw_args),
                        )
                    )

                raw_usage = data.get("usage") or {}
                in_toks = int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0)
                out_toks = int(raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0)
                prompt_details = raw_usage.get("prompt_tokens_details") or {}
                comp_details = raw_usage.get("completion_tokens_details") or {}
                cached_toks = int(prompt_details.get("cached_tokens") or 0)
                cache_write_toks = int(prompt_details.get("cache_write_tokens") or 0)
                reasoning_toks = int(comp_details.get("reasoning_tokens") or 0)

                if self.ledger is not None:
                    cost = self.ledger.record(
                        model=self.model,
                        phase=phase,
                        endpoint=f"{self.provider_name}/chat/completions",
                        input_tokens=in_toks,
                        output_tokens=out_toks,
                        cached_input_tokens=cached_toks,
                        cache_write_tokens=cache_write_toks,
                        status="ok",
                    )
                else:
                    cost = compute_cost_usd(
                        self.model, in_toks, out_toks, cached_toks, cache_write_toks
                    )

                usage = Usage(
                    input_tokens=in_toks,
                    cached_input_tokens=cached_toks,
                    cache_write_tokens=cache_write_toks,
                    output_tokens=out_toks,
                    reasoning_tokens=reasoning_toks,
                    cost_usd=cost,
                )
                return LLMResponse(
                    content=content,
                    tool_calls=parsed_calls,
                    usage=usage,
                    model=self.model,
                    finish_reason=str(choice.get("finish_reason") or "stop"),
                    latency_ms=latency_ms,
                    raw_model_id=str(data.get("model") or self.model),
                )
            except httpx.HTTPError as exc:
                last_err = exc
                time.sleep(min(6.0, 1.0 * (2**attempt)))

        raise RuntimeError(f"Provider {self.provider_name} failed after {self.max_retries} retries: {last_err}")
