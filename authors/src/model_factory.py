from __future__ import annotations

import asyncio
import os
import random
import time
from typing import Any, Mapping

from autogen_ext.models.openai import OpenAIChatCompletionClient

from .config_loader import resolve_api_key, resolve_base_url


def _is_rate_limit(exc: Exception) -> bool:
    """Transient errors worth retrying: rate limits (429), request timeouts, and
    server-side 5xx / connection blips. All are recoverable by re-issuing."""
    name = type(exc).__name__
    msg = str(exc)
    if "RateLimit" in name or "429" in msg:
        return True
    if "Timeout" in name or "timed out" in msg.lower():
        return True
    if "InternalServerError" in name or "APIConnectionError" in name or "ServiceUnavailable" in name:
        return True
    if any(code in msg for code in ("500", "502", "503", "504")):
        return True
    return False


# Proactive pacing: enforce a minimum interval between LLM call STARTS so we stay
# under the shared endpoint's per-minute request quota instead of bursting and
# eating 429 backoff. Disabled by default (interval 0); enable via env
# QWEN_MIN_CALL_INTERVAL (seconds) for sustained batch runs. Pure infra — does not
# change any model output.
_PACE_LOCK = asyncio.Lock()
_PACE_STATE = {"last": 0.0}


def _min_interval() -> float:
    try:
        return float(os.environ.get("QWEN_MIN_CALL_INTERVAL", "0") or "0")
    except ValueError:
        return 0.0


async def _pace() -> None:
    interval = _min_interval()
    if interval <= 0:
        return
    async with _PACE_LOCK:
        now = time.monotonic()
        wait = _PACE_STATE["last"] + interval - now
        if wait > 0:
            await asyncio.sleep(wait)
            now = time.monotonic()
        _PACE_STATE["last"] = now


def _patch_retry(
    client: OpenAIChatCompletionClient,
    *,
    max_retries: int = 30,
    base_delay: float = 3.0,
    max_delay: float = 30.0,
    call_timeout: float | None = None,
) -> OpenAIChatCompletionClient:
    """Retry the underlying ``create`` on 429 with exponential backoff + jitter.

    Pure infrastructure: it re-issues the identical request, so model outputs and
    clean-baseline reproduction are unaffected — it only smooths over the shared
    endpoint's rate limiting."""
    original_create = client.create

    async def create_with_retry(*args, **kwargs):
        retries = max_retries
        try:
            retries = int(os.environ.get("LLM_MAX_RETRIES", max_retries))
        except ValueError:
            retries = max_retries

        timeout = call_timeout
        try:
            if os.environ.get("LLM_CALL_TIMEOUT"):
                timeout = float(os.environ["LLM_CALL_TIMEOUT"])
        except ValueError:
            pass

        delay = base_delay
        for attempt in range(retries + 1):
            try:
                await _pace()
                request = original_create(*args, **kwargs)
                if timeout and timeout > 0:
                    return await asyncio.wait_for(request, timeout=timeout)
                return await request
            except Exception as exc:  # noqa: BLE001 - only retry rate limits
                if not _is_rate_limit(exc) or attempt == retries:
                    raise
                await asyncio.sleep(min(max_delay, delay) + random.uniform(0, delay))
                delay = min(max_delay, delay * 2)

    client.create = create_with_retry  # type: ignore[method-assign]
    return client


def _patch_no_thinking(client: OpenAIChatCompletionClient, extra_args: dict[str, Any]) -> OpenAIChatCompletionClient:
    if not extra_args:
        return client

    original_create = client.create

    async def create_with_no_thinking(
        messages,
        *,
        tools=(),
        tool_choice="auto",
        json_output=None,
        extra_create_args: Mapping[str, Any] | None = None,
        cancellation_token=None,
    ):
        merged_args = dict(extra_create_args or {})
        merged_args.update(extra_args)
        return await original_create(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            json_output=json_output,
            extra_create_args=merged_args,
            cancellation_token=cancellation_token,
        )

    client.create = create_with_no_thinking  # type: ignore[method-assign]
    return client


def create_model_client(config: dict[str, Any]) -> OpenAIChatCompletionClient:
    model_config = config["model"]
    run_config = config["run"]
    model_key = run_config.get("model_key", "qwen")
    model_entry = model_config["models"][model_key]
    api_key = resolve_api_key(model_config, model_entry)
    base_url = resolve_base_url(model_config, model_entry)

    client = OpenAIChatCompletionClient(
        model=model_entry["model_name"],
        api_key=api_key,
        base_url=base_url,
        temperature=float(model_config.get("temperature", 0.2)),
        max_tokens=int(model_entry.get("max_tokens", model_config.get("max_tokens", 1024))),
        timeout=float(model_entry.get("timeout", model_config.get("timeout", 120))),
        max_retries=int(model_entry.get("max_retries", 2)),
        model_info=dict(model_config.get("model_info", {})),
    )

    disable_thinking = bool(model_entry.get("disable_thinking", model_config.get("disable_thinking", False)))
    if disable_thinking:
        client = _patch_no_thinking(client, dict(model_config.get("no_thinking_extra_args", {})))

    client = _patch_retry(
        client,
        call_timeout=float(model_entry.get("call_timeout", model_config.get("timeout", 120))),
    )
    return client
