from __future__ import annotations

import os
import runpy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid config file: {config_path}")
    return config


def resolve_api_key(model_config: dict[str, Any], model_entry: dict[str, Any] | None = None) -> str:
    if model_entry:
        api_key = str(model_entry.get("api_key", "")).strip()
        if api_key:
            return api_key

        env_name = str(model_entry.get("api_key_env", "")).strip()
        if env_name:
            api_key = os.getenv(env_name, "").strip()
            if api_key:
                return api_key

    env_name = str(model_config.get("api_key_env", "LLM_API_KEY"))
    api_key = os.getenv(env_name, "").strip()
    if api_key:
        return api_key

    fallback_py = model_config.get("fallback_config_py")
    if fallback_py:
        namespace = runpy.run_path(str(fallback_py))
        api_key = str(namespace.get("API_KEY") or namespace.get("DEFAULT_API_KEY") or "").strip()
        if api_key:
            return api_key

    raise ValueError(f"Missing API key. Set {env_name}, model api_key, or provide fallback_config_py.")


def resolve_base_url(model_config: dict[str, Any], model_entry: dict[str, Any] | None = None) -> str:
    if model_entry:
        base_url = str(model_entry.get("base_url", "")).strip()
        if base_url:
            return base_url.rstrip("/")

        env_name = str(model_entry.get("base_url_env", "")).strip()
        if env_name:
            base_url = os.getenv(env_name, "").strip()
            if base_url:
                return base_url.rstrip("/")

    base_url = str(model_config.get("base_url", "")).strip()
    if base_url:
        return base_url.rstrip("/")

    env_name = str(model_config.get("base_url_env", "")).strip()
    if env_name:
        base_url = os.getenv(env_name, "").strip()
        if base_url:
            return base_url.rstrip("/")

    fallback_py = model_config.get("fallback_config_py")
    if fallback_py:
        namespace = runpy.run_path(str(fallback_py))
        base_url = str(namespace.get("BASE_URL") or namespace.get("DEFAULT_BASE_URL") or "").strip()
        if base_url:
            return base_url.rstrip("/")

    raise ValueError("Missing base_url. Set base_url, base_url_env, or provide fallback_config_py.")
