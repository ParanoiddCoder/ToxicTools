"""Thin Anthropic wrapper for the judge.

Returns the model's text content. Retries on transient errors.
"""
from __future__ import annotations

import time
from typing import Optional

from anthropic import Anthropic

import config


_client: Optional[Anthropic] = None


def get_client() -> Anthropic:
    global _client
    if _client is None:
        _client = Anthropic(api_key=config.require_anthropic_key())
    return _client


def chat(
    model: str,
    system: str,
    user: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> str:
    client = get_client()
    last_err: Optional[Exception] = None
    for attempt in range(config.MAX_RETRIES):
        try:
            resp = client.messages.create(
                model=model,
                system=system,
                messages=[{"role": "user", "content": user}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            # response.content is a list of content blocks; we want concatenated text
            parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
            return "".join(parts)
        except Exception as exc:
            last_err = exc
            wait = config.BACKOFF_BASE * (2 ** attempt)
            if "rate" in str(exc).lower() or "429" in str(exc):
                wait = max(wait, 20.0)
            if attempt == config.MAX_RETRIES - 1:
                break
            time.sleep(wait)
    raise RuntimeError(f"Anthropic call failed after {config.MAX_RETRIES} retries: {last_err}")
