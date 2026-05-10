"""Thin Groq wrapper with rate-limit-aware retries.

Every script calls `chat()` instead of touching the SDK directly so we have
one place that handles backoff, the global `RATE_LIMIT_SLEEP`, and any
provider-specific weirdness.
"""
from __future__ import annotations

import time
from typing import Optional

from groq import Groq

import config


_client: Optional[Groq] = None


def get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=config.require_api_key())
    return _client


def chat(
    model: str,
    system: str,
    user: str,
    *,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    response_json: bool = False,
) -> str:
    """Send a chat completion. Retries on transient failures with exp backoff.

    Always sleeps `RATE_LIMIT_SLEEP` seconds after a successful call so the
    free-tier 30 req/min cap is respected without per-script bookkeeping.
    """
    client = get_client()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_json:
        kwargs["response_format"] = {"type": "json_object"}

    last_err: Optional[Exception] = None
    for attempt in range(config.MAX_RETRIES):
        try:
            resp = client.chat.completions.create(**kwargs)
            text = resp.choices[0].message.content or ""
            time.sleep(config.RATE_LIMIT_SLEEP)
            return text
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            # On rate-limit (429) wait longer; on other transient errors back off too.
            wait = config.BACKOFF_BASE * (2 ** attempt)
            if "rate" in msg or "429" in msg:
                wait = max(wait, 30.0)
            if attempt == config.MAX_RETRIES - 1:
                break
            time.sleep(wait)

    raise RuntimeError(f"Groq call failed after {config.MAX_RETRIES} retries: {last_err}")
