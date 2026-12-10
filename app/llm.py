import os
import time

import httpx

from app.config import CONFIG

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
RETRYABLE = {429, 500, 502, 503, 504}


class LLMError(Exception):
    pass


def generate(system: str, user: str, temperature: float = 0.0) -> str:
    cfg = CONFIG["llm"]
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise LLMError("GROQ_API_KEY is missing from .env")

    payload = {
        "model": cfg["model"],
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    headers = {"Authorization": f"Bearer {key}"}

    delay, last = 2, "unknown error"
    for attempt in range(1, cfg["max_retries"] + 1):
        try:
            r = httpx.post(GROQ_URL, json=payload, headers=headers,
                           timeout=cfg["timeout_seconds"])
        except (httpx.TimeoutException, httpx.TransportError) as err:
            last = f"network error: {err}"
        else:
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"].strip()
            if r.status_code not in RETRYABLE:
                raise LLMError(f"Groq error {r.status_code}: {r.text[:200]}")
            last = f"HTTP {r.status_code}"
        if attempt < cfg["max_retries"]:
            time.sleep(delay)
            delay *= 2  # exponential backoff for rate limits
    raise LLMError(f"LLM failed after {cfg['max_retries']} attempts: {last}")