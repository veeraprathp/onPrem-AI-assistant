"""Async HTTP client for a local Ollama `/api/generate` endpoint."""

import time
from typing import Any

import httpx

from component_a_llm.config import OLLAMA_BASE_URL, OLLAMA_MODEL


class OllamaError(RuntimeError):
    """Raised when the Ollama API returns an error or an unexpected payload."""


async def generate_completion(
    prompt: str,
    *,
    model: str | None = None,
    base_url: str | None = None,
    client: httpx.AsyncClient | None = None,
    timeout_s: float = 600.0,
) -> tuple[str, float]:
    """
    Send a prompt to Ollama and return the decoded text plus round-trip latency in ms.

    If ``client`` is omitted, a one-off client is created for this call.
    """
    url = f"{(base_url or OLLAMA_BASE_URL).rstrip('/')}/api/generate"
    payload: dict[str, Any] = {
        "model": model or OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }

    t0 = time.perf_counter()

    async def _do_call(c: httpx.AsyncClient) -> dict[str, Any]:
        resp = await c.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise OllamaError("Ollama response JSON must be an object")
        return data

    try:
        if client is None:
            async with httpx.AsyncClient(timeout=timeout_s) as c:
                data = await _do_call(c)
        else:
            data = await _do_call(client)
    except httpx.HTTPStatusError as e:
        raise OllamaError(f"Ollama HTTP {e.response.status_code}: {e.response.text}") from e
    except httpx.RequestError as e:
        raise OllamaError(f"Ollama request failed: {e}") from e

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    answer = data.get("response")
    if not isinstance(answer, str):
        raise OllamaError("Missing or invalid 'response' field in Ollama JSON")
    return answer.strip(), elapsed_ms
