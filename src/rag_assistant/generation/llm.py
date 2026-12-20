"""LLM provider adapters: deterministic offline mock and local Ollama HTTP client."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable

import httpx

from rag_assistant.domain.errors import ProviderUnavailableError

_SOURCE_BLOCK_RE = re.compile(r"\[SOURCE (S\d+)\][^\n]*\n(.*?)(?=\n\[/SOURCE\]|\Z)", re.DOTALL)
_SYSTEM_QUERY_RE = re.compile(r"User question:\s*(.+?)(?:\n\n|\Z)", re.DOTALL)


class MockLLMProvider:
    """Deterministic local LLM mock for CI, unit, and integration tests."""

    def __init__(
        self,
        *,
        model_name: str = "mock-llm-v1",
        handler: Callable[[str, str, bool], str] | None = None,
        available: bool = True,
    ) -> None:
        self._model_name = model_name
        self._handler = handler
        self._available = available
        self.calls: list[dict[str, object]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def provider_name(self) -> str:
        return "mock"

    def is_available(self) -> bool:
        return self._available

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "json_mode": json_mode,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if not self._available:
            raise ProviderUnavailableError(
                "Mock LLM configured as unavailable.",
                safe_message="Local language model is currently unavailable.",
            )
        if self._handler is not None:
            return self._handler(system_prompt, user_prompt, json_mode)

        # Default extractive mock behavior for end-to-end grounded RAG tests.
        sources = _SOURCE_BLOCK_RE.findall(user_prompt)
        if json_mode and sources:
            first_id, first_text = sources[0]
            snippet = " ".join(first_text.strip().split())[:220]
            match = _SYSTEM_QUERY_RE.search(user_prompt)
            question = match.group(1).strip() if match else ""
            answer = f"Based on the indexed document [{first_id}], {snippet}"
            if question and len(answer) > 500:
                answer = answer[:500]
            payload = {
                "answer": answer,
                "source_ids": [first_id],
                "follow_ups": [],
                "abstained": False,
                "conflict_noted": False,
                "quotes": {first_id: snippet[:140]},
            }
            return json.dumps(payload)

        if json_mode:
            return json.dumps(
                {
                    "answer": "I could not find sufficient evidence in the indexed documents.",
                    "source_ids": [],
                    "follow_ups": [],
                    "abstained": True,
                    "conflict_noted": False,
                    "quotes": {},
                }
            )
        return "Mock response."


class OllamaLLMProvider:
    """Bounded local Ollama HTTP client using `/api/chat`."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model_name: str = "qwen2.5:3b",
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model_name = model_name
        self._timeout_seconds = max(1.0, timeout_seconds)
        self._max_retries = max(0, max_retries)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def provider_name(self) -> str:
        return "ollama"

    def is_available(self) -> bool:
        try:
            with httpx.Client(timeout=min(1.5, self._timeout_seconds)) as client:
                resp = client.get(f"{self._base_url}/api/tags")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        payload: dict[str, object] = {
            "model": self._model_name,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"

        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                with httpx.Client(timeout=self._timeout_seconds) as client:
                    resp = client.post(f"{self._base_url}/api/chat", json=payload)
                if 400 <= resp.status_code < 500:
                    # Deterministic client error — do not retry.
                    raise ProviderUnavailableError(
                        f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}",
                        safe_message=(
                            f"Local LLM server rejected the request (HTTP {resp.status_code}). "
                            f"Check that model '{self._model_name}' is pulled in Ollama."
                        ),
                        retryable=False,
                    )
                if resp.status_code >= 500:
                    raise ProviderUnavailableError(
                        f"Ollama server error HTTP {resp.status_code}",
                        safe_message="Local LLM server encountered an internal error.",
                        retryable=True,
                    )
                data = resp.json()
                message = data.get("message")
                content = message.get("content") if isinstance(message, dict) else None
                if not isinstance(content, str) or not content.strip():
                    raise ProviderUnavailableError(
                        "Ollama returned empty message content.",
                        safe_message="Local LLM returned an empty response.",
                        retryable=False,
                    )
                return content
            except ProviderUnavailableError as exc:
                last_exc = exc
                if not exc.retryable or attempt >= self._max_retries:
                    raise
            except (httpx.TimeoutException, httpx.TransportError, ValueError) as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    raise ProviderUnavailableError(
                        f"Ollama request failed after {attempt + 1} attempt(s): {exc}",
                        safe_message=(
                            f"Could not reach local Ollama server at {self._base_url}. "
                            "Ensure Ollama is running and the configured model is available."
                        ),
                        retryable=True,
                    ) from exc
            time.sleep(min(2.0, 0.4 * (2**attempt)))

        raise ProviderUnavailableError(
            f"Ollama request failed: {last_exc}",
            safe_message="Local LLM server is unavailable.",
        )
