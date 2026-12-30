"""Ollama client and target adapter (Phase 1).

All inference goes to the local Ollama runtime. There is no fallback provider: if Ollama is
unreachable or a model is missing, calls raise and the run is recorded as an execution error.
Calls are serialized through one process-wide lock (concurrency = 1, 4 GB VRAM budget).
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from backend.app.core.config import ModelRegistryConfig

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_INFERENCE_LOCK = threading.Lock()


class LLMError(RuntimeError):
    """Base class for inference failures."""


class OllamaUnavailableError(LLMError):
    pass


class ModelNotInstalledError(LLMError):
    pass


class InferenceTimeoutError(LLMError):
    pass


class MalformedResponseError(LLMError):
    pass


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ChatResult:
    model: str
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    done_reason: str | None = None
    options: dict[str, Any] = field(default_factory=dict)


class ChatClient(Protocol):
    """Anything that can answer a chat request (the Ollama client, or a scripted test double)."""

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResult: ...


def strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


class OllamaClient:
    def __init__(self, config: ModelRegistryConfig, *, transport: httpx.BaseTransport | None = None):
        self.config = config
        self.base_url = config.runtime.base_url
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(config.limits.request_timeout_seconds, connect=5.0),
            transport=transport,
        )
        self._installed_cache: set[str] | None = None

    # ------------------------------------------------------------------ status
    def list_models(self) -> list[dict[str, Any]]:
        try:
            resp = self._client.get("/api/tags", timeout=10.0)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(f"Ollama not reachable at {self.base_url}: {exc}") from exc
        models = resp.json().get("models", [])
        self._installed_cache = {m.get("name", "") for m in models} | {
            m.get("model", "") for m in models
        }
        return models

    def version(self) -> str | None:
        try:
            resp = self._client.get("/api/version", timeout=5.0)
            resp.raise_for_status()
            return resp.json().get("version")
        except httpx.HTTPError:
            return None

    def status(self) -> dict[str, Any]:
        try:
            models = self.list_models()
        except OllamaUnavailableError as exc:
            return {"available": False, "base_url": self.base_url, "error": str(exc), "models": []}
        return {
            "available": True,
            "base_url": self.base_url,
            "version": self.version(),
            "models": [
                {
                    "name": m.get("name"),
                    "digest": m.get("digest"),
                    "size": m.get("size"),
                    "parameter_size": (m.get("details") or {}).get("parameter_size"),
                }
                for m in models
            ],
        }

    def model_digest(self, model: str) -> str | None:
        try:
            for m in self.list_models():
                if {m.get("name"), m.get("model")} & {model, f"{model}:latest"}:
                    return m.get("digest")
        except OllamaUnavailableError:
            return None
        return None

    def ensure_installed(self, model: str) -> None:
        if self._installed_cache is None or model not in self._installed_cache:
            self.list_models()
        assert self._installed_cache is not None
        if model not in self._installed_cache and f"{model}:latest" not in self._installed_cache:
            raise ModelNotInstalledError(
                f"Model {model!r} is not installed in Ollama. Run: ollama pull {model}"
            )

    # -------------------------------------------------------------------- chat
    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResult:
        self.ensure_installed(model)
        limits = self.config.limits
        options = {
            "temperature": temperature,
            "num_predict": max_tokens or limits.max_output_tokens,
            "num_ctx": limits.num_ctx,
            "seed": 0,
        }
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if model.startswith("qwen3"):
            payload["think"] = False
        if tools:
            payload["tools"] = tools
        if json_mode:
            payload["format"] = "json"

        last_exc: Exception | None = None
        for _attempt in range(limits.max_retries + 1):
            started = time.perf_counter()
            try:
                with _INFERENCE_LOCK:
                    resp = self._client.post("/api/chat", json=payload)
            except httpx.TimeoutException as exc:
                last_exc = InferenceTimeoutError(
                    f"Inference timed out after {limits.request_timeout_seconds}s for {model}"
                )
                continue
            except httpx.HTTPError as exc:
                raise OllamaUnavailableError(f"Ollama request failed: {exc}") from exc
            latency = (time.perf_counter() - started) * 1000
            if resp.status_code == 404:
                raise ModelNotInstalledError(f"Ollama reports model {model!r} not found")
            if resp.status_code >= 400:
                # Some models reject the tools / think fields; retry once without them.
                if ("tools" in payload or "think" in payload) and resp.status_code == 400:
                    payload.pop("tools", None)
                    payload.pop("think", None)
                    last_exc = MalformedResponseError(resp.text[:300])
                    continue
                raise LLMError(f"Ollama error {resp.status_code}: {resp.text[:300]}")
            try:
                data = resp.json()
                message = data["message"]
            except (ValueError, KeyError) as exc:
                raise MalformedResponseError(f"Malformed Ollama response: {resp.text[:300]}") from exc
            calls = []
            for tc in message.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {"_raw": args}
                if fn.get("name"):
                    calls.append(ToolCall(name=str(fn["name"]), arguments=args if isinstance(args, dict) else {"_raw": args}))
            return ChatResult(
                model=model,
                content=strip_thinking(message.get("content") or ""),
                tool_calls=tuple(calls),
                latency_ms=round(latency, 1),
                prompt_tokens=data.get("prompt_eval_count"),
                completion_tokens=data.get("eval_count"),
                done_reason=data.get("done_reason"),
                options=options,
            )
        assert last_exc is not None
        raise last_exc


class ScriptedChatClient:
    """Deterministic offline test double. `responder(model, messages, tools)` returns a ChatResult
    or a string. Used by tests and the offline demo; never used as a fallback for Ollama."""

    def __init__(self, responder):
        self.responder = responder
        self.calls: list[dict[str, Any]] = []

    def chat(self, *, model, messages, temperature=0.0, tools=None, max_tokens=None, json_mode=False):
        self.calls.append({"model": model, "messages": messages, "tools": tools})
        out = self.responder(model, messages, tools)
        if isinstance(out, ChatResult):
            return out
        return ChatResult(model=model, content=str(out), options={"temperature": temperature})
