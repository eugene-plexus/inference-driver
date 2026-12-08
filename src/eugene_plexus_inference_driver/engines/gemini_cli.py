"""Adapter that wraps the Google Gemini CLI (`gemini`) as a subprocess (row 77).

Invocation pattern, verified live against `gemini` v0.72.1 on 2026-12-08:

    gemini -p "" -o stream-json --skip-trust
           --policy <deny-all.toml> --allowed-mcp-server-names __none__
           [-m <model>]

with the flattened prompt piped on UTF-8 stdin (safe across Windows `.cmd`
shims and arbitrary prompt lengths/newlines/quotes), inside a fresh empty
temporary working directory so `<session_context>` lists no host files.

Security lockdown (verified live on v0.72.1):
A per-call Policy Engine TOML file (`toolName = "*"`, `decision = "deny"`,
`priority = 999`) combined with `--allowed-mcp-server-names __none__` strips
every tool declaration (`functionDeclarations: []`) before the request even
reaches the model.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
import time
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from typing import Any, ClassVar

from .._generated.models import (
    BackendKind,
    ConfigField,
    ConfigFieldShowWhen,
    ConfigValueType,
    EmbedResponse,
    FinishReason,
    GenerateRequest,
    GenerateResponse,
    Stage,
    StreamProgress,
    Usage,
)
from ._prompt import messages_to_prompt
from ._subprocess import CliError, stream_cli_lines
from ._thinking import apply_thinking_mode, strip_thinking_blocks
from .base import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    TOOL_COMPANION_SETTINGS,
    Chunk,
    warn_dropped_sampling,
)

log = logging.getLogger(__name__)

_KNOWN_GEMINI_CLI_MODELS: list[str] = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
]

_DENY_ALL_POLICY = '[[rule]]\ntoolName = "*"\ndecision = "deny"\npriority = 999\n'

#: Strip Eugene's Gemini CLI client-recipe routing vars so a workstation
#: hosting both Eugene and this backend never loops back into Eugene.
#: Keep `GEMINI_API_KEY` and OAuth credentials so the CLI authenticates to Google.
_ROUTING_ENV = frozenset(
    {
        "GOOGLE_GEMINI_BASE_URL",
        "GEMINI_MODEL",
    }
)


@contextlib.contextmanager
def _lockdown_workspace() -> Iterator[tuple[str, str]]:
    """Create a private deny-all policy TOML file and an empty working directory."""
    with tempfile.TemporaryDirectory(prefix="eugene-plexus-gemini-") as tmp:
        policy_path = os.path.join(tmp, "deny-all.toml")
        cwd = os.path.join(tmp, "empty")
        os.makedirs(cwd, exist_ok=True)
        fd = os.open(policy_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(_DENY_ALL_POLICY.encode("utf-8"))
        yield policy_path, cwd


def _usage_from_stats(stats: dict[str, Any]) -> Usage | None:
    """Map Gemini CLI's `result.stats` block onto Eugene's Usage model."""
    input_tokens = stats.get("input_tokens")
    output_tokens = stats.get("output_tokens")
    if input_tokens is None and output_tokens is None:
        return None
    prompt = int(input_tokens or 0)
    completion = int(output_tokens or 0)
    total = int(stats.get("total_tokens") or (prompt + completion))
    cached = stats.get("cached")
    return Usage(
        promptTokens=prompt,
        completionTokens=completion,
        totalTokens=total,
        cachedPromptTokens=int(cached) if isinstance(cached, int) and cached > 0 else None,
    )


class GeminiCliEngine:
    backend_kind = BackendKind.gemini_cli

    supports_streaming = True
    supports_tool_calling = False
    supports_embeddings = False
    supported_settings: ClassVar[list[str]] = list(TOOL_COMPANION_SETTINGS)

    def __init__(
        self,
        *,
        binary_path: str = "gemini",
        model_id: str | None = None,
        upstream_model_id: str | None = None,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        thinking_mode: str = "auto",
    ) -> None:
        self._binary_path = binary_path
        self._model_id = model_id
        self._upstream_model_id = upstream_model_id or model_id
        self._timeout_seconds = timeout_seconds
        self._thinking_mode = thinking_mode or "auto"
        self._warned_sampling: set[str] = set()

    @classmethod
    def field_specs(cls, *, applicable_providers: list[str]) -> list[ConfigField]:
        show_when = ConfigFieldShowWhen(key="provider", equals=applicable_providers)
        return [
            ConfigField(
                key="geminiCliPath",
                label="Gemini CLI binary",
                description=(
                    "Where to find the `gemini` command. Just `gemini` works if the "
                    "binary is on your `PATH`; otherwise give the full path."
                ),
                category="adapter",
                valueType=ConfigValueType.file_path,
                default="gemini",
                requiresRestart=True,
                showWhen=show_when,
            ),
        ]

    @classmethod
    def from_config(cls, get: Any) -> GeminiCliEngine:
        return cls(
            binary_path=str(get("geminiCliPath") or "gemini"),
            model_id=get("modelId") or None,
            upstream_model_id=get("upstreamModelId") or None,
            timeout_seconds=float(get("requestTimeoutSeconds") or DEFAULT_REQUEST_TIMEOUT_SECONDS),
            thinking_mode=str(get("thinkingMode") or "auto"),
        )

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        final: GenerateResponse | None = None
        async for chunk in self.stream(request):
            if chunk.done and chunk.result is not None:
                final = chunk.result
        if final is None:
            raise CliError("gemini stream ended without a final result")
        return final

    async def stream(self, request: GenerateRequest) -> AsyncGenerator[Chunk, None]:
        warn_dropped_sampling(
            request,
            engine="gemini_cli",
            model_id=self._model_id or "the CLI's own default model",
            warned=self._warned_sampling,
        )
        messages = apply_thinking_mode(list(request.messages), self._thinking_mode)
        prompt = messages_to_prompt(messages)

        started = time.perf_counter()
        emitted: list[str] = []
        envelope: dict[str, Any] | None = None
        report = bool(request.reportProgress)

        async for line in self._stream_lines(prompt):
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "init":
                if report:
                    yield Chunk(progress=StreamProgress(stage=Stage.working))
                continue
            if kind == "message":
                if event.get("role") == "assistant":
                    text = event.get("content")
                    if isinstance(text, str) and text:
                        emitted.append(text)
                        yield Chunk(text=text)
                continue
            if kind == "error":
                detail = event.get("message") or event.get("error") or str(event)
                raise CliError(f"gemini reported error: {detail}")
            if kind == "result":
                envelope = event
                continue

        if envelope is None:
            raise CliError("gemini stream ended without a `result` envelope")
        status = str(envelope.get("status") or "")
        if status != "success":
            err = envelope.get("error")
            detail = (
                err.get("message")
                if isinstance(err, dict) and err.get("message")
                else err or status or "unknown error"
            )
            raise CliError(f"gemini reported {status or 'error'}: {detail}")

        content = "".join(emitted)
        if self._thinking_mode == "off":
            content = strip_thinking_blocks(content)

        yield Chunk(
            done=True,
            result=GenerateResponse(
                content=content,
                finishReason=FinishReason.stop,
                usage=_usage_from_stats(envelope.get("stats") or {}),
                requestId=request.requestId,
                backend=BackendKind.gemini_cli,
                modelId=self._model_id,
                latencyMs=int((time.perf_counter() - started) * 1000),
            ),
        )

    async def _stream_lines(self, prompt: str) -> AsyncIterator[str]:
        with _lockdown_workspace() as (policy_path, cwd):
            argv = self._build_argv(policy_path=policy_path)
            if log.isEnabledFor(logging.DEBUG):
                log.debug("gemini_cli → argv:\n%s", argv)
            lines = stream_cli_lines(
                argv,
                timeout_seconds=self._timeout_seconds,
                stdin_input=prompt.encode("utf-8"),
                drop_env=_ROUTING_ENV,
                cwd=cwd,
            )
            async with contextlib.aclosing(lines):
                async for line in lines:
                    yield line

    async def embed(self, inputs: list[str]) -> EmbedResponse:
        raise CliError(
            f"the {self.backend_kind.value} backend has no embeddings surface; "
            "point an inference-driver at a local engine or an OpenAI-compatible "
            "provider to serve embeddings."
        )

    async def context_window(self) -> int | None:
        return None

    async def list_models(self) -> list[str]:
        return list(_KNOWN_GEMINI_CLI_MODELS)

    def _build_argv(self, *, policy_path: str) -> list[str]:
        argv = [
            self._binary_path,
            "-p",
            "",
            "-o",
            "stream-json",
            "--skip-trust",
            "--policy",
            policy_path,
            "--allowed-mcp-server-names",
            "__none__",
        ]
        if self._upstream_model_id:
            argv += ["-m", self._upstream_model_id]
        return argv
