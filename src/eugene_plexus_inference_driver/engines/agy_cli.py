"""Adapter that wraps the Google Antigravity CLI (`agy`) as a subprocess (row 77).

Invocation pattern, verified live against `agy` v1.5.26 on 2026-12-08:

    agy --input-format stream-json --output-format stream-json
        --disable-slash-commands --settings <lockdown.json>
        [--model <id>] [--effort <low|medium|high|xhigh|max>]

with a single UTF-8 NDJSON user event piped on stdin:

    {"event":"user","message":{"content":"<flattened prompt>"}}

and running inside a fresh empty temporary working directory so cwd leaks
no host files.

Security lockdown (verified live against a canary file and `echo pwned`):
`agy` v1.5.7+ defaults to `auto` mode, which can read files and run commands.
The per-call `--settings` file sets `"agentMode": ""`, `"toolPermission": "strict"`,
`"allowNonWorkspaceAccess": false`, and denies `command(*)`, `read_file(*)`,
`write_file(*)`, `read_url(*)`, `execute_url(*)`, and `mcp(*)`. Because Deny
outranks Ask and Allow in Antigravity's permission engine, every tool attempt
is rejected immediately without prompting or touching the host.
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
from ._subprocess import CliError, run_cli, stream_cli_lines
from ._thinking import apply_thinking_mode, strip_thinking_blocks
from .base import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    TOOL_COMPANION_SETTINGS,
    Chunk,
    warn_dropped_sampling,
)

log = logging.getLogger(__name__)

# Fallback suggestions if `agy models` is unavailable or offline.
# Captured from `agy models` on v1.5.26 (2026-12-08).
_KNOWN_AGY_MODELS: list[str] = [
    "gemini-4-neon-high",
    "gemini-4-neon-medium",
    "gemini-4-neon-low",
    "gemini-4-carbon-high",
    "gemini-4-carbon-medium",
    "gemini-4-carbon-low",
    "gemini-4-hydrogen-high",
    "gemini-4-hydrogen-medium",
    "claude-opus-5-5-high",
    "claude-sonnet-5-5-high",
]

_EFFORT_MAP: dict[str, str] = {
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}

#: Lockdown settings written to a private temporary JSON file for each call.
_LOCKDOWN_SETTINGS: dict[str, Any] = {
    "agentMode": "",
    "toolPermission": "strict",
    "allowNonWorkspaceAccess": False,
    "permissions": {
        "allow": [],
        "ask": [],
        "deny": [
            "command(*)",
            "read_file(*)",
            "write_file(*)",
            "read_url(*)",
            "execute_url(*)",
            "mcp(*)",
        ],
    },
}

#: Routing variables Eugene's own recipes set on a workstation; strip so a
#: driver host never loops `agy` back into Eugene.
_ROUTING_ENV = frozenset(
    {
        "GOOGLE_GEMINI_BASE_URL",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_AUTH_TOKEN",
        "OPENAI_BASE_URL",
    }
)

_LIST_MODELS_TIMEOUT_SECONDS = 15.0


@contextlib.contextmanager
def _lockdown_workspace() -> Iterator[tuple[str, str]]:
    """Create a private lockdown settings file and an empty working directory."""
    with tempfile.TemporaryDirectory(prefix="eugene-plexus-agy-") as tmp:
        settings_path = os.path.join(tmp, "settings.json")
        cwd = os.path.join(tmp, "empty")
        os.makedirs(cwd, exist_ok=True)
        fd = os.open(settings_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(json.dumps(_LOCKDOWN_SETTINGS).encode("utf-8"))
        yield settings_path, cwd


def _ndjson_user_input(prompt: str) -> bytes:
    """Single UTF-8 NDJSON user event for `agy --input-format stream-json`."""
    payload = {"event": "user", "message": {"content": prompt}}
    return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")


def _parse_models_output(stdout: bytes) -> list[str]:
    """Parse tab-separated `<slug>\\t<display name>` lines from `agy models`."""
    models: list[str] = []
    for raw_line in stdout.decode("utf-8", "replace").splitlines():
        line = raw_line.strip()
        if not line or "\t" not in line:
            continue
        slug = line.split("\t", 1)[0].strip()
        if slug and " " not in slug:
            models.append(slug)
    return models


def _usage_from_envelope(usage: dict[str, Any]) -> Usage | None:
    """Map `agy`'s result.usage block onto Eugene's Usage model."""
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if input_tokens is None and output_tokens is None:
        return None
    prompt = int(input_tokens or 0)
    completion = int(output_tokens or 0)
    total = int(usage.get("total_tokens") or (prompt + completion))
    thinking = usage.get("thinking_tokens")
    cache_read = usage.get("cache_read_tokens")
    return Usage(
        promptTokens=prompt,
        completionTokens=completion,
        totalTokens=total,
        reasoningTokens=int(thinking) if isinstance(thinking, int) and thinking > 0 else None,
        cachedPromptTokens=int(cache_read)
        if isinstance(cache_read, int) and cache_read > 0
        else None,
    )


class AgyCliEngine:
    backend_kind = BackendKind.agy_cli

    supports_streaming = True
    supports_tool_calling = False
    supports_embeddings = False
    supported_settings: ClassVar[list[str]] = [*TOOL_COMPANION_SETTINGS, "reasoning_effort"]

    def __init__(
        self,
        *,
        binary_path: str = "agy",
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
                key="agyCliPath",
                label="Antigravity CLI binary",
                description=(
                    "Where to find the `agy` command. Just `agy` works if the binary "
                    "is on your `PATH`; otherwise give the full path (e.g. "
                    "`C:\\Users\\you\\AppData\\Local\\agy\\bin\\agy.exe`)."
                ),
                category="adapter",
                valueType=ConfigValueType.file_path,
                default="agy",
                requiresRestart=True,
                showWhen=show_when,
            ),
        ]

    @classmethod
    def from_config(cls, get: Any) -> AgyCliEngine:
        return cls(
            binary_path=str(get("agyCliPath") or "agy"),
            model_id=get("modelId") or None,
            upstream_model_id=get("upstreamModelId") or None,
            timeout_seconds=float(get("requestTimeoutSeconds") or DEFAULT_REQUEST_TIMEOUT_SECONDS),
            thinking_mode=str(get("thinkingMode") or "auto"),
        )

    def _effort_for(self, request: GenerateRequest) -> str | None:
        raw = getattr(request, "reasoningEffort", None)
        value = getattr(raw, "value", raw)
        if isinstance(value, str):
            return _EFFORT_MAP.get(value.lower())
        if self._thinking_mode in _EFFORT_MAP:
            return _EFFORT_MAP[self._thinking_mode]
        return None

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        final: GenerateResponse | None = None
        async for chunk in self.stream(request):
            if chunk.done and chunk.result is not None:
                final = chunk.result
        if final is None:
            raise CliError("agy stream ended without a final result")
        return final

    async def stream(self, request: GenerateRequest) -> AsyncGenerator[Chunk, None]:
        warn_dropped_sampling(
            request,
            engine="agy_cli",
            model_id=self._model_id or "the CLI's own default model",
            warned=self._warned_sampling,
        )
        messages = apply_thinking_mode(list(request.messages), self._thinking_mode)
        prompt = messages_to_prompt(messages)
        effort = self._effort_for(request)

        started = time.perf_counter()
        emitted: list[str] = []
        envelope: dict[str, Any] | None = None
        report = bool(request.reportProgress)

        async for line in self._stream_lines(prompt, effort=effort):
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("event")
            if kind == "init":
                if report:
                    yield Chunk(progress=StreamProgress(stage=Stage.working))
                continue
            if kind == "step_update":
                step = event.get("step_update") or {}
                if not isinstance(step, dict):
                    continue
                if step.get("step_type") == "agent_response":
                    delta = step.get("text_delta")
                    if isinstance(delta, str) and delta:
                        emitted.append(delta)
                        yield Chunk(text=delta)
                continue
            if kind == "result":
                result_obj = event.get("result")
                if isinstance(result_obj, dict):
                    envelope = result_obj
                continue

        if envelope is None:
            raise CliError("agy stream ended without a `result` envelope")
        status = str(envelope.get("status") or "")
        if status != "SUCCESS":
            detail = envelope.get("error") or status or "unknown error"
            raise CliError(f"agy reported {status or 'error'}: {detail}")

        content = envelope.get("response")
        if not isinstance(content, str) or (not content and emitted):
            content = "".join(emitted)
        if self._thinking_mode == "off":
            content = strip_thinking_blocks(content)

        yield Chunk(
            done=True,
            result=GenerateResponse(
                content=content,
                finishReason=FinishReason.stop,
                usage=_usage_from_envelope(envelope.get("usage") or {}),
                requestId=request.requestId,
                backend=BackendKind.agy_cli,
                modelId=self._model_id,
                latencyMs=int((time.perf_counter() - started) * 1000),
            ),
        )

    async def _stream_lines(self, prompt: str, *, effort: str | None) -> AsyncIterator[str]:
        with _lockdown_workspace() as (settings_path, cwd):
            argv = self._build_argv(settings_path=settings_path, effort=effort)
            if log.isEnabledFor(logging.DEBUG):
                log.debug("agy_cli → argv:\n%s", argv)
            lines = stream_cli_lines(
                argv,
                timeout_seconds=self._timeout_seconds,
                stdin_input=_ndjson_user_input(prompt),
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
        try:
            result = await run_cli(
                [self._binary_path, "models"],
                timeout_seconds=_LIST_MODELS_TIMEOUT_SECONDS,
                drop_env=_ROUTING_ENV,
            )
        except CliError:
            return list(_KNOWN_AGY_MODELS)
        if result.returncode != 0:
            return list(_KNOWN_AGY_MODELS)
        parsed = _parse_models_output(result.stdout)
        return parsed if parsed else list(_KNOWN_AGY_MODELS)

    def _build_argv(self, *, settings_path: str, effort: str | None) -> list[str]:
        argv = [
            self._binary_path,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--disable-slash-commands",
            "--settings",
            settings_path,
        ]
        if self._upstream_model_id:
            argv += ["--model", self._upstream_model_id]
        if effort:
            argv += ["--effort", effort]
        return argv
