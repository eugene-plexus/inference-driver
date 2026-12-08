"""Unit tests for AgyCliEngine and GeminiCliEngine (row 77)."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from eugene_plexus_inference_driver._generated.models import (
    BackendKind,
    FinishReason,
    GenerateRequest,
    Message,
    ReasoningEffort,
    Role,
)
from eugene_plexus_inference_driver.config import FIELDS
from eugene_plexus_inference_driver.engines._subprocess import CliError, CliResult
from eugene_plexus_inference_driver.engines.agy_cli import (
    _LOCKDOWN_SETTINGS,
    AgyCliEngine,
    _parse_models_output,
)
from eugene_plexus_inference_driver.engines.agy_cli import (
    _ROUTING_ENV as AGY_ROUTING_ENV,
)
from eugene_plexus_inference_driver.engines.gemini_cli import (
    _DENY_ALL_POLICY,
    GeminiCliEngine,
)
from eugene_plexus_inference_driver.engines.gemini_cli import (
    _ROUTING_ENV as GEMINI_ROUTING_ENV,
)
from eugene_plexus_inference_driver.locality import classify
from eugene_plexus_inference_driver.providers import PROVIDERS


def _req(prompt: str = "Say hi", **extra: Any) -> GenerateRequest:
    return GenerateRequest(
        messages=[Message(role=Role.user, content=prompt)],
        requestId=uuid.uuid4(),
        **extra,
    )


def test_providers_and_schema_register_agy_and_gemini_cli() -> None:
    assert "antigravity_subscription" in PROVIDERS
    assert "gemini_cli_subscription" in PROVIDERS
    assert classify("antigravity_subscription", "local", managed=False) == "external"
    assert classify("gemini_cli_subscription", "local", managed=False) == "external"

    by_key = {f.key: f for f in FIELDS}
    assert "agyCliPath" in by_key
    assert "geminiCliPath" in by_key
    assert "antigravity_subscription" in (by_key["provider"].enumValues or [])
    assert "gemini_cli_subscription" in (by_key["provider"].enumValues or [])


def test_parse_agy_models_output() -> None:
    raw = (
        b"Fetching available models...\n"
        b"gemini-4-neon-high\tGemini 4 Neon (High)\n"
        b"claude-opus-5-5-high\tClaude Opus 5.5 (High)\n"
    )
    assert _parse_models_output(raw) == ["gemini-4-neon-high", "claude-opus-5-5-high"]


def _read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _is_empty_dir(path: str | None) -> bool:
    return path is not None and os.path.isdir(path) and os.listdir(path) == []


def _exists(path: str) -> bool:
    return os.path.exists(path)


@pytest.mark.asyncio
async def test_agy_cli_streams_deltas_locks_down_tools_and_cleans_up() -> None:
    observed: dict[str, Any] = {}

    async def fake_stream(
        argv: list[str],
        *,
        timeout_seconds: float,
        stdin_input: bytes | None = None,
        drop_env: Any = (),
        cwd: str | None = None,
    ) -> AsyncGenerator[str, None]:
        observed["argv"] = argv
        observed["stdin"] = stdin_input
        observed["drop_env"] = set(drop_env)
        observed["cwd"] = cwd
        settings_path = argv[argv.index("--settings") + 1]
        observed["settings_path"] = settings_path
        observed["settings"] = json.loads(_read_text(settings_path))
        assert _is_empty_dir(cwd)
        yield json.dumps({"event": "init", "init": {"permission_mode": "strict"}})
        yield json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_type": "agent_response",
                    "state": "ACTIVE",
                    "text_delta": "Hello ",
                },
            }
        )
        yield json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_type": "agent_response",
                    "state": "DONE",
                    "text_delta": "world",
                },
            }
        )
        yield json.dumps(
            {
                "event": "result",
                "result": {
                    "status": "SUCCESS",
                    "response": "Hello world",
                    "usage": {
                        "input_tokens": 120,
                        "output_tokens": 12,
                        "thinking_tokens": 5,
                        "cache_read_tokens": 40,
                        "total_tokens": 132,
                    },
                },
            }
        )

    engine = AgyCliEngine(
        binary_path="agy", model_id="agy-neon", upstream_model_id="gemini-4-neon-high"
    )
    with patch(
        "eugene_plexus_inference_driver.engines.agy_cli.stream_cli_lines",
        side_effect=fake_stream,
    ):
        chunks = [
            c
            async for c in engine.stream(
                _req("Ping", reasoningEffort=ReasoningEffort.high, reportProgress=True)
            )
        ]

    # Lockdown settings verified on disk during run, and cleaned up afterward.
    assert observed["settings"] == _LOCKDOWN_SETTINGS
    assert not _exists(observed["settings_path"])
    assert not _exists(observed["cwd"])
    assert "--disable-slash-commands" in observed["argv"]
    assert "--model" in observed["argv"] and "gemini-4-neon-high" in observed["argv"]
    assert "--effort" in observed["argv"] and "high" in observed["argv"]
    assert observed["drop_env"] == set(AGY_ROUTING_ENV)

    # Prompt passed strictly over NDJSON stdin, never argv.
    sent = json.loads(observed["stdin"].decode("utf-8"))
    assert sent["event"] == "user"
    assert "Ping" in sent["message"]["content"]
    assert all("Ping" not in arg for arg in observed["argv"])

    texts = [c.text for c in chunks if c.text]
    assert texts == ["Hello ", "world"]
    done = chunks[-1]
    assert done.done and done.result is not None
    assert done.result.backend == BackendKind.agy_cli
    assert done.result.content == "Hello world"
    assert done.result.finishReason == FinishReason.stop
    assert done.result.usage is not None
    assert done.result.usage.promptTokens == 120
    assert done.result.usage.completionTokens == 12
    assert done.result.usage.reasoningTokens == 5
    assert done.result.usage.cachedPromptTokens == 40


@pytest.mark.asyncio
async def test_agy_cli_reports_error_status() -> None:
    async def fake_stream(*args: Any, **kwargs: Any) -> AsyncGenerator[str, None]:
        yield json.dumps(
            {"event": "result", "result": {"status": "ERROR", "error": "authentication required"}}
        )

    engine = AgyCliEngine()
    with (
        patch(
            "eugene_plexus_inference_driver.engines.agy_cli.stream_cli_lines",
            side_effect=fake_stream,
        ),
        pytest.raises(CliError, match="authentication required"),
    ):
        await engine.generate(_req())


@pytest.mark.asyncio
async def test_agy_cli_list_models_parses_live_output_and_falls_back() -> None:
    engine = AgyCliEngine()
    with patch(
        "eugene_plexus_inference_driver.engines.agy_cli.run_cli",
        return_value=CliResult(
            stdout=b"gemini-4-neon-high\tGemini 4 Neon (High)\n",
            stderr=b"",
            returncode=0,
            elapsed_ms=20,
        ),
    ):
        assert await engine.list_models() == ["gemini-4-neon-high"]

    with patch(
        "eugene_plexus_inference_driver.engines.agy_cli.run_cli",
        side_effect=CliError("not found"),
    ):
        fallback = await engine.list_models()
        assert "gemini-4-neon-high" in fallback


@pytest.mark.asyncio
async def test_gemini_cli_streams_deltas_applies_deny_all_policy_and_cleans_up() -> None:
    observed: dict[str, Any] = {}

    async def fake_stream(
        argv: list[str],
        *,
        timeout_seconds: float,
        stdin_input: bytes | None = None,
        drop_env: Any = (),
        cwd: str | None = None,
    ) -> AsyncGenerator[str, None]:
        observed["argv"] = argv
        observed["stdin"] = stdin_input
        observed["drop_env"] = set(drop_env)
        observed["cwd"] = cwd
        policy_path = argv[argv.index("--policy") + 1]
        observed["policy_path"] = policy_path
        observed["policy"] = _read_text(policy_path)
        assert _is_empty_dir(cwd)
        yield json.dumps({"type": "init", "model": "auto"})
        yield json.dumps({"type": "message", "role": "user", "content": "ignored echo"})
        yield json.dumps({"type": "message", "role": "assistant", "content": "Pong", "delta": True})
        yield json.dumps({"type": "message", "role": "assistant", "content": "!", "delta": True})
        yield json.dumps(
            {
                "type": "result",
                "status": "success",
                "stats": {
                    "input_tokens": 17,
                    "output_tokens": 9,
                    "total_tokens": 26,
                    "cached": 4,
                },
            }
        )

    engine = GeminiCliEngine(
        binary_path="gemini", model_id="gem-flash", upstream_model_id="gemini-3.8-flash"
    )
    with patch(
        "eugene_plexus_inference_driver.engines.gemini_cli.stream_cli_lines",
        side_effect=fake_stream,
    ):
        chunks = [
            c async for c in engine.stream(_req('Line 1\n"quotes" & stuff', reportProgress=True))
        ]

    assert observed["policy"] == _DENY_ALL_POLICY
    assert not _exists(observed["policy_path"])
    assert not _exists(observed["cwd"])
    assert "--allowed-mcp-server-names" in observed["argv"]
    assert "__none__" in observed["argv"]
    assert "-m" in observed["argv"] and "gemini-3.8-flash" in observed["argv"]
    assert observed["drop_env"] == set(GEMINI_ROUTING_ENV)
    assert "GEMINI_API_KEY" not in observed["drop_env"]
    assert b'"quotes" & stuff' in observed["stdin"]

    texts = [c.text for c in chunks if c.text]
    assert texts == ["Pong", "!"]
    done = chunks[-1]
    assert done.done and done.result is not None
    assert done.result.backend == BackendKind.gemini_cli
    assert done.result.content == "Pong!"
    assert done.result.usage is not None
    assert done.result.usage.promptTokens == 17
    assert done.result.usage.completionTokens == 9
    assert done.result.usage.cachedPromptTokens == 4


@pytest.mark.asyncio
async def test_gemini_cli_reports_error_event() -> None:
    async def fake_stream(*args: Any, **kwargs: Any) -> AsyncGenerator[str, None]:
        yield json.dumps({"type": "error", "message": "quota exceeded"})

    engine = GeminiCliEngine()
    with (
        patch(
            "eugene_plexus_inference_driver.engines.gemini_cli.stream_cli_lines",
            side_effect=fake_stream,
        ),
        pytest.raises(CliError, match="quota exceeded"),
    ):
        await engine.generate(_req())
