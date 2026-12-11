"""Chat generation, SSE streaming, progress framing, and raw text completions
for `OpenAiCompatibleHttpEngine`.

Internal module composed by `engines/openai_compat_http.py`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any

import httpx

from .._generated.models import (
    ChatAnnotation,
    ChatLogprobs,
    ChatTokenLogprob,
    FinishReason,
    Function1,
    GenerateRequest,
    GenerateResponse,
    Stage,
    StreamProgress,
    ToolCallDelta,
    Usage,
)
from ..audio_out import AudioAssembly
from ..failures import retry_after
from ..images import attachment_kinds
from ..raw_completion import (
    CARRIED,
    OLLAMA_CARRIED,
    CompletionRefusal,
    infill_answer,
    infill_payload,
    ollama_answer,
    ollama_payload,
    openai_answer,
    openai_payload,
    refuse_uncarried,
    sse_json,
)
from ..raw_completion import finish as raw_finish
from ..raw_completion import usage as raw_usage
from . import _compat_adapters
from ._compat_payload import (
    _FINISH_REASON_MAP,
    COMPAT_LOGGER_NAME,
    _accumulate_tool_calls,
    _annotations_of,
    _attachment_hint,
    _finish_tool_calls,
    _forced_call,
    _logprobs_of,
    _reasoning_of,
    _redact,
    _sanitize_upstream_payload,
    _stalled,
    _stop_sequence,
    _Target,
    _timed_out,
    _tool_call_deltas_from_wire,
    _tool_calls_from_wire,
    _usage_from_envelope,
)
from ._subprocess import CliError
from ._thinking import ThinkingFilter, strip_thinking_blocks
from .base import Chunk

if TYPE_CHECKING:
    from .openai_compat_http import OpenAiCompatibleHttpEngine

log = logging.getLogger(COMPAT_LOGGER_NAME)

# The fewest seconds between two `working` progress frames made from SSE
# keepalive comments.
_KEEPALIVE_PROGRESS_SECONDS = 2.0

# The fewest seconds between two `generating` progress frames.
_GENERATING_PROGRESS_SECONDS = 0.5


def _stream_failure(event: Any) -> CliError | None:
    """The failure an upstream frame reports, when it reports only that."""
    if not isinstance(event, dict) or "choices" in event:
        return None
    error = event.get("error")
    if not isinstance(error, dict):
        return None
    code = error.get("code")
    message = error.get("message")
    return CliError(
        f"openai_compat_http stream error: {_redact(str(message)[:500])}",
        upstream_status=code if isinstance(code, int) else None,
    )


def _sse_data(line: str) -> str | None:
    """The payload of one SSE `data:` line, or None for anything else."""
    if not line or line.startswith(":"):
        return None
    if not line.startswith("data:"):
        return None
    return line[5:].strip()


def _generating_progress(timings: Any) -> StreamProgress | None:
    """llama.cpp's running count of tokens written, or None."""
    if not isinstance(timings, dict):
        return None
    written = timings.get("predicted_n")
    if not isinstance(written, int) or isinstance(written, bool) or written <= 0:
        return None
    speed = timings.get("predicted_per_second")
    return StreamProgress(
        stage=Stage.generating,
        generatedTokens=written,
        tokensPerSecond=(
            round(float(speed), 1)
            if isinstance(speed, int | float) and not isinstance(speed, bool) and speed > 0
            else None
        ),
    )


def _prompt_progress(read: dict[str, Any]) -> StreamProgress | None:
    """llama.cpp's `prompt_progress` in the contract's words, or None."""

    def count(key: str) -> int | None:
        value = read.get(key)
        return int(value) if isinstance(value, int | float) and value >= 0 else None

    total, processed = count("total"), count("processed")
    if total is None or processed is None:
        return None
    return StreamProgress(
        stage=Stage.prompt,
        promptTokens=total,
        cachedTokens=count("cache"),
        processedTokens=processed,
        elapsedMs=count("time_ms"),
    )


async def generate_chat(
    engine: OpenAiCompatibleHttpEngine, request: GenerateRequest, slot: int | None
) -> GenerateResponse:
    """Non-streaming chat completion over `/v1/chat/completions`."""
    if request.audioOutput is not None:
        return await engine._assembled(request)
    if request.completion is not None:
        return await engine._complete(request, slot)
    started = time.perf_counter()
    target = engine.resolve_model(request.model)
    forced = await engine._forced_tool(request)
    await engine._know_if_llama_cpp(request)
    payload = _sanitize_upstream_payload(
        engine._payload_for(request, target, forced), upstream_model=target.upstream
    )
    await _compat_adapters.apply(engine, target.adapter, payload)
    if slot is not None:
        payload["id_slot"] = slot
    hint = _attachment_hint(attachment_kinds(request.messages))
    attachment_request = hint is not None

    if log.isEnabledFor(logging.DEBUG) and not attachment_request:
        log.debug(
            "openai_compat_http → POST %s/v1/chat/completions\n%s",
            engine._base_url,
            json.dumps(payload, indent=2, ensure_ascii=False),
        )

    headers = {
        **engine._headers(),
        **({"X-Request-ID": str(request.requestId)} if request.requestId else {}),
    }

    client = engine._client()
    try:
        response = await client.post(
            "/v1/chat/completions",
            headers=headers,
            json=payload,
        )
    except httpx.ConnectTimeout as e:
        raise CliError(f"openai_compat_http could not connect: {e!r}") from e
    except httpx.TimeoutException as e:
        raise _timed_out(e, engine._timeout_seconds, "the completion") from e
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http request failed: {e!r}") from e

    if response.status_code >= 400:
        if log.isEnabledFor(logging.DEBUG) and not attachment_request:
            log.debug(
                "openai_compat_http ← HTTP %d (%dms) body:\n%s",
                response.status_code,
                int((time.perf_counter() - started) * 1000),
                _redact(response.text[:4000]),
            )
        raise engine._upstream_refusal(
            response.text,
            status=response.status_code,
            payload=payload,
            target=target,
            hint=hint,
            retry_after_seconds=retry_after(response.headers.get("Retry-After")),
        )

    try:
        body = response.json()
    except ValueError as e:
        raise CliError("openai_compat_http returned non-JSON") from e

    if log.isEnabledFor(logging.DEBUG) and not attachment_request:
        log.debug(
            "openai_compat_http ← HTTP %d (%dms) body:\n%s",
            response.status_code,
            int((time.perf_counter() - started) * 1000),
            json.dumps(body, indent=2, ensure_ascii=False),
        )

    choices = body.get("choices") or []
    if not choices:
        raise CliError("openai_compat_http returned no choices")

    first = choices[0] or {}
    message = first.get("message") or {}
    content = message.get("content")
    tool_calls = _tool_calls_from_wire(message.get("tool_calls"))
    reasoning = _reasoning_of(message)
    if forced is not None and not tool_calls:
        made = _forced_call(forced, content, first.get("finish_reason"))
        if made is not None:
            tool_calls, content = [made], None
            first = {**first, "finish_reason": "tool_calls"}
    if not isinstance(content, str):
        if not tool_calls and not reasoning:
            raise CliError("openai_compat_http response missing string content")
        content = None
    elif engine._thinking_mode_for(request) == "off":
        content = strip_thinking_blocks(content)

    stop_sequence = _stop_sequence(first, request)
    message = first.get("message")
    citations = _annotations_of(message.get("annotations") if isinstance(message, dict) else None)
    return GenerateResponse(
        content=content,
        logprobs=_logprobs_of(first.get("logprobs")),
        annotations=citations or None,
        reasoning=reasoning if engine._thinking_mode_for(request) != "off" else None,
        toolCalls=tool_calls or None,
        finishReason=FinishReason.stop_sequence
        if stop_sequence is not None
        else _FINISH_REASON_MAP.get(str(first.get("finish_reason") or "stop"), FinishReason.stop),
        stopSequence=stop_sequence,
        usage=_usage_from_envelope(body.get("usage") or {}),
        requestId=request.requestId,
        backend=engine.backend_kind,
        modelId=engine._public_model_id(body.get("model"), target),
        latencyMs=int((time.perf_counter() - started) * 1000),
    )


async def stream_chat(
    engine: OpenAiCompatibleHttpEngine,
    request: GenerateRequest,
    slot: int | None,
    *,
    assemble_audio: bool = False,
    generating_progress_seconds: float | None = None,
) -> AsyncGenerator[Chunk, None]:
    """Token-by-token chat streaming over upstream's SSE."""
    if request.completion is not None:
        async with contextlib.aclosing(engine._complete_stream(request, slot)) as chunks:
            async for chunk in chunks:
                yield chunk
        return
    progress_interval = (
        _GENERATING_PROGRESS_SECONDS
        if generating_progress_seconds is None
        else generating_progress_seconds
    )
    target = engine.resolve_model(request.model)
    forced = await engine._forced_tool(request)
    await engine._know_if_llama_cpp(request)
    payload = _sanitize_upstream_payload(
        engine._payload_for(request, target, forced), upstream_model=target.upstream
    )
    await _compat_adapters.apply(engine, target.adapter, payload)
    if slot is not None:
        payload["id_slot"] = slot
    held: list[str] = []
    hint = _attachment_hint(attachment_kinds(request.messages))
    payload["stream"] = True
    payload["stream_options"] = {"include_usage": True}
    report = bool(request.reportProgress)
    if report and await engine._answers_as_llama_cpp():
        payload["return_progress"] = True
        payload["timings_per_token"] = True
    last_keepalive = 0.0
    last_generating = 0.0
    generated = 0

    started = time.perf_counter()
    filtered = ThinkingFilter() if engine._thinking_mode_for(request) == "off" else None
    emitted: list[str] = []
    show_reasoning = engine._thinking_mode_for(request) != "off"
    reasoned: list[str] = []
    stop_sequence: str | None = None
    saw_terminator = False
    finish_reason = "stop"
    usage_payload: dict[str, Any] = {}
    call_parts: dict[int, dict[str, str]] = {}
    served_model = target.id
    audio = AudioAssembly(keep=assemble_audio) if request.audioOutput is not None else None
    token_logprobs: list[ChatTokenLogprob] = []
    citations: list[ChatAnnotation] = []

    client = engine._client()
    try:
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            headers={
                **engine._headers(),
                "Accept": "text/event-stream",
                **({"X-Request-ID": str(request.requestId)} if request.requestId else {}),
            },
            json=payload,
        ) as response:
            if response.status_code >= 400:
                body = await response.aread()
                raise engine._upstream_refusal(
                    body.decode("utf-8", "replace"),
                    status=response.status_code,
                    payload=payload,
                    target=target,
                    hint=hint,
                    retry_after_seconds=retry_after(response.headers.get("Retry-After")),
                )
            if report:
                yield Chunk(progress=StreamProgress(stage=Stage.working))
            lines = response.aiter_lines()
            hollow_pings = engine._llama_cpp is True
            quiet = 0.0
            saw_first_data = False
            while True:
                waited = 0.0
                try:
                    if saw_first_data and engine._stall_seconds > 0:
                        began = time.perf_counter()
                        try:
                            async with asyncio.timeout(max(engine._stall_seconds - quiet, 0.0)):
                                line = await anext(lines)
                        except TimeoutError as stall:
                            if saw_terminator:
                                log.debug(
                                    "stream stalled after its finish_reason; treating as complete"
                                )
                                break
                            raise _stalled(
                                engine._stall_seconds,
                                len("".join(emitted)) + len("".join(reasoned)),
                            ) from stall
                        waited = time.perf_counter() - began
                    else:
                        line = await anext(lines)
                except StopAsyncIteration:
                    break
                if hollow_pings and not line.startswith("data:"):
                    quiet += waited
                else:
                    quiet = 0.0
                if report and line.startswith(":"):
                    now = time.perf_counter()
                    if now - last_keepalive >= _KEEPALIVE_PROGRESS_SECONDS:
                        last_keepalive = now
                        yield Chunk(progress=StreamProgress(stage=Stage.working))
                    continue
                data = _sse_data(line)
                if data is None:
                    continue
                if data == "[DONE]":
                    saw_first_data = True
                    saw_terminator = True
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    saw_first_data = True
                    log.debug("openai_compat_http: unparseable SSE frame (contents omitted)")
                    continue
                failure = _stream_failure(event)
                if failure is not None:
                    raise failure
                read = event.get("prompt_progress") if isinstance(event, dict) else None
                if isinstance(read, dict):
                    if report:
                        progress = _prompt_progress(read)
                        if progress is not None:
                            yield Chunk(progress=progress)
                else:
                    saw_first_data = True
                    if report and isinstance(event, dict):
                        writing = _generating_progress(event.get("timings"))
                        now = time.perf_counter()
                        if (
                            writing is not None
                            and (writing.generatedTokens or 0) > generated
                            and now - last_generating >= progress_interval
                        ):
                            last_generating = now
                            generated = writing.generatedTokens or 0
                            yield Chunk(progress=writing)
                served_model = engine._public_model_id(event.get("model") or served_model, target)
                if event.get("usage"):
                    usage_payload = event["usage"]
                for choice in event.get("choices") or []:
                    if choice.get("finish_reason"):
                        finish_reason = str(choice["finish_reason"])
                        saw_terminator = True
                        stop_sequence = _stop_sequence(choice, request)
                    delta = choice.get("delta") or {}
                    frame_logprobs = _logprobs_of(choice.get("logprobs"))
                    if frame_logprobs is not None:
                        token_logprobs.extend(frame_logprobs.content or [])
                    cited = _annotations_of(delta.get("annotations"))
                    if cited:
                        citations.extend(cited)
                        yield Chunk(annotations=cited)
                    thought = _reasoning_of(delta)
                    if thought and show_reasoning:
                        reasoned.append(thought)
                        yield Chunk(reasoning=thought)
                    if audio is not None and delta.get("audio") is not None:
                        try:
                            fragment = audio.feed(delta["audio"])
                        except ValueError as e:
                            raise CliError(f"openai_compat_http: {e}") from e
                        if fragment is not None:
                            yield Chunk(audio=fragment)
                    raw_calls = delta.get("tool_calls")
                    if raw_calls:
                        fragments = _tool_call_deltas_from_wire(raw_calls)
                        if fragments:
                            _accumulate_tool_calls(call_parts, raw_calls)
                            yield Chunk(toolCalls=fragments)
                    text = (delta.get("content")) or ""
                    if not text:
                        if frame_logprobs is not None:
                            yield Chunk(logprobs=frame_logprobs)
                        continue
                    if forced is not None:
                        held.append(text)
                        continue
                    visible = filtered.feed(text) if filtered is not None else text
                    if visible:
                        emitted.append(visible)
                        yield Chunk(text=visible, logprobs=frame_logprobs)
                    elif frame_logprobs is not None:
                        yield Chunk(logprobs=frame_logprobs)
    except httpx.ConnectTimeout as e:
        raise CliError(f"openai_compat_http could not connect: {e!r}") from e
    except httpx.TimeoutException as e:
        raise _timed_out(e, engine._timeout_seconds, "the stream") from e
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http stream failed: {e!r}") from e

    if not saw_terminator:
        raise CliError(
            "openai_compat_http stream ended without [DONE] or a finish_reason "
            f"after {len(''.join(emitted)) + len(''.join(reasoned))} characters: "
            "the backend closed the "
            "connection mid-answer"
        )

    if filtered is not None:
        tail = filtered.flush()
        if tail:
            emitted.append(tail)
            yield Chunk(text=tail)

    if forced is not None and held and not call_parts:
        made = _forced_call(forced, "".join(held), finish_reason)
        if made is not None:
            yield Chunk(
                toolCalls=[
                    ToolCallDelta(
                        index=0,
                        id=made.id,
                        type="function",
                        function=Function1(
                            name=made.function.name, arguments=made.function.arguments
                        ),
                    )
                ]
            )
            call_parts[0] = {
                "id": made.id,
                "name": made.function.name,
                "arguments": made.function.arguments,
            }
            finish_reason = "tool_calls"
        else:
            emitted.append("".join(held))
            yield Chunk(text="".join(held))

    content = "".join(emitted)
    tool_calls = _finish_tool_calls(call_parts)
    spoken = audio is not None and audio.heard
    clip = (
        audio.result(request.audioOutput.format)
        if assemble_audio and audio is not None and request.audioOutput is not None
        else None
    )
    yield Chunk(
        done=True,
        result=GenerateResponse(
            content=content if (content or not (tool_calls or spoken)) else None,
            audio=clip,
            logprobs=ChatLogprobs(content=token_logprobs) if token_logprobs else None,
            annotations=citations or None,
            reasoning="".join(reasoned) or None,
            toolCalls=tool_calls or None,
            finishReason=FinishReason.stop_sequence
            if stop_sequence is not None
            else _FINISH_REASON_MAP.get(finish_reason, FinishReason.stop),
            stopSequence=stop_sequence,
            usage=_usage_from_envelope(usage_payload),
            requestId=request.requestId,
            backend=engine.backend_kind,
            modelId=served_model,
            latencyMs=int((time.perf_counter() - started) * 1000),
        ),
    )


# --------------------------------------------------------------------------- #
# Raw completion (P6)
# --------------------------------------------------------------------------- #


async def probe_completion(engine: OpenAiCompatibleHttpEngine) -> tuple[bool, bool]:
    """`(continues raw text, fills in the middle)` for a single-model driver."""
    if engine._completion_caps is not None:
        return engine._completion_caps
    if getattr(engine, "routing_locality", None) != "local":
        return (False, False)
    client = engine._client()
    try:
        props = await client.get("/props", headers=engine._headers(), timeout=2.0)
        if props.status_code == 200 and isinstance(props.json(), dict):
            infill = await client.post(
                "/infill",
                headers=engine._headers(),
                json={"input_prefix": "", "input_suffix": "", "n_predict": 0},
                timeout=5.0,
            )
            engine._completion_caps = (True, infill.status_code == 200)
            return engine._completion_caps
        version = await client.get("/version", headers=engine._headers(), timeout=2.0)
        body = version.json() if version.status_code == 200 else None
        if isinstance(body, dict) and isinstance(body.get("version"), str):
            engine._completion_caps = (True, False)
            return engine._completion_caps
    except (httpx.HTTPError, ValueError):
        return (False, False)
    engine._completion_caps = (False, False)
    return engine._completion_caps


async def completion_route(
    engine: OpenAiCompatibleHttpEngine,
    request: GenerateRequest,
    target: _Target,
    *,
    stream: bool,
    slot: int | None = None,
) -> tuple[str, dict[str, Any], str]:
    """Where and how this backend continues raw text: `(path, payload, kind)`."""
    completion = request.completion
    assert completion is not None
    if engine._dialect.catalogue == "ollama":
        refuse_uncarried(request, OLLAMA_CARRIED)
        caps = target.entry.capabilities if target.entry is not None else None
        if completion.suffix is not None and not (caps is not None and caps.fillInMiddle):
            raise CompletionRefusal(
                f"suffix: {target.id!r} does not fill in the middle (Ollama lists no insert "
                "capability for it); send the prompt alone"
            )
        return (
            "/api/generate",
            _sanitize_upstream_payload(
                ollama_payload(request, target.upstream, stream=stream),
                upstream_model=target.upstream,
            ),
            "ollama",
        )
    refuse_uncarried(request, CARRIED)
    if completion.suffix is not None:
        _, fills = await engine.probe_completion()
        if not fills:
            raise CompletionRefusal(
                f"suffix: {target.id!r} does not fill in the middle on this backend; send the "
                "prompt alone, or a model whose fill_in_middle is true"
            )
        route = (
            "/infill",
            _sanitize_upstream_payload(infill_payload(request, stream=stream)),
            "infill",
        )
    else:
        route = (
            "/v1/completions",
            _sanitize_upstream_payload(
                openai_payload(request, target.upstream, stream=stream),
                upstream_model=target.upstream,
            ),
            "openai",
        )
    if slot is not None:
        route[1]["id_slot"] = slot
    return route


async def complete_raw(
    engine: OpenAiCompatibleHttpEngine, request: GenerateRequest, slot: int | None = None
) -> GenerateResponse:
    """A raw completion, whole (P6)."""
    started = time.perf_counter()
    target = engine.resolve_model(request.model)
    path, payload, kind = await engine._completion_route(request, target, stream=False, slot=slot)
    await _compat_adapters.apply(engine, target.adapter, payload)
    try:
        response = await engine._client().post(
            path,
            headers={
                **engine._headers(),
                **({"X-Request-ID": str(request.requestId)} if request.requestId else {}),
            },
            json=payload,
        )
    except httpx.ConnectTimeout as e:
        raise CliError(f"openai_compat_http could not connect: {e!r}") from e
    except httpx.TimeoutException as e:
        raise _timed_out(e, engine._timeout_seconds, "the completion") from e
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http completion failed: {e!r}") from e
    if response.status_code >= 400:
        raise CliError(
            f"openai_compat_http returned {response.status_code} for a completion: "
            f"{_redact(response.text[:500])}",
            upstream_status=response.status_code,
            retry_after_seconds=retry_after(response.headers.get("Retry-After")),
        )
    try:
        body = response.json()
        parse = {"ollama": ollama_answer, "infill": infill_answer}.get(kind, openai_answer)
        text, reason, used = parse(body)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
        raise CliError(f"openai_compat_http completion answer was not usable: {e}") from e
    return GenerateResponse(
        content=text,
        finishReason=reason,
        usage=used,
        backend=engine.backend_kind,
        modelId=engine._public_model_id(body.get("model"), target),
        latencyMs=int((time.perf_counter() - started) * 1000),
    )


async def complete_raw_stream(
    engine: OpenAiCompatibleHttpEngine, request: GenerateRequest, slot: int | None = None
) -> AsyncGenerator[Chunk, None]:
    """A raw completion, streamed (P6)."""
    started = time.perf_counter()
    target = engine.resolve_model(request.model)
    path, payload, kind = await engine._completion_route(request, target, stream=True, slot=slot)
    await _compat_adapters.apply(engine, target.adapter, payload)
    parts: list[str] = []
    reason = FinishReason.stop
    used: Usage | None = None
    ended = False
    try:
        async with engine._client().stream(
            "POST",
            path,
            headers={
                **engine._headers(),
                **({"X-Request-ID": str(request.requestId)} if request.requestId else {}),
            },
            json=payload,
        ) as response:
            if response.status_code >= 400:
                await response.aread()
                raise CliError(
                    f"openai_compat_http returned {response.status_code} for a completion: "
                    f"{_redact(response.text[:500])}",
                    upstream_status=response.status_code,
                    retry_after_seconds=retry_after(response.headers.get("Retry-After")),
                )
            async for line in response.aiter_lines():
                piece = ""
                if kind == "ollama":
                    try:
                        frame = json.loads(line) if line.strip() else None
                    except ValueError:
                        frame = None
                    if not isinstance(frame, dict):
                        continue
                    piece = frame.get("response") or ""
                    if frame.get("done"):
                        ended = True
                        reason = raw_finish(frame.get("done_reason"))
                        used = raw_usage(frame.get("prompt_eval_count"), frame.get("eval_count"))
                elif kind == "infill":
                    frame = sse_json(line)
                    if frame is None:
                        continue
                    piece = frame.get("content") or ""
                    if frame.get("stop"):
                        ended = True
                        reason = raw_finish(frame.get("stop_type"))
                        used = raw_usage(
                            frame.get("tokens_evaluated"), frame.get("tokens_predicted")
                        )
                else:
                    if line.strip() == "data: [DONE]":
                        ended = True
                        continue
                    frame = sse_json(line)
                    if frame is None:
                        continue
                    counted = frame.get("usage")
                    if isinstance(counted, dict):
                        used = raw_usage(
                            counted.get("prompt_tokens"), counted.get("completion_tokens")
                        )
                    choices = frame.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        piece = choices[0].get("text") or ""
                        if choices[0].get("finish_reason"):
                            ended = True
                            reason = raw_finish(choices[0]["finish_reason"])
                if piece:
                    parts.append(piece)
                    yield Chunk(text=piece)
    except httpx.ConnectTimeout as e:
        raise CliError(f"openai_compat_http could not connect: {e!r}") from e
    except httpx.TimeoutException as e:
        raise _timed_out(e, engine._timeout_seconds, "the completion") from e
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http completion stream failed: {e!r}") from e
    if not ended:
        raise CliError(
            f"openai_compat_http completion stream from {path} ended before it said it was "
            f"finished, after {sum(len(p) for p in parts)} characters: the backend stopped "
            "sending without a terminator"
        )
    yield Chunk(
        done=True,
        result=GenerateResponse(
            content="".join(parts),
            finishReason=reason,
            usage=used,
            backend=engine.backend_kind,
            modelId=target.id,
            latencyMs=int((time.perf_counter() - started) * 1000),
        ),
    )
