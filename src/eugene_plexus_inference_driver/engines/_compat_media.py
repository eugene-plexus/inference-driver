"""Audio (speech & transcription), image, and video endpoints for
`OpenAiCompatibleHttpEngine`.

Internal module composed by `engines/openai_compat_http.py`.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import httpx

from .._generated.models import (
    ImageCapabilities,
    ImagePartial,
    ImageRequest,
    ImageResponse,
    SpeakRequest,
    SpeechFormat,
    TranscribeRequest,
    TranscribeResponse,
    VideoJob,
    VideoRequest,
)
from ..failures import retry_after
from ..images_out import ImageRefusal as ImageOutRefusal
from ..images_out import completed_from, event_kind, format_name, partial_from
from ..images_out import response_from as images_response_from
from ..speech import (
    ALL_FORMATS,
    OPENROUTER_FORMATS,
    SpeechRefusal,
    refuse_format,
    streaming_wav_header,
)
from ..transcription import TranscriptionRefusal, response_from
from ..videos_out import VideoRefusal
from ..videos_out import job_from as video_job_from
from ._catalogue import _LIST_TIMEOUT
from ._compat_payload import _redact, _Target, _timed_out
from ._subprocess import CliError

if TYPE_CHECKING:
    from .openai_compat_http import OpenAiCompatibleHttpEngine


# --------------------------------------------------------------------------- #
# Audio: speech & transcription / translation (P3)
# --------------------------------------------------------------------------- #


def speech_formats(engine: OpenAiCompatibleHttpEngine, target: _Target) -> tuple[SpeechFormat, ...]:
    """The formats this model can be given in (P3a)."""
    caps = target.entry.capabilities if target.entry is not None else None
    if caps is not None and caps.speechFormats:
        return tuple(caps.speechFormats)
    if engine._dialect.catalogue == "openrouter":
        return OPENROUTER_FORMATS
    return ALL_FORMATS


async def speak(
    engine: OpenAiCompatibleHttpEngine, request: SpeakRequest
) -> AsyncGenerator[bytes, None]:
    """`POST /v1/audio/speech` upstream, streamed back as it arrives (P3a)."""
    target = engine.resolve_model(request.model)
    if target.entry is not None and "speech" not in (target.entry.surfaces or []):
        raise SpeechRefusal(f"{target.id!r} does not speak; choose a model with the speech surface")
    formats = engine.speech_formats(target)
    asked = request.format or SpeechFormat.mp3
    refuse_format(asked, formats)
    if request.instructions and engine._dialect.catalogue == "openrouter":
        raise SpeechRefusal(
            "instructions: OpenRouter's speech API takes no speaking instructions, so "
            "they would be dropped; remove them, or choose a model that takes them"
        )
    made_here = asked is SpeechFormat.wav and engine._dialect.catalogue == "openrouter"
    payload: dict[str, Any] = {
        "model": target.upstream,
        "input": request.input,
        "voice": request.voice,
        "response_format": (SpeechFormat.pcm if made_here else asked).value,
    }
    if request.speed is not None:
        payload["speed"] = request.speed
    if request.instructions:
        payload["instructions"] = request.instructions
    client = engine._client()
    try:
        async with client.stream(
            "POST",
            "/v1/audio/speech",
            headers={
                **engine._headers(),
                "Accept": "application/octet-stream",
                **({"X-Request-ID": str(request.requestId)} if request.requestId else {}),
            },
            json=payload,
        ) as response:
            if response.status_code >= 400:
                body = await response.aread()
                raise CliError(
                    f"openai_compat_http returned {response.status_code} for speech: "
                    f"{_redact(body.decode('utf-8', 'replace')[:500])}",
                    upstream_status=response.status_code,
                    retry_after_seconds=retry_after(response.headers.get("Retry-After")),
                )
            header_sent = not made_here
            async for chunk in response.aiter_raw():
                if not chunk:
                    continue
                if not header_sent:
                    header_sent = True
                    yield streaming_wav_header()
                yield chunk
    except httpx.ConnectTimeout as e:
        raise CliError(f"openai_compat_http could not connect: {e!r}") from e
    except httpx.TimeoutException as e:
        raise _timed_out(e, engine._timeout_seconds, "the speech request") from e
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http speech failed: {e!r}") from e


async def transcribe(
    engine: OpenAiCompatibleHttpEngine, request: TranscribeRequest, audio: bytes
) -> TranscribeResponse:
    """`POST /v1/audio/transcriptions` (or `/translations`) upstream."""
    started = time.perf_counter()
    target = engine.resolve_model(request.model)
    if request.prompt and engine._dialect.catalogue == "openrouter":
        raise TranscriptionRefusal(
            "prompt: OpenRouter's transcription API takes no prompt and would ignore "
            "one; remove it, or choose a model that takes one"
        )
    fields: dict[str, Any] = {"model": target.upstream}
    if request.verbose:
        fields["response_format"] = "verbose_json"
    if request.language:
        fields["language"] = request.language
    if request.prompt:
        fields["prompt"] = request.prompt
    if request.temperature is not None:
        fields["temperature"] = str(request.temperature)
    if request.timestampGranularities:
        fields["timestamp_granularities[]"] = [g.value for g in request.timestampGranularities]
    what = "translation" if request.translate else "transcription"
    upload = (
        request.audio.filename,
        audio,
        request.audio.mediaType or "application/octet-stream",
    )
    client = engine._client()
    try:
        response = await client.post(
            f"/v1/audio/{what}s",
            headers={
                **engine._headers(),
                **({"X-Request-ID": str(request.requestId)} if request.requestId else {}),
            },
            data=fields,
            files={"file": upload},
        )
    except httpx.ConnectTimeout as e:
        raise CliError(f"openai_compat_http could not connect: {e!r}") from e
    except httpx.TimeoutException as e:
        raise _timed_out(e, engine._timeout_seconds, f"the {what}") from e
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http {what} failed: {e!r}") from e
    if response.status_code >= 400:
        raise CliError(
            f"openai_compat_http returned {response.status_code} for a {what}: "
            f"{_redact(response.text[:500])}",
            upstream_status=response.status_code,
            retry_after_seconds=retry_after(response.headers.get("Retry-After")),
        )
    try:
        body = response.json()
        return response_from(
            body,
            model_id=body.get("model") if isinstance(body.get("model"), str) else target.id,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
    except (ValueError, AttributeError) as e:
        raise CliError(f"openai_compat_http {what} answer was not usable: {e}") from e


# --------------------------------------------------------------------------- #
# Images: generation, edits & streaming partials (P4)
# --------------------------------------------------------------------------- #


#: Row 67a: what stable-diffusion.cpp's `sd-server` takes on its OpenAI-shaped
#: route (`routes_openai.cpp`, master-1206-baf0da0): a prompt, `n`, `size` as
#: `WxH`, `output_format` and `output_compression`. One image job at a time,
#: no partial renders, no mask; edits wait for the model's recipe (67a-3).
SD_CPP_IMAGE_CAPABILITIES = ImageCapabilities(
    streaming=False,
    minReferences=0,
    maxReferences=0,
    mask=False,
    qualities=[],
    backgrounds=[],
    outputFormats=["png", "jpeg", "webp"],
    sizeMultiple=8,
)
_SD_CPP_FIELDS = frozenset({"n", "size", "output_format", "output_compression"})
#: The prompt tag `sd-server` reads settings from, file paths included, with
#: no resolver (`<sd_cpp_extra_args>{json}</sd_cpp_extra_args>`). Only the
#: driver writes it, for the runtime's own LoRA stack.
EXTRA_ARGS_TAG = "<sd_cpp_extra_args>"


def with_loras(prompt: str, loras: list[tuple[float, str]]) -> str:
    """`prompt` with the runtime's LoRA stack for stable-diffusion.cpp, in
    order, each with its weight; the prompt alone when there is none."""
    if not loras:
        return prompt
    stack = [{"path": path, "multiplier": weight} for weight, path in loras]
    return f"{prompt}<sd_cpp_extra_args>{json.dumps({'lora': stack})}</sd_cpp_extra_args>"


def image_target(
    engine: OpenAiCompatibleHttpEngine, request: ImageRequest, mask: bytes | None
) -> _Target:
    """The model an image request is for, refused before any upload leaves."""
    target = engine.resolve_model(request.model)
    if target.entry is not None and "image" not in (target.entry.surfaces or []):
        raise ImageOutRefusal(
            f"{target.id!r} does not make images; choose a model with the image surface"
        )
    caps = target.entry.capabilities.image if target.entry and target.entry.capabilities else None
    if caps is None and engine.image_model:
        caps = SD_CPP_IMAGE_CAPABILITIES
    if mask is not None and caps is not None and not caps.mask:
        raise ImageOutRefusal(
            f"mask: {target.id!r} does not honour a mask (only OpenAI's own API does), so "
            "the edit would change the whole image. Send it without mask, or to an OpenAI "
            "account's image model."
        )
    if engine.image_model:
        if request.references:
            raise ImageOutRefusal(
                f"image: {target.id!r} makes images from a prompt here and does not edit them "
                "yet. Send the prompt alone to /v1/images/generations."
            )
        if EXTRA_ARGS_TAG in request.prompt.lower():
            raise ImageOutRefusal(
                "prompt: it carries <sd_cpp_extra_args>, which hands stable-diffusion.cpp "
                "settings and file paths directly. Remove it; LoRAs come from the model's "
                "settings profile."
            )
    return target


def image_request(
    engine: OpenAiCompatibleHttpEngine,
    target: _Target,
    request: ImageRequest,
    uploads: list[bytes],
    mask: bytes | None,
    *,
    stream: bool,
) -> tuple[str, dict[str, Any]]:
    """The upstream path and `httpx` arguments for one image request."""
    settings: list[tuple[str, Any]] = [
        ("n", request.n),
        ("size", request.size),
        ("quality", request.quality),
        ("background", request.background),
        ("output_format", request.outputFormat),
        ("output_compression", request.outputCompression),
        ("moderation", request.moderation),
        ("style", request.style),
        ("user", request.user),
        ("input_fidelity", request.inputFidelity),
    ]
    if stream:
        settings.append(("stream", True))
        settings.append(("partial_images", request.partialImages))
    chosen = {key: value for key, value in settings if value is not None}
    if engine.image_model:
        # Row 67a: stable-diffusion.cpp reads only these; the rest would be
        # dropped without a word, and the listing says it takes none of them.
        chosen = {k: v for k, v in chosen.items() if k in _SD_CPP_FIELDS}
        prompt = with_loras(request.prompt, engine.image_loras)
        body: dict[str, Any] = {"model": target.upstream, "prompt": prompt, **chosen}
        return "/v1/images/generations", {"json": body}
    dall_e = target.upstream.lower().startswith("dall-e-")
    if engine._dialect.catalogue == "openrouter" or not request.references:
        payload: dict[str, Any] = {"model": target.upstream, "prompt": request.prompt, **chosen}
        if request.references:
            payload["input_references"] = [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{ref.mediaType};base64,{ref.data}"},
                }
                for ref in request.references
            ]
        if dall_e:
            payload["response_format"] = "b64_json"
        if engine._dialect.catalogue == "openrouter":
            return "/v1/images", {"json": payload}
        return "/v1/images/generations", {"json": payload}
    fields: dict[str, Any] = {"model": target.upstream, "prompt": request.prompt}
    for key, value in chosen.items():
        fields[key] = "true" if value is True else str(value)
    if dall_e:
        fields["response_format"] = "b64_json"
    name = "image" if len(uploads) == 1 else "image[]"
    files: list[tuple[str, tuple[str, bytes, str]]] = []
    for index, (ref, raw) in enumerate(zip(request.references, uploads, strict=True)):
        ext = format_name(ref.mediaType)
        files.append((name, (f"image{index}.{ext}", raw, ref.mediaType)))
    if mask is not None and request.mask is not None:
        files.append(
            (
                "mask",
                (f"mask.{format_name(request.mask.mediaType)}", mask, request.mask.mediaType),
            )
        )
    return "/v1/images/edits", {"data": fields, "files": files}


async def image(
    engine: OpenAiCompatibleHttpEngine,
    request: ImageRequest,
    uploads: list[bytes],
    mask: bytes | None,
) -> ImageResponse:
    """Images made or edited, answered as base64 with the media type their bytes carry."""
    started = time.perf_counter()
    target = engine._image_target(request, mask)
    path, sending = engine._image_request(target, request, uploads, mask, stream=False)
    client = engine._client()
    try:
        response = await client.post(
            path,
            headers={
                **engine._headers(),
                **({"X-Request-ID": str(request.requestId)} if request.requestId else {}),
            },
            **sending,
        )
    except httpx.ConnectTimeout as e:
        raise CliError(f"openai_compat_http could not connect: {e!r}") from e
    except httpx.TimeoutException as e:
        raise _timed_out(e, engine._timeout_seconds, "the image request") from e
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http image request failed: {e!r}") from e
    if response.status_code >= 400:
        raise CliError(
            f"openai_compat_http returned {response.status_code} for an image request: "
            f"{_redact(response.text[:500])}",
            upstream_status=response.status_code,
            retry_after_seconds=retry_after(response.headers.get("Retry-After")),
        )
    try:
        return images_response_from(
            response.json(),
            model_id=target.id,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
    except (ValueError, AttributeError) as e:
        raise CliError(f"openai_compat_http image answer was not usable: {e}") from e


async def image_stream(
    engine: OpenAiCompatibleHttpEngine,
    request: ImageRequest,
    uploads: list[bytes],
    mask: bytes | None,
) -> AsyncGenerator[ImagePartial | ImageResponse, None]:
    """Partial renders as they arrive, then the final `ImageResponse`."""
    started = time.perf_counter()
    target = engine._image_target(request, mask)
    caps = target.entry.capabilities.image if target.entry and target.entry.capabilities else None
    if caps is None and engine.image_model:
        caps = SD_CPP_IMAGE_CAPABILITIES
    if caps is not None and not caps.streaming:
        raise ImageOutRefusal(f"stream: {target.id!r} does not stream partial images")
    path, sending = engine._image_request(target, request, uploads, mask, stream=True)
    client = engine._client()
    completed: list[dict[str, Any]] = []
    partials = 0
    try:
        async with client.stream(
            "POST",
            path,
            headers={
                **engine._headers(),
                "Accept": "text/event-stream",
                **({"X-Request-ID": str(request.requestId)} if request.requestId else {}),
            },
            **sending,
        ) as response:
            if response.status_code >= 400:
                body = await response.aread()
                raise CliError(
                    f"openai_compat_http returned {response.status_code} for an image "
                    f"stream: {_redact(body.decode('utf-8', 'replace')[:500])}",
                    upstream_status=response.status_code,
                    retry_after_seconds=retry_after(response.headers.get("Retry-After")),
                )
            if "text/event-stream" not in response.headers.get("content-type", ""):
                await response.aread()
                raise ImageOutRefusal(
                    f"stream: {target.id!r} answered one JSON document although asked to "
                    "stream, so it gives no partial images. Ask without stream."
                )
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except ValueError as e:
                    raise CliError(f"openai_compat_http image stream sent a bad frame: {e}") from e
                if isinstance(event, dict) and (event.get("type") == "error" or "error" in event):
                    raise CliError(
                        "openai_compat_http image stream failed: "
                        f"{_redact(json.dumps(event.get('error', event))[:500])}"
                    )
                kind = event_kind(event)
                try:
                    if kind == "partial":
                        yield partial_from(event, partials)
                        partials += 1
                    elif kind == "completed":
                        completed.append(event)
                except ValueError as e:
                    raise CliError(
                        f"openai_compat_http image stream frame was not usable: {e}"
                    ) from e
    except httpx.ConnectTimeout as e:
        raise CliError(f"openai_compat_http could not connect: {e!r}") from e
    except httpx.TimeoutException as e:
        raise _timed_out(e, engine._timeout_seconds, "the image stream") from e
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http image stream failed: {e!r}") from e
    try:
        yield completed_from(
            completed,
            model_id=target.id,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
    except ValueError as e:
        raise CliError(f"openai_compat_http image stream ended badly: {e}") from e


# --------------------------------------------------------------------------- #
# Video: submit, poll, and download (P5)
# --------------------------------------------------------------------------- #


def ensure_video_source(engine: OpenAiCompatibleHttpEngine) -> None:
    """Only OpenRouter makes videos here."""
    if engine._dialect.catalogue != "openrouter":
        raise VideoRefusal(
            "This backend makes no videos: only an OpenRouter account does (OpenAI's own "
            "video API shut down on 2026-09-24)."
        )


async def video(
    engine: OpenAiCompatibleHttpEngine, request: VideoRequest, first_frame: bytes | None
) -> VideoJob:
    """Submit one video job to OpenRouter, in its own shape (P5)."""
    engine._video_source()
    target = engine.resolve_model(request.model)
    if target.entry is not None and "video" not in (target.entry.surfaces or []):
        raise VideoRefusal(f"{target.id!r} makes no videos; choose a model with the video surface")
    caps = target.entry.capabilities.video if target.entry and target.entry.capabilities else None
    if (
        request.firstFrame is not None
        and first_frame is not None
        and (caps is None or not caps.firstFrame)
    ):
        raise VideoRefusal(
            f"input_reference: {target.id!r} takes no first frame, so the image would be ignored"
        )
    payload: dict[str, Any] = {"model": target.upstream, "prompt": request.prompt}
    if request.seconds is not None:
        payload["duration"] = request.seconds
    if request.size is not None:
        payload["size"] = request.size
    frame = request.firstFrame
    if frame is not None:
        payload["frame_images"] = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:{frame.mediaType};base64,{frame.data}"},
                "frame_type": "first_frame",
            }
        ]
    client = engine._client()
    try:
        response = await client.post(
            "/v1/videos",
            headers={
                **engine._headers(),
                **({"X-Request-ID": str(request.requestId)} if request.requestId else {}),
            },
            json=payload,
        )
    except httpx.ConnectTimeout as e:
        raise CliError(f"openai_compat_http could not connect: {e!r}") from e
    except httpx.TimeoutException as e:
        raise _timed_out(e, engine._timeout_seconds, "the video submit") from e
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http video submit failed: {e!r}") from e
    if response.status_code >= 400:
        raise CliError(
            f"openai_compat_http returned {response.status_code} for a video submit: "
            f"{_redact(response.text[:500])}",
            upstream_status=response.status_code,
            retry_after_seconds=retry_after(response.headers.get("Retry-After")),
        )
    try:
        return video_job_from(response.json(), model_id=target.id)
    except (ValueError, AttributeError) as e:
        raise CliError(f"openai_compat_http video submit answer was not usable: {e}") from e


async def video_job(engine: OpenAiCompatibleHttpEngine, job_id: str) -> VideoJob:
    """Poll one video job."""
    engine._video_source()
    client = engine._client()
    try:
        response = await client.get(
            f"/v1/videos/{quote(job_id, safe='')}",
            headers=engine._headers(),
            timeout=_LIST_TIMEOUT,
        )
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http video poll failed: {e!r}") from e
    if response.status_code >= 400:
        raise CliError(
            f"openai_compat_http returned {response.status_code} for a video poll: "
            f"{_redact(response.text[:500])}",
            upstream_status=response.status_code,
        )
    try:
        return video_job_from(response.json(), model_id=None)
    except (ValueError, AttributeError) as e:
        raise CliError(f"openai_compat_http video poll answer was not usable: {e}") from e


async def video_content(
    engine: OpenAiCompatibleHttpEngine, job_id: str
) -> AsyncGenerator[bytes, None]:
    """Stream a finished video job's MP4 content."""
    engine._video_source()
    client = engine._client()
    try:
        async with client.stream(
            "GET",
            f"/v1/videos/{quote(job_id, safe='')}/content",
            params={"index": 0},
            headers={**engine._headers(), "Accept": "video/mp4"},
        ) as response:
            if response.status_code >= 400:
                body = await response.aread()
                raise CliError(
                    f"openai_compat_http returned {response.status_code} for a video's "
                    "content: "
                    f"{_redact(body.decode('utf-8', 'replace')[:500])}",
                    upstream_status=response.status_code,
                )
            async for chunk in response.aiter_raw():
                if chunk:
                    yield chunk
    except httpx.ConnectTimeout as e:
        raise CliError(f"openai_compat_http could not connect: {e!r}") from e
    except httpx.TimeoutException as e:
        raise _timed_out(e, engine._timeout_seconds, "the video download") from e
    except httpx.HTTPError as e:
        raise CliError(f"openai_compat_http video download failed: {e!r}") from e
