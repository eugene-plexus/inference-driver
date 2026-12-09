"""Row 67a-3: stable-diffusion.cpp's settings, LoRAs, progress and edits.

Internal module composed by `engines/_compat_media.py`, for a companion
whose backend is `sd-server` (`imageModel`). Read off sd-server at
`master-1206-baf0da0` (`examples/server/api.md`, `routes_sdcpp.cpp`,
`routes_openai.cpp`, `runtime.cpp`):

* **Two routes.** The native `/sdcpp/v1/img_gen` queues a job and answers
  202; `GET /sdcpp/v1/jobs/{id}` reports its stage, its step and, when
  asked, a preview, and `POST .../cancel` stops it. Every setting is a
  field there. The OpenAI-shaped `/v1/images/generations` (and `/edits`)
  answers when the image is made, with nothing in between, and reads the
  same fields from a `<sd_cpp_extra_args>{json}</sd_cpp_extra_args>` tag
  at the end of the prompt.
* **A LoRA is opened by its path only on the OpenAI-shaped route.** The
  native route looks a LoRA up by name in what it scanned of `loras`
  folders in its model roots, not by path. So a request with a LoRA stack
  goes to the OpenAI-shaped route, with no progress or previews, and every
  other request to the native route.
* **sd-server reads a file only inside its model roots** (row 67a-4): the
  agent gives it each Library folder this node knew at the start, the
  same folders as `imageLibraryFolders`. A LoRA in a folder learnt later is
  refused ("file model read denied") until the model starts again.
* **The tag is parsed with `std::regex("<sd_cpp_extra_args>(.*?)</...>")`**,
  so the JSON must be one line, must not contain the closing tag, and is
  kept short: a recursive regex over a long match can overflow the stack.
  `<` and `>` are escaped in it, and images never ride in it.
* **Capabilities per model.** `GET /sdcpp/v1/capabilities` gives the loaded
  model's recipe defaults, the engine's sampler and scheduler names, and
  whether the model starts from an image (`init_image`), takes reference
  images (`ref_images`) and honours a mask.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import math
import os
import time
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any

import httpx

from .._generated.models import (
    ImageCapabilities,
    ImagePartial,
    ImageProgress,
    ImageRequest,
    ImageResponse,
    LocalImageCapabilities,
    LocalImageDefaults,
    LoraStackMode,
)
from ..failures import retry_after
from ..images_out import ImageRefusal, _image
from ..images_out import response_from as images_response_from
from ._compat_payload import _redact
from ._subprocess import BackendTimeout, CliError

if TYPE_CHECKING:
    from ._compat_payload import _Target
    from .openai_compat_http import OpenAiCompatibleHttpEngine

log = logging.getLogger(__name__)

#: Between two polls of a native job (monkeypatched in tests).
POLL_SECONDS = 0.5
#: How long a capabilities answer is kept; a failed read is asked again sooner.
CAPS_SECONDS = 30.0
CAPS_RETRY_SECONDS = 5.0
_CAPS_TIMEOUT = httpx.Timeout(3.0, connect=2.0)
_CANCEL_TIMEOUT = httpx.Timeout(3.0, connect=2.0)
#: A LoRA file sd.cpp loads that cannot run code when read (no pickle).
LORA_SUFFIXES = (".safetensors", ".sft", ".gguf")
#: The longest settings tag sent: see the module note on `std::regex`.
MAX_TAG_CHARS = 4096
#: The prompt tag `sd-server` reads settings and file paths from. Only this
#: driver writes it.
EXTRA_ARGS_TAG = "sd_cpp_extra_args"
_TERMINAL = frozenset({"completed", "failed", "cancelled"})

#: When the engine cannot be asked (still loading): what 67a-1 measured.
FALLBACK_CAPABILITIES = ImageCapabilities(
    streaming=False,
    minReferences=0,
    maxReferences=0,
    mask=False,
    qualities=[],
    backgrounds=[],
    outputFormats=["png", "jpeg", "webp"],
    sizeMultiple=8,
)


@dataclass(frozen=True)
class SdCaps:
    """What the loaded model takes, as the engine said."""

    image: ImageCapabilities
    init_image: bool = False
    ref_images: bool = False
    mask: bool = False


# --------------------------------------------------------------------------- #
# The node's Library folders, and a request's LoRA paths
# --------------------------------------------------------------------------- #


def parse_folders(value: object) -> list[tuple[str, str]]:
    """`imageLibraryFolders` as `(library, local)` pairs: each entry is the
    folder as the Library spells it, a tab, and how this node opens it. An
    entry that does not parse is left out and logged, never guessed at."""
    out: list[tuple[str, str]] = []
    if not isinstance(value, list):
        return out
    for entry in value:
        library, sep, local = str(entry).partition("\t")
        if not sep or not library.strip() or not local.strip():
            log.warning("imageLibraryFolders entry %r is not library, tab, local; left out", entry)
            continue
        out.append((library.strip(), local.strip()))
    return out


def _windows_shaped(path: str) -> bool:
    return (len(path) >= 2 and path[1] == ":" and path[0].isalpha()) or path.startswith(
        ("\\\\", "//")
    )


def _parts(path: str, *, windows: bool) -> tuple[tuple[str, ...], tuple[str, ...]]:
    raw = PureWindowsPath(path).parts if windows else PurePosixPath(path).parts
    return (tuple(p.casefold() for p in raw) if windows else raw), raw


def library_to_local(path: str, folders: Sequence[tuple[str, str]]) -> str | None:
    """`path`, as the Library spells it, as this node opens it: through the
    longest Library folder it lies under, component by component, in the
    folder's own convention (a drive or UNC prefix folds case and reads
    either separator). None when it lies under none, or climbs out (`..`).
    The agent's path mapping, kept to what a LoRA needs (duplicated: the
    components share schemas, not code)."""
    best: tuple[int, str, tuple[str, ...]] | None = None
    for library, local in folders:
        windows = _windows_shaped(library)
        root, _ = _parts(library, windows=windows)
        folded, raw = _parts(path, windows=windows)
        if not root or len(folded) <= len(root) or folded[: len(root)] != root:
            continue
        remainder = raw[len(root) :]
        if any(part in ("..", ".") for part in remainder):
            return None
        if best is None or len(root) > best[0]:
            best = (len(root), local, remainder)
    if best is None:
        return None
    _, local, remainder = best
    sep = "\\" if _windows_shaped(local) else "/"
    return local.rstrip("\\/") + sep + sep.join(remainder)


def _inside(child: str, root: str) -> bool:
    try:
        return os.path.commonpath([os.path.normcase(child), os.path.normcase(root)]) == (
            os.path.normcase(root)
        )
    except ValueError:  # different drives
        return False


def open_lora(path: str, folders: Sequence[tuple[str, str]], field: str) -> str:
    """The file this node opens for a request's LoRA `path`, or a refusal
    that names `field` and why. It must lie in a Library folder after every
    link is followed, exist, and be a `.safetensors`, `.sft` or `.gguf`."""
    if not folders:
        raise ImageRefusal(
            f"{field}: this machine does not know the Library folders yet, so the LoRA "
            "cannot be opened. Start the model again from the console; it then learns them."
        )
    local = library_to_local(path, folders)
    if local is None:
        raise ImageRefusal(f"{field}: {path!r} is not in a Library folder")
    roots = [os.path.realpath(here) for library, here in folders]
    real = os.path.realpath(local)
    if not any(_inside(real, root) for root in roots):
        raise ImageRefusal(f"{field}: {path!r} is not in a Library folder once its links are read")
    if not real.lower().endswith(LORA_SUFFIXES):
        raise ImageRefusal(
            f"{field}: {path!r} is not a .safetensors, .sft or .gguf file; a LoRA in another "
            "format can run code when it is read"
        )
    if not os.path.isfile(real):
        raise ImageRefusal(f"{field}: no such file on this machine ({local})")
    return real


def lora_stack(engine: OpenAiCompatibleHttpEngine, request: ImageRequest) -> list[dict[str, Any]]:
    """The LoRAs for this request, in order: the runtime's stack, then the
    request's (or the request's alone, for `replace`), as sd.cpp takes them."""
    local = request.local
    asked = list(local.loras or []) if local is not None else []
    replace = local is not None and local.loraMode is LoraStackMode.replace
    stack = [] if replace else [(w, p) for w, p in engine.image_loras]
    folders = engine.image_library_folders
    for index, entry in enumerate(asked):
        weight = 1.0 if entry.weight is None else float(entry.weight)
        if not math.isfinite(weight):
            raise ImageRefusal(f"local.loras[{index}].weight: must be a finite number")
        stack.append((weight, open_lora(entry.path, folders, f"local.loras[{index}]")))
    return [{"path": path, "multiplier": weight} for weight, path in stack]


# --------------------------------------------------------------------------- #
# What the loaded model takes
# --------------------------------------------------------------------------- #


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _obj(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def caps_from(body: Any, *, loras: bool, streaming: bool) -> SdCaps:
    """`GET /sdcpp/v1/capabilities` as this driver's listing."""
    if not isinstance(body, dict):
        raise ValueError("capabilities is not a JSON object")
    mode = "img_gen"

    defaults = _obj(_obj(body.get("defaults_by_mode")).get(mode))
    features = _obj(_obj(body.get("features_by_mode")).get(mode))
    sample = _obj(defaults.get("sample_params"))
    guidance = _obj(sample.get("guidance"))
    limits = _obj(body.get("limits"))
    formats = _obj(body.get("output_formats_by_mode")).get(mode)
    init_image = features.get("init_image") is True
    ref_images = features.get("ref_images") is True
    mask = features.get("mask_image") is True and (init_image or ref_images)
    if ref_images:
        most: int | None = None  # the engine checks the count
    elif init_image:
        most = 1
    else:
        most = 0
    names = [str(s) for s in body.get("samplers") or [] if isinstance(s, str)]
    schedules = [str(s) for s in body.get("schedulers") or [] if isinstance(s, str)]
    image = ImageCapabilities(
        streaming=streaming,
        maxImages=_int(limits.get("max_batch_count")),
        minReferences=0,
        maxReferences=most,
        mask=mask,
        qualities=[],
        backgrounds=[],
        outputFormats=[str(f) for f in formats if isinstance(f, str)]
        if isinstance(formats, list)
        else ["png", "jpeg", "webp"],
        sizeMultiple=8,
        local=LocalImageCapabilities(
            defaults=LocalImageDefaults(
                negativePrompt=_text(defaults.get("negative_prompt")),
                steps=_int(sample.get("sample_steps")),
                cfg=_num(guidance.get("txt_cfg")),
                sampler=_text(sample.get("sample_method")),
                scheduler=_text(sample.get("scheduler")),
                strength=_num(defaults.get("strength")),
                width=_int(defaults.get("width")),
                height=_int(defaults.get("height")),
            ),
            samplers=names,
            schedulers=schedules,
            loras=loras,
            progress=streaming,
            maxWidth=_int(limits.get("max_width")),
            maxHeight=_int(limits.get("max_height")),
        ),
    )
    return SdCaps(image=image, init_image=init_image, ref_images=ref_images, mask=mask)


def _fallback(engine: OpenAiCompatibleHttpEngine) -> SdCaps:
    return SdCaps(
        image=FALLBACK_CAPABILITIES.model_copy(
            update={
                "local": LocalImageCapabilities(
                    loras=bool(engine.image_library_folders), progress=False
                )
            }
        )
    )


async def capabilities(engine: OpenAiCompatibleHttpEngine) -> SdCaps:
    """The loaded model's capabilities, kept `CAPS_SECONDS`. When sd-server
    cannot be asked (it opens its port only once the model is loaded), what
    67a-1 measured: prompt only, no edits, no previews."""
    now = time.perf_counter()
    held: tuple[float, SdCaps] | None = getattr(engine, "_sd_caps", None)
    if held is not None and now < held[0]:
        return held[1]
    # A runtime with its own LoRA stack always takes the OpenAI-shaped route,
    # which gives no partial images and no progress.
    streaming = not engine.image_loras
    loras = bool(engine.image_library_folders)
    try:
        response = await engine._client().get(
            "/sdcpp/v1/capabilities", headers=engine._headers(), timeout=_CAPS_TIMEOUT
        )
        response.raise_for_status()
        caps = caps_from(response.json(), loras=loras, streaming=streaming)
        engine._sd_caps = (now + CAPS_SECONDS, caps)
    except (httpx.HTTPError, ValueError) as exc:
        log.info("stable-diffusion.cpp capabilities not read (%s); using what 67a-1 measured", exc)
        caps = _fallback(engine)
        engine._sd_caps = (now + CAPS_RETRY_SECONDS, caps)
    return caps


# --------------------------------------------------------------------------- #
# A request
# --------------------------------------------------------------------------- #


def check(target: _Target, request: ImageRequest, mask: bytes | None, caps: SdCaps) -> None:
    """Everything refused before anything is sent: a prompt or negative
    prompt that carries the settings tag, an edit or a mask the loaded model
    does not take."""
    if f"<{EXTRA_ARGS_TAG}>" in request.prompt.lower():
        raise ImageRefusal(
            "prompt: it carries <sd_cpp_extra_args>, which hands stable-diffusion.cpp "
            "settings and file paths directly. Remove it; send settings in "
            "x_eugene_plexus.image, and LoRAs come from the Library."
        )
    local = request.local
    if (
        local is not None
        and local.negativePrompt
        and EXTRA_ARGS_TAG in local.negativePrompt.lower()
    ):
        raise ImageRefusal("local.negativePrompt: it carries sd_cpp_extra_args; remove it")
    refs = len(request.references or [])
    most = caps.image.maxReferences
    if refs and most == 0:
        raise ImageRefusal(
            f"image: {target.id!r} makes images from a prompt and does not edit them. Send the "
            "prompt alone to /v1/images/generations."
        )
    if most is not None and refs > most:
        raise ImageRefusal(f"image: {target.id!r} starts from one image; it takes at most {most}")
    if mask is not None and not caps.mask:
        raise ImageRefusal(
            f"mask: {target.id!r} does not honour a mask, so the edit would change the whole "
            "image. Send it without mask."
        )


def _size(value: str | None) -> tuple[int, int] | None:
    if not value or "x" not in value:
        return None
    width, _, height = value.lower().partition("x")
    try:
        return int(width), int(height)
    except ValueError:
        return None


def settings(request: ImageRequest, *, partials: int) -> dict[str, Any]:
    """The native fields for everything but the images: what the request
    set, and nothing else, so the engine's recipe defaults hold."""
    body: dict[str, Any] = {}
    size = _size(request.size)
    if size is not None:
        body["width"], body["height"] = size
    if request.n is not None:
        body["batch_count"] = request.n
    if request.outputFormat is not None:
        body["output_format"] = request.outputFormat
    if request.outputCompression is not None:
        body["output_compression"] = request.outputCompression
    local = request.local
    sample: dict[str, Any] = {}
    if local is not None:
        if local.negativePrompt is not None:
            body["negative_prompt"] = local.negativePrompt
        if local.seed is not None:
            body["seed"] = local.seed
        if local.strength is not None:
            body["strength"] = local.strength
        if local.steps is not None:
            sample["sample_steps"] = local.steps
        if local.sampler is not None:
            sample["sample_method"] = local.sampler
        if local.scheduler is not None:
            sample["scheduler"] = local.scheduler
        if local.cfg is not None:
            sample["guidance"] = {"txt_cfg": local.cfg}
    if sample:
        body["sample_params"] = sample
    if partials > 0:
        steps = (local.steps if local is not None else None) or 0
        body["preview"] = "proj"
        body["preview_interval"] = max(1, math.ceil(steps / (partials + 1))) if steps else 1
    else:
        body["preview"] = "none"
    return body


def _tag(fields: dict[str, Any]) -> str:
    raw = json.dumps(fields, separators=(",", ":"), ensure_ascii=True)
    raw = raw.replace("<", "\\u003c").replace(">", "\\u003e")
    if len(raw) > MAX_TAG_CHARS:
        raise ImageRefusal(
            f"local: the settings sent with LoRAs come to {len(raw)} characters; "
            f"stable-diffusion.cpp reads at most {MAX_TAG_CHARS} safely there. Shorten the "
            "negative prompt, or use fewer LoRAs."
        )
    return f"<{EXTRA_ARGS_TAG}>{raw}</{EXTRA_ARGS_TAG}>"


def _failed(response: httpx.Response, what: str) -> CliError:
    return CliError(
        f"stable-diffusion.cpp returned {response.status_code} for {what}: "
        f"{_redact(response.text[:500])}",
        upstream_status=response.status_code,
        retry_after_seconds=retry_after(response.headers.get("Retry-After")),
    )


async def _tagged(
    engine: OpenAiCompatibleHttpEngine,
    target: _Target,
    request: ImageRequest,
    uploads: list[bytes],
    mask: bytes | None,
    caps: SdCaps,
    loras: list[dict[str, Any]],
) -> ImageResponse:
    """A request with a LoRA stack: the OpenAI-shaped route, settings and
    LoRAs in the driver's own tag. Images ride as files, never in the tag."""
    started = time.perf_counter()
    fields = settings(request, partials=0)
    fields.pop("preview", None)
    form: dict[str, Any] = {}
    for key in ("width", "height", "batch_count", "output_format", "output_compression"):
        if key in fields:
            form[key] = fields.pop(key)
    prompt = request.prompt + _tag({**fields, "lora": loras})
    out: dict[str, Any] = {"prompt": prompt, "model": target.upstream}
    if "width" in form:
        out["size"] = f"{form['width']}x{form['height']}"
    if "batch_count" in form:
        out["n"] = form["batch_count"]
    for key in ("output_format", "output_compression"):
        if key in form:
            out[key] = form[key]
    client = engine._client()
    try:
        if uploads:
            if not caps.ref_images:
                raise ImageRefusal(
                    f"local.loras: {target.id!r} edits by starting from the image, which "
                    "stable-diffusion.cpp does not do together with LoRAs read by path. Send "
                    "the edit without LoRAs, or use a model that takes reference images."
                )
            files: list[tuple[str, tuple[str, bytes, str]]] = [
                ("image[]", (f"image{i}.png", raw, "application/octet-stream"))
                for i, raw in enumerate(uploads)
            ]
            if mask is not None:
                files.append(("mask", ("mask.png", mask, "application/octet-stream")))
            data = {k: str(v) for k, v in out.items()}
            response = await client.post(
                "/v1/images/edits", headers=engine._headers(), data=data, files=files
            )
        else:
            response = await client.post(
                "/v1/images/generations", headers=engine._headers(), json=out
            )
    except httpx.TimeoutException as e:
        raise BackendTimeout(
            f"stable-diffusion.cpp did not make the image within {engine._timeout_seconds:g}s "
            f"({type(e).__name__}). Raise requestTimeoutSeconds on this driver.",
            limit_seconds=engine._timeout_seconds,
        ) from e
    except httpx.HTTPError as e:
        raise CliError(f"stable-diffusion.cpp image request failed: {e!r}") from e
    if response.status_code >= 400:
        if "read denied" in response.text:
            raise CliError(
                f"stable-diffusion.cpp may not read a LoRA of this request "
                f"({_redact(response.text[:300])}): it reads only the Library folders this "
                "machine knew when the model started. Start the model again.",
                upstream_status=response.status_code,
            )
        raise _failed(response, "an image request")
    try:
        return images_response_from(
            response.json(),
            model_id=target.id,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
    except (ValueError, AttributeError) as e:
        raise CliError(f"stable-diffusion.cpp image answer was not usable: {e}") from e


def _progress(job: dict[str, Any]) -> ImageProgress | None:
    raw = job.get("progress")
    if not isinstance(raw, dict) or not isinstance(raw.get("stage"), str):
        return None
    return ImageProgress(
        stage=raw["stage"][:64],
        step=_int(raw.get("completed")),
        steps=_int(raw.get("total")),
        unit=_text(raw.get("unit")),
        samplingPass=max(0, _int(raw.get("pass")) or 0),
        elapsedMs=max(0, _int(raw.get("elapsed_ms")) or 0),
        queuePosition=max(0, _int(job.get("queue_position")) or 0),
    )


async def _native(
    engine: OpenAiCompatibleHttpEngine,
    target: _Target,
    request: ImageRequest,
    uploads: list[bytes],
    mask: bytes | None,
    caps: SdCaps,
    *,
    stream: bool,
) -> AsyncGenerator[ImageProgress | ImagePartial | ImageResponse, None]:
    """A request with no LoRA stack: a native job, polled until it ends.
    Its progress and previews are yielded when the stream asked for them;
    a job left behind (the client went away) is cancelled."""
    started = time.perf_counter()
    partials = (request.partialImages or 0) if stream else 0
    want_progress = stream and request.local is not None and request.local.progress is True
    body: dict[str, Any] = {"prompt": request.prompt, **settings(request, partials=partials)}
    if uploads:
        encoded = [base64.b64encode(raw).decode("ascii") for raw in uploads]
        if caps.ref_images:
            body["ref_images"] = encoded
        else:
            body["init_image"] = encoded[0]
    if mask is not None:
        body["mask_image"] = base64.b64encode(mask).decode("ascii")
    client = engine._client()
    try:
        response = await client.post("/sdcpp/v1/img_gen", headers=engine._headers(), json=body)
    except httpx.HTTPError as e:
        raise CliError(f"stable-diffusion.cpp did not take the image job: {e!r}") from e
    if response.status_code >= 400:
        raise _failed(response, "an image job")
    try:
        job_id = str(response.json()["id"])
    except (ValueError, KeyError, TypeError) as e:
        raise CliError(f"stable-diffusion.cpp answered the job without an id: {e}") from e
    ended = False
    shown: tuple[Any, ...] | None = None
    previews: set[tuple[int, int]] = set()
    try:
        while True:
            await asyncio.sleep(POLL_SECONDS)
            if time.perf_counter() - started > engine._timeout_seconds:
                raise BackendTimeout(
                    f"stable-diffusion.cpp did not make the image within "
                    f"{engine._timeout_seconds:g}s; the job was cancelled. A large image on "
                    "the processor can take minutes: raise requestTimeoutSeconds on this "
                    "driver (and on the gateway).",
                    limit_seconds=engine._timeout_seconds,
                )
            try:
                polled = await client.get(f"/sdcpp/v1/jobs/{job_id}", headers=engine._headers())
            except httpx.HTTPError as e:
                raise CliError(f"stable-diffusion.cpp image job could not be read: {e!r}") from e
            if polled.status_code >= 400:
                ended = polled.status_code in (404, 410)
                raise _failed(polled, "the image job")
            job = polled.json()
            status = job.get("status")
            if status in _TERMINAL:
                ended = True
            if status == "completed":
                result = _obj(job.get("result"))
                images = [
                    {"b64_json": item.get("b64_json")}
                    for item in result.get("images") or []
                    if isinstance(item, dict)
                ]
                done = job.get("completed")
                answer = images_response_from(
                    {
                        "data": images,
                        "created": int(done) // 1000 if isinstance(done, int) else None,
                    },
                    model_id=target.id,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )
                yield answer
                return
            if status in ("failed", "cancelled"):
                error = _obj(job.get("error"))
                words = error.get("message") or error.get("code") or status
                raise CliError(f"stable-diffusion.cpp {status} the image: {_redact(str(words))}")
            if want_progress:
                progress = _progress(job)
                key = (
                    (progress.stage, progress.step, progress.samplingPass, progress.queuePosition)
                    if progress
                    else None
                )
                if progress is not None and key != shown:
                    shown = key
                    yield progress
            preview = job.get("preview")
            if partials and isinstance(preview, dict) and len(previews) < partials:
                where = (_int(preview.get("pass")) or 0, _int(preview.get("step")) or 0)
                raw = preview.get("b64_json")
                if where not in previews and isinstance(raw, str) and raw:
                    previews.add(where)
                    yield ImagePartial(image=_image(raw), index=len(previews) - 1)
    finally:
        if not ended:
            with contextlib.suppress(Exception):
                await asyncio.shield(
                    client.post(
                        f"/sdcpp/v1/jobs/{job_id}/cancel",
                        headers=engine._headers(),
                        timeout=_CANCEL_TIMEOUT,
                    )
                )


async def run(
    engine: OpenAiCompatibleHttpEngine,
    target: _Target,
    request: ImageRequest,
    uploads: list[bytes],
    mask: bytes | None,
    *,
    stream: bool,
) -> AsyncGenerator[ImageProgress | ImagePartial | ImageResponse, None]:
    """One image request on sd-server, by whichever route can carry it."""
    caps = await capabilities(engine)
    check(target, request, mask, caps)
    loras = lora_stack(engine, request)
    if loras:
        yield await _tagged(engine, target, request, uploads, mask, caps, loras)
        return
    async with contextlib.aclosing(
        _native(engine, target, request, uploads, mask, caps, stream=stream)
    ) as items:
        async for item in items:
            yield item
