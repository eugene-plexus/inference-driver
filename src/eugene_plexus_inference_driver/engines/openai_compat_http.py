"""Engine that speaks the OpenAI-compatible HTTP API shape.

Drives every provider that implements `POST /v1/chat/completions`
with `Authorization: Bearer <key>`:

  - OpenAI itself (`https://api.openai.com`)
  - xAI (`https://api.x.ai`)
  - OpenRouter, Together, Groq, Fireworks, DeepInfra, MiniMax, ...
  - Local OpenAI-compatible servers (Ollama, vLLM, LM Studio,
    llama.cpp's server)

This is a *transport* — the user-facing "provider" picker decides
which `Provider` from the registry is in play, and the registry
hands this engine a `default_base_url`, an optional
`fixed_temperature_pattern`, and the `backend_kind` to report. New providers
that share this protocol = a new entry in `providers.py`, not a
new engine file.

Auth: `Authorization: Bearer <api_key>` header. The API key is
read from config (`apiKey`, sensitive) with a fallback to the
`OPENAI_API_KEY` env var so existing setups still work.

Submodule layout:
  - `_compat_payload.py`    — wire formatting, message/tool translation, payload shaping
  - `_compat_stream.py`     — chat generation, SSE streaming, raw completions
  - `_compat_media.py`      — audio (speech/transcribe), image, and video endpoints
  - `_compat_embeddings.py` — embeddings, rerank, moderation, token count, capability probes
  - `_compat_discovery.py`  — catalogue fetch, context-window probes, modality checks, listing
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
import re
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import Any

import httpx

from .._generated.models import (
    BackendKind,
    ConfigField,
    ConfigFieldShowWhen,
    ConfigValueType,
    DriverModel,
    EmbedResponse,
    GenerateRequest,
    GenerateResponse,
    ImagePartial,
    ImageProgress,
    ImageRequest,
    ImageResponse,
    Message,
    ModerateRequest,
    ModerateResponse,
    NamedToolChoice,
    ReasoningEffort,
    RerankPassagesRequest,
    RerankPassagesResponse,
    RerankScale,
    SettingNotHonoured,
    SpeakRequest,
    SpeechFormat,
    Tool,
    ToolChoice,
    TranscribeRequest,
    TranscribeResponse,
    VideoJob,
    VideoRequest,
)
from .._http import client_for
from ..failures import every, tools_refusal
from ..slots import SlotPins
from . import (
    _compat_adapters,
    _compat_discovery,
    _compat_embeddings,
    _compat_media,
    _compat_payload,
    _compat_stream,
    _sd_cpp,
    dialects,
)
from ._catalogue import Catalogue, EngineDefaults
from ._compat_discovery import (
    _CONTEXT_MISS_TTL as _CONTEXT_MISS_TTL,
)
from ._compat_discovery import (
    _CONTEXT_PROBE_BUDGET_SECONDS as _CONTEXT_PROBE_BUDGET_SECONDS,
)
from ._compat_discovery import (
    _CONTEXT_PROBE_TIMEOUT as _CONTEXT_PROBE_TIMEOUT,
)
from ._compat_discovery import (
    _CONTEXT_TTL_SECONDS as _CONTEXT_TTL_SECONDS,
)
from ._compat_embeddings import (
    _COUNT_TIMEOUT_SECONDS as _COUNT_TIMEOUT_SECONDS,
)
from ._compat_embeddings import (
    _RERANK_PROBE_PASSAGES as _RERANK_PROBE_PASSAGES,
)
from ._compat_embeddings import (
    _RERANK_PROBE_QUERY as _RERANK_PROBE_QUERY,
)
from ._compat_embeddings import (
    _RERANK_PROBE_TIMEOUT as _RERANK_PROBE_TIMEOUT,
)
from ._compat_embeddings import (
    _count as _count,
)
from ._compat_embeddings import (
    _logistic as _logistic,
)
from ._compat_embeddings import (
    _number as _number,
)
from ._compat_embeddings import (
    _probe_scores as _probe_scores,
)
from ._compat_embeddings import (
    _rerank_scores as _rerank_scores,
)
from ._compat_embeddings import (
    _rerank_usage as _rerank_usage,
)
from ._compat_embeddings import (
    _vectors_from_envelope as _vectors_from_envelope,
)
from ._compat_payload import (
    _ALL_ENGINE_SETTINGS as _ALL_ENGINE_SETTINGS,
)
from ._compat_payload import (
    _AUDIO_ERROR_HINT as _AUDIO_ERROR_HINT,
)
from ._compat_payload import (
    _CACHE_CONTROL_MODELS as _CACHE_CONTROL_MODELS,
)
from ._compat_payload import (
    _CHAT_MODEL_PREFIXES as _CHAT_MODEL_PREFIXES,
)
from ._compat_payload import (
    _CHAT_TOOL_SETTINGS as _CHAT_TOOL_SETTINGS,
)
from ._compat_payload import (
    _ENGINE_SETTINGS as _ENGINE_SETTINGS,
)
from ._compat_payload import (
    _FILE_ERROR_HINT as _FILE_ERROR_HINT,
)
from ._compat_payload import (
    _FINISH_REASON_MAP as _FINISH_REASON_MAP,
)
from ._compat_payload import (
    _FIXED_SAMPLER_SETTINGS as _FIXED_SAMPLER_SETTINGS,
)
from ._compat_payload import (
    _FORBIDDEN_UPSTREAM_FIELDS as _FORBIDDEN_UPSTREAM_FIELDS,
)
from ._compat_payload import (
    _HINTS as _HINTS,
)
from ._compat_payload import (
    _HOSTED_SETTINGS as _HOSTED_SETTINGS,
)
from ._compat_payload import (
    _IMAGE_ERROR_HINT as _IMAGE_ERROR_HINT,
)
from ._compat_payload import (
    _LOCAL_ENGINE_SETTINGS as _LOCAL_ENGINE_SETTINGS,
)
from ._compat_payload import (
    _NO_SUCH_PATH as _NO_SUCH_PATH,
)
from ._compat_payload import (
    _NON_CHAT_PREFIXES as _NON_CHAT_PREFIXES,
)
from ._compat_payload import (
    _NOT_NOW as _NOT_NOW,
)
from ._compat_payload import (
    _O_SERIES_RE as _O_SERIES_RE,
)
from ._compat_payload import (
    _OLLAMA_DROPPED_SETTINGS as _OLLAMA_DROPPED_SETTINGS,
)
from ._compat_payload import (
    _RESPONSES_ONLY_TOOLS as _RESPONSES_ONLY_TOOLS,
)
from ._compat_payload import (
    _TOOL_COMPANIONS as _TOOL_COMPANIONS,
)
from ._compat_payload import (
    _UNLISTED_TOOL_SETTINGS as _UNLISTED_TOOL_SETTINGS,
)
from ._compat_payload import (
    _UNREAD_TOOL_SETTINGS as _UNREAD_TOOL_SETTINGS,
)
from ._compat_payload import (
    NOT_DELIVERED as NOT_DELIVERED,
)
from ._compat_payload import (
    OPENAI_FIXED_TEMPERATURE_PATTERN as OPENAI_FIXED_TEMPERATURE_PATTERN,
)
from ._compat_payload import (
    _accumulate_tool_calls as _accumulate_tool_calls,
)
from ._compat_payload import (
    _annotations_of as _annotations_of,
)
from ._compat_payload import (
    _attachment_hint as _attachment_hint,
)
from ._compat_payload import (
    _contract_value as _contract_value,
)
from ._compat_payload import (
    _detail as _detail,
)
from ._compat_payload import (
    _finish_tool_calls as _finish_tool_calls,
)
from ._compat_payload import (
    _float_or_none as _float_or_none,
)
from ._compat_payload import (
    _force_by_schema as _force_by_schema,
)
from ._compat_payload import (
    _forced_call as _forced_call,
)
from ._compat_payload import (
    _gaps_in as _gaps_in,
)
from ._compat_payload import (
    _is_openai_endpoint as _is_openai_endpoint,
)
from ._compat_payload import (
    _is_plausible_chat_model as _is_plausible_chat_model,
)
from ._compat_payload import (
    _logprobs_of as _logprobs_of,
)
from ._compat_payload import (
    _max_tokens_field_for as _max_tokens_field_for,
)
from ._compat_payload import (
    _new_call_id as _new_call_id,
)
from ._compat_payload import (
    _only_or_named as _only_or_named,
)
from ._compat_payload import (
    _reasoning_of as _reasoning_of,
)
from ._compat_payload import (
    _redact as _redact,
)
from ._compat_payload import (
    _results_in_call_order as _results_in_call_order,
)
from ._compat_payload import (
    _sanitize_upstream_payload as _sanitize_upstream_payload,
)
from ._compat_payload import (
    _stalled as _stalled,
)
from ._compat_payload import (
    _stop_sequence as _stop_sequence,
)
from ._compat_payload import (
    _Target as _Target,
)
from ._compat_payload import (
    _timed_out as _timed_out,
)
from ._compat_payload import (
    _to_openai_messages as _to_openai_messages,
)
from ._compat_payload import (
    _tool_call_deltas_from_wire as _tool_call_deltas_from_wire,
)
from ._compat_payload import (
    _tool_call_to_wire as _tool_call_to_wire,
)
from ._compat_payload import (
    _tool_calls_from_wire as _tool_calls_from_wire,
)
from ._compat_payload import (
    _ToolsOff as _ToolsOff,
)
from ._compat_payload import (
    _usage_from_envelope as _usage_from_envelope,
)
from ._compat_payload import (
    classify_openai_model as classify_openai_model,
)
from ._compat_payload import (
    unlisted_tool_settings as unlisted_tool_settings,
)
from ._compat_payload import (
    unread_tool_settings as unread_tool_settings,
)
from ._compat_stream import (
    _KEEPALIVE_PROGRESS_SECONDS as _KEEPALIVE_PROGRESS_SECONDS,
)
from ._compat_stream import (
    _generating_progress as _generating_progress,
)
from ._compat_stream import (
    _prompt_progress as _prompt_progress,
)
from ._compat_stream import (
    _sse_data as _sse_data,
)
from ._compat_stream import (
    _stream_failure as _stream_failure,
)
from ._subprocess import CliError, ToolsRefused
from ._thinking import apply_thinking_mode
from .base import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_STREAM_STALL_SECONDS,
    Chunk,
    ModelNotServed,
    ModelRequired,
    resolve_single_model,
)

log = logging.getLogger(__name__)

# The fewest seconds between two `generating` progress frames (monkeypatched in tests).
_GENERATING_PROGRESS_SECONDS = _compat_stream._GENERATING_PROGRESS_SECONDS

# How often a backend that refused tools is asked again (monkeypatched in tests).
TOOLS_REASK_SECONDS = 600.0

# How long that question may take.
_TOOLS_ASK_TIMEOUT = httpx.Timeout(60.0, connect=5.0)


def parse_loras(value: object) -> list[tuple[float, str]]:
    """`imageLoras` as `(weight, path)` pairs, in order. An entry is its weight
    and the file, separated by the first space; one that does not parse is
    left out and logged, never guessed at."""
    out: list[tuple[float, str]] = []
    if not isinstance(value, list):
        return out
    for entry in value:
        weight, _, path = str(entry).strip().partition(" ")
        try:
            number = float(weight)
        except ValueError:
            log.warning("imageLoras entry %r is not `<weight> <file>`; left out", entry)
            continue
        if path.strip() and math.isfinite(number):
            out.append((number, path.strip()))
    return out


class OpenAiCompatibleHttpEngine:
    """OpenAI-compatible HTTP engine. Provider-agnostic."""

    follows_runtimes = True
    serves_accounts = True
    supports_streaming = True
    supports_tool_calling = True
    supports_embeddings = False

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com",
        model_id: str | None = "gpt-4o",
        upstream_model_id: str | None = None,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        stall_seconds: float = DEFAULT_STREAM_STALL_SECONDS,
        fixed_temperature_pattern: re.Pattern[str] | None = None,
        backend_kind: BackendKind = BackendKind.openai_api,
        thinking_mode: str = "auto",
        auth_required: bool = True,
        filter_models: bool = True,
        runtime: str | None = None,
        catalogue_source: str = "openai",
        dialect: str | None = None,
        require_parameters: bool = False,
        get: Callable[[str], Any] | None = None,
        catalogue_path: Path | None = None,
        provider: str | None = None,
        slot_pinning: bool = False,
        image_model: bool = False,
        image_loras: list[tuple[float, str]] | None = None,
        image_library_folders: list[tuple[str, str]] | None = None,
        adapters: dict[str, str] | None = None,
    ) -> None:
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if auth_required and not resolved_key:
            raise CliError(
                "openai_compat_http engine has no API key — set `apiKey` in "
                "config or export OPENAI_API_KEY in the environment."
            )
        self._api_key = resolved_key
        self._base_url = base_url.rstrip("/")
        self._dialect = dialects.select(dialect, base_url=base_url, catalogue=catalogue_source)
        self._model_id = model_id
        self._upstream_model_id = upstream_model_id or model_id or ""
        self._timeout_seconds = timeout_seconds
        self._stall_seconds = stall_seconds
        self._slot_pinning = slot_pinning
        #: Row 67a: the backend is stable-diffusion.cpp's `sd-server`, which
        #: makes images and nothing else, with this LoRA stack on every image.
        self.image_model = image_model
        self.image_loras = list(image_loras or [])
        #: Row 67a-3: each Library folder as the Library spells it and as this
        #: node opens it, so a request's LoRA (a Library path) can be opened.
        self.image_library_folders = list(image_library_folders or [])
        #: Row 61: the runtime's LoRA adapters, `{name: file}` as the engine
        #: loaded them; each is served as `<model id>:<name>`.
        self.adapters = dict(adapters or {})
        self._adapter_state: _compat_adapters.AdapterState | None = None
        self._sd_caps: Any = None
        self._pins: SlotPins | None = None
        self._pins_read = False
        self._fixed_temperature_pattern = fixed_temperature_pattern
        self._warned_dropped: set[tuple[str, str]] = set()
        self._temperature_is_fixed = model_id is not None and self._fixes_temperature(
            self._upstream_model_id
        )
        if self._temperature_is_fixed:
            log.warning(
                "model %r does not accept a tunable `temperature`; the driver "
                "will omit the parameter on every request and let the model "
                "use its own default. Everything else works normally.",
                model_id,
            )
        self._tools_refused: dict[str, _ToolsOff] = {}
        self._tools_reask_seconds = TOOLS_REASK_SECONDS
        self._tools_watch: asyncio.Task[None] | None = None
        self.supports_tool_calling = self._tool_calling_assumed()
        self.backend_kind = backend_kind
        self._thinking_mode = thinking_mode or "auto"
        self._filter_models = filter_models
        self._require_parameters = require_parameters
        self._completion_caps: tuple[bool, bool] | None = None
        self.catalogue: Catalogue | None = None
        if model_id is None:
            self.catalogue = Catalogue(
                source=self._dialect.catalogue,
                origin=f"{provider or catalogue_source}|{self._base_url}",
                fetch=self._fetch_catalogue,
                get=get or (lambda _key: None),
                path=catalogue_path,
                view=self._served_view,
            )
        self.runtime = runtime
        self._context_window: int | None = None
        self._context_window_checked_at: float | None = None
        self._embeddings: bool | None = None
        self._rerank: bool | None = None
        self._rerank_scale: RerankScale | None = None
        self._llama_cpp: bool | None = None
        self._http_client: httpx.AsyncClient | None = None

    def _client(self) -> httpx.AsyncClient:
        """This engine's HTTP client, built once and reused."""
        if self._http_client is None:
            self._http_client = client_for(
                self._base_url,
                base_url=self._base_url,
                timeout=httpx.Timeout(self._timeout_seconds, connect=10.0),
            )
        return self._http_client

    async def aclose(self) -> None:
        """Stop asking about tools, and release the connection pool. Idempotent."""
        watch, self._tools_watch = self._tools_watch, None
        if watch is not None and not watch.done():
            watch.cancel()
            await asyncio.wait({watch})
        client, self._http_client = self._http_client, None
        if client is not None:
            await client.aclose()

    @classmethod
    def field_specs(cls, *, applicable_providers: list[str]) -> list[ConfigField]:
        """Config fields this engine reads."""
        show_when = ConfigFieldShowWhen(key="provider", equals=applicable_providers)
        return [
            ConfigField(
                key="apiKey",
                label="API Key",
                description=(
                    "Secret key sent as the `Authorization: Bearer ...` "
                    "header on every API call. Get one from the provider's "
                    "console (OpenAI, xAI, OpenRouter, MiniMax, your "
                    "self-hosted server, etc.). If left blank, the driver "
                    "falls back to the `OPENAI_API_KEY` environment variable "
                    "in the shell that started it. Stored on disk in plain "
                    "text in v0.1; at-rest encryption is on the v0.2 list."
                ),
                category="adapter",
                valueType=ConfigValueType.secret,
                sensitive=True,
                requiresRestart=True,
                showWhen=show_when,
            ),
            ConfigField(
                key="streamStallSeconds",
                label="Stream stall timeout",
                description=(
                    "How long a streamed answer may go silent between tokens "
                    "before the driver ends it with an error.\n\n"
                    "The clock starts at the first token; model load and prompt "
                    "reading before it fall under the backend timeout. Be generous for "
                    "a model on the processor, where tokens can be seconds apart. 0 "
                    "turns the check off. Each driver has its own value."
                ),
                category="network",
                valueType=ConfigValueType.duration,
                default=DEFAULT_STREAM_STALL_SECONDS,
                minimum=0,
                maximum=600,
                requiresRestart=True,
                showWhen=show_when,
            ),
            ConfigField(
                key="slotPinning",
                label="Keep each conversation in one slot",
                description=(
                    "Keeps each conversation in one llama.cpp slot; the agent sets "
                    "it from the model's settings profile.\n\n"
                    "The agent also turns on the engine's `--no-cache-idle-slots`. "
                    "Each conversation keeps one slot, least recently used out. A "
                    "request never names a busy slot; it waits here instead, because "
                    "naming one can stall llama-server. Worth a few points of prompt "
                    "reuse where the context per slot holds a whole conversation, and "
                    "worse where it does not."
                ),
                category="adapter",
                valueType=ConfigValueType.boolean,
                default=False,
                requiresRestart=True,
                showWhen=show_when,
            ),
            ConfigField(
                key="imageModel",
                label="Makes images",
                description=(
                    "The backend is stable-diffusion.cpp, which makes images and nothing "
                    "else; the agent sets it for an image model's runtime."
                ),
                category="adapter",
                valueType=ConfigValueType.boolean,
                default=False,
                requiresRestart=True,
                showWhen=show_when,
            ),
            ConfigField(
                key="imageLoras",
                label="LoRAs on every image",
                description=(
                    "The LoRAs added to every image, in order. Each is its weight and the "
                    "file (`0.8 /models/ink.safetensors`); the agent sets them from the "
                    "model's settings profile."
                ),
                category="adapter",
                valueType=ConfigValueType.string_list,
                default=[],
                requiresRestart=True,
                showWhen=show_when,
            ),
            ConfigField(
                key="adapters",
                label="LoRA adapters",
                description=(
                    "The LoRA adapters the engine holds beside its model. Each is served "
                    "as `<model>:<name>` and applied only to a request for it. Each entry "
                    "is the name, a tab, and the file; the agent sets them from the "
                    "model's settings profile."
                ),
                category="adapter",
                valueType=ConfigValueType.string_list,
                default=[],
                requiresRestart=True,
                showWhen=show_when,
            ),
            ConfigField(
                key="imageLibraryFolders",
                label="Library folders on this machine",
                description=(
                    "Where this machine opens each Library folder: the folder as the "
                    "Library names it, a tab, and the path here. A LoRA named in a request "
                    "must lie in one of them; the agent sets them."
                ),
                category="adapter",
                valueType=ConfigValueType.string_list,
                default=[],
                requiresRestart=True,
                showWhen=show_when,
            ),
            ConfigField(
                key="catalogueInclude",
                label="Models to use",
                description=(
                    "When Model is left empty this driver uses every model "
                    "the provider lists. Keep only the ones matching these "
                    "patterns: `*` matches anything, `/` included, so "
                    "`anthropic/*` keeps one vendor's models on OpenRouter "
                    "and `qwen3*` every Qwen 3 in Ollama. The default `*` "
                    "keeps everything. Takes effect without a restart."
                ),
                category="adapter",
                valueType=ConfigValueType.string_list,
                default=["*"],
                requiresRestart=False,
                showWhen=show_when,
            ),
            ConfigField(
                key="catalogueExclude",
                label="Models to leave out",
                description=(
                    "Patterns for models to leave out even when they match "
                    "Models to use, for example `*:free` or `*-preview`. "
                    "Takes effect without a restart."
                ),
                category="adapter",
                valueType=ConfigValueType.string_list,
                default=[],
                requiresRestart=False,
                showWhen=show_when,
            ),
            ConfigField(
                key="catalogueRefreshMinutes",
                label="Model list refresh",
                description=(
                    "How often, in minutes, this driver reads the "
                    "provider's model list again when Model is left empty. "
                    "A failed read keeps the list it already has."
                ),
                category="adapter",
                valueType=ConfigValueType.integer,
                default=60,
                minimum=1,
                maximum=1440,
                requiresRestart=False,
                showWhen=show_when,
            ),
        ]

    @classmethod
    def from_config(
        cls,
        get: Any,
        *,
        default_base_url: str | None,
        fixed_temperature_pattern: re.Pattern[str] | None,
        backend_kind: BackendKind,
        auth_required: bool = True,
        filter_models: bool = True,
        runtime_url: str | None = None,
        runtime_name: str | None = None,
        catalogue_source: str = "openai",
        dialect: str | None = None,
        require_parameters: bool = False,
        catalogue_path: Path | None = None,
        provider: str | None = None,
    ) -> OpenAiCompatibleHttpEngine:
        base_url = str(runtime_url or get("baseUrl") or default_base_url or "").strip()
        if not base_url:
            raise CliError(
                "OpenAI-compatible engine has no backend. For the custom provider, "
                "set `runtimeName` to a runtime the agent supervises, or `baseUrl` "
                "for an endpoint that is not one. For named providers this is a "
                "registry bug — file an issue."
            )
        raw_stall = get("streamStallSeconds")
        return cls(
            api_key=str(get("apiKey") or "") or None,
            base_url=base_url,
            model_id=str(get("modelId") or "").strip() or None,
            upstream_model_id=str(get("upstreamModelId") or "") or None,
            timeout_seconds=float(get("requestTimeoutSeconds") or DEFAULT_REQUEST_TIMEOUT_SECONDS),
            stall_seconds=(
                DEFAULT_STREAM_STALL_SECONDS
                if raw_stall is None or raw_stall == ""
                else float(raw_stall)
            ),
            fixed_temperature_pattern=fixed_temperature_pattern,
            backend_kind=backend_kind,
            thinking_mode=str(get("thinkingMode") or "auto"),
            auth_required=auth_required,
            filter_models=filter_models,
            runtime=runtime_name if runtime_url else None,
            catalogue_source=catalogue_source,
            dialect=str(
                (get("wireDialect") if dialect in (None, "auto") else None) or dialect or "auto"
            ),
            require_parameters=require_parameters,
            get=get,
            catalogue_path=catalogue_path,
            provider=provider,
            slot_pinning=get("slotPinning") is True,
            image_model=get("imageModel") is True,
            image_loras=parse_loras(get("imageLoras")),
            image_library_folders=_sd_cpp.parse_folders(get("imageLibraryFolders")),
            adapters=_compat_adapters.parse_adapters(get("adapters")),
        )

    # -- which model a request is for (P1) ---------------------------------

    @property
    def model_id(self) -> str | None:
        """The one model a single-model driver serves; None for an account."""
        return self._model_id

    def _fixes_temperature(self, upstream: str) -> bool:
        pattern = self._fixed_temperature_pattern
        return pattern is not None and bool(pattern.match(upstream))

    def _chat_tools_unavailable(self, upstream: str) -> bool:
        """A model OpenAI's own Chat Completions serves without tools."""
        return self._dialect.openai_parameters and bool(_RESPONSES_ONLY_TOOLS.match(upstream))

    def _tool_calling_assumed(self) -> bool:
        return not (
            self._model_id is not None and self._chat_tools_unavailable(self._upstream_model_id)
        )

    # -- tools: assumed, and off only on the backend's own word ---------------

    @property
    def tools_reask_seconds(self) -> float:
        """How often a backend that refused tools is asked again."""
        return self._tools_reask_seconds

    def tools_refused_words(self, model: str | None = None) -> str | None:
        off = self._tools_refused.get(model or self._model_id or "")
        return off.words if off is not None else None

    def tools_off_because(self, model: str | None = None) -> str | None:
        try:
            target = self.resolve_model(model)
        except (ModelNotServed, ModelRequired):
            return None
        return self._tools_off_because(target)

    def _learn_tools_refused(self, target: _Target, words: str, status: int) -> None:
        if target.id in self._tools_refused:
            return
        self._tools_refused[target.id] = _ToolsOff(words=words, upstream=target.upstream)
        if target.entry is None:
            self.supports_tool_calling = False
        log.info(
            "%s answered HTTP %d to a request carrying tools: %r. Reporting toolCalling false "
            "for %r. This driver asks the backend again every %s, with a one-token request "
            "that carries a tool, and reports tools again the first time it answers one; "
            "said once.",
            self._base_url,
            status,
            words,
            target.id,
            every(self._tools_reask_seconds),
        )
        self._watch_tools()

    def _clear_tools_refused(self, model_id: str) -> None:
        if self._tools_refused.pop(model_id, None) is None:
            return
        if self.catalogue is None:
            self.supports_tool_calling = self._tool_calling_assumed()
        log.info(
            "%s answered a request carrying a tool for %r. Reporting toolCalling true again.",
            self._base_url,
            model_id,
        )

    def _watch_tools(self) -> None:
        if self._tools_watch is not None and not self._tools_watch.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._tools_watch = loop.create_task(self._ask_tools_again(), name="tools-again")

    async def _ask_tools_again(self) -> None:
        while self._tools_refused:
            await asyncio.sleep(self._tools_reask_seconds)
            try:
                await self._ask_tools_once()
            except Exception:
                log.warning(
                    "asking %s about tools again failed unexpectedly; will ask again",
                    self._base_url,
                    exc_info=True,
                )

    async def _ask_tools_once(self) -> None:
        for model_id, off in list(self._tools_refused.items()):
            if self.catalogue is not None and self.catalogue.find(model_id) is None:
                self._tools_refused.pop(model_id, None)
                continue
            if await self._tools_answered(off.upstream) is True:
                self._clear_tools_refused(model_id)

    async def _tools_answered(self, upstream: str) -> bool | None:
        body = {
            "model": upstream,
            "messages": [{"role": "user", "content": "Hi"}],
            self._dialect.max_tokens_field: 1,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "probe",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        }
        try:
            response = await self._client().post(
                "/v1/chat/completions",
                headers=self._headers(),
                json=body,
                timeout=_TOOLS_ASK_TIMEOUT,
            )
        except httpx.HTTPError as e:
            log.debug("asking %s about tools again: could not say (%r)", self._base_url, e)
            return None
        if response.is_success:
            return True
        if tools_refusal(response.text[:4000]) is not None:
            return False
        log.debug(
            "asking %s about tools again: HTTP %d, which says nothing of tools",
            self._base_url,
            response.status_code,
        )
        return None

    def _served_view(self, model: DriverModel) -> DriverModel:
        return _compat_payload.served_view(self, model)

    def _upstream_refusal(
        self,
        text: str,
        *,
        status: int,
        payload: dict[str, Any],
        target: _Target,
        hint: str | None,
        retry_after_seconds: float | None,
    ) -> CliError:
        words = tools_refusal(text[:4000]) if payload.get("tools") else None
        if words is not None:
            self._learn_tools_refused(target, words, status)
            return ToolsRefused(
                f"openai_compat_http returned {status}: {_redact(text[:500])}. The backend "
                f"refused this request because it carries tools, in its own words above, so "
                f"Eugene treats tools as off for {target.id!r}. This driver asks the backend "
                f"again every {every(self._tools_reask_seconds)}, with a one-token request "
                f"that carries a tool, and turns tools back on the first time it answers one.",
                words=words,
                upstream_status=status,
                retry_after_seconds=retry_after_seconds,
            )
        return CliError(
            f"openai_compat_http returned {status}: "
            f"{_redact(text[:500]) if hint is None else hint}",
            upstream_status=status,
            retry_after_seconds=retry_after_seconds,
        )

    def settings_not_honoured(self) -> list[SettingNotHonoured]:
        gaps = unread_tool_settings() if self._dialect.catalogue == "ollama" else []
        if self._effort_by_template():
            gaps = [
                *gaps,
                SettingNotHonoured(
                    setting="reasoningEffort",
                    values=[e.value for e in ReasoningEffort if e is not ReasoningEffort.none],
                ),
            ]
        return gaps

    def _gaps_for(self, target: _Target) -> list[SettingNotHonoured]:
        if target.entry is None:
            return self.settings_not_honoured()
        caps = target.entry.capabilities
        return list(caps.settingsNotHonoured or []) if caps is not None else []

    def _none_is_given_as_no_tools(self, target: _Target) -> bool:
        return any(
            gap.setting == "toolChoice" and ToolChoice.none.value not in gap.values
            for gap in self._gaps_for(target)
        )

    def _asks_require_parameters(self, request: GenerateRequest) -> bool:
        return self._require_parameters and bool(
            set(request.callerSettings or []) - {"reasoningEffort"}
        )

    def _withheld_settings(self, target: _Target, request: GenerateRequest) -> frozenset[str]:
        if (
            not self._asks_require_parameters(request)
            or self._dialect.catalogue != "openrouter"
            or target.entry is None
        ):
            return frozenset()
        return frozenset(gap.setting for gap in self._gaps_for(target))

    def ignored_settings(self, request: GenerateRequest) -> list[str]:
        try:
            target = self.resolve_model(request.model)
        except (ModelNotServed, ModelRequired):
            return []
        gaps = self._gaps_for(target)
        if request.toolChoice == ToolChoice.none and self._none_is_given_as_no_tools(target):
            gaps = []
        sent = set(request.callerSettings or [])
        named = [
            gap.setting
            for gap in gaps
            if gap.setting in sent and _contract_value(request, gap.setting) in gap.values
        ]
        if (
            "reasoningEffort" in sent
            and request.reasoningEffort is not None
            and "reasoningEffort" in self._unsupported_settings(target)
        ):
            named.append("reasoningEffort")
        return named

    async def _know_if_llama_cpp(self, request: GenerateRequest) -> None:
        hosted = self._dialect.openai_parameters or self._dialect.catalogue == "openrouter"
        if (
            request.reasoningEffort is ReasoningEffort.none
            and self._llama_cpp is None
            and not hosted
        ):
            await self._answers_as_llama_cpp()

    def _effort_by_template(self) -> bool:
        return self._llama_cpp is True and not self._dialect.openai_parameters

    def resolve_model(self, requested: str | None) -> _Target:
        if self.catalogue is None:
            adapter = _compat_adapters.adapter_of(self, requested)
            if adapter is not None:
                # Row 61: the runtime's model with one of its adapters applied.
                return _Target(
                    id=f"{self._model_id}:{adapter}",
                    upstream=self._upstream_model_id,
                    temperature_fixed=self._temperature_is_fixed,
                    adapter=adapter,
                )
            resolve_single_model(self._model_id, requested)
            return _Target(
                id=self._model_id or "",
                upstream=self._upstream_model_id,
                temperature_fixed=self._temperature_is_fixed,
            )
        if not requested:
            raise ModelRequired(
                "This driver is a provider account serving "
                f"{self.catalogue.summary().exposed} models; a request must name one "
                "in `model`."
            )
        entry = self.catalogue.find(requested)
        if entry is None:
            raise ModelNotServed(requested, served=self.catalogue.summary().exposed)
        upstream = entry.upstreamId or entry.id
        return _Target(
            id=entry.id,
            upstream=upstream,
            temperature_fixed=self._fixes_temperature(upstream),
            entry=entry,
        )

    def engine_defaults(self, upstream: str = "") -> EngineDefaults:
        return EngineDefaults(
            supported_settings=self._supported_for(
                _Target(
                    id="",
                    upstream=upstream,
                    temperature_fixed=self._fixes_temperature(upstream),
                )
            ),
            tool_calling=self.supports_tool_calling,
            streaming=self.supports_streaming,
        )

    async def _fetch_catalogue(self) -> list[DriverModel]:
        return await _compat_discovery.fetch_catalogue(self)

    def _with_fixed_temperature(self, model: DriverModel) -> DriverModel:
        if model.capabilities is None or not self._fixes_temperature(model.upstreamId or model.id):
            return model
        caps = model.capabilities
        caps.supportedSettings = [
            s for s in (caps.supportedSettings or []) if s not in _FIXED_SAMPLER_SETTINGS
        ]
        return model

    def _with_chat_tools(self, model: DriverModel) -> DriverModel:
        caps = model.capabilities
        if caps is None or not self._chat_tools_unavailable(model.upstreamId or model.id):
            return model
        caps.toolCalling = False
        caps.supportedSettings = [s for s in (caps.supportedSettings or []) if s != "tools"]
        return model

    @property
    def supported_settings(self) -> list[str]:
        return self._supported_for(
            _Target(
                id=self._model_id or "",
                upstream=self._upstream_model_id,
                temperature_fixed=self._temperature_is_fixed,
            )
        )

    def _supported_for(self, target: _Target) -> list[str]:
        unsupported = self._unsupported_settings(target)
        offered = [field for field in _ENGINE_SETTINGS if field not in unsupported]
        return (
            [*offered, "cacheControl"] if self._carries_cache_control(target.upstream) else offered
        )

    def _carries_cache_control(self, upstream: str) -> bool:
        return self._dialect.catalogue == "openrouter" and upstream.startswith(
            _CACHE_CONTROL_MODELS
        )

    def _unsupported_settings(self, target: _Target) -> frozenset[str]:
        return _compat_payload.unsupported_settings(self, target)

    def _payload_for(
        self, request: GenerateRequest, target: _Target, forced: Tool | None = None
    ) -> dict[str, Any]:
        return _compat_payload.build_chat_payload(self, request, target, forced)

    def _thinking_mode_for(self, request: GenerateRequest) -> str:
        return self._thinking_mode

    def _messages_for(self, request: GenerateRequest) -> list[Message]:
        return apply_thinking_mode(list(request.messages), self._thinking_mode_for(request))

    async def _forced_tool(self, request: GenerateRequest) -> Tool | None:
        choice = request.toolChoice
        if not isinstance(choice, NamedToolChoice) or not request.tools:
            return None
        if self._dialect.catalogue != "openai":
            return None
        tool = next((t for t in request.tools if t.function.name == choice.function.name), None)
        if tool is None or not await self._answers_as_llama_cpp():
            return None
        return tool

    def _public_model_id(self, reported: object, target: _Target) -> str:
        if target.entry is not None:
            return target.id
        if target.upstream != target.id:
            return target.id
        return str(reported or target.id)

    def _warn_dropped(self, field: str, target: _Target, *, why: str | None = None) -> None:
        if (target.id, field) in self._warned_dropped:
            return
        self._warned_dropped.add((target.id, field))
        if why is not None:
            log.warning(
                "model %r: omitting `%s` from a request that carries no tools, because %s. "
                "This is said once per parameter for the life of this engine.",
                target.id,
                field,
                why,
            )
            return
        log.warning(
            "model %r does not accept `%s`; the driver is omitting it on every "
            "request and letting the model use its own default. This is said "
            "once per parameter for the life of this engine.",
            target.id,
            field,
        )

    def _warn_not_delivered(self, field: str, target: _Target) -> None:
        if (target.id, field) in self._warned_dropped:
            return
        self._warned_dropped.add((target.id, field))
        log.warning(
            "model %r: `%s` is %s. It is left out of every request that carries it, and where "
            "that matters the caller is told (`settingsNotHonoured`, "
            "`x-eugene-plexus-ignored-settings`). This is said once per parameter for the "
            "life of this engine.",
            target.id,
            field,
            NOT_DELIVERED,
        )

    def _tools_off_because(self, target: _Target) -> str | None:
        off = self._tools_refused.get(target.id)
        if off is not None:
            return (
                f"this backend refused tools in its own words ({off.words!r}) and has not "
                "taken one since"
            )
        if self._chat_tools_unavailable(target.upstream):
            return (
                "OpenAI's Chat Completions API serves this model without tools (it takes them "
                "on its Responses API only)"
            )
        caps = target.entry.capabilities if target.entry is not None else None
        if caps is None or caps.toolCalling is not False:
            return None
        if self._dialect.catalogue == "openrouter":
            return "OpenRouter's own listing for this model names no tools"
        if self._dialect.catalogue == "ollama":
            return "Ollama's own capabilities for this model do not list tools"
        return "this account's own listing for this model says it takes no tools"

    def _warn_companion_dropped(self, field: str, target: _Target, cause: str) -> None:
        self._warn_dropped(
            field,
            target,
            why=f"{cause}, so there is nothing for it to choose among or to run in parallel",
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    async def _slot_map(self) -> SlotPins | None:
        if not self._slot_pinning:
            return None
        if not self._pins_read:
            self._pins_read = True
            total = None
            try:
                response = await self._client().get("/props", headers=self._headers())
                total = response.json().get("total_slots") if response.is_success else None
            except (httpx.HTTPError, ValueError, AttributeError) as e:
                log.warning("slot pinning: could not read /props: %s", e)
            if isinstance(total, int) and total >= 1:
                self._pins = SlotPins(total)
                log.info("slot pinning: %d slots, one conversation each", total)
            else:
                log.warning(
                    "slot pinning is on but the engine reported no slot count; "
                    "requests go unpinned and the engine chooses"
                )
        return self._pins

    # -- chat generation, streaming & raw completions (_compat_stream) --------

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        pins = await self._slot_map() if request.audioOutput is None else None
        if pins is None:
            return await self._generate(request, None)
        async with pins.hold(request.conversationKey) as slot:
            return await self._generate(request, slot)

    async def _generate(self, request: GenerateRequest, slot: int | None) -> GenerateResponse:
        return await _compat_stream.generate_chat(self, request, slot)

    async def _assembled(self, request: GenerateRequest) -> GenerateResponse:
        result: GenerateResponse | None = None
        async for chunk in self.stream(request, assemble_audio=True):
            if chunk.done:
                result = chunk.result
        if result is None:
            raise CliError("openai_compat_http stream ended without a result")
        return result

    async def stream(
        self, request: GenerateRequest, *, assemble_audio: bool = False
    ) -> AsyncGenerator[Chunk, None]:
        pins = await self._slot_map() if request.audioOutput is None else None
        if pins is None:
            async with contextlib.aclosing(
                self._stream(request, None, assemble_audio=assemble_audio)
            ) as chunks:
                async for chunk in chunks:
                    yield chunk
            return
        async with (
            pins.hold(request.conversationKey) as slot,
            contextlib.aclosing(
                self._stream(request, slot, assemble_audio=assemble_audio)
            ) as chunks,
        ):
            async for chunk in chunks:
                yield chunk

    async def _stream(
        self, request: GenerateRequest, slot: int | None, *, assemble_audio: bool = False
    ) -> AsyncGenerator[Chunk, None]:
        async with contextlib.aclosing(
            _compat_stream.stream_chat(
                self,
                request,
                slot,
                assemble_audio=assemble_audio,
                generating_progress_seconds=_GENERATING_PROGRESS_SECONDS,
            )
        ) as chunks:
            async for chunk in chunks:
                yield chunk

    async def probe_completion(self) -> tuple[bool, bool]:
        return await _compat_stream.probe_completion(self)

    async def _completion_route(
        self, request: GenerateRequest, target: _Target, *, stream: bool, slot: int | None = None
    ) -> tuple[str, dict[str, Any], str]:
        return await _compat_stream.completion_route(
            self, request, target, stream=stream, slot=slot
        )

    async def _complete(
        self, request: GenerateRequest, slot: int | None = None
    ) -> GenerateResponse:
        return await _compat_stream.complete_raw(self, request, slot)

    async def _complete_stream(
        self, request: GenerateRequest, slot: int | None = None
    ) -> AsyncGenerator[Chunk, None]:
        async with contextlib.aclosing(
            _compat_stream.complete_raw_stream(self, request, slot)
        ) as chunks:
            async for chunk in chunks:
                yield chunk

    # -- audio, image & video (_compat_media) ---------------------------------

    def speech_formats(self, target: _Target) -> tuple[SpeechFormat, ...]:
        return _compat_media.speech_formats(self, target)

    async def speak(self, request: SpeakRequest) -> AsyncGenerator[bytes, None]:
        async with contextlib.aclosing(_compat_media.speak(self, request)) as chunks:
            async for chunk in chunks:
                yield chunk

    async def transcribe(self, request: TranscribeRequest, audio: bytes) -> TranscribeResponse:
        return await _compat_media.transcribe(self, request, audio)

    def _image_target(self, request: ImageRequest, mask: bytes | None) -> _Target:
        return _compat_media.image_target(self, request, mask)

    def _image_request(
        self,
        target: _Target,
        request: ImageRequest,
        uploads: list[bytes],
        mask: bytes | None,
        *,
        stream: bool,
    ) -> tuple[str, dict[str, Any]]:
        return _compat_media.image_request(self, target, request, uploads, mask, stream=stream)

    async def image(
        self, request: ImageRequest, uploads: list[bytes], mask: bytes | None
    ) -> ImageResponse:
        return await _compat_media.image(self, request, uploads, mask)

    async def image_stream(
        self, request: ImageRequest, uploads: list[bytes], mask: bytes | None
    ) -> AsyncGenerator[ImagePartial | ImageProgress | ImageResponse, None]:
        async with contextlib.aclosing(
            _compat_media.image_stream(self, request, uploads, mask)
        ) as items:
            async for item in items:
                yield item

    def _video_source(self) -> None:
        _compat_media.ensure_video_source(self)

    async def video(self, request: VideoRequest, first_frame: bytes | None) -> VideoJob:
        return await _compat_media.video(self, request, first_frame)

    async def video_job(self, job_id: str) -> VideoJob:
        return await _compat_media.video_job(self, job_id)

    async def video_content(self, job_id: str) -> AsyncGenerator[bytes, None]:
        async with contextlib.aclosing(_compat_media.video_content(self, job_id)) as chunks:
            async for chunk in chunks:
                yield chunk

    # -- embeddings, rerank, moderation & probes (_compat_embeddings) ---------

    async def moderate(self, request: ModerateRequest) -> ModerateResponse:
        return await _compat_embeddings.moderate(self, request)

    async def embed(self, inputs: list[str], *, model: str | None = None) -> EmbedResponse:
        return await _compat_embeddings.embed(self, inputs, model=model)

    async def rerank(self, request: RerankPassagesRequest) -> RerankPassagesResponse:
        return await _compat_embeddings.rerank(self, request)

    def _rerank_failure(self, response: httpx.Response) -> Exception:
        return _compat_embeddings.rerank_failure(self, response)

    def _scale_of(self, scores: list[float]) -> RerankScale:
        return _compat_embeddings.scale_of(self, scores)

    async def count_prompt_tokens(self, request: GenerateRequest) -> int:
        return await _compat_embeddings.count_prompt_tokens(self, request)

    async def probe_rerank(self) -> bool | None:
        return await _compat_embeddings.probe_rerank(self)

    async def probe_embeddings(self) -> bool:
        return await _compat_embeddings.probe_embeddings(self)

    # -- modality & context probes, model listing (_compat_discovery) ---------

    async def probe_image_input(self) -> bool:
        return await self._probe_modality("vision")

    async def probe_audio_input(self) -> bool:
        return await self._probe_modality("audio")

    async def _probe_modality(self, modality: str) -> bool:
        return await _compat_discovery.probe_modality(self, modality)

    async def context_window(self) -> int | None:
        return await _compat_discovery.context_window(self)

    async def _ctx_llama_cpp(self, client: httpx.AsyncClient) -> int | None:
        return await _compat_discovery.ctx_llama_cpp(self, client)

    async def _answers_as_llama_cpp(self) -> bool:
        if self._llama_cpp is None:
            try:
                await self._ctx_llama_cpp(self._client())
            except (httpx.HTTPError, ValueError):
                log.debug("could not tell whether %s is llama.cpp", self._base_url)
        return self._llama_cpp is True

    async def _ctx_vllm(self, client: httpx.AsyncClient) -> int | None:
        return await _compat_discovery.ctx_vllm(self, client)

    async def _ctx_ollama(self, client: httpx.AsyncClient) -> int | None:
        return await _compat_discovery.ctx_ollama(self, client)

    async def list_models(self) -> list[str]:
        return await _compat_discovery.list_models(self)
