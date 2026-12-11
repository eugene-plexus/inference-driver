"""Wire payload shaping, tool-gap rules, message translation, and response helpers
for `OpenAiCompatibleHttpEngine`.

Internal module composed by `engines/openai_compat_http.py`. All tested symbols
are re-exported from `openai_compat_http` for backward compatibility.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx

from .._generated.models import (
    ChatAnnotation,
    ChatLogprobs,
    DriverModel,
    FinishReason,
    Function1,
    FunctionCall,
    GenerateRequest,
    NamedToolChoice,
    ReasoningEffort,
    SettingNotHonoured,
    Tool,
    ToolCall,
    ToolCallDelta,
    ToolChoice,
    Usage,
)
from ..images import content_wire
from . import dialects
from ._catalogue import TOOL_SETTINGS
from ._redact import redact
from ._subprocess import BackendTimeout, CliError
from .base import TOOL_COMPANION_SETTINGS, refuse_unsupported_settings

if TYPE_CHECKING:
    from .openai_compat_http import OpenAiCompatibleHttpEngine

COMPAT_LOGGER_NAME = "eugene_plexus_inference_driver.engines.openai_compat_http"
log = logging.getLogger(COMPAT_LOGGER_NAME)

#: Per-request fields that `mlx_lm.server` interprets as dynamic local-path or
#: HuggingFace Hub loads (inference-driver#15). Never forwarded upstream.
_FORBIDDEN_UPSTREAM_FIELDS = frozenset({"adapters", "draft_model"})


def _sanitize_upstream_payload(
    payload: dict[str, Any], *, upstream_model: str | None = None
) -> dict[str, Any]:
    """Strip forbidden dynamic-load fields and pin `model` to the configured
    upstream identifier at the wire boundary (inference-driver#15)."""
    for forbidden in _FORBIDDEN_UPSTREAM_FIELDS:
        payload.pop(forbidden, None)
    if upstream_model is not None:
        payload["model"] = upstream_model
    return payload


_IMAGE_ERROR_HINT = (
    "Image request refused by the backend. Check the loaded vision model/projector "
    "and available context; try a smaller image or shorter conversation. "
    "Upstream body omitted to protect attachment data."
)
_AUDIO_ERROR_HINT = (
    "Audio request refused by the backend. Check that the model takes audio input and "
    "the clip's format; try a shorter clip or conversation. "
    "Upstream body omitted to protect attachment data."
)
_FILE_ERROR_HINT = (
    "File request refused by the backend. Check that the model reads PDFs; try a smaller "
    "file or shorter conversation. Upstream body omitted to protect attachment data."
)


def _attachment_hint(kinds: frozenset[str]) -> str | None:
    """What to say instead of an upstream error body that may echo an attachment."""
    if "image" in kinds:
        return _IMAGE_ERROR_HINT
    if "audio" in kinds:
        return _AUDIO_ERROR_HINT
    if "file" in kinds:
        return _FILE_ERROR_HINT
    return None


# The answers that mean "this server has no such endpoint", as opposed to
# "not now". Only these settle that a backend is not `llama-server`.
_NO_SUCH_PATH = frozenset({404, 405, 410, 501})

# The answers that mean "not now", which say nothing about what the backend
# can do. `llama-server` answers 503 ("Loading model") until its model is in
# memory, and the agent starts a runtime's driver beside the engine and not
# after it, so the driver's first look at the backend usually lands in that
# window: measured 2026-10-11 (MR3), an embedding model that took a few
# seconds to load was listed as chat for the driver's whole life.
_NOT_NOW = frozenset({408, 425, 429, 502, 503, 504})


def _only_or_named(
    entries: list[dict[str, Any]], model_id: str, *, keys: tuple[str, ...]
) -> dict[str, Any] | None:
    """The entry describing `model_id`, or the sole entry if there is one.

    Matching by name first matters when a server hosts several models:
    taking the first card would report one model's window for another,
    and a window that is wrong is worse than one that is missing. The
    single-entry fallback covers the servers that do not echo the id we
    configured in the form we configured it.
    """
    named = [e for e in entries if any(e.get(k) == model_id for k in keys)]
    if named:
        return named[0]
    return entries[0] if len(entries) == 1 else None


# Models whose `temperature` is not tunable: OpenAI's o-series rejects
# the parameter outright, and the gpt-5 family schema-accepts it but
# errors on any value other than the default. Sending it is a 400, so
# the adapter drops it and warns rather than refusing the model.
OPENAI_FIXED_TEMPERATURE_PATTERN: re.Pattern[str] = re.compile(
    r"^(?:o\d+|gpt-[5-9])(?:[-.]|$)",
    re.IGNORECASE,
)

# GPT-6 models that take tools on OpenAI's Responses API only ("Using
# GPT-6", 2026-10-03). This engine speaks Chat Completions, so on OpenAI's
# own endpoint they are not offered as tool-capable.
_RESPONSES_ONLY_TOOLS: re.Pattern[str] = re.compile(
    r"^(?:gpt-6-astra|gpt-6\.1-sol)(?:[-.]|$)",
    re.IGNORECASE,
)

# The settings that only mean something with tools.
_CHAT_TOOL_SETTINGS = TOOL_SETTINGS

# The two that ride with tools.
_TOOL_COMPANIONS = frozenset(TOOL_COMPANION_SETTINGS)


#: What a backend that does not read each tool setting leaves unhonoured, by value, in
#: the order `capabilities.settingsNotHonoured` lists them (`unread_tool_settings`).
_UNREAD_TOOL_SETTINGS: tuple[tuple[str, tuple[str | bool, ...]], ...] = (
    ("toolChoice", ("required", "function")),
    ("parallelToolCalls", (False,)),
)

#: The same for a tool setting an OpenRouter model's listing leaves out
#: (`unlisted_tool_settings`), with **`none` named as well**.
_UNLISTED_TOOL_SETTINGS: tuple[tuple[str, tuple[str | bool, ...]], ...] = (
    ("toolChoice", ("none", "required", "function")),
    ("parallelToolCalls", (False,)),
)

#: Why a tool setting an OpenRouter model's listing leaves out is not sent, in the one set of
#: words the log and the docstrings use.
NOT_DELIVERED = (
    "not delivered: OpenRouter lists no provider of this model that takes it, and Eugene asks "
    "OpenRouter only for providers that take every parameter it sends (require_parameters)"
)


def _gaps_in(
    table: tuple[tuple[str, tuple[str | bool, ...]], ...], only: Collection[str] | None
) -> list[SettingNotHonoured]:
    """A fresh list of the gaps in `table`, for the settings in `only` (all when None): the
    models are mutable, so nobody holding one can change what the next is told."""
    return [
        SettingNotHonoured(setting=setting, values=list(values))
        for setting, values in table
        if only is None or setting in only
    ]


def unread_tool_settings(only: Collection[str] | None = None) -> list[SettingNotHonoured]:
    """What a backend that never reads `tool_choice` or `parallel_tool_calls` does
    not honour, by value: `capabilities.settingsNotHonoured` (2026-10-12,
    `docs/design/tools-assumed.md`). `only` limits it to those settings, for a
    backend that reads one and not the other."""
    return _gaps_in(_UNREAD_TOOL_SETTINGS, only)


def unlisted_tool_settings(listed: Collection[str]) -> list[SettingNotHonoured]:
    """What an OpenRouter model's own listing leaves out of its tool settings, named as
    `capabilities.settingsNotHonoured` names a gap."""
    names = set(listed)
    if "tools" not in names:
        return []
    return _gaps_in(_UNLISTED_TOOL_SETTINGS, _TOOL_COMPANIONS - names)


def _contract_value(request: GenerateRequest, setting: str) -> str | bool | None:
    """The value of one of this request's settings as `SettingNotHonoured` spells
    it: a `toolChoice` is its mode (`function` for a named one), a boolean is itself."""
    value = getattr(request, setting, None)
    if setting == "toolChoice":
        if isinstance(value, NamedToolChoice):
            return "function"
        return str(value.value) if isinstance(value, ToolChoice) else None
    return value if isinstance(value, bool | str) else None


@dataclass(frozen=True)
class _ToolsOff:
    """A model whose tools the backend refused, in its own words (`_learn_tools_refused`)."""

    #: The backend's message on its own, without the JSON around it.
    words: str
    #: What the backend is asked for, to ask it again (`_tools_answered`).
    upstream: str


@dataclass(frozen=True)
class _Target:
    """The model one request is for: what callers see, what the backend is
    asked for, and the one per-model fact the payload shaping reads."""

    id: str
    upstream: str
    temperature_fixed: bool
    #: The account's catalogue entry; None for a single-model driver.
    entry: DriverModel | None = None
    #: Row 61: the runtime's LoRA adapter this request applies, by name.
    adapter: str | None = None


_NON_CHAT_PREFIXES = (
    "text-embedding-",
    "text-similarity-",
    "text-search-",
    "code-search-",
    "dall-e-",
    "whisper-",
    "tts-",
    "omni-moderation-",
    "babbage",
    "davinci",
    "ada-",
    "curie-",
    "computer-use-",
    "codex-",  # the standalone Codex models — different surface from chatgpt_subscription
)

_CHAT_MODEL_PREFIXES = (
    "gpt-",
    "chatgpt-",
    "claude-",
    "llama",
    "mistral",
    "qwen",
    "deepseek",
    "grok",
    "abab",  # MiniMax
)

_O_SERIES_RE = re.compile(r"^o\d+(?:[-.]|$)", re.IGNORECASE)


def _is_plausible_chat_model(model_id: str) -> bool:
    lowered = model_id.lower()
    if lowered.startswith(_NON_CHAT_PREFIXES):
        return False
    if "embedding" in lowered or "moderation" in lowered:
        return False
    if "audio" in lowered or "realtime" in lowered or "transcribe" in lowered or "tts" in lowered:
        return False
    if "image" in lowered or "vision-preview" in lowered:
        return False
    return lowered.startswith(_CHAT_MODEL_PREFIXES) or bool(_O_SERIES_RE.match(lowered))


def classify_openai_model(model_id: str) -> list[str]:
    """Sort an id from OpenAI's own `/v1/models` into the surfaces it answers."""
    lowered = model_id.lower()
    if "embedding" in lowered or lowered.startswith(("text-similarity-", "text-search-")):
        return ["embeddings"]
    if "moderation" in lowered:
        return ["moderation"]
    if lowered.startswith("tts-") or "-tts" in lowered:
        return ["speech"]
    if lowered.startswith("whisper-"):
        return ["transcription", "translation"]
    if "transcribe" in lowered:
        return ["transcription"]
    if lowered.startswith(("dall-e-", "gpt-image-", "chatgpt-image-")):
        return ["image"]
    if lowered.startswith("sora"):
        return ["video"]
    return ["chat"] if _is_plausible_chat_model(model_id) else []


_FINISH_REASON_MAP = {
    "stop": FinishReason.stop,
    "length": FinishReason.length,
    "content_filter": FinishReason.content_filter,
    "tool_calls": FinishReason.tool_calls,
    "function_call": FinishReason.tool_calls,
}


def _max_tokens_field_for(base_url: str, catalogue_source: str = "openai") -> str:
    return dialects.select(None, base_url=base_url, catalogue=catalogue_source).max_tokens_field


def _is_openai_endpoint(base_url: str) -> bool:
    return dialects.is_openai_endpoint(base_url)


_LOCAL_ENGINE_SETTINGS = frozenset({"topK", "minP"})
_OLLAMA_DROPPED_SETTINGS = frozenset({"topK", "minP"})
_HOSTED_SETTINGS = frozenset(
    {"logprobs", "logitBias", "reasoningEffort", "verbosity", "prediction", "webSearchOptions"}
)
_HINTS: tuple[tuple[str, str], ...] = (
    ("promptCacheKey", "prompt_cache_key"),
    ("promptCacheRetention", "prompt_cache_retention"),
    ("serviceTier", "service_tier"),
    ("safetyIdentifier", "safety_identifier"),
)
_CACHE_CONTROL_MODELS = "anthropic/"
_FIXED_SAMPLER_SETTINGS = frozenset({"temperature", "topP", "frequencyPenalty", "presencePenalty"})

_ENGINE_SETTINGS: tuple[str, ...] = (
    "maxTokens",
    "temperature",
    "topP",
    "seed",
    "stop",
    "tools",
    "toolChoice",
    "responseFormat",
    "topK",
    "minP",
    "frequencyPenalty",
    "presencePenalty",
    "parallelToolCalls",
    "logprobs",
    "logitBias",
    "reasoningEffort",
    "verbosity",
    "prediction",
    "webSearchOptions",
)
_ALL_ENGINE_SETTINGS = frozenset(_ENGINE_SETTINGS)


def _float_or_none(value: float | None) -> float | None:
    return None if value is None else float(value)


def _logprobs_of(raw: Any) -> ChatLogprobs | None:
    """A choice's `logprobs`, OpenAI's shape, or None when absent/malformed."""
    if not isinstance(raw, dict) or not raw.get("content"):
        return None
    try:
        return ChatLogprobs.model_validate(raw)
    except ValueError:
        log.debug("openai_compat_http: logprobs in an unexpected shape (omitted)")
        return None


def _annotations_of(raw: Any) -> list[ChatAnnotation]:
    """The `url_citation` annotations on a message or delta."""
    out: list[ChatAnnotation] = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict) and item.get("type") == "url_citation":
            try:
                out.append(ChatAnnotation.model_validate(item))
            except ValueError:
                log.debug("openai_compat_http: a citation in an unexpected shape (omitted)")
    return out


def _reasoning_of(obj: dict[str, Any]) -> str | None:
    """A message's or delta's separately-reported reasoning, if any."""
    for key in ("reasoning_content", "reasoning"):
        value = obj.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _stop_sequence(choice: dict[str, Any], request: GenerateRequest) -> str | None:
    """Which requested stop string ended the answer, if the backend says."""
    reason = choice.get("stop_reason")
    if isinstance(reason, str) and request.stop and reason in request.stop:
        return reason
    return None


def _timed_out(exc: httpx.TimeoutException, limit_seconds: float, what: str) -> BackendTimeout:
    """The one failure whose cause we know exactly, said in words."""
    return BackendTimeout(
        f"openai_compat_http {what} did not answer within {limit_seconds:g}s "
        f"({type(exc).__name__}). The backend was still working, not broken: a large model "
        f"on CPU or a long answer can take minutes. Raise requestTimeoutSeconds on this "
        f"driver (and on the gateway, which holds the shorter deadline of the two).",
        limit_seconds=limit_seconds,
    )


def _stalled(stall_seconds: float, emitted_chars: int) -> BackendTimeout:
    """The backend WAS answering and went silent on an open socket."""
    return BackendTimeout(
        f"openai_compat_http stream went silent for {stall_seconds:g}s mid-answer, "
        f"after {emitted_chars} characters. The backend stopped producing tokens without "
        f"closing the stream or sending a finish reason. If this backend legitimately "
        f"pauses that long between tokens, raise streamStallSeconds on this driver "
        f"(0 disables the check).",
        limit_seconds=stall_seconds,
    )


def _redact(text: str) -> str:
    """Take credentials out of an upstream error body (see `_redact.redact`)."""
    return redact(text)


# --------------------------------------------------------------------------- #
# Message & tool-call wire translation
# --------------------------------------------------------------------------- #


def _to_openai_messages(
    messages: list[Any],
    *,
    send_reasoning: bool = True,
    reasoning_key: str = "reasoning_content",
    results_in_call_order: bool = False,
) -> list[dict[str, Any]]:
    """Map our Message[] to OpenAI chat-completions messages."""
    from .._generated.models import Role

    out: list[dict[str, Any]] = []
    for m in messages:
        role = getattr(m, "role", None)
        content = content_wire(getattr(m, "content", None))
        if role == Role.system:
            out.append({"role": "system", "content": content or ""})
        elif role == Role.user:
            out.append({"role": "user", "content": content or ""})
        elif role == Role.assistant:
            msg: dict[str, Any] = {"role": "assistant", "content": content}
            calls = getattr(m, "toolCalls", None)
            if calls:
                msg["tool_calls"] = [_tool_call_to_wire(c) for c in calls]
            reasoning = getattr(m, "reasoning", None)
            if send_reasoning and reasoning:
                msg[reasoning_key] = reasoning
            out.append(msg)
        elif role == Role.tool:
            out.append(
                {
                    "role": "tool",
                    "content": content or "",
                    "tool_call_id": getattr(m, "toolCallId", None) or "",
                }
            )
        else:
            out.append({"role": "user", "content": content or ""})
    return _results_in_call_order(out) if results_in_call_order else out


def _results_in_call_order(wire: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each run of `tool` messages after an assistant's calls, in call order."""
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(wire):
        message = wire[i]
        out.append(message)
        i += 1
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not calls:
            continue
        run_end = i
        while run_end < len(wire) and wire[run_end].get("role") == "tool":
            run_end += 1
        position = {call.get("id"): n for n, call in enumerate(calls) if call.get("id")}
        run = wire[i:run_end]
        run = sorted(run, key=lambda m: position.get(m.get("tool_call_id"), len(position)))
        out.extend(run)
        i = run_end
    return out


def _tool_call_to_wire(call: Any) -> dict[str, Any]:
    """One of our tool calls as OpenAI sends them back up."""
    if isinstance(call, dict):
        fn = call.get("function") or {}
        return {
            "id": call.get("id") or "",
            "type": "function",
            "function": {
                "name": (fn.get("name") if isinstance(fn, dict) else None) or "",
                "arguments": (fn.get("arguments") if isinstance(fn, dict) else None) or "",
            },
        }
    return {
        "id": getattr(call, "id", "") or "",
        "type": "function",
        "function": {
            "name": getattr(call.function, "name", "") or "",
            "arguments": getattr(call.function, "arguments", "") or "",
        },
    }


def _tool_call_deltas_from_wire(raw: Any) -> list[ToolCallDelta]:
    """One frame's worth of tool-call fragments, forwarded as-is."""
    if not isinstance(raw, list):
        return []
    out: list[ToolCallDelta] = []
    for position, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        raw_fn = item.get("function")
        fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else {}
        out.append(
            ToolCallDelta(
                index=int(index) if isinstance(index, int) else position,
                id=item.get("id"),
                type="function",
                function=Function1(name=fn.get("name"), arguments=fn.get("arguments"))
                if fn
                else None,
            )
        )
    return out


def _new_call_id() -> str:
    """`call_` and 24 hex digits, the shape OpenAI's ids have."""
    return f"call_{uuid.uuid4().hex[:24]}"


def _force_by_schema(payload: dict[str, Any], tool: Tool) -> None:
    """Ask llama-server for one tool's arguments as structured output."""
    for key in ("tools", "tool_choice", "parallel_tool_calls"):
        payload.pop(key, None)
    function = tool.function
    payload["response_format"] = {
        "type": "json_schema",
        "json_schema": {"name": function.name, "schema": function.parameters or {"type": "object"}},
    }
    about = f": {function.description}" if function.description else ""
    line = (
        f"Call the function `{function.name}` now{about}. "
        "Reply with its arguments only, as a JSON object."
    )
    messages: list[dict[str, Any]] = payload["messages"]
    if messages and messages[0].get("role") == "system":
        first = dict(messages[0])
        content = first.get("content")
        if isinstance(content, list):
            first["content"] = [*content, {"type": "text", "text": line}]
        else:
            first["content"] = f"{content}\n\n{line}" if content else line
        messages[0] = first
    else:
        messages.insert(0, {"role": "system", "content": line})


def _forced_call(tool: Tool, content: str | None, finish: str | None) -> ToolCall | None:
    """The call a forced answer makes, or None when it made none."""
    if finish == "length" or not isinstance(content, str):
        return None
    try:
        parsed = json.loads(content)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    return ToolCall(
        id=_new_call_id(),
        type="function",
        function=FunctionCall(name=tool.function.name, arguments=content.strip()),
    )


def _accumulate_tool_calls(parts: dict[int, dict[str, str]], raw: Any) -> None:
    """Fold one frame's fragments into the calls being assembled."""
    if not isinstance(raw, list):
        return
    for position, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        key = int(index) if isinstance(index, int) else position
        slot = parts.setdefault(key, {"id": "", "name": "", "arguments": ""})
        if item.get("id"):
            slot["id"] = str(item["id"])
        fn = item.get("function")
        if isinstance(fn, dict):
            if fn.get("name"):
                slot["name"] = str(fn["name"])
            if fn.get("arguments"):
                slot["arguments"] += str(fn["arguments"])


def _finish_tool_calls(parts: dict[int, dict[str, str]]) -> list[ToolCall]:
    """The assembled calls, in index order."""
    calls: list[ToolCall] = []
    for key in sorted(parts):
        slot = parts[key]
        if not slot.get("name"):
            continue
        calls.append(
            ToolCall(
                id=slot.get("id") or _new_call_id(),
                type="function",
                function=FunctionCall(name=slot["name"], arguments=slot.get("arguments") or ""),
            )
        )
    return calls


def _tool_calls_from_wire(raw: Any) -> list[ToolCall]:
    """Parse a backend's `tool_calls` array into our shape."""
    if not isinstance(raw, list):
        return []
    calls: list[ToolCall] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") or {}
        name = fn.get("name") if isinstance(fn, dict) else None
        if not name:
            continue
        args = fn.get("arguments") if isinstance(fn, dict) else None
        calls.append(
            ToolCall(
                id=str(item.get("id") or _new_call_id()),
                type="function",
                function=FunctionCall(name=str(name), arguments=str(args or "")),
            )
        )
    return calls


def _usage_from_envelope(usage: dict[str, Any]) -> Usage | None:
    if not usage:
        return None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    if prompt is None and completion is None:
        return None
    return Usage(
        promptTokens=prompt or 0,
        completionTokens=completion or 0,
        totalTokens=total if total is not None else (prompt or 0) + (completion or 0),
        cachedPromptTokens=_detail(usage, "prompt_tokens_details", "cached_tokens"),
        reasoningTokens=_detail(usage, "completion_tokens_details", "reasoning_tokens"),
    )


def _detail(usage: dict[str, Any], group: str, key: str) -> int | None:
    details = usage.get(group)
    value = details.get(key) if isinstance(details, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


# --------------------------------------------------------------------------- #
# Chat request payload shaping & served-model capability projection
# --------------------------------------------------------------------------- #


def served_view(engine: OpenAiCompatibleHttpEngine, model: DriverModel) -> DriverModel:
    """An account's model as it is SERVED: what this engine knows about its
    backend, laid over the provider's own listing."""
    caps = model.capabilities
    if caps is None:
        return model
    chat = "chat" in model.surfaces
    gaps = list(engine.settings_not_honoured()) if chat else []
    unlisted = (
        unlisted_tool_settings(caps.supportedSettings or [])
        if chat and engine._dialect.catalogue == "openrouter"
        else []
    )
    if engine._require_parameters:
        gaps += [gap for gap in unlisted if all(gap.setting != named.setting for named in gaps)]
    learned = model.id in engine._tools_refused
    off = learned or (chat and caps.toolCalling is False)
    caches = (
        chat
        and engine._carries_cache_control(model.upstreamId or model.id)
        and "cacheControl" not in (caps.supportedSettings or [])
    )
    if not gaps and not off and not unlisted and not caches:
        return model
    update: dict[str, Any] = {}
    if gaps:
        update["settingsNotHonoured"] = gaps
    if off or unlisted or caches:
        offered = list(caps.supportedSettings or [])
        offered += [gap.setting for gap in unlisted if gap.setting not in offered]
        if learned:
            update["toolCalling"] = False
        if off:
            offered = [s for s in offered if s != "tools"]
            offered += [s for s in TOOL_COMPANION_SETTINGS if s not in offered]
        if caches:
            offered.append("cacheControl")
        update["supportedSettings"] = offered
    return model.model_copy(update={"capabilities": caps.model_copy(update=update)})


def unsupported_settings(engine: OpenAiCompatibleHttpEngine, target: _Target) -> frozenset[str]:
    """What this backend cannot carry, whoever asks."""
    unsupported: set[str] = set()
    if target.temperature_fixed:
        unsupported |= _FIXED_SAMPLER_SETTINGS
    if engine._dialect.openai_parameters:
        unsupported |= _LOCAL_ENGINE_SETTINGS
    if engine._chat_tools_unavailable(target.upstream) or target.id in engine._tools_refused:
        unsupported.add("tools")
    if engine._dialect.catalogue == "ollama":
        unsupported |= _OLLAMA_DROPPED_SETTINGS
    caps = target.entry.capabilities if target.entry is not None else None
    listed_by_provider = engine._dialect.catalogue == "openrouter" and caps is not None
    if not engine._dialect.openai_parameters and not listed_by_provider:
        unsupported |= _HOSTED_SETTINGS
    if listed_by_provider and caps is not None:
        listed = set(caps.supportedSettings or [])
        unsupported |= _ALL_ENGINE_SETTINGS - listed
    if engine._effort_by_template():
        unsupported.discard("reasoningEffort")  # `none` is honoured; the rest are named
    return frozenset(unsupported)


def build_chat_payload(
    engine: OpenAiCompatibleHttpEngine,
    request: GenerateRequest,
    target: _Target,
    forced: Tool | None = None,
) -> dict[str, Any]:
    """The chat-completions body for this request.

    Shared by `generate` and `stream` so the two cannot drift on param shaping.
    `forced` is the tool a named `tool_choice` forces on llama-server (`_forced_tool`).
    """
    if request.toolChoice == ToolChoice.none and engine._none_is_given_as_no_tools(target):
        request = request.model_copy(
            update={"tools": None, "toolChoice": None, "parallelToolCalls": None}
        )
    unsupported = engine._unsupported_settings(target)
    asks_require_parameters = engine._asks_require_parameters(request)
    withheld = engine._withheld_settings(target, request)
    logprobs_held = target.temperature_fixed and request.reasoningEffort is not (
        ReasoningEffort.none
    )
    if logprobs_held and request.logprobs and "logprobs" in (request.callerSettings or []):
        raise CliError(
            f"logprobs: {target.id!r} returns log probabilities only with "
            "reasoning_effort set to none; set reasoning_effort to none, or remove "
            "logprobs.",
            upstream_status=400,
        )
    off_because = engine._tools_off_because(target)
    dropping_because = off_because if not request.tools else None
    if off_because is not None and request.tools:
        refuse_unsupported_settings(request, unsupported=_CHAT_TOOL_SETTINGS, because=off_because)
    refusable = (
        set(unsupported) - _TOOL_COMPANIONS if dropping_because is not None else set(unsupported)
    )
    if refusable:
        refuse_unsupported_settings(request, unsupported=refusable)
    messages = engine._messages_for(request)
    payload: dict[str, Any] = {
        "model": target.upstream,
        "messages": _to_openai_messages(
            messages,
            send_reasoning=engine._dialect.send_reasoning,
            reasoning_key=engine._dialect.reasoning_key,
            results_in_call_order=engine._dialect.results_in_call_order,
        ),
    }
    if request.maxTokens is not None:
        cap = engine._dialect.max_tokens_field
        payload[cap] = request.maxTokens
    for field, key, value in (
        ("temperature", "temperature", _float_or_none(request.temperature)),
        ("topP", "top_p", _float_or_none(request.topP)),
        ("seed", "seed", None if request.seed is None else int(request.seed)),
        ("stop", "stop", list(request.stop) if request.stop else None),
        ("topK", "top_k", request.topK),
        ("minP", "min_p", request.minP),
        ("frequencyPenalty", "frequency_penalty", request.frequencyPenalty),
        ("presencePenalty", "presence_penalty", request.presencePenalty),
        ("parallelToolCalls", "parallel_tool_calls", request.parallelToolCalls),
    ):
        if value is None:
            continue
        if dropping_because is not None and field in _TOOL_COMPANIONS:
            engine._warn_companion_dropped(key, target, dropping_because)
            continue
        if field in unsupported:
            engine._warn_dropped(key, target)
            continue
        if field in withheld:
            engine._warn_not_delivered(key, target)
            continue
        payload[key] = value
    if request.tools:
        payload["tools"] = [t.model_dump(mode="json", exclude_none=True) for t in request.tools]
    if request.toolChoice is not None and dropping_because is not None:
        engine._warn_companion_dropped("tool_choice", target, dropping_because)
    elif request.toolChoice is not None and "toolChoice" in withheld:
        engine._warn_not_delivered("tool_choice", target)
    elif request.toolChoice is not None:
        choice = request.toolChoice
        payload["tool_choice"] = (
            str(choice.value)
            if hasattr(choice, "value")
            else choice.model_dump(mode="json", exclude_none=True)
            if hasattr(choice, "model_dump")
            else choice
        )
    if request.responseFormat is not None:
        payload["response_format"] = request.responseFormat.model_dump(
            mode="json", by_alias=True, exclude_none=True
        )
    if asks_require_parameters:
        payload["provider"] = {"require_parameters": True}
    if request.logprobs is not None and logprobs_held:
        engine._warn_dropped("logprobs", target)
    elif request.logprobs is not None:
        payload["logprobs"] = request.logprobs
        if request.topLogprobs is not None:
            payload["top_logprobs"] = request.topLogprobs
    if request.logitBias is not None:
        payload["logit_bias"] = dict(request.logitBias)
    if request.reasoningEffort is not None:
        if engine._effort_by_template():
            if request.reasoningEffort is ReasoningEffort.none:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            else:
                engine._warn_dropped("reasoning_effort", target)
        elif "reasoningEffort" in unsupported:
            engine._warn_dropped("reasoning_effort", target)
        else:
            payload["reasoning_effort"] = request.reasoningEffort.value
    if request.verbosity is not None:
        payload["verbosity"] = request.verbosity.value
    if request.prediction is not None:
        payload["prediction"] = request.prediction.model_dump(mode="json", exclude_none=True)
    if request.webSearchOptions is not None:
        payload["web_search_options"] = request.webSearchOptions.model_dump(
            mode="json", exclude_none=True
        )
    for ours, theirs in _HINTS:
        value = getattr(request, ours)
        if value is None:
            continue
        if engine._dialect.openai_parameters:
            payload[theirs] = getattr(value, "value", value)
        else:
            engine._warn_dropped(theirs, target)
    if request.cacheControl is not None:
        if engine._carries_cache_control(target.upstream):
            payload["cache_control"] = {
                "type": "ephemeral",
                **({"ttl": request.cacheControl.ttl.value} if request.cacheControl.ttl else {}),
            }
        else:
            engine._warn_dropped("cache_control", target)
    if request.audioOutput is not None:
        payload["modalities"] = ["text", "audio"]
        payload["audio"] = {"voice": request.audioOutput.voice, "format": "pcm16"}
    if forced is not None:
        _force_by_schema(payload, forced)
    return payload
