"""Provider registry — what subscriptions / services this driver can wrap.

A *provider* is the user-facing identity ("OpenAI", "xAI", "Claude
(Pro/Max)", "OpenRouter", "Local — Ollama"). An *engine* is the
protocol-level adapter (HTTP, CLI subprocess) — see `engines/`.
Many providers share one engine; this registry is where they're paired
up.

Adding a new OpenAI-compatible provider = one entry below. Adding a
new wire protocol = one new engine class + entries here that point at
it. Neither requires touching `config.py` or `app.py`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ._generated.models import BackendKind, ConfigField
from .engines.agy_cli import AgyCliEngine
from .engines.claude_code_cli import ClaudeCodeCliEngine
from .engines.codex_cli import CodexCliEngine
from .engines.elevenlabs_http import ElevenLabsHttpEngine
from .engines.gemini_api import DEFAULT_BASE_URL as GEMINI_BASE_URL
from .engines.gemini_api import GeminiApiEngine
from .engines.gemini_cli import GeminiCliEngine
from .engines.openai_compat_http import (
    OPENAI_FIXED_TEMPERATURE_PATTERN,
    OpenAiCompatibleHttpEngine,
)
from .engines.strata_http import StrataHttpEngine
from .engines.systemone_http import SystemOneHttpEngine


@dataclass(frozen=True)
class Provider:
    """One row of the registry — what shows up in the user's `provider` dropdown."""

    key: str
    """Stored as the `provider` config value. Stable, machine-friendly."""

    label: str
    """Shown in the UI dropdown — operator-facing language."""

    engine_class: Any
    """Which engine class talks to this provider's backend. Typed as
    `Any` rather than `type[BackendEngine]` because Python Protocol
    classes are invariant in `type[]` and concrete engine classes
    don't unify under a single Protocol subtype — runtime correctness
    is enforced by the engines all implementing the protocol shape."""

    engine_kwargs: dict[str, Any] = field(default_factory=dict)
    """Provider-specific kwargs forwarded to `engine_class.from_config(get, **engine_kwargs)`."""

    extra_field_specs: list[ConfigField] = field(default_factory=list)
    """Extra config fields specific to this single provider (e.g. the custom
    provider needs a user-supplied `baseUrl` — most providers don't)."""


# Which backend the custom provider fronts. Two fields, and which one is
# set decides how the backend is addressed — `runtimeName` wins when both
# are. Shown only for the custom provider: for named providers the URL is
# implicit in the registry entry, and a cloud API is not a runtime we
# supervise. Defined here so a future "BYO compat URL" variant could
# reuse the same declarations.
def _custom_backend_fields() -> list[ConfigField]:
    from ._generated.models import ConfigFieldShowWhen, ConfigValueType

    # Shared by both BYO providers: the chat one and the System One one.
    # Defined once and attached to one registry entry, because
    # `collect_extra_field_specs` unions the lists and two providers
    # each declaring `baseUrl` would be two fields with one key.
    only_custom = ConfigFieldShowWhen(
        key="provider", equals=["openai_compat_custom", "systemone_custom"]
    )
    return [
        ConfigField(
            key="wireDialect",
            label="Wire protocol",
            description=(
                "Choose the provider protocol when this address is a proxy. Auto recognizes "
                "exact OpenAI hosts; other addresses use the compatible-server protocol."
            ),
            category="adapter",
            valueType=ConfigValueType.enum,
            default="auto",
            enumValues=["auto", "compatible", "openai", "openrouter", "ollama", "lmstudio"],
            requiresRestart=True,
            showWhen=ConfigFieldShowWhen(key="provider", equals=["openai_compat_custom"]),
        ),
        ConfigField(
            key="runtimeName",
            label="Supervised runtime",
            description=(
                "The engine runtime this driver fronts, by the name it has on the "
                "agent.\n\n"
                "The driver looks the name up on the agent whenever it starts, so it "
                "follows the runtime if the agent moves its port; a typed URL would "
                "not. It wins over `baseUrl` when both are set. Leave it empty for a "
                "backend this install does not supervise."
            ),
            category="adapter",
            valueType=ConfigValueType.runtime_name,
            requiresRestart=True,
            showWhen=only_custom,
        ),
        ConfigField(
            key="baseUrl",
            label="Base URL",
            description=(
                "The address of an endpoint this install does not supervise, such "
                "as a remote LM Studio.\n\n"
                "For example `https://my-vllm.example.com`, or any self-hosted server. "
                "The driver adds the protocol's own path: `/v1/chat/completions` for "
                "an OpenAI-compatible server, `/v1/systemone` for a System One "
                "decision server. Ignored when `runtimeName` is set; one of the two is "
                "required."
            ),
            category="adapter",
            valueType=ConfigValueType.url,
            requiresRestart=True,
            showWhen=only_custom,
        ),
    ]


# Future xAI fixed-temperature pattern lives here for symmetry — Grok
# models that reject temperature would land here. Empty for now since
# Grok-2 / 3 / 4 all support temperature; revisit if xAI ships a
# reasoning-only variant that doesn't.
_XAI_FIXED_TEMPERATURE_PATTERN: re.Pattern[str] | None = None

# Provider registry. The dict order is the order entries appear in the
# UI dropdown — group personal-subscription engines first, then OpenAI
# proper, then OpenAI-compatible third-party providers, then local
# options, then the BYO escape hatch.
PROVIDERS: dict[str, Provider] = {
    "strata_local": Provider(
        key="strata_local",
        label="Strata (experimental)",
        engine_class=StrataHttpEngine,
        engine_kwargs={
            # No default: a Strata driver fronts the runtime it is named
            # for (`runtimeName`), or a `baseUrl`. Missing, every Strata
            # driver came up degraded and nothing reached Strata through
            # the gateway (2026-10-10, Troy's live install).
            "default_base_url": None,
            "backend_kind": BackendKind.openai_compat_http,
            "dialect": "compatible",
            "auth_required": False,
            "filter_models": False,
            "fixed_temperature_pattern": None,
        },
        extra_field_specs=_custom_backend_fields(),
    ),
    "claude_subscription": Provider(
        key="claude_subscription",
        label="Claude (Pro/Max subscription via Claude Code CLI)",
        engine_class=ClaudeCodeCliEngine,
    ),
    "chatgpt_subscription": Provider(
        key="chatgpt_subscription",
        label="ChatGPT (subscription via Codex CLI)",
        engine_class=CodexCliEngine,
    ),
    "antigravity_subscription": Provider(
        key="antigravity_subscription",
        label="Antigravity (subscription via agy CLI)",
        engine_class=AgyCliEngine,
    ),
    "gemini_cli_subscription": Provider(
        key="gemini_cli_subscription",
        label="Gemini (subscription via Gemini CLI)",
        engine_class=GeminiCliEngine,
    ),
    "openai": Provider(
        key="openai",
        label="OpenAI API",
        engine_class=OpenAiCompatibleHttpEngine,
        engine_kwargs={
            "dialect": "openai",
            "default_base_url": "https://api.openai.com",
            "fixed_temperature_pattern": OPENAI_FIXED_TEMPERATURE_PATTERN,
            "backend_kind": BackendKind.openai_api,
            "catalogue_source": "openai",
        },
    ),
    "xai": Provider(
        key="xai",
        label="xAI (Grok)",
        engine_class=OpenAiCompatibleHttpEngine,
        engine_kwargs={
            "dialect": "compatible",
            "default_base_url": "https://api.x.ai",
            "fixed_temperature_pattern": _XAI_FIXED_TEMPERATURE_PATTERN,
            "backend_kind": BackendKind.openai_compat_http,
            "catalogue_source": "openai",
        },
    ),
    "openrouter": Provider(
        key="openrouter",
        label="OpenRouter",
        engine_class=OpenAiCompatibleHttpEngine,
        engine_kwargs={
            "dialect": "openrouter",
            "default_base_url": "https://openrouter.ai/api",
            # OpenRouter proxies many providers — we don't try to
            # second-guess which models are temp-tunable here. If a
            # specific underlying model rejects temperature, the
            # request just 400s and the new error-propagation surfaces
            # the upstream message clearly.
            "fixed_temperature_pattern": None,
            "backend_kind": BackendKind.openai_compat_http,
            # An account reads OpenRouter's own catalogue, which says per
            # model what it takes and accepts (P1-3) -- so the chat-name
            # heuristic has nothing to add, and applied to the model
            # dropdown it hid every `openai/`, `anthropic/` and `google/`
            # model, since OpenRouter's ids lead with the vendor.
            "filter_models": False,
            "catalogue_source": "openrouter",
            "require_parameters": True,
        },
    ),
    "minimax": Provider(
        key="minimax",
        label="MiniMax",
        engine_class=OpenAiCompatibleHttpEngine,
        engine_kwargs={
            "dialect": "compatible",
            "default_base_url": "https://api.minimax.io",
            "fixed_temperature_pattern": None,
            "backend_kind": BackendKind.openai_compat_http,
            "catalogue_source": "openai",
        },
    ),
    "ollama_local": Provider(
        key="ollama_local",
        label="Local — Ollama",
        engine_class=OpenAiCompatibleHttpEngine,
        engine_kwargs={
            "dialect": "ollama",
            "default_base_url": "http://127.0.0.1:11434",
            "fixed_temperature_pattern": None,
            "backend_kind": BackendKind.openai_compat_http,
            # Ollama doesn't require auth on its local endpoint; the
            # apiKey field exists but is optional. Without this flag,
            # engine construction fails on a blank key even though the
            # request would have worked.
            "auth_required": False,
            # Ollama only lists what the operator pulled. Disable the
            # chat-prefix heuristic — model ids like
            # `huihui_ai/dolphin3-abliterated:...` don't match it and
            # would be invisibly hidden from the dropdown.
            "filter_models": False,
            # `/api/show` names each pulled model's capabilities.
            "catalogue_source": "ollama",
        },
    ),
    "lmstudio_local": Provider(
        key="lmstudio_local",
        label="Local — LM Studio",
        engine_class=OpenAiCompatibleHttpEngine,
        engine_kwargs={
            "dialect": "lmstudio",
            "default_base_url": "http://127.0.0.1:1234",
            "fixed_temperature_pattern": None,
            "backend_kind": BackendKind.openai_compat_http,
            "auth_required": False,
            "filter_models": False,
            "catalogue_source": "lmstudio",
        },
    ),
    "openai_compat_custom": Provider(
        key="openai_compat_custom",
        label="Custom OpenAI-compatible URL",
        engine_class=OpenAiCompatibleHttpEngine,
        engine_kwargs={
            "dialect": "auto",
            # No default — user must supply baseUrl.
            "default_base_url": None,
            "fixed_temperature_pattern": None,
            "backend_kind": BackendKind.openai_compat_http,
            # A custom URL is at least as likely to be a local engine
            # with no auth (llama-server, vLLM) as a hosted service, and
            # this is the provider a driver uses to front a runtime the
            # agent supervises — the control plane's headline case.
            # Requiring a key there would mean typing a fake one to
            # reach a model on your own machine. When the endpoint does
            # want a key and none was set, the upstream 401 propagates
            # with its own message, which beats refusing to construct.
            "auth_required": False,
            # And don't second-guess what the endpoint serves: a local
            # runtime's model id is its alias, which defaults to the
            # model's own filename and generally will not match a
            # chat-model prefix heuristic. The operator chose the URL.
            "filter_models": False,
            # The OpenAI `/v1/models` shape: a `llama-server` in router
            # mode, a vLLM, any server that lists what it holds.
            "catalogue_source": "openai",
        },
        extra_field_specs=_custom_backend_fields(),
    ),
    "elevenlabs": Provider(
        key="elevenlabs",
        label="ElevenLabs (speech)",
        engine_class=ElevenLabsHttpEngine,
        engine_kwargs={
            "default_base_url": "https://api.elevenlabs.io",
            "auth_required": True,
        },
    ),
    "gemini": Provider(
        key="gemini",
        label="Google Gemini API",
        engine_class=GeminiApiEngine,
        engine_kwargs={
            "default_base_url": GEMINI_BASE_URL,
            "auth_required": True,
        },
    ),
    "typesafe": Provider(
        key="typesafe",
        label="TypeSafe (hosted Jev)",
        engine_class=SystemOneHttpEngine,
        engine_kwargs={
            "default_base_url": "https://api.typesafe.ai",
            # The hosted provider requires a key; constructing without
            # one would only defer the refusal to the first request.
            "auth_required": True,
        },
    ),
    "openrouter_systemone": Provider(
        key="openrouter_systemone",
        label="OpenRouter (hosted Jev)",
        engine_class=SystemOneHttpEngine,
        engine_kwargs={
            # OpenRouter serves the same pinned protocol at
            # `/api/v1/systemone`; the engine appends `/v1/systemone`.
            # Jev's id there is `typesafe/jev-1.13` (`upstreamModelId`).
            "default_base_url": "https://openrouter.ai/api",
            "auth_required": True,
            "backend_kind": BackendKind.systemone_http,
            # Ask OpenRouter not to re-route a decision to another host
            # behind our back. Honouring it is OpenRouter's responsibility.
            "provider_preferences": {"allow_fallbacks": False},
        },
    ),
    "systemone_custom": Provider(
        key="systemone_custom",
        label="Custom System One URL (Kev, or another decision server)",
        engine_class=SystemOneHttpEngine,
        engine_kwargs={
            # No default — a supervised Kev runtime arrives by
            # `runtimeName`, anything else by `baseUrl`.
            "default_base_url": None,
            # A local decision server (Kev binds loopback with no auth,
            # by upstream's own design) is the headline case; a key, if
            # the endpoint wants one, still rides `apiKey`.
            "auth_required": False,
        },
    ),
}


def providers_using(engine_class: Any) -> list[str]:
    """Return the provider keys that route to a given engine class.

    Used by the schema builder to compute `showWhen` predicates — an
    engine's config fields are visible only when the selected provider
    is in this list.
    """
    return [p.key for p in PROVIDERS.values() if p.engine_class is engine_class]


def collect_extra_field_specs() -> list[ConfigField]:
    """Provider-specific config fields (the union across all providers).
    Each carries its own `showWhen` so the UI hides what's irrelevant."""
    out: list[ConfigField] = []
    for provider in PROVIDERS.values():
        out.extend(provider.extra_field_specs)
    return out


def get_provider(key: str) -> Provider:
    """Look up a provider by key, raising KeyError with a helpful list
    on unknown keys."""
    try:
        return PROVIDERS[key]
    except KeyError as e:
        valid = ", ".join(PROVIDERS.keys())
        raise KeyError(f"unknown provider {key!r}; valid: {valid}") from e
