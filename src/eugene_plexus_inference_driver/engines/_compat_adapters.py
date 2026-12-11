"""A runtime's LoRA adapters, each its own model on its companion (row 61).

The agent tells the companion each adapter's name and the file the engine
loaded it from (`adapters`, `<name>\\t<path>`). The companion lists
`<model id>:<name>` for each adapter its engine holds, and applies one to a
request for that id alone:

* **llama-server** is started with `--lora <path>` for each, in order, and
  `--lora-init-without-apply`, and lists them on `GET /lora-adapters` as
  `[{id, path, scale}]`. Every request names every adapter the engine
  lists, with its scale: 1 for the adapter asked for and 0 for each other
  one, so the base model's own traffic never gets an adapter. A shorter list
  is not enough: llama-server keeps its own scale for an adapter a request
  leaves out, and the release the agent installs lists (and applies) 1.0
  even under `--lora-init-without-apply`; `lora: []` gets every adapter.
* **vLLM** is started with `--lora-modules <name>=<path>` and serves each
  adapter under its name (`GET /v1/models`). A request names it as `model`.

Which of the two answers is read off the engine: llama-server has
`/lora-adapters`, vLLM does not.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx

from .._generated.models import DriverModel
from ._subprocess import CliError

if TYPE_CHECKING:
    from .openai_compat_http import OpenAiCompatibleHttpEngine

log = logging.getLogger(__name__)

#: How long what vLLM said it serves is kept, and how soon an engine that
#: did not answer is asked again.
_REREAD_SECONDS = 30.0
_READ_TIMEOUT = httpx.Timeout(5.0, connect=2.0)

LLAMA = "llama"
VLLM = "vllm"


def parse_adapters(value: object) -> dict[str, str]:
    """`adapters` as `{name: path}`, in order. An entry is the name, a tab
    and the file; one that does not parse is left out and logged."""
    out: dict[str, str] = {}
    if not isinstance(value, list):
        return out
    for entry in value:
        name, tab, path = str(entry).partition("\t")
        if not tab or not name.strip() or not path.strip():
            log.warning("adapters entry %r is not `<name>\\t<file>`; left out", entry)
            continue
        out[name.strip()] = path.strip()
    return out


def _last_part(path: str) -> str:
    return path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


@dataclass
class AdapterState:
    """What the engine said it holds, when it was asked."""

    mode: str
    #: llama-server's id for each declared adapter it lists, by name.
    ids: dict[str, int] = field(default_factory=dict)
    #: The declared adapters the engine holds.
    held: list[str] = field(default_factory=list)
    #: Every id llama-server lists, declared or not, in its order.
    every: list[int] = field(default_factory=list)
    read_at: float = 0.0


def adapter_of(engine: OpenAiCompatibleHttpEngine, requested: str | None) -> str | None:
    """The adapter a request for `requested` names, or None for the base."""
    base = engine.model_id
    if not requested or not base or not engine.adapters:
        return None
    prefix = f"{base}:"
    if requested.startswith(prefix) and requested[len(prefix) :] in engine.adapters:
        return requested[len(prefix) :]
    return None


async def read(engine: OpenAiCompatibleHttpEngine, *, force: bool = False) -> AdapterState | None:
    """Ask the engine which adapters it holds. None when it did not answer.

    A llama-server read is kept for the life of this process: its ids are
    its `--lora` order, which changes only with a restart that the agent
    pairs with this companion's own. vLLM's is read again after a while."""
    state = engine._adapter_state
    now = time.perf_counter()
    if (
        state is not None
        and not force
        and (state.mode == LLAMA or now - state.read_at < _REREAD_SECONDS)
    ):
        return state
    client = engine._client()
    try:
        response = await client.get(
            "/lora-adapters", headers=engine._headers(), timeout=_READ_TIMEOUT
        )
        if response.is_success:
            listed = response.json()
            state = _llama_state(engine, listed if isinstance(listed, list) else [], now)
        else:
            models = await client.get(
                "/v1/models", headers=engine._headers(), timeout=_READ_TIMEOUT
            )
            if not models.is_success:
                return None
            data = models.json().get("data") if isinstance(models.json(), dict) else None
            served = {str(item.get("id")) for item in data or [] if isinstance(item, dict)}
            held = [name for name in engine.adapters if name in served]
            state = AdapterState(mode=VLLM, held=held, read_at=now)
    except (httpx.HTTPError, ValueError) as e:
        log.debug("adapter read from %s failed: %s", engine._base_url, e)
        return None
    engine._adapter_state = state
    return state


def _llama_state(engine: OpenAiCompatibleHttpEngine, listed: list[Any], now: float) -> AdapterState:
    ids: dict[str, int] = {}
    by_path: dict[str, int] = {}
    by_name: dict[str, int] = {}
    every: list[int] = []
    for item in listed:
        if not isinstance(item, dict):
            continue
        ident, path = item.get("id"), item.get("path")
        if isinstance(ident, int) and not isinstance(ident, bool):
            if ident not in every:
                every.append(ident)
            if isinstance(path, str):
                by_path.setdefault(path, ident)
                by_name.setdefault(_last_part(path), ident)
    for name, path in engine.adapters.items():
        found = by_path.get(path)
        if found is None:
            found = by_name.get(_last_part(path))
        if found is not None:
            ids[name] = found
    return AdapterState(mode=LLAMA, ids=ids, held=list(ids), every=every, read_at=now)


async def models(engine: OpenAiCompatibleHttpEngine, base: DriverModel) -> list[DriverModel]:
    """One entry per adapter: those the engine holds, or every declared one
    while the engine does not answer (a stopped runtime can be woken for
    one). Only a chat model's adapters, which serve chat and completion."""
    if not engine.adapters or "chat" not in base.surfaces:
        return []
    state = await read(engine)
    names = list(engine.adapters) if state is None else state.held
    surfaces = [s for s in base.surfaces if s in ("chat", "completion")]
    return [
        base.model_copy(
            update={
                "id": f"{base.id}:{name}",
                "adapter": name,
                "upstreamId": None,
                "surfaces": list(surfaces),
            },
            deep=True,
        )
        for name in names
    ]


async def apply(
    engine: OpenAiCompatibleHttpEngine, adapter: str | None, payload: dict[str, Any]
) -> None:
    """Set `payload` for its adapter, or for the base model with every adapter
    at 0. Refuses, before the engine is asked, an adapter it does not hold:
    the base model must never answer a request for an adapter."""
    if not engine.adapters:
        return
    state = await read(engine)
    if state is None or (adapter is not None and adapter not in state.held):
        state = await read(engine, force=True)
    if state is None:
        if adapter is None:
            # Nothing to name: an engine that does not answer this read will
            # not answer the request either, and its failure is the cause.
            return
        raise CliError(
            f"The engine did not say which adapters it holds, so {adapter} was not applied. "
            "Try again when the model has started.",
            upstream_status=503,
        )
    if adapter is not None and adapter not in state.held:
        raise CliError(
            f"The engine does not hold the adapter {adapter}. Start the model again to load it.",
            upstream_status=404,
        )
    if state.mode == VLLM:
        if adapter is not None:
            payload["model"] = adapter
        return
    payload["model"] = engine._upstream_model_id or payload.get("model")
    chosen = state.ids.get(adapter) if adapter is not None else None
    payload["lora"] = [
        {"id": ident, "scale": 1.0 if ident == chosen else 0.0} for ident in state.every
    ]
