"""Row 61: a runtime's LoRA adapters, each its own model on this driver.

A request for `<alias>:<adapter>` gets that adapter applied to it alone; a
request for the alias gets the base model, every adapter at scale 0. The
companion lists an adapter only while its engine holds it.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from eugene_plexus_inference_driver._generated.models import (
    BackendKind,
    GenerateRequest,
    Message,
    Role,
)
from eugene_plexus_inference_driver.engines._subprocess import CliError
from eugene_plexus_inference_driver.engines.base import ModelNotServed
from eugene_plexus_inference_driver.engines.openai_compat_http import OpenAiCompatibleHttpEngine
from eugene_plexus_inference_driver.routes.info import _single_model

BASE = "http://127.0.0.1:9"
POET = "D:/m/loras/poet.gguf"
PIRATE = "D:/m/loras/pirate.gguf"
#: One the engine loaded that no adapter entry names (a `--lora` in extra arguments).
OTHER = "D:/m/loras/other.gguf"

_ANSWER = {
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
    ],
    "model": "tiny",
}


def _engine(adapters: list[str] | None = None) -> OpenAiCompatibleHttpEngine:
    config = {
        "baseUrl": BASE,
        "modelId": "tiny",
        "adapters": adapters if adapters is not None else [f"poet\t{POET}", f"pirate\t{PIRATE}"],
    }
    return OpenAiCompatibleHttpEngine.from_config(
        config.get,
        default_base_url=None,
        fixed_temperature_pattern=None,
        backend_kind=BackendKind.openai_compat_http,
        auth_required=False,
    )


def _request(model: str | None) -> GenerateRequest:
    return GenerateRequest(model=model, messages=[Message(role=Role.user, content="hi")])


def _llama_lists(*paths: str) -> None:
    respx.get(f"{BASE}/lora-adapters").mock(
        return_value=httpx.Response(
            # The managed build lists 1.0 even under `--lora-init-without-apply`, and
            # applies it to a request that does not name every adapter (row 61).
            200,
            json=[{"id": i, "path": p, "scale": 1.0} for i, p in enumerate(paths)],
        )
    )


@respx.mock
async def test_the_request_names_its_adapter() -> None:
    """llama-server: the adapter by the id `/lora-adapters` gave it, at full
    strength, and every other adapter at 0."""
    _llama_lists(POET, PIRATE, OTHER)
    chat = respx.post(f"{BASE}/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_ANSWER)
    )
    engine = _engine()

    answer = await engine.generate(_request("tiny:pirate"))

    sent = json.loads(chat.calls[0].request.content)
    assert sent["lora"] == [
        {"id": 0, "scale": 0.0},
        {"id": 1, "scale": 1.0},
        {"id": 2, "scale": 0.0},
    ]
    assert answer.modelId == "tiny:pirate"


@respx.mock
async def test_the_base_model_gets_no_adapter() -> None:
    """Never silently applied to the base model's own traffic: every adapter
    is named at scale 0, whatever the engine's global scales are."""
    _llama_lists(POET, PIRATE, OTHER)
    chat = respx.post(f"{BASE}/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_ANSWER)
    )
    await _engine().generate(_request("tiny"))
    # An empty list keeps the engine's own scales, which apply the adapter.
    assert json.loads(chat.calls[0].request.content)["lora"] == [
        {"id": 0, "scale": 0.0},
        {"id": 1, "scale": 0.0},
        {"id": 2, "scale": 0.0},
    ]


@respx.mock
async def test_a_driver_without_adapters_sends_no_lora_field() -> None:
    chat = respx.post(f"{BASE}/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_ANSWER)
    )
    await _engine([]).generate(_request("tiny"))
    assert "lora" not in json.loads(chat.calls[0].request.content)


def test_an_adapter_it_does_not_hold_is_not_served() -> None:
    with pytest.raises(ModelNotServed):
        _engine().resolve_model("tiny:stranger")
    with pytest.raises(ModelNotServed):
        _engine().resolve_model("other:poet")


@respx.mock
async def test_an_adapter_the_engine_did_not_load_is_refused_not_answered_by_the_base() -> None:
    _llama_lists(POET)
    chat = respx.post(f"{BASE}/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_ANSWER)
    )
    with pytest.raises(CliError) as refused:
        await _engine().generate(_request("tiny:pirate"))
    assert "pirate" in str(refused.value)
    assert not chat.called


@respx.mock
async def test_vllm_is_asked_for_the_adapter_by_name() -> None:
    respx.get(f"{BASE}/lora-adapters").mock(return_value=httpx.Response(404))
    respx.get(f"{BASE}/v1/models").mock(
        return_value=httpx.Response(
            200, json={"data": [{"id": "tiny"}, {"id": "poet"}, {"id": "pirate"}]}
        )
    )
    chat = respx.post(f"{BASE}/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_ANSWER)
    )
    engine = _engine([f"poet\t{POET}", f"pirate\t{PIRATE}"])
    await engine.generate(_request("tiny:poet"))
    sent = json.loads(chat.calls[0].request.content)
    assert sent["model"] == "poet"
    assert "lora" not in sent


@respx.mock
async def test_each_adapter_the_engine_holds_is_listed_as_its_own_model() -> None:
    _llama_lists(POET)
    respx.get(f"{BASE}/props").mock(return_value=httpx.Response(200, json={}))
    respx.route().mock(return_value=httpx.Response(404))

    models = await _single_model(_engine())

    ids = [m.id for m in models]
    assert ids == ["tiny", "tiny:poet"]
    adapter = models[1]
    assert adapter.adapter == "poet"
    assert "chat" in adapter.surfaces


@respx.mock
async def test_a_stopped_engine_still_lists_what_it_will_hold() -> None:
    """So a request for an adapter can wake the runtime that holds it."""
    respx.route().mock(side_effect=httpx.ConnectError("refused"))
    models = await _single_model(_engine())
    assert [m.id for m in models] == ["tiny", "tiny:poet", "tiny:pirate"]
