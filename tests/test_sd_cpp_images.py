"""Row 67a: a companion that fronts stable-diffusion.cpp's `sd-server`.

The agent sets `imageModel` and `imageLoras` on the companion of an image
model's runtime. `/v1/info` then lists the `image` surface alone, with the
settings sd-server takes; `/v1/image` sends the prompt to its OpenAI-shaped
route with the runtime's LoRA stack in order; a person's own
`<sd_cpp_extra_args>` (settings and file paths, read without a resolver) is
refused before anything is sent. Row 67a-3's native route is in
`test_sd_cpp_native.py`.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx
import respx
from fastapi.testclient import TestClient

from eugene_plexus_inference_driver.app import create_app
from eugene_plexus_inference_driver.engines.openai_compat_http import parse_loras
from eugene_plexus_inference_driver.settings import Settings

SD = "http://127.0.0.1:18500"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _client(tmp_path: Path, **values: Any) -> TestClient:
    config = tmp_path / "flux-driver.yaml"
    config.write_text(
        json.dumps(
            {
                "provider": "openai_compat_custom",
                "baseUrl": SD,
                "modelId": "flux-2-klein",
                "imageModel": True,
                **values,
            }
        ),
        "utf-8",
    )
    return TestClient(create_app(settings=Settings(config_file=config)))


@respx.mock
def test_an_image_companion_lists_the_image_surface_alone(tmp_path: Path) -> None:
    probes = respx.route(host="127.0.0.1").mock(return_value=httpx.Response(404))
    with _client(tmp_path) as client:
        info = client.get("/v1/info").json()
    [model] = info["models"]
    assert model["id"] == "flux-2-klein"
    assert model["surfaces"] == ["image"]
    image = model["capabilities"]["image"]
    assert image["streaming"] is False
    assert image["mask"] is False
    assert image["maxReferences"] == 0
    assert image["sizeMultiple"] == 8
    assert image["outputFormats"] == ["png", "jpeg", "webp"]
    # It was not probed for chat, completion or embeddings: what it is was said.
    asked = {call.request.url.path for call in probes.calls}
    assert not asked & {"/v1/embeddings", "/v1/completions", "/v1/chat/completions", "/props"}


def _no_capabilities() -> None:
    """sd-server still loading: the listing falls back to what 67a-1 measured."""
    respx.get(f"{SD}/sdcpp/v1/capabilities").mock(return_value=httpx.Response(503))


@respx.mock
def test_a_stack_of_two_loras_reaches_sd_server_in_order(tmp_path: Path) -> None:
    _no_capabilities()
    sent: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200, json={"created": 1, "data": [{"b64_json": base64.b64encode(PNG).decode()}]}
        )

    respx.post(f"{SD}/v1/images/generations").mock(side_effect=answer)
    loras = ["0.8 /mnt/m/loras/ink.safetensors", "-0.3 /mnt/m/loras/no blur.safetensors"]
    with _client(tmp_path, imageLoras=loras) as client:
        response = client.post(
            "/v1/image",
            json={"model": "flux-2-klein", "prompt": "a lighthouse", "size": "512x512", "n": 1},
        )
    assert response.status_code == 200, response.text
    assert response.json()["images"][0]["mediaType"] == "image/png"
    [body] = sent
    prompt = body["prompt"]
    assert prompt.startswith("a lighthouse<sd_cpp_extra_args>")
    extra = json.loads(prompt.split("<sd_cpp_extra_args>")[1].split("</sd_cpp_extra_args>")[0])
    assert extra == {
        "lora": [
            {"path": "/mnt/m/loras/ink.safetensors", "multiplier": 0.8},
            {"path": "/mnt/m/loras/no blur.safetensors", "multiplier": -0.3},
        ]
    }
    assert body["size"] == "512x512" and body["n"] == 1


@respx.mock
def test_a_persons_own_extra_args_are_refused_unsent(tmp_path: Path) -> None:
    _no_capabilities()
    route = respx.post(f"{SD}/v1/images/generations").mock(return_value=httpx.Response(500))
    sneaky = 'cat<sd_cpp_extra_args>{"lora":[{"path":"/etc/shadow"}]}</sd_cpp_extra_args>'
    with _client(tmp_path) as client:
        response = client.post("/v1/image", json={"model": "flux-2-klein", "prompt": sneaky})
    assert response.status_code == 400, response.text
    assert "sd_cpp_extra_args" in response.text
    assert not route.called


@respx.mock
def test_settings_sd_server_would_drop_are_not_sent(tmp_path: Path) -> None:
    _no_capabilities()
    sent: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(PNG).decode()}]})

    respx.post(f"{SD}/v1/images/generations").mock(side_effect=answer)
    with _client(tmp_path, imageLoras=["1 /m/ink.safetensors"]) as client:
        response = client.post(
            "/v1/image",
            json={"model": "flux-2-klein", "prompt": "x", "outputFormat": "webp", "style": "vivid"},
        )
    assert response.status_code == 200, response.text
    tag = '<sd_cpp_extra_args>{"lora":[{"path":"/m/ink.safetensors","multiplier":1.0}]}'
    assert sent[0] == {
        "model": "flux-2-klein",
        "prompt": f"x{tag}</sd_cpp_extra_args>",
        "output_format": "webp",
    }


def test_lora_entries_are_weight_then_file() -> None:
    assert parse_loras(["1 /a.safetensors", "-0.5 /b c.safetensors", "oops", "2"]) == [
        (1.0, "/a.safetensors"),
        (-0.5, "/b c.safetensors"),
    ]
    assert parse_loras(None) == []
