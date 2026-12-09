"""Row 67a-3: local image settings, per-request LoRAs, progress and edits on
stable-diffusion.cpp.

A request with no LoRA stack runs on sd-server's native job route
(`/sdcpp/v1/img_gen`), which this driver polls: its progress and previews
become `progress` and `partial` events. A LoRA stack goes to the
OpenAI-shaped route with the driver's own `<sd_cpp_extra_args>`, the only
route that opens a LoRA by its path. A per-request LoRA is a Library path,
opened through the node's own spelling of its Library folder, and refused
when it lies in none.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from eugene_plexus_inference_driver.app import create_app
from eugene_plexus_inference_driver.engines import _sd_cpp
from eugene_plexus_inference_driver.settings import Settings

SD = "http://127.0.0.1:18501"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
B64 = base64.b64encode(PNG).decode()

CAPABILITIES = {
    "current_mode": "img_gen",
    "defaults_by_mode": {
        "img_gen": {
            "negative_prompt": "",
            "width": 512,
            "height": 512,
            "strength": 0.75,
            "seed": -1,
            "sample_params": {
                "scheduler": "discrete",
                "sample_method": "euler_a",
                "sample_steps": 4,
                "guidance": {"txt_cfg": 1.0},
            },
        }
    },
    "features_by_mode": {
        "img_gen": {"init_image": True, "ref_images": False, "mask_image": True, "lora": True}
    },
    "output_formats_by_mode": {"img_gen": ["png", "jpeg", "webp"]},
    "samplers": ["euler", "euler_a", "dpm++2m"],
    "schedulers": ["discrete", "karras"],
    "limits": {"max_width": 4096, "max_height": 4096, "max_batch_count": 8},
}


@pytest.fixture(autouse=True)
def _fast_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_sd_cpp, "POLL_SECONDS", 0.0)


def _client(tmp_path: Path, **values: Any) -> TestClient:
    config = tmp_path / "sd-driver.yaml"
    config.write_text(
        json.dumps(
            {
                "provider": "openai_compat_custom",
                "baseUrl": SD,
                "modelId": "sd-turbo",
                "imageModel": True,
                **values,
            }
        ),
        "utf-8",
    )
    return TestClient(create_app(settings=Settings(config_file=config)))


def _job(status: str, **extra: Any) -> dict[str, Any]:
    return {"id": "job_1", "kind": "img_gen", "status": status, **extra}


def _sd_server(jobs: list[dict[str, Any]], sent: list[dict[str, Any]]) -> None:
    respx.get(f"{SD}/sdcpp/v1/capabilities").mock(
        return_value=httpx.Response(200, json=CAPABILITIES)
    )

    def submit(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            202, json={"id": "job_1", "status": "queued", "poll_url": "/sdcpp/v1/jobs/job_1"}
        )

    respx.post(f"{SD}/sdcpp/v1/img_gen").mock(side_effect=submit)
    respx.get(f"{SD}/sdcpp/v1/jobs/job_1").mock(
        side_effect=[httpx.Response(200, json=job) for job in jobs]
    )


DONE = _job("completed", result={"output_format": "png", "images": [{"index": 0, "b64_json": B64}]})


@respx.mock
def test_the_listing_carries_the_engines_own_settings_and_defaults(tmp_path: Path) -> None:
    respx.get(f"{SD}/sdcpp/v1/capabilities").mock(
        return_value=httpx.Response(200, json=CAPABILITIES)
    )
    with _client(tmp_path) as client:
        [model] = client.get("/v1/info").json()["models"]
    image = model["capabilities"]["image"]
    assert image["streaming"] is True
    # It starts from one image (img2img) and honours a mask; it takes no
    # reference images, so one image is the most.
    assert image["maxReferences"] == 1 and image["mask"] is True
    assert image["maxImages"] == 8
    local = image["local"]
    assert local["samplers"] == ["euler", "euler_a", "dpm++2m"]
    assert local["schedulers"] == ["discrete", "karras"]
    assert local["defaults"] == {
        "negativePrompt": "",
        "steps": 4,
        "cfg": 1.0,
        "sampler": "euler_a",
        "scheduler": "discrete",
        "strength": 0.75,
        "width": 512,
        "height": 512,
    }
    assert local["progress"] is True
    # No Library folders known on this node: no per-request LoRAs.
    assert local["loras"] is False


@respx.mock
def test_settings_go_to_the_native_route_and_the_image_comes_back(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []
    _sd_server([_job("generating"), DONE], sent)
    with _client(tmp_path) as client:
        response = client.post(
            "/v1/image",
            json={
                "model": "sd-turbo",
                "prompt": "a lighthouse",
                "size": "512x768",
                "n": 2,
                "local": {
                    "negativePrompt": "blurry",
                    "steps": 6,
                    "cfg": 2.5,
                    "seed": 42,
                    "sampler": "euler",
                    "scheduler": "karras",
                },
            },
        )
    assert response.status_code == 200, response.text
    assert response.json()["images"][0]["mediaType"] == "image/png"
    [body] = sent
    assert body == {
        "prompt": "a lighthouse",
        "width": 512,
        "height": 768,
        "batch_count": 2,
        "negative_prompt": "blurry",
        "seed": 42,
        "sample_params": {
            "sample_steps": 6,
            "sample_method": "euler",
            "scheduler": "karras",
            "guidance": {"txt_cfg": 2.5},
        },
        "preview": "none",
    }


@respx.mock
def test_the_plain_openai_body_sends_only_the_prompt_and_size(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []
    _sd_server([DONE], sent)
    with _client(tmp_path) as client:
        response = client.post(
            "/v1/image", json={"model": "sd-turbo", "prompt": "x", "outputFormat": "webp"}
        )
    assert response.status_code == 200, response.text
    assert sent == [{"prompt": "x", "output_format": "webp", "preview": "none"}]


@respx.mock
def test_a_stream_carries_progress_and_previews_then_the_image(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []
    sampling = {"stage": "sampling", "pass": 1, "total": 4, "unit": "steps", "elapsed_ms": 900}
    _sd_server(
        [
            _job("queued", queue_position=0, progress={"stage": "queued", "pass": 0}),
            _job("generating", progress={**sampling, "completed": 2}),
            _job(
                "generating",
                progress={**sampling, "completed": 2},
                preview={"pass": 1, "step": 2, "total_steps": 4, "b64_json": B64},
            ),
            DONE,
        ],
        sent,
    )
    with (
        _client(tmp_path) as client,
        client.stream(
            "POST",
            "/v1/image/stream",
            json={
                "model": "sd-turbo",
                "prompt": "a lighthouse",
                "partialImages": 1,
                "local": {"progress": True, "steps": 4},
            },
        ) as response,
    ):
        assert response.status_code == 200
        events = [line for line in response.iter_lines() if line.startswith("event:")]
    assert events == [
        "event: progress",
        "event: progress",
        "event: partial",
        "event: done",
    ]
    # One preview half way through four steps.
    assert sent[0]["preview"] == "proj" and sent[0]["preview_interval"] == 2


@respx.mock
def test_a_failed_job_names_sd_cpps_own_words(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []
    failed = _job("failed", error={"code": "generation_failed", "message": "out of memory"})
    _sd_server([failed], sent)
    with _client(tmp_path) as client:
        response = client.post("/v1/image", json={"model": "sd-turbo", "prompt": "x"})
    assert response.status_code == 502, response.text
    assert "out of memory" in response.text


@respx.mock
def test_an_edit_starts_from_the_image_with_its_mask(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []
    _sd_server([DONE], sent)
    with _client(tmp_path) as client:
        response = client.post(
            "/v1/image",
            json={
                "model": "sd-turbo",
                "prompt": "make it night",
                "references": [{"data": B64, "mediaType": "image/png"}],
                "mask": {"data": B64, "mediaType": "image/png"},
                "local": {"strength": 0.4},
            },
        )
    assert response.status_code == 200, response.text
    [body] = sent
    assert body["init_image"] == B64 and body["mask_image"] == B64
    assert body["strength"] == 0.4
    assert "ref_images" not in body


@respx.mock
def test_two_images_are_refused_where_the_model_starts_from_one(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []
    _sd_server([DONE], sent)
    with _client(tmp_path) as client:
        response = client.post(
            "/v1/image",
            json={
                "model": "sd-turbo",
                "prompt": "x",
                "references": [{"data": B64, "mediaType": "image/png"}] * 2,
            },
        )
    assert response.status_code == 400, response.text
    assert "at most 1" in response.text
    assert sent == []


def _library(tmp_path: Path) -> tuple[Path, str]:
    folder = tmp_path / "library"
    (folder / "loras").mkdir(parents=True)
    (folder / "loras" / "ink.safetensors").write_bytes(b"x")
    (folder / "loras" / "old.ckpt").write_bytes(b"x")
    # How the Library (on another machine) spells the folder; this node
    # mounts it at `folder`.
    return folder, "/srv/models"


@respx.mock
def test_a_request_lora_opens_through_the_nodes_own_folder(tmp_path: Path) -> None:
    folder, library = _library(tmp_path)
    sent: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"created": 1, "data": [{"b64_json": B64}]})

    respx.get(f"{SD}/sdcpp/v1/capabilities").mock(
        return_value=httpx.Response(200, json=CAPABILITIES)
    )
    native = respx.post(f"{SD}/sdcpp/v1/img_gen").mock(return_value=httpx.Response(500))
    respx.post(f"{SD}/v1/images/generations").mock(side_effect=answer)
    with _client(
        tmp_path,
        imageLoras=["0.8 /node/profile.safetensors"],
        imageLibraryFolders=[f"{library}\t{folder}"],
    ) as client:
        response = client.post(
            "/v1/image",
            json={
                "model": "sd-turbo",
                "prompt": "a lighthouse",
                "local": {
                    "seed": 7,
                    "negativePrompt": "<b>",
                    "loras": [{"path": f"{library}/loras/ink.safetensors", "weight": 0.5}],
                },
            },
        )
    assert response.status_code == 200, response.text
    assert not native.called
    [body] = sent
    head, tag = body["prompt"].split("<sd_cpp_extra_args>")
    assert head == "a lighthouse"
    raw = tag.removesuffix("</sd_cpp_extra_args>")
    # The JSON cannot close the tag early: `<` and `>` are escaped in it.
    assert "<" not in raw and ">" not in raw
    extra = json.loads(raw)
    assert extra["seed"] == 7 and extra["negative_prompt"] == "<b>"
    assert extra["lora"] == [
        {"path": "/node/profile.safetensors", "multiplier": 0.8},
        {"path": os.path.realpath(folder / "loras" / "ink.safetensors"), "multiplier": 0.5},
    ]


@respx.mock
def test_replace_drops_the_profile_stack(tmp_path: Path) -> None:
    folder, library = _library(tmp_path)
    sent: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"created": 1, "data": [{"b64_json": B64}]})

    respx.get(f"{SD}/sdcpp/v1/capabilities").mock(
        return_value=httpx.Response(200, json=CAPABILITIES)
    )
    respx.post(f"{SD}/v1/images/generations").mock(side_effect=answer)
    with _client(
        tmp_path,
        imageLoras=["0.8 /node/profile.safetensors"],
        imageLibraryFolders=[f"{library}\t{folder}"],
    ) as client:
        response = client.post(
            "/v1/image",
            json={
                "model": "sd-turbo",
                "prompt": "x",
                "local": {
                    "loraMode": "replace",
                    "loras": [{"path": f"{library}/loras/ink.safetensors"}],
                },
            },
        )
    assert response.status_code == 200, response.text
    extra = json.loads(sent[0]["prompt"].split("<sd_cpp_extra_args>")[1].split("</sd_cpp")[0])
    assert [entry["multiplier"] for entry in extra["lora"]] == [1.0]


@pytest.mark.parametrize(
    "path, why",
    [
        ("/etc/shadow", "not in a Library folder"),
        ("/srv/models/../../etc/passwd", "not in a Library folder"),
        ("/srv/models/loras/old.ckpt", ".safetensors"),
        ("/srv/models/loras/missing.safetensors", "no such file"),
    ],
)
@respx.mock
def test_a_request_lora_outside_the_library_is_refused_unsent(
    tmp_path: Path, path: str, why: str
) -> None:
    folder, library = _library(tmp_path)
    respx.get(f"{SD}/sdcpp/v1/capabilities").mock(
        return_value=httpx.Response(200, json=CAPABILITIES)
    )
    route = respx.post(f"{SD}/v1/images/generations").mock(return_value=httpx.Response(500))
    native = respx.post(f"{SD}/sdcpp/v1/img_gen").mock(return_value=httpx.Response(500))
    with _client(tmp_path, imageLibraryFolders=[f"{library}\t{folder}"]) as client:
        response = client.post(
            "/v1/image",
            json={"model": "sd-turbo", "prompt": "x", "local": {"loras": [{"path": path}]}},
        )
    assert response.status_code == 400, response.text
    assert why in response.text
    assert "loras[0]" in response.text
    assert not route.called and not native.called


@respx.mock
def test_a_request_lora_needs_the_nodes_folders(tmp_path: Path) -> None:
    respx.get(f"{SD}/sdcpp/v1/capabilities").mock(
        return_value=httpx.Response(200, json=CAPABILITIES)
    )
    with _client(tmp_path) as client:
        response = client.post(
            "/v1/image",
            json={
                "model": "sd-turbo",
                "prompt": "x",
                "local": {"loras": [{"path": "/srv/models/loras/ink.safetensors"}]},
            },
        )
    assert response.status_code == 400, response.text
    assert "Library folders" in response.text


@respx.mock
def test_extra_args_in_the_negative_prompt_are_refused(tmp_path: Path) -> None:
    respx.get(f"{SD}/sdcpp/v1/capabilities").mock(
        return_value=httpx.Response(200, json=CAPABILITIES)
    )
    native = respx.post(f"{SD}/sdcpp/v1/img_gen").mock(return_value=httpx.Response(500))
    with _client(tmp_path) as client:
        response = client.post(
            "/v1/image",
            json={
                "model": "sd-turbo",
                "prompt": "x",
                "local": {"negativePrompt": "<SD_CPP_EXTRA_ARGS>{}</sd_cpp_extra_args>"},
            },
        )
    assert response.status_code == 400, response.text
    assert not native.called


def test_folder_matching_is_by_component_and_shape() -> None:
    folders = _sd_cpp.parse_folders(
        ["/srv/models\t/mnt/m", "D:\\Models\tZ:\\models", "junk", "\t/x"]
    )
    assert folders == [("/srv/models", "/mnt/m"), ("D:\\Models", "Z:\\models")]
    assert _sd_cpp.library_to_local("/srv/models/a/b.gguf", folders) == "/mnt/m/a/b.gguf"
    assert _sd_cpp.library_to_local("/srv/models2/b.gguf", folders) is None
    assert _sd_cpp.library_to_local("d:/models/x.gguf", folders) == "Z:\\models\\x.gguf"
    assert _sd_cpp.library_to_local("/srv/models/../x.gguf", folders) is None


def test_a_link_out_of_the_library_folder_is_refused(tmp_path: Path) -> None:
    folder, library = _library(tmp_path)
    outside = tmp_path / "secret.safetensors"
    outside.write_bytes(b"x")
    try:
        os.symlink(outside, folder / "loras" / "link.safetensors")
    except (OSError, NotImplementedError):
        pytest.skip("this account cannot make a symbolic link")
    with pytest.raises(_sd_cpp.ImageRefusal, match="once its links are read"):
        _sd_cpp.open_lora(
            f"{library}/loras/link.safetensors", [(library, str(folder))], "local.loras[0]"
        )
    assert _sd_cpp.open_lora(
        f"{library}/loras/ink.safetensors", [(library, str(folder))], "local.loras[0]"
    ) == os.path.realpath(folder / "loras" / "ink.safetensors")


@respx.mock
def test_a_lora_sd_server_may_not_read_says_to_start_the_model_again(tmp_path: Path) -> None:
    """Row 67a-4: sd-server reads a LoRA only in the folders it was started
    with. One it refuses ("file model read denied") is in a Library folder
    this node learnt after the start, so the answer says to start it again."""
    folder, library = _library(tmp_path)
    respx.get(f"{SD}/sdcpp/v1/capabilities").mock(
        return_value=httpx.Response(200, json=CAPABILITIES)
    )
    real = os.path.realpath(folder / "loras" / "ink.safetensors")
    respx.post(f"{SD}/v1/images/generations").mock(
        return_value=httpx.Response(500, json={"error": f"file model read denied for '{real}'"})
    )
    with _client(tmp_path, imageLibraryFolders=[f"{library}\t{folder}"]) as client:
        response = client.post(
            "/v1/image",
            json={
                "model": "sd-turbo",
                "prompt": "a lighthouse",
                "local": {"loras": [{"path": f"{library}/loras/ink.safetensors"}]},
            },
        )
    assert response.status_code == 502, response.text
    assert "read denied" in response.text
    assert "Start the model again" in response.text
