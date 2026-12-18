"""Integration and validation tests for the Skin Lesion AI Analyzer backend."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import RESEARCH_ROOT, Settings
from app.core.model_loader import ModelLoadError, load_exp03_model
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _sample_real_image_bytes() -> tuple[str, bytes]:
    img_dir = RESEARCH_ROOT / "datasets" / "processed" / "HAM10000" / "images"
    sample = next(img_dir.glob("*.jpg"))
    return sample.name, sample.read_bytes()


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["experiment_id"] == "EXP-03"
    assert data["device"] in ("mps", "cpu", "cuda")


def test_model_info_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/model/info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["experiment_id"] == "EXP-03"
    assert data["architecture"] == "EfficientNet-B0"
    assert data["training_strategy"] == "Weighted Random Sampling"
    assert data["num_classes"] == 7
    assert data["input_size"] == [224, 224]


def test_classes_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/classes")
    assert resp.status_code == 200
    classes = resp.json()["classes"]
    assert len(classes) == 7
    assert [c["code"] for c in classes] == ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]


def test_prediction_real_image(client: TestClient) -> None:
    fname, raw = _sample_real_image_bytes()
    resp = client.post("/api/v1/predictions", files={"file": (fname, raw, "image/jpeg")})
    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_class"] in {"AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"}
    assert len(data["scores"]) == 7
    prob_sum = sum(item["score"] for item in data["scores"])
    assert abs(prob_sum - 1.0) < 1e-4
    assert data["model_info"]["experiment_id"] == "EXP-03"
    assert data["processing_time_ms"] > 0


def test_gradcam_real_image(client: TestClient) -> None:
    fname, raw = _sample_real_image_bytes()
    resp = client.post("/api/v1/predictions/gradcam", files={"file": (fname, raw, "image/jpeg")})
    assert resp.status_code == 200
    data = resp.json()
    assert data["target_layer"] == "model.features[-1]"
    assert data["original_image"].startswith("data:image/png;base64,")
    assert data["gradcam_heatmap"].startswith("data:image/png;base64,")
    assert data["gradcam_overlay"].startswith("data:image/png;base64,")
    assert len(data["scores"]) == 7


def test_empty_upload_rejected(client: TestClient) -> None:
    resp = client.post("/api/v1/predictions", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert resp.status_code == 400
    assert resp.json()["error"] == "request_error"


def test_invalid_extension_rejected(client: TestClient) -> None:
    resp = client.post("/api/v1/predictions", files={"file": ("note.txt", b"hello", "text/plain")})
    assert resp.status_code == 400


def test_corrupted_image_rejected(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/predictions",
        files={"file": ("bad.jpg", b"not-a-real-jpeg-content", "image/jpeg")},
    )
    assert resp.status_code == 400


def test_oversized_image_rejected(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 80, 60)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    small_settings = Settings(max_upload_size_bytes=100)
    monkeypatch.setattr("app.api.routes.prediction.get_settings", lambda: small_settings)
    resp = client.post("/api/v1/predictions", files={"file": ("big.png", png_bytes, "image/png")})
    assert resp.status_code == 400


def test_missing_checkpoint_raises_model_load_error(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError):
        load_exp03_model(tmp_path / "does_not_exist.pt", device_preference="cpu")


def test_batch_prediction_real_images(client: TestClient) -> None:
    img_dir = RESEARCH_ROOT / "datasets" / "processed" / "HAM10000" / "images"
    samples = list(img_dir.glob("*.jpg"))[:2]
    files = [
        ("files", (samples[0].name, samples[0].read_bytes(), "image/jpeg")),
        ("files", (samples[1].name, samples[1].read_bytes(), "image/jpeg")),
        ("files", ("bad.txt", b"invalid", "text/plain")),
    ]
    resp = client.post("/api/v1/predictions/batch", files=files)
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_images"] == 3
    assert data["succeeded"] == 2
    assert data["failed"] == 1
    assert data["items"][0]["status"] == "ok"
    assert len(data["items"][0]["scores"]) == 7
    assert data["items"][2]["status"] == "error"
