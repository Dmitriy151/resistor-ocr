"""Validate API and CLI error paths without a network or real model."""

import csv
import json
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from resistor_ocr import api, cli
from resistor_ocr.cli import main


def test_cli_bad_image_is_a_technical_error(tmp_path, capsys):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"bad")
    assert main(["predict", str(bad)]) == 1
    assert '"status": "error"' in capsys.readouterr().err


def test_api_invalid_and_flat_input():
    client = TestClient(api.app)
    assert client.get("/health").status_code == 200
    assert client.post("/predict", files={"file": ("a.png", b"bad")}).status_code == 422
    image = BytesIO()
    Image.new("RGB", (40, 20), "gray").save(image, format="PNG")
    response = client.post("/predict", files={"file": ("a.png", image.getvalue())})
    assert response.status_code == 200
    assert response.json()["status"] == "abstain"


def test_backend_failure_is_not_a_normal_refusal(monkeypatch, crop):
    def fail(_):
        raise RuntimeError("broken backend")

    monkeypatch.setattr(api, "backend", fail)
    buffer = BytesIO()
    crop.save(buffer, format="PNG")
    response = TestClient(api.app).post(
        "/predict", files={"file": ("a.png", buffer.getvalue())}
    )
    assert response.status_code == 503


def test_evaluation_reports_known_and_unreadable_separately(
    monkeypatch, crop, tmp_path
):
    class FakeBackend:
        def __call__(self, image):
            assert isinstance(image, Image.Image)
            return [{"text": "103", "confidence": 0.9}]

        def metadata(self):
            return {"loaded": False, "sha256": None}

    monkeypatch.setattr(cli, "RapidBackend", FakeBackend)
    crop.save(tmp_path / "crop.png")
    fields = [
        "sample_id",
        "image_path",
        "board_id",
        "split",
        "label_status",
        "expected_code",
        "rotation",
    ]
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerow(["a", "crop.png", "", "development", "confirmed", "103", 0])
        writer.writerow(["b", "crop.png", "", "development", "unreadable", "", 0])
    output = tmp_path / "result"
    args = ["evaluate", "--manifest", str(manifest), "--output", str(output)]
    assert main(args) == 0
    stats = json.loads((output / "summary.json").read_text())["development"]
    assert stats["correct"] == 1
    assert stats["accepted_on_unreadable"] == 1
    assert (output / "report.md").is_file()
    before = (output / "summary.json").read_bytes()
    assert main(args) == 1  # Refuse to overwrite the first run.
    assert (output / "summary.json").read_bytes() == before
