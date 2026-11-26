"""Prevent misleading scores and leakage across repeated board photographs."""

import csv

import pytest
from PIL import Image

from resistor_ocr.evaluation import load_manifest, score


def test_unknown_truth_is_not_counted_as_wrong():
    result = score([{"label_status": "unlabeled", "status": "accepted", "code": "103"}])
    assert result["exact_code_accuracy"] is None
    assert result["coverage"] == 1


def test_errors_and_unreadable_stay_separate():
    rows = [
        {
            "label_status": "confirmed",
            "expected_code": "103",
            "status": "accepted",
            "code": "103",
        },
        {
            "label_status": "confirmed",
            "expected_code": "102",
            "status": "accepted",
            "code": "103",
        },
        {"label_status": "confirmed", "expected_code": "103", "status": "error"},
        {"label_status": "unreadable", "status": "abstain"},
        {"label_status": "unreadable", "status": "accepted", "code": "103"},
    ]
    result = score(rows)
    assert result["exact_code_accuracy"] == 1 / 3
    assert result["wrong_accepted"] == 1
    assert result["technical_errors"] == 1
    assert result["accepted_on_unreadable"] == 1
    assert result["readable_abstentions"] == 0


def test_manifest_rejects_board_leakage_and_unknown_test(tmp_path):
    Image.new("RGB", (40, 20)).save(tmp_path / "a.png")
    fields = [
        "sample_id",
        "image_path",
        "board_id",
        "split",
        "label_status",
        "expected_code",
        "rotation",
    ]
    path = tmp_path / "manifest.csv"

    def write(board):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerow(["a", "a.png", "B1", "development", "confirmed", "103", 0])
            writer.writerow(["b", "a.png", board, "test", "confirmed", "103", 0])

    write("B1")
    with pytest.raises(ValueError, match="leaks"):
        load_manifest(path)
    write("")
    with pytest.raises(ValueError, match="physical"):
        load_manifest(path)
    write("B2")
    with pytest.raises(ValueError, match="Identical image"):
        load_manifest(path)
