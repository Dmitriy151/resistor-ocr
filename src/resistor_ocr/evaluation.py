"""Manifest validation and scoring, isolated from recognition."""

import csv
import hashlib
from pathlib import Path

from .decoder import normalize
from .pipeline import Config


def load_manifest(path: Path) -> list[dict]:
    """Read samples; unknown physical identity is allowed only in development."""
    fields = {
        "sample_id",
        "image_path",
        "board_id",
        "split",
        "label_status",
        "expected_code",
        "rotation",
    }
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not fields.issubset(reader.fieldnames or []):
            raise ValueError("Missing manifest columns")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty manifest")
    seen, groups, hashes = set(), {}, {}
    for row in rows:
        if any(row.get(key) is None for key in fields):
            raise ValueError("Incomplete manifest row")
        for key in fields:
            row[key] = row[key].strip()
        if not row["sample_id"] or row["sample_id"] in seen:
            raise ValueError("Empty or duplicate sample_id")
        seen.add(row["sample_id"])
        if row["split"] not in {"development", "test"}:
            raise ValueError("Split must be development or test")
        if row["label_status"] not in {"confirmed", "unreadable", "unlabeled"}:
            raise ValueError("Invalid label_status")
        if bool(row["expected_code"]) != (row["label_status"] == "confirmed"):
            raise ValueError("Only confirmed samples require expected_code")
        if not row["board_id"]:
            if row["split"] == "test":
                raise ValueError("Test requires known physical board_id")
        elif groups.setdefault(row["board_id"], row["split"]) != row["split"]:
            raise ValueError("Physical board leaks across splits")
        Config(rotation=int(row["rotation"]))
        row["path"] = (path.parent / row["image_path"]).resolve()
        if not row["path"].is_file():
            raise ValueError(f"Missing image for {row['sample_id']}")
        image_hash = hashlib.sha256(row["path"].read_bytes()).hexdigest()
        if hashes.setdefault(image_hash, row["split"]) != row["split"]:
            raise ValueError("Identical image leaks across splits")
    return rows


def score(rows: list[dict]) -> dict:
    """Keep unreadable, unlabeled, refusals and execution failures separate."""
    known = [r for r in rows if r["label_status"] == "confirmed"]
    readable_accepted = [r for r in known if r["status"] == "accepted"]
    correct = sum(
        normalize(r["code"]) == normalize(r["expected_code"]) for r in readable_accepted
    )
    unreadable = [r for r in rows if r["label_status"] == "unreadable"]
    return {
        "samples": len(rows),
        "confirmed": len(known),
        "correct": correct,
        "wrong_accepted": len(readable_accepted) - correct,
        "readable_abstentions": sum(r["status"] == "abstain" for r in known),
        "exact_code_accuracy": correct / len(known) if known else None,
        "accuracy_among_readable_accepted": correct / len(readable_accepted)
        if readable_accepted
        else None,
        "coverage": sum(r["status"] == "accepted" for r in rows) / len(rows)
        if rows
        else None,
        "unreadable": len(unreadable),
        "accepted_on_unreadable": sum(r["status"] == "accepted" for r in unreadable),
        "unlabeled": sum(r["label_status"] == "unlabeled" for r in rows),
        "technical_errors": sum(r["status"] == "error" for r in rows),
    }
