"""Command-line recognition and reproducible development evaluation."""

import argparse
import hashlib
import importlib.metadata
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

from .backend import RapidBackend
from .evaluation import load_manifest, score
from .images import load_image
from .pipeline import Config, predict


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(manifest: Path, output: Path, config: Config) -> int:
    rows = load_manifest(manifest)
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "manifest_sha256": digest(manifest),
        "config": asdict(config),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("resistor-ocr", "rapidocr", "onnxruntime", "numpy", "pillow")
        },
        "images": {r["sample_id"]: digest(r["path"]) for r in rows},
        "code_sha256": {
            path.name: digest(path)
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "warning": (
            "Development is not an independent test. One board stays in one split."
        ),
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    backend, predictions = RapidBackend(), []
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            started = time.perf_counter()
            try:
                result = predict(
                    load_image(row["path"]),
                    backend,
                    replace(config, rotation=int(row["rotation"])),
                )
            except Exception as error:
                result = {"status": "error", "code": None, "reason": str(error)}
            result.update({k: v for k, v in row.items() if k != "path"})
            result["seconds"] = time.perf_counter() - started
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            predictions.append(result)
    summaries = {
        split: score([r for r in predictions if r["split"] == split])
        for split in sorted({r["split"] for r in predictions})
    }
    metadata["recognition_weights"] = backend.metadata()
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (output / "summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    report = [
        "# OCR evaluation",
        "",
        "Development results are not an independent estimate of accuracy.",
        "",
        "| Split | Confirmed | Correct | Wrong accepted | Readable refusals | "
        "Accepted unreadable | Technical errors |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split, stats in summaries.items():
        report.append(
            f"| {split} | {stats['confirmed']} | {stats['correct']} | "
            f"{stats['wrong_accepted']} | {stats['readable_abstentions']} | "
            f"{stats['accepted_on_unreadable']} | {stats['technical_errors']} |"
        )
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return int(any(r["status"] == "error" for r in predictions))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    single = sub.add_parser("predict", help="Read a crop of one resistor")
    single.add_argument("image", type=Path)
    single.add_argument("--rotation", type=int, default=0, choices=[0, 90, 180, 270])
    batch = sub.add_parser("evaluate", help="Score a labeled manifest")
    batch.add_argument("--manifest", type=Path, required=True)
    batch.add_argument("--output", type=Path, required=True)
    for command in (single, batch):
        command.add_argument(
            "--policy", choices=["body", "inner", "consensus"], default="consensus"
        )
        command.add_argument("--confidence", type=float, default=0.7)
    args = parser.parse_args(argv)
    try:
        config = Config(args.confidence, args.policy, getattr(args, "rotation", 0))
        if args.command == "evaluate":
            return evaluate(args.manifest.resolve(), args.output, config)
        result = predict(load_image(args.image), RapidBackend(), config)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except Exception as error:
        print(
            json.dumps({"status": "error", "reason": str(error)}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
