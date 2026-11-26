"""Recognition with explicit abstentions and a fixed agreement policy."""

import math
from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image

from .decoder import decode
from .images import inner_crop, quality

Recognizer = Callable[[Image.Image], list[dict]]


@dataclass(frozen=True)
class Config:
    confidence: float = 0.7
    policy: str = "consensus"
    rotation: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be in [0, 1]")
        if self.policy not in {"body", "inner", "consensus"}:
            raise ValueError("Unknown policy")
        if self.rotation not in {0, 90, 180, 270}:
            raise ValueError("Rotation must be 0/90/180/270 counterclockwise")


def abstain(reason: str) -> dict:
    return {"status": "abstain", "reason": reason, "code": None, "ohms": None}


def decide(tokens: list[dict], threshold: float) -> dict:
    """Reject ambiguity, low confidence and unsupported codes."""
    tokens = [token for token in tokens if token["text"].strip()]
    if len(tokens) != 1:
        return abstain("multiple_tokens" if tokens else "no_text")
    token = tokens[0]
    confidence = token["confidence"]
    if not math.isfinite(confidence) or not threshold <= confidence <= 1:
        return abstain("low_confidence")
    decoded = decode(token["text"])
    if decoded["status"] != "decoded":
        return abstain("unsupported_code")
    return {**decoded, "status": "accepted", "reason": None, "confidence": confidence}


def predict(image: Image.Image, recognize: Recognizer, config: Config) -> dict:
    """Recognize one resistor, keeping raw outputs for diagnosis."""
    oriented = image.rotate(config.rotation, expand=True).convert("RGB")
    diagnostics = quality(oriented)
    base = {
        "policy": config.policy,
        "rotation": config.rotation,
        "quality": diagnostics,
    }
    if oriented.width < 20 or oriented.height < 12:
        return {**base, **abstain("quality_too_small"), "raw": {}}
    if diagnostics["inner_contrast_std"] < 5:
        return {**base, **abstain("quality_flat"), "raw": {}}
    names = ["body", "inner"] if config.policy == "consensus" else [config.policy]
    inputs = {"body": oriented, "inner": inner_crop(oriented)}
    raw = {name: recognize(inputs[name]) for name in names}
    decisions = {
        name: decide(tokens, config.confidence) for name, tokens in raw.items()
    }
    if config.policy != "consensus":
        result = decisions[config.policy]
    elif any(d["status"] != "accepted" for d in decisions.values()):
        result = abstain("branch_abstain")
    elif decisions["body"]["code"] != decisions["inner"]["code"]:
        result = abstain("codes_disagree")
    else:
        result = {
            **decisions["body"],
            "confidence": min(d["confidence"] for d in decisions.values()),
        }
    return {**base, **result, "raw": raw, "decisions": decisions}
