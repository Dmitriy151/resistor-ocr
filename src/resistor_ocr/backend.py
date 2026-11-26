"""Lazy CPU RapidOCR adapter: images only, never labels or BOM."""

import hashlib
import logging
import os
from pathlib import Path

import numpy as np
from PIL import Image


class RapidBackend:
    """Initialize once per instance; recognize an already isolated text line."""

    def __init__(self) -> None:
        self._engine = None
        configured = os.getenv("RESISTOR_OCR_MODEL")
        self.model_path = (
            Path(configured).expanduser()
            if configured
            else Path.home() / ".cache/resistor-ocr/eslav_PP-OCRv5_rec_mobile.onnx"
        )

    def metadata(self) -> dict:
        """Identify actual recognition weights when inference has loaded them."""
        loaded = self._engine is not None and self.model_path.is_file()
        return {
            "loaded": loaded,
            "path": str(self.model_path),
            "sha256": (
                hashlib.sha256(self.model_path.read_bytes()).hexdigest()
                if loaded
                else None
            ),
        }

    def __call__(self, image: Image.Image) -> list[dict]:
        if self._engine is None:
            from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

            logging.getLogger("RapidOCR").setLevel(logging.ERROR)
            params = {
                "Global.use_det": False,
                "Global.use_cls": False,
                "Global.log_level": "error",
                "Global.model_root_dir": str(self.model_path.parent),
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.lang_type": LangRec.ESLAV,
                "Rec.model_type": ModelType.MOBILE,
            }
            model = os.getenv("RESISTOR_OCR_MODEL")
            if model:
                if not self.model_path.is_file():
                    raise ValueError("RESISTOR_OCR_MODEL does not point to a file")
                params["Rec.model_path"] = str(self.model_path)
            self._engine = RapidOCR(params=params)
        result = self._engine(
            np.asarray(image)[:, :, ::-1], use_det=False, use_cls=False
        )
        if result.txts is None:
            return []
        return [
            {"text": str(text), "confidence": float(confidence)}
            for text, confidence in zip(result.txts, result.scores, strict=True)
        ]
