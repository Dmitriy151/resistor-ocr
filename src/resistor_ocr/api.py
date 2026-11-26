"""Local API for single-resistor crops; model loading is lazy."""

from threading import Lock
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile

from .backend import RapidBackend
from .images import MAX_BYTES, load_image
from .pipeline import Config, predict

app = FastAPI(title="Resistor OCR", version="0.1.0")
backend = RapidBackend()
lock = Lock()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": backend._engine is not None}


@app.post("/predict")
def recognize(file: Annotated[UploadFile, File()], rotation: int = 0) -> dict:
    try:
        config = Config(rotation=rotation)
        raw = file.file.read(MAX_BYTES + 1)
        image = load_image(raw)
    except Exception as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    try:
        with lock:
            return predict(image, backend, config)
    except Exception as error:
        raise HTTPException(status_code=503, detail="OCR backend failed") from error
