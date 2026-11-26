"""Image loading and fixed crop geometry; no restoration of missing symbols."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000


def load_image(source: Path | bytes) -> Image.Image:
    """Load a bounded image, respecting EXIF orientation and copying its pixels."""
    if isinstance(source, Path):
        if source.stat().st_size > MAX_BYTES:
            raise ValueError("Image exceeds 10 MiB")
        raw = source.read_bytes()
    else:
        raw = source
    if len(raw) > MAX_BYTES:
        raise ValueError("Image exceeds 10 MiB")
    with Image.open(BytesIO(raw)) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Image exceeds 20 million pixels")
        return ImageOps.exif_transpose(image).convert("RGB")


def inner_crop(image: Image.Image) -> Image.Image:
    """Remove 10% per side and 15% top/bottom, as in the development experiment."""
    x, y = round(image.width * 0.1), round(image.height * 0.15)
    return image.crop((x, y, image.width - x, image.height - y))


def quality(image: Image.Image) -> dict:
    """Return basic diagnostics; this is not a calibrated readability model."""
    inner = inner_crop(image)
    gray = np.asarray(ImageOps.grayscale(inner))
    return {
        "width": image.width,
        "height": image.height,
        "inner_contrast_std": float(gray.std()) if gray.size else 0.0,
    }
