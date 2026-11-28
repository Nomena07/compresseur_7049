from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import imagecodecs
import numpy as np
from PIL import Image


def load_image(path: str | Path) -> tuple[np.ndarray, str]:
    with Image.open(path) as image:
        image.load()
        mode = image.mode
        if mode not in ("RGB", "RGBA"):
            mode = "RGBA" if "A" in image.getbands() else "RGB"
            image = image.convert(mode)
        array = np.ascontiguousarray(np.asarray(image))
        if mode == "RGBA" and np.all(array[..., 3] == 255):
            array = np.ascontiguousarray(array[..., :3])
            mode = "RGB"
        return array, mode


def image_candidates() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {"id": "png-opt", "codec": "png", "mode": "lossless", "ext": ".png", "quality": None},
        {"id": "webp-lossless", "codec": "webp-lossless", "mode": "lossless", "ext": ".webp", "quality": None},
    ]
    for quality in (95, 90, 85, 80, 75):
        specs.append({"id": f"jpeg-q{quality}", "codec": "jpeg", "mode": "lossy", "ext": ".jpg", "quality": quality})
        specs.append({"id": f"webp-q{quality}", "codec": "webp", "mode": "lossy", "ext": ".webp", "quality": quality})
    for quality in (95, 90, 85, 80):
        specs.append({"id": f"avif-q{quality}", "codec": "avif", "mode": "lossy", "ext": ".avif", "quality": quality})
    for quality in (95, 90, 85):
        specs.append({"id": f"jxl-q{quality}", "codec": "jxl", "mode": "lossy", "ext": ".jxl", "quality": quality})
    return specs


def image_candidate_rounds() -> list[list[dict[str, Any]]]:
    first = image_candidates()
    second = [
        {"id": "avif-q75", "codec": "avif", "mode": "lossy", "ext": ".avif", "quality": 75},
        {"id": "avif-q70", "codec": "avif", "mode": "lossy", "ext": ".avif", "quality": 70},
        {"id": "jxl-q80", "codec": "jxl", "mode": "lossy", "ext": ".jxl", "quality": 80},
        {"id": "webp-q70", "codec": "webp", "mode": "lossy", "ext": ".webp", "quality": 70},
        {"id": "jpeg-q65", "codec": "jpeg", "mode": "lossy", "ext": ".jpg", "quality": 65},
    ]
    return [first, second]


def encode_image(array: np.ndarray, mode: str, spec: dict[str, Any]) -> bytes:
    image = Image.fromarray(array, mode=mode)
    codec = spec["codec"]
    quality = spec.get("quality")
    buffer = io.BytesIO()
    if codec == "png":
        image.save(buffer, format="PNG", optimize=True, compress_level=9)
    elif codec == "webp-lossless":
        image.save(buffer, format="WEBP", lossless=True, method=6)
    elif codec == "jpeg":
        image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=True)
    elif codec == "webp":
        image.save(buffer, format="WEBP", quality=quality, method=6)
    elif codec == "avif":
        data = np.ascontiguousarray(np.asarray(image.convert("RGB")))
        return imagecodecs.avif_encode(data, level=quality, speed=6)
    elif codec == "jxl":
        data = np.ascontiguousarray(np.asarray(image.convert("RGB")))
        return imagecodecs.jpegxl_encode(data, level=quality, effort=3)
    elif codec == "bmp":
        image.save(buffer, format="BMP")
    elif codec == "tiff":
        image.save(buffer, format="TIFF", compression=spec.get("compression", "tiff_deflate"))
    elif codec == "gif":
        image.convert("P").save(buffer, format="GIF")
    elif codec == "jxr":
        if image.mode == "RGBA":
            data = np.ascontiguousarray(np.asarray(image))
            return imagecodecs.jpegxr_encode(data, level=quality, hasalpha=True)
        data = np.ascontiguousarray(np.asarray(image.convert("RGB")))
        return imagecodecs.jpegxr_encode(data, level=quality)
    else:
        raise ValueError(f"Codec image inconnu : {codec}")
    return buffer.getvalue()


def decode_image(payload: bytes, spec: dict[str, Any]) -> np.ndarray:
    codec = spec["codec"]
    if codec == "avif":
        return np.asarray(imagecodecs.avif_decode(payload))
    if codec == "jxl":
        return np.asarray(imagecodecs.jpegxl_decode(payload))
    if codec == "jxr":
        return np.asarray(imagecodecs.jpegxr_decode(payload))
    with Image.open(io.BytesIO(payload)) as image:
        image.load()
        if codec in ("png", "webp-lossless", "bmp", "tiff"):
            return np.asarray(image)
        return np.asarray(image.convert("RGB"))
