from __future__ import annotations

import hashlib
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def reduction_percent(original_size: int, compressed_size: int) -> float:
    if original_size <= 0:
        return 0.0
    return 100.0 * (1.0 - compressed_size / original_size)


def mae(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    return float(np.mean(np.abs(x - y)))


def mse(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    return float(np.mean((x - y) ** 2))


def psnr_from_mse(value: float, peak: float) -> float:
    if value <= 0.0:
        return math.inf
    return 10.0 * math.log10((peak * peak) / value)


def ssim(a: np.ndarray, b: np.ndarray, window: int = 7) -> float:
    from scipy.ndimage import uniform_filter

    x = np.asarray(a, dtype=np.float32)
    y = np.asarray(b, dtype=np.float32)
    if x.shape != y.shape:
        return 0.0
    if x.ndim == 3:
        values = [ssim(x[..., c], y[..., c], window) for c in range(x.shape[2])]
        return float(np.mean(values))
    if x.ndim != 2:
        return 0.0
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mx = uniform_filter(x, size=window, mode="reflect")
    my = uniform_filter(y, size=window, mode="reflect")
    xx = uniform_filter(x * x, size=window, mode="reflect")
    yy = uniform_filter(y * y, size=window, mode="reflect")
    xy = uniform_filter(x * y, size=window, mode="reflect")
    vx = xx - mx * mx
    vy = yy - my * my
    vxy = xy - mx * my
    numerator = (2.0 * mx * my + c1) * (2.0 * vxy + c2)
    denominator = (mx * mx + my * my + c1) * (vx + vy + c2)
    return float(np.mean(numerator / denominator))


def audio_statistics(reference: np.ndarray, reconstructed: np.ndarray) -> dict[str, float]:
    x = np.asarray(reference, dtype=np.float64)
    y = np.asarray(reconstructed, dtype=np.float64)
    n = min(len(x), len(y))
    x = x[:n]
    y = y[:n]
    rms_x = float(np.sqrt(np.mean(x * x)))
    rms_y = float(np.sqrt(np.mean(y * y)))
    peak = float(np.max(np.abs(x))) if n else 0.0
    error_rms = float(np.sqrt(np.mean((x - y) ** 2))) if n else 0.0
    if peak > 0.0 and rms_x > 0.0:
        dynamic = 20.0 * math.log10(peak / rms_x)
    else:
        dynamic = 0.0
    if error_rms > 0.0 and rms_x > 0.0:
        snr = 20.0 * math.log10(rms_x / error_rms)
    else:
        snr = math.inf
    return {
        "rms_original": rms_x,
        "rms_reconstructed": rms_y,
        "dynamic_range_db": dynamic,
        "snr_db": snr,
    }


def run_command(
    command: list[str], *, stdin: bytes | None = None, timeout: int = 300
) -> bytes:
    process = subprocess.run(
        command,
        input=stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )
    if process.returncode != 0:
        message = process.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(message[-800:] or f"Command failed: {command[0]}")
    return process.stdout


def ffprobe_data(path: str | Path) -> dict[str, Any]:
    import json

    output = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ]
    )
    return json.loads(output.decode("utf-8"))


def first_stream(info: dict[str, Any], kind: str) -> dict[str, Any] | None:
    for stream in info.get("streams", []):
        if stream.get("codec_type") == kind:
            return stream
    return None
