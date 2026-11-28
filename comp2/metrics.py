from __future__ import annotations

import hashlib
import math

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
    x = np.asarray(reference, dtype=np.float64).reshape(-1)
    y = np.asarray(reconstructed, dtype=np.float64).reshape(-1)
    n = min(len(x), len(y))
    x = x[:n]
    y = y[:n]
    rms_x = float(np.sqrt(np.mean(x * x))) if n else 0.0
    rms_y = float(np.sqrt(np.mean(y * y))) if n else 0.0
    peak = float(np.max(np.abs(x))) if n else 0.0
    error_rms = float(np.sqrt(np.mean((x - y) ** 2))) if n else 0.0
    dynamic = 20.0 * math.log10(peak / rms_x) if peak > 0.0 and rms_x > 0.0 else 0.0
    snr = 20.0 * math.log10(rms_x / error_rms) if error_rms > 0.0 and rms_x > 0.0 else math.inf
    return {
        "rms_original": rms_x,
        "rms_reconstructed": rms_y,
        "dynamic_range_db": dynamic,
        "snr_db": snr,
    }


def metrics_from_arrays(
    reference: np.ndarray, reconstructed: np.ndarray, *, peak: float = 255.0, with_ssim: bool = True
) -> "Metrics":
    from .models import Metrics

    x = np.asarray(reference)
    y = np.asarray(reconstructed)
    if x.shape != y.shape:
        n = min(len(x), len(y))
        x = x[:n]
        y = y[:n]
    value = mse(x, y)
    return Metrics(
        mae=mae(x, y),
        mse=value,
        psnr=psnr_from_mse(value, peak),
        ssim=ssim(x, y) if with_ssim else None,
        exact=bool(np.array_equal(x, y)),
    )


def metrics_from_audio(reference: np.ndarray, reconstructed: np.ndarray) -> "Metrics":
    from .models import Metrics

    x = np.asarray(reference)
    y = np.asarray(reconstructed)
    n = min(len(x), len(y))
    x = x[:n]
    y = y[:n]
    value = mse(x, y)
    result = metrics_from_arrays(x, y, peak=1.0, with_ssim=False)
    result.mse = value
    result.psnr = psnr_from_mse(value, 1.0)
    stats = audio_statistics(x, y)
    result.rms_original = stats["rms_original"]
    result.rms_reconstructed = stats["rms_reconstructed"]
    result.dynamic_range_db = stats["dynamic_range_db"]
    result.snr_db = stats["snr_db"]
    return result


def metrics_from_frame_sets(reference: np.ndarray, reconstructed: np.ndarray) -> "Metrics":
    from .models import Metrics

    count = min(len(reference), len(reconstructed))
    if count == 0:
        return Metrics()
    values = [
        metrics_from_arrays(reference[i], reconstructed[i], peak=255.0, with_ssim=True)
        for i in range(count)
    ]
    error = float(np.mean([v.mse for v in values]))
    exact = all(v.exact for v in values)
    return Metrics(
        mae=float(np.mean([v.mae for v in values])),
        mse=error,
        psnr=math.inf if exact else psnr_from_mse(error, 255.0),
        ssim=float(np.mean([v.ssim or 0.0 for v in values])),
        exact=exact,
    )


def lossless_metrics() -> "Metrics":
    from .models import Metrics

    return Metrics(mae=0.0, mse=0.0, psnr=math.inf, ssim=1.0, exact=True)
