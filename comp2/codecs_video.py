from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .models import SearchConfig
from .utils import run_command

FORMATS = {
    ".mkv": "matroska",
    ".mp4": "mp4",
    ".m4v": "mp4",
    ".webm": "webm",
    ".avi": "avi",
    ".mov": "mov",
    ".ts": "mpegts",
    ".flv": "flv",
    ".wmv": "asf",
    ".mpg": "mpeg",
    ".mpeg": "mpeg",
}


def video_candidates() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {"id": "ffv1-lossless", "codec": "ffv1", "mode": "lossless", "ext": ".mkv", "level": "3"},
    ]
    for crf in (28, 23, 18):
        specs.append({"id": f"x264-crf{crf}", "codec": "libx264", "mode": "lossy", "ext": ".mp4", "crf": crf})
        specs.append({"id": f"x265-crf{crf}", "codec": "libx265", "mode": "lossy", "ext": ".mkv", "crf": crf})
    for crf in (36, 32, 28):
        specs.append({"id": f"vp9-crf{crf}", "codec": "libvpx-vp9", "mode": "lossy", "ext": ".webm", "crf": crf})
        specs.append({"id": f"vp8-crf{crf}", "codec": "libvpx", "mode": "lossy", "ext": ".webm", "crf": crf})
    return specs


def video_candidate_rounds() -> list[list[dict[str, Any]]]:
    first = video_candidates()
    second = [
        {"id": "x265-crf30-medium", "codec": "libx265", "mode": "lossy", "ext": ".mkv", "crf": 30, "preset": "medium"},
        {"id": "x265-crf31-medium", "codec": "libx265", "mode": "lossy", "ext": ".mkv", "crf": 31, "preset": "medium"},
        {"id": "x265-300k-medium", "codec": "libx265", "mode": "lossy", "ext": ".mkv", "bitrate": "300k", "preset": "medium"},
        {"id": "vp9-crf40-cpu4", "codec": "libvpx-vp9", "mode": "lossy", "ext": ".webm", "crf": 40, "cpu_used": 4},
    ]
    third = [
        {"id": "x265-360-crf30", "codec": "libx265", "mode": "lossy", "ext": ".mkv", "crf": 30, "preset": "medium", "scale_width": 360},
        {"id": "x265-360-crf32", "codec": "libx265", "mode": "lossy", "ext": ".mkv", "crf": 32, "preset": "fast", "scale_width": 360},
        {"id": "x265-320-crf32", "codec": "libx265", "mode": "lossy", "ext": ".mkv", "crf": 32, "preset": "fast", "scale_width": 320},
    ]
    fourth = [
        {"id": "x265-250k-medium", "codec": "libx265", "mode": "lossy", "ext": ".mkv", "bitrate": "250k", "preset": "medium"},
        {"id": "vp9-300k-cpu4", "codec": "libvpx-vp9", "mode": "lossy", "ext": ".webm", "bitrate": "300k", "cpu_used": 4},
    ]
    return [first, second, third, fourth]


def scaled_size(width: int, height: int, max_width: int) -> tuple[int, int]:
    target_width = min(int(width), int(max_width))
    target_width = max(2, target_width - target_width % 2)
    ratio = target_width / max(1, width)
    target_height = max(2, int(round(height * ratio / 2.0) * 2))
    return target_width, target_height


def read_frames(
    path: str | Path, config: SearchConfig, size: tuple[int, int]
) -> np.ndarray:
    width, height = size
    command = [
        "ffmpeg", "-v", "error",
        "-t", str(config.max_video_seconds),
        "-i", str(path), "-an", "-map", "0:v:0",
        "-vf", f"scale={width}:{height},format=yuv420p",
        "-frames:v", str(config.video_max_frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = run_command(command, timeout=600)
    frame_bytes = width * height * 3
    usable = len(raw) - (len(raw) % frame_bytes)
    if usable <= 0:
        raise RuntimeError("Aucune image vidéo n'a pu être décodée.")
    return np.frombuffer(raw[:usable], dtype=np.uint8).reshape(-1, height, width, 3)


def _size_after_options(spec: dict[str, Any], size: tuple[int, int]) -> tuple[int, int]:
    width, height = size
    scale_width = spec.get("scale_width")
    if scale_width:
        width = min(width, int(scale_width))
        width = max(2, width - width % 2)
        height = max(2, int(round(size[1] * width / size[0] / 2.0) * 2))
    return width, height


def _rate_arguments(spec: dict[str, Any]) -> list[str]:
    bitrate = spec.get("bitrate")
    if "qscale" in spec:
        return ["-q:v", str(spec["qscale"])]
    if bitrate:
        value = str(bitrate)
        suffix = value[-1].lower() if value[-1].lower() in ("k", "m") else ""
        number = int(value[:-1]) if suffix else int(value)
        return ["-b:v", value, "-maxrate", value, "-bufsize", f"{number * 2}{suffix}"]
    return ["-crf", str(spec["crf"])]


def encode_video(
    path: str | Path, spec: dict[str, Any], config: SearchConfig, size: tuple[int, int]
) -> bytes:
    width, height = _size_after_options(spec, size)
    codec = spec["codec"]
    preset = spec.get("preset", "ultrafast")
    cpu_used = str(spec.get("cpu_used", 8))
    pixel_format = spec.get("pix_fmt", "yuv420p")
    if codec == "ffv1":
        args = ["-c:v", "ffv1", "-level", str(spec["level"]), "-pix_fmt", pixel_format]
        extension = ".mkv"
    elif codec == "libx264":
        rate = ["-qp", str(spec["qp"])] if "qp" in spec else _rate_arguments(spec)
        args = ["-c:v", "libx264", "-preset", preset, *rate, "-pix_fmt", pixel_format]
        extension = ".mp4"
    elif codec == "libx265":
        args = [
            "-c:v", "libx265", "-preset", preset, *_rate_arguments(spec), "-pix_fmt", pixel_format
        ]
        extension = ".mkv"
    elif codec in ("libvpx-vp9", "libvpx"):
        rate = ["-b:v", str(spec["bitrate"])] if spec.get("bitrate") else ["-b:v", "0", "-crf", str(spec["crf"])]
        args = [
            "-c:v", codec, *rate, "-deadline", "realtime",
            "-cpu-used", cpu_used, "-pix_fmt", pixel_format,
        ]
        extension = ".webm"
    elif codec in ("mpeg4", "mjpeg", "mpeg2video", "flv", "wmv2"):
        args = ["-c:v", codec, *_rate_arguments(spec), "-pix_fmt", pixel_format]
        extension = ".mkv"
    else:
        raise ValueError(f"Codec vidéo inconnu : {codec}")
    extension = spec.get("ext", extension)
    filters = [f"scale={width}:{height}"]
    if spec.get("fps"):
        filters.append(f"fps={spec['fps']}")
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / f"encoded{extension}"
        command = [
            "ffmpeg", "-v", "error", "-y",
            "-t", str(config.max_video_seconds),
            "-i", str(path), "-an", "-map", "0:v:0",
            "-vf", ",".join(filters),
        ] + args + ["-f", FORMATS[extension], str(output)]
        run_command(command, timeout=900)
        return output.read_bytes()
