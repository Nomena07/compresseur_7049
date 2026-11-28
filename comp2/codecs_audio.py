from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .utils import run_command

SAMPLE_RATE = 48000
CHANNELS = 2

FORMATS = {
    ".flac": "flac",
    ".opus": "opus",
    ".ogg": "ogg",
    ".oga": "ogg",
    ".mp3": "mp3",
    ".m4a": "mp4",
    ".aac": "adts",
    ".wav": "wav",
    ".aiff": "aiff",
    ".aif": "aiff",
    ".wma": "asf",
}


def audio_candidates() -> list[dict[str, Any]]:
    return [
        {"id": "flac-5", "codec": "flac", "mode": "lossless", "ext": ".flac", "level": "5"},
        {"id": "flac-12", "codec": "flac", "mode": "lossless", "ext": ".flac", "level": "12"},
        {"id": "opus-128", "codec": "opus", "mode": "lossy", "ext": ".opus", "bitrate": "128k"},
        {"id": "opus-96", "codec": "opus", "mode": "lossy", "ext": ".opus", "bitrate": "96k"},
        {"id": "opus-64", "codec": "opus", "mode": "lossy", "ext": ".opus", "bitrate": "64k"},
        {"id": "mp3-192", "codec": "mp3", "mode": "lossy", "ext": ".mp3", "bitrate": "192k"},
        {"id": "mp3-128", "codec": "mp3", "mode": "lossy", "ext": ".mp3", "bitrate": "128k"},
        {"id": "aac-192", "codec": "aac", "mode": "lossy", "ext": ".m4a", "bitrate": "192k"},
        {"id": "aac-128", "codec": "aac", "mode": "lossy", "ext": ".m4a", "bitrate": "128k"},
    ]


def audio_candidate_rounds() -> list[list[dict[str, Any]]]:
    first = audio_candidates()
    second = [
        {"id": "opus-48", "codec": "opus", "mode": "lossy", "ext": ".opus", "bitrate": "48k"},
        {"id": "opus-32", "codec": "opus", "mode": "lossy", "ext": ".opus", "bitrate": "32k"},
        {"id": "mp3-96", "codec": "mp3", "mode": "lossy", "ext": ".mp3", "bitrate": "96k"},
        {"id": "aac-96", "codec": "aac", "mode": "lossy", "ext": ".m4a", "bitrate": "96k"},
    ]
    return [first, second]


def read_audio(path: str | Path, max_seconds: float | None = None) -> np.ndarray:
    command = [
        "ffmpeg", "-v", "error",
    ]
    if max_seconds is not None:
        command += ["-t", str(max_seconds)]
    command += [
        "-i", str(path), "-vn", "-map", "0:a:0",
        "-ac", str(CHANNELS), "-ar", str(SAMPLE_RATE),
        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    return np.frombuffer(run_command(command), dtype="<f4").astype(np.float64).reshape(-1, CHANNELS)


def decode_audio(payload: bytes, max_seconds: float | None = None) -> np.ndarray:
    command = ["ffmpeg", "-v", "error"]
    if max_seconds is not None:
        command += ["-t", str(max_seconds)]
    command += [
        "-i", "pipe:0", "-vn", "-map", "0:a:0",
        "-ac", str(CHANNELS), "-ar", str(SAMPLE_RATE),
        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    return np.frombuffer(run_command(command, stdin=payload), dtype="<f4").astype(np.float64).reshape(-1, CHANNELS)


def encode_audio(path: str | Path, spec: dict[str, Any]) -> bytes:
    codec = spec["codec"]
    if codec == "flac":
        args = ["-c:a", "flac", "-compression_level", str(spec["level"])]
        extension = ".flac"
    elif codec == "opus":
        args = ["-c:a", "libopus", "-b:a", str(spec["bitrate"]), "-vbr", "on"]
        extension = ".opus"
    elif codec == "mp3":
        args = ["-c:a", "libmp3lame", "-b:a", str(spec["bitrate"])]
        extension = ".mp3"
    elif codec == "aac":
        args = ["-c:a", "aac", "-b:a", str(spec["bitrate"])]
        extension = ".m4a"
    elif codec in ("pcm_f32le", "pcm_s24be", "pcm_s16le"):
        args = ["-c:a", codec]
        extension = ".wav"
    elif codec == "aac_adts":
        args = ["-c:a", "aac", "-b:a", str(spec["bitrate"])]
        extension = ".aac"
    elif codec == "wmav2":
        args = ["-c:a", "wmav2", "-b:a", str(spec["bitrate"])]
        extension = ".wma"
    else:
        raise ValueError(f"Codec audio inconnu : {codec}")
    extension = spec.get("ext", extension)
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / f"encoded{extension}"
        run_command(
            ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vn", "-map", "0:a:0"]
            + args
            + ["-f", FORMATS.get(extension, extension.lstrip(".")), str(output)],
            timeout=600,
        )
        return output.read_bytes()
