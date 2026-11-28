from __future__ import annotations

from pathlib import Path

import numpy as np

from .models import Profile
from .utils import ffprobe_data, first_stream

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".avif", ".jxl", ".jxr"
}
AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".aiff", ".aif", ".wma"
}
VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".ts", ".flv", ".wmv", ".mpg", ".mpeg"
}


def byte_entropy(path: Path, limit: int = 1_048_576) -> float:
    with path.open("rb") as handle:
        sample = handle.read(limit)
    if not sample:
        return 0.0
    counts = np.bincount(np.frombuffer(sample, dtype=np.uint8), minlength=256).astype(np.float64)
    probabilities = counts[counts > 0] / len(sample)
    return float(-np.sum(probabilities * np.log2(probabilities)))


def detect_family(path: Path) -> str:
    extension = path.suffix.lower()
    if extension in IMAGE_EXTENSIONS:
        return "image"
    if extension in AUDIO_EXTENSIONS:
        return "audio"
    if extension in VIDEO_EXTENSIONS:
        return "video"
    with path.open("rb") as handle:
        header = handle.read(16)
    if header.startswith(b"\x89PNG\r\n\x1a\n") or header.startswith(b"\xff\xd8\xff"):
        return "image"
    if header.startswith(b"RIFF") and len(header) >= 12 and header[8:12] == b"WAVE":
        return "audio"
    if header.startswith(b"fLaC") or header.startswith(b"OggS"):
        return "audio"
    if header.startswith(b"RIFF") and len(header) >= 12 and header[8:12] == b"AVI ":
        return "video"
    if len(header) >= 8 and header[4:8] in (b"ftyp", b"moov", b"mdat"):
        return "video"
    return "data"


def profile_file(path: str | Path) -> Profile:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(str(source))
    family = detect_family(source)
    details: dict[str, object] = {}
    warnings: list[str] = []
    if family in ("audio", "video"):
        try:
            info = ffprobe_data(source)
            fmt = info.get("format", {})
            duration = float(fmt.get("duration", 0.0))
            details["duration_s"] = round(duration, 3)
            if family == "audio":
                stream = first_stream(info, "audio")
                if stream:
                    details["sample_rate"] = int(stream.get("sample_rate", 0))
                    details["channels"] = int(stream.get("channels", 0))
                    details["codec"] = stream.get("codec_name", "")
            else:
                stream = first_stream(info, "video")
                if stream:
                    details["width"] = int(stream.get("width", 0))
                    details["height"] = int(stream.get("height", 0))
                    details["fps"] = stream.get("r_frame_rate", "0/0")
                    details["codec"] = stream.get("codec_name", "")
        except Exception as exc:
            warnings.append(f"ffprobe indisponible : {exc}")
    elif family == "image":
        try:
            from PIL import Image

            with Image.open(source) as image:
                details["width"], details["height"] = image.size
                details["mode"] = image.mode
                details["format"] = image.format
        except Exception as exc:
            warnings.append(f"Pillow indisponible : {exc}")
    entropy = byte_entropy(source)
    if family == "data" and entropy >= 7.85:
        warnings.append("Entropie proche de 8 bits/octet : données déjà compressées ou chiffrées.")
    return Profile(
        path=str(source.resolve()),
        family=family,
        size=source.stat().st_size,
        extension=source.suffix.lower(),
        entropy=entropy,
        details=details,
        warnings=warnings,
    )
