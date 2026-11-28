from __future__ import annotations

from pathlib import Path
from typing import Any

from .profiler import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS

ALIASES = {
    ".jpeg": ".jpg",
    ".tif": ".tiff",
    ".oga": ".ogg",
    ".opus": ".ogg",
    ".aif": ".aiff",
    ".mpeg": ".mpg",
    ".m4v": ".mp4",
}

IMAGE_EXTRA = {
    ".bmp": [{"id": "bmp", "codec": "bmp", "mode": "lossless", "ext": ".bmp", "quality": None}],
    ".tiff": [
        {"id": "tiff-deflate", "codec": "tiff", "mode": "lossless", "ext": ".tiff", "compression": "tiff_deflate"},
        {"id": "tiff-lzw", "codec": "tiff", "mode": "lossless", "ext": ".tiff", "compression": "tiff_lzw"},
        {"id": "tiff-packbits", "codec": "tiff", "mode": "lossless", "ext": ".tiff", "compression": "tiff_packbits"},
    ],
    ".gif": [{"id": "gif", "codec": "gif", "mode": "lossy", "ext": ".gif", "quality": None}],
    ".jxr": [
        {"id": "jxr-lossless", "codec": "jxr", "mode": "lossless", "ext": ".jxr", "level": None},
        {"id": "jxr-q95", "codec": "jxr", "mode": "lossy", "ext": ".jxr", "level": 95},
        {"id": "jxr-q85", "codec": "jxr", "mode": "lossy", "ext": ".jxr", "level": 85},
    ],
}

AUDIO_EXTRA = {
    ".wav": [
        {"id": "wav-pcm32", "codec": "pcm_f32le", "mode": "lossless", "ext": ".wav"},
        {"id": "wav-pcm16", "codec": "pcm_s16le", "mode": "lossy", "ext": ".wav"},
    ],
    ".aiff": [
        {"id": "aiff-pcm24", "codec": "pcm_s24be", "mode": "lossless", "ext": ".aiff"},
        {"id": "aiff-pcm16", "codec": "pcm_s16le", "mode": "lossy", "ext": ".aiff"},
    ],
    ".aac": [
        {"id": "aac-adts-192", "codec": "aac_adts", "mode": "lossy", "ext": ".aac", "bitrate": "192k"},
        {"id": "aac-adts-128", "codec": "aac_adts", "mode": "lossy", "ext": ".aac", "bitrate": "128k"},
        {"id": "aac-adts-96", "codec": "aac_adts", "mode": "lossy", "ext": ".aac", "bitrate": "96k"},
    ],
    ".wma": [
        {"id": "wma-192", "codec": "wmav2", "mode": "lossy", "ext": ".wma", "bitrate": "192k"},
        {"id": "wma-128", "codec": "wmav2", "mode": "lossy", "ext": ".wma", "bitrate": "128k"},
    ],
}

VIDEO_EXTRA = {
    ".mp4": [
        {"id": "x264-lossless", "codec": "libx264", "mode": "lossless", "ext": ".mp4", "qp": 0, "pix_fmt": "yuv444p"},
    ],
    ".avi": [
        {"id": "avi-ffv1", "codec": "ffv1", "mode": "lossless", "ext": ".avi", "level": "3"},
        {"id": "avi-mpeg4-q5", "codec": "mpeg4", "mode": "lossy", "ext": ".avi", "qscale": 5},
        {"id": "avi-mjpeg-q3", "codec": "mjpeg", "mode": "lossy", "ext": ".avi", "qscale": 3},
    ],
    ".mov": [
        {"id": "mov-x264-crf23", "codec": "libx264", "mode": "lossy", "ext": ".mov", "crf": 23},
        {"id": "mov-mpeg4-q5", "codec": "mpeg4", "mode": "lossy", "ext": ".mov", "qscale": 5},
    ],
    ".ts": [
        {"id": "ts-x264-crf23", "codec": "libx264", "mode": "lossy", "ext": ".ts", "crf": 23},
        {"id": "ts-mpeg2-q5", "codec": "mpeg2video", "mode": "lossy", "ext": ".ts", "qscale": 5},
    ],
    ".flv": [
        {"id": "flv-x264-crf23", "codec": "libx264", "mode": "lossy", "ext": ".flv", "crf": 23},
        {"id": "flv-flv1-q5", "codec": "flv", "mode": "lossy", "ext": ".flv", "qscale": 5},
    ],
    ".wmv": [
        {"id": "wmv2-192", "codec": "wmv2", "mode": "lossy", "ext": ".wmv", "bitrate": "192k"},
        {"id": "wmv2-128", "codec": "wmv2", "mode": "lossy", "ext": ".wmv", "bitrate": "128k"},
    ],
    ".mpg": [
        {"id": "mpeg2-q5", "codec": "mpeg2video", "mode": "lossy", "ext": ".mpg", "qscale": 5},
        {"id": "mpeg2-600k", "codec": "mpeg2video", "mode": "lossy", "ext": ".mpg", "bitrate": "600k"},
    ],
}


def canonical_extension(extension: str) -> str:
    value = str(extension).lower()
    if value and not value.startswith("."):
        value = "." + value
    return ALIASES.get(value, value)


def source_extension(path: str | Path) -> str:
    return Path(path).suffix.lower()


def family_for_extension(extension: str) -> str | None:
    value = canonical_extension(extension)
    if value in {canonical_extension(item) for item in IMAGE_EXTENSIONS}:
        return "image"
    if value in {canonical_extension(item) for item in AUDIO_EXTENSIONS}:
        return "audio"
    if value in {canonical_extension(item) for item in VIDEO_EXTENSIONS}:
        return "video"
    return None


def with_extension(spec: dict[str, Any], extension: str) -> dict[str, Any]:
    result = dict(spec)
    result["ext"] = extension
    if spec.get("ext") != extension:
        result["id"] = f"{spec['id']}-{extension.lstrip('.')}"
    return result


def preserve_specs(family: str, extension: str) -> list[dict[str, Any]]:
    from . import codecs_audio, codecs_image, codecs_video

    canonical = canonical_extension(extension)
    if family == "image":
        rounds, extra = codecs_image.image_candidate_rounds(), IMAGE_EXTRA
    elif family == "audio":
        rounds, extra = codecs_audio.audio_candidate_rounds(), AUDIO_EXTRA
    elif family == "video":
        rounds, extra = codecs_video.video_candidate_rounds(), VIDEO_EXTRA
    else:
        return []
    base = [spec for group in rounds for spec in group]

    specs = [
        with_extension(spec, extension)
        for spec in base
        if canonical_extension(spec.get("ext", "")) == canonical
    ]
    specs.extend(
        with_extension(spec, extension)
        for spec in extra.get(canonical, [])
        if canonical_extension(spec["ext"]) == canonical
    )
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for spec in specs:
        if spec["id"] not in seen:
            seen.add(spec["id"])
            unique.append(spec)
    if unique:
        return unique
    return [
        {
            "id": f"original-{extension.lstrip('.')}",
            "codec": "copy",
            "mode": "lossless",
            "ext": extension,
            "copy": True,
        }
    ]
